import argparse
import concurrent.futures
import json
import os
import re
import threading
import time
from pathlib import Path
from urllib.parse import urlparse

import httpx

ROLES = [
    ("planner", "TRUSTED_PLANNER_JSON", "planner.json"),
    ("jury", "TRUSTED_JURY_JSON", "jury.json"),
    ("worker", "WORKERS_JSON", "workers.json"),
]

GEO_KEYWORDS = (
    "region", "country", "geo", "location", "not available in your",
    "not supported in your", "unsupported country", "forbidden area",
    "access denied from your ip", "blocked ip", "mainland",
)
WAF_MARKERS = (
    "just a moment", "cf-browser-verification", "attention required",
    "cloudflare", "<!doctype html", "<html", "access denied |",
)
_URL_RE = re.compile(r"https?://\S+", re.IGNORECASE)
_IP_RE = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")
_GENERIC_LABELS = {
    "api", "sub", "www", "inference", "integrate", "free", "cloud", "prod", "app", "gateway",
}


def _collect_private_tokens(base_url: str) -> list[str]:
    host = (urlparse(base_url).netloc or "").split(":")[0].lower().strip()
    if not host or host in ("localhost", "127.0.0.1", "::1"):
        return []
    tokens = {host}
    parts = host.split(".")
    if len(parts) >= 2:
        tokens.add(".".join(parts[-2:]))
        for p in parts[:-1]:
            if len(p) >= 4 and p not in _GENERIC_LABELS:
                tokens.add(p)
    return sorted(tokens, key=len, reverse=True)


def _scrub_private(text: str, tokens: list[str]) -> str:
    s = _URL_RE.sub("[url]", text or "")
    s = _IP_RE.sub("[ip]", s)
    for tok in tokens:
        s = re.sub(re.escape(tok), "[redacted]", s, flags=re.IGNORECASE)
    return s


def classify_http(status_code: int, ctype: str, body: str) -> str:
    low = (body or "").lower()
    ct = (ctype or "").lower()
    if status_code == 451 or (status_code == 403 and any(k in low for k in GEO_KEYWORDS)):
        return "GEO/IP BLOCK"
    if "text/html" in ct or any(m in low for m in WAF_MARKERS):
        return "WAF/HTML"
    if status_code == 403:
        return "GEO/IP OR 403"
    if status_code == 401:
        return "401 AUTH"
    if status_code == 404:
        return "404 MODEL/URL"
    if status_code == 429:
        return "429 RATE LIMIT"
    if status_code == 400:
        return "400 BAD REQ"
    if status_code >= 500:
        return f"{status_code} UPSTREAM"
    return f"HTTP-{status_code}"


def clean_snippet(text: str, tokens: list[str], limit: int = 110) -> str:
    s = re.sub(r"\s+", " ", _scrub_private(text or "", tokens)).strip()
    return s[:limit].replace("|", "/")


def load_targets(secrets_dir: Path | None) -> tuple[list[dict], list[str]]:
    dedup: dict[tuple, dict] = {}
    order: list[tuple] = []
    private_tokens: set[str] = set()

    for role, env_name, filename in ROLES:
        raw = os.environ.get(env_name, "").strip()
        if not raw and secrets_dir:
            fp = secrets_dir / filename
            if fp.exists():
                raw = fp.read_text(encoding="utf-8").strip()
        if not raw:
            continue
        configs = json.loads(raw)
        for idx, cfg in enumerate(configs):
            base_url = cfg["base_url"].strip()
            api_key = cfg["api_key"].strip()
            private_tokens.update(_collect_private_tokens(base_url))
            group = cfg.get("provider_group") or f"{role}_{idx}"
            cap = max(1, int(cfg.get("provider_max_inflight", 2)))
            api_mode = cfg.get("api", "chat")
            extra_headers = cfg.get("extra_headers") or {}
            prov_timeout = float(cfg.get("timeout", 45.0))
            models = cfg.get("models") or [
                {"name": cfg["name"], "id": cfg["model"], "max_inflight": cap}
            ]
            for m in models:
                m_api = m.get("api", api_mode)
                key = (group, m["id"], base_url, m_api)
                if key in dedup:
                    if role not in dedup[key]["roles"]:
                        dedup[key]["roles"].append(role)
                    continue
                dedup[key] = {
                    "roles": [role],
                    "group": group,
                    "name": m["name"],
                    "model_id": m["id"],
                    "api": m_api,
                    "base_url": base_url,
                    "api_key": api_key,
                    "cap": min(cap, max(1, int(m.get("max_inflight", cap)))),
                    "stream": bool(m.get("stream", cfg.get("stream", False))),
                    "timeout": float(m.get("timeout", prov_timeout)),
                    "extra_headers": extra_headers,
                    "reasoning_effort": m.get("reasoning_effort"),
                    "extra_body": m.get("extra_body"),
                }
                order.append(key)

    return [dedup[k] for k in order], sorted(private_tokens, key=len, reverse=True)


def probe_one(target: dict, sem: threading.Semaphore, max_timeout: float, tokens: list[str]) -> dict:
    timeout_s = min(target["timeout"], max_timeout)
    if target["group"] == "t1":
        timeout_s = min(target["timeout"], max(max_timeout, 75.0))

    headers = {
        "Authorization": f"Bearer {target['api_key']}",
        "Content-Type": "application/json",
        **target["extra_headers"],
    }
    is_responses = target["api"] == "responses"
    if is_responses:
        url = target["base_url"].rstrip("/") + "/responses"
        headers["Accept"] = "text/event-stream"
        payload = {
            "model": target["model_id"],
            "instructions": 'Reply with ONLY valid JSON: {"ok": true}',
            "input": [{"role": "user", "content": "ping"}],
            "store": False,
            "stream": True,
        }
        use_stream = True
    else:
        url = target["base_url"].rstrip("/") + "/chat/completions"
        payload = {
            "model": target["model_id"],
            "messages": [
                {"role": "system", "content": 'Reply with ONLY valid JSON: {"ok": true}'},
                {"role": "user", "content": "ping"},
            ],
            "stream": target["stream"],
        }
        if target["reasoning_effort"]:
            payload["reasoning_effort"] = target["reasoning_effort"]
        if isinstance(target["extra_body"], dict):
            payload.update(target["extra_body"])
        use_stream = target["stream"]

    res = {
        "roles": "+".join(target["roles"]),
        "group": target["group"],
        "name": target["name"],
        "model_id": target["model_id"],
        "ok": False,
        "category": "UNKNOWN",
        "http_status": None,
        "latency_s": 0.0,
        "detail": "",
    }

    with sem:
        t0 = time.monotonic()
        http_timeout = httpx.Timeout(connect=15.0, read=timeout_s, write=20.0, pool=15.0)
        try:
            with httpx.Client(timeout=http_timeout, follow_redirects=True) as client:
                if use_stream:
                    with client.stream("POST", url, headers=headers, json=payload) as resp:
                        res["http_status"] = resp.status_code
                        ctype = resp.headers.get("content-type", "")
                        if resp.status_code >= 400:
                            body = resp.read().decode("utf-8", errors="replace")
                            res["category"] = classify_http(resp.status_code, ctype, body)
                            res["detail"] = clean_snippet(body, tokens)
                            res["latency_s"] = round(time.monotonic() - t0, 2)
                            return res

                        if "text/event-stream" not in ctype.lower():
                            body = resp.read().decode("utf-8", errors="replace")
                            return _finalize_body(res, ctype, body, t0, tokens)

                        parts = []
                        final_text = ""
                        deadline = t0 + timeout_s
                        for line in resp.iter_lines():
                            if time.monotonic() > deadline:
                                raise httpx.ReadTimeout("stream wall-clock timeout")
                            if not line or not line.startswith("data:"):
                                continue
                            raw = line[5:].strip()
                            if not raw or raw == "[DONE]":
                                continue
                            try:
                                ev = json.loads(raw)
                            except json.JSONDecodeError:
                                continue
                            if isinstance(ev, dict) and ev.get("error"):
                                res["category"] = "STREAM ERROR"
                                res["detail"] = clean_snippet(json.dumps(ev["error"]), tokens)
                                res["latency_s"] = round(time.monotonic() - t0, 2)
                                return res
                            if is_responses:
                                et = ev.get("type", "")
                                if et == "response.output_text.delta":
                                    parts.append(ev.get("delta", ""))
                                elif et == "response.output_text.done" and ev.get("text"):
                                    final_text = ev["text"]
                            else:
                                ch = (ev.get("choices") or [{}])[0]
                                delta = (ch.get("delta") or {}).get("content")
                                if delta:
                                    parts.append(delta)
                        content = "".join(parts).strip() or final_text.strip()
                        return _finalize_content(res, content, t0, tokens)
                else:
                    resp = client.post(url, headers=headers, json=payload)
                    res["http_status"] = resp.status_code
                    ctype = resp.headers.get("content-type", "")
                    body = resp.text
                    if resp.status_code >= 400:
                        res["category"] = classify_http(resp.status_code, ctype, body)
                        res["detail"] = clean_snippet(body, tokens)
                        res["latency_s"] = round(time.monotonic() - t0, 2)
                        return res
                    return _finalize_body(res, ctype, body, t0, tokens)
        except httpx.TimeoutException as e:
            res["category"] = "TIMEOUT"
            res["detail"] = clean_snippet(str(e) or f"exceeded {timeout_s:.0f}s", tokens)
        except httpx.ConnectError as e:
            res["category"] = "CONN ERROR"
            res["detail"] = clean_snippet(str(e), tokens)
        except Exception as e:
            res["category"] = type(e).__name__
            res["detail"] = clean_snippet(str(e), tokens)
        res["latency_s"] = round(time.monotonic() - t0, 2)
        return res


def _finalize_body(res: dict, ctype: str, body: str, t0: float, tokens: list[str]) -> dict:
    if "text/html" in ctype.lower() or any(m in body.lower() for m in WAF_MARKERS):
        res["category"] = "WAF/HTML"
        res["detail"] = clean_snippet(body, tokens)
        res["latency_s"] = round(time.monotonic() - t0, 2)
        return res
    try:
        data = json.loads(body)
    except json.JSONDecodeError:
        res["category"] = "BAD HTTP JSON"
        res["detail"] = clean_snippet(body, tokens)
        res["latency_s"] = round(time.monotonic() - t0, 2)
        return res
    if isinstance(data, dict) and data.get("error"):
        res["category"] = "API ERROR"
        res["detail"] = clean_snippet(json.dumps(data["error"]), tokens)
        res["latency_s"] = round(time.monotonic() - t0, 2)
        return res
    content = ""
    if isinstance(data, dict):
        if data.get("choices"):
            content = ((data["choices"][0] or {}).get("message") or {}).get("content") or ""
        elif data.get("output_text"):
            content = data["output_text"]
        elif isinstance(data.get("output"), list):
            parts = []
            for item in data["output"]:
                for c in item.get("content", []) if isinstance(item, dict) else []:
                    if isinstance(c, dict) and c.get("text"):
                        parts.append(c["text"])
            content = "".join(parts)
    return _finalize_content(res, content, t0, tokens)


def _finalize_content(res: dict, content: str, t0: float, tokens: list[str]) -> dict:
    res["latency_s"] = round(time.monotonic() - t0, 2)
    text = re.sub(r"<think>.*?</think>", "", content or "", flags=re.DOTALL).strip()
    if text.lstrip(" [*#`").startswith(("Bridge Error", "Bridge Timeout")):
        res["category"] = "BRIDGE ERROR"
        res["detail"] = clean_snippet(text, tokens)
        return res
    if any(m in text.lower() for m in WAF_MARKERS):
        res["category"] = "WAF/HTML"
        res["detail"] = clean_snippet(text, tokens)
        return res
    if not text:
        res["category"] = "EMPTY REPLY"
        res["detail"] = "200 OK with empty content"
        return res
    res["ok"] = True
    res["category"] = "OK"
    res["detail"] = clean_snippet(text, tokens, 50)
    return res


def render_markdown(results: list[dict], env_label: str) -> str:
    passed = sum(1 for r in results if r["ok"])
    lines = [
        f"## Slot & Model Probe — {env_label}",
        f"**Passed:** {passed}/{len(results)}",
        "",
        "| Role | Slot / Model | Status | Latency | Detail |",
        "| :--- | :--- | :--- | ---: | :--- |",
    ]
    for r in results:
        icon = "PASS" if r["ok"] else "FAIL"
        lines.append(
            f"| `{r['roles']}` | `{r['group']}/{r['name']}` "
            f"| **{icon}** `{r['category']}` | {r['latency_s']:.2f}s | {r['detail']} |"
        )
    return "\n".join(lines) + "\n"


def render_comparison(local_rows: list[dict], cloud_rows: list[dict]) -> str:
    lmap = {(r["group"], r["model_id"]): r for r in local_rows}
    cmap = {(r["group"], r["model_id"]): r for r in cloud_rows}
    keys = list(dict.fromkeys(list(lmap.keys()) + list(cmap.keys())))
    lines = [
        "## Local IP vs. GitHub Cloud IP Comparison",
        "",
        "| Slot / Model | Local IP | Cloud IP | Verdict |",
        "| :--- | :--- | :--- | :--- |",
    ]
    for k in keys:
        lr, cr = lmap.get(k), cmap.get(k)
        name = (lr or cr)["name"]
        ltxt = f"{'PASS' if lr['ok'] else 'FAIL'} {lr['category']} ({lr['latency_s']}s)" if lr else "-"
        ctxt = f"{'PASS' if cr['ok'] else 'FAIL'} {cr['category']} ({cr['latency_s']}s)" if cr else "-"
        if lr and cr:
            if lr["ok"] and cr["ok"]:
                verdict = "KEEP ON CLOUD"
            elif lr["ok"] and not cr["ok"]:
                verdict = "MOVE TO PERSONAL SERVER"
            elif not lr["ok"] and cr["ok"]:
                verdict = "CLOUD ONLY"
            else:
                verdict = "REMOVE"
        else:
            verdict = "CHECK"
        lines.append(f"| `{k[0]}/{name}` | {ltxt} | {ctxt} | **{verdict}** |")
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--secrets-dir", default=str(Path.home() / ".config/hf_secrets"))
    ap.add_argument("--timeout", type=float, default=45.0)
    ap.add_argument("--out", default="")
    ap.add_argument("--compare", default="", help="Path to a previous probe JSON (e.g., probe_cloud.json)")
    args = ap.parse_args()

    sdir = Path(args.secrets_dir) if args.secrets_dir else None
    targets, tokens = load_targets(sdir)
    if not targets:
        raise SystemExit("No models found in env vars or --secrets-dir.")

    sems = {t["group"]: threading.Semaphore(t["cap"]) for t in targets}
    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        futs = [pool.submit(probe_one, t, sems[t["group"]], args.timeout, tokens) for t in targets]
        for fut in futs:
            results.append(fut.result())

    env_label = "GitHub Actions (Cloud IP)" if os.environ.get("GITHUB_ACTIONS") == "true" else "Local Machine IP"
    md = render_markdown(results, env_label)
    print(md, flush=True)

    if args.out:
        Path(args.out).write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"Saved probe JSON to {args.out}", flush=True)

    if args.compare:
        other = json.loads(Path(args.compare).read_text(encoding="utf-8"))
        cmp_md = render_comparison(results, other)
        print("\n" + cmp_md, flush=True)
        md += "\n" + cmp_md

    summary_path = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary_path:
        with open(summary_path, "a", encoding="utf-8") as fh:
            fh.write(md)


if __name__ == "__main__":
    main()
