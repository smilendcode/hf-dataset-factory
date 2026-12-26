from urllib.parse import urlparse
import json
import os
import re
import threading
import time
import httpx
from openai import (
    OpenAI,
    RateLimitError,
    BadRequestError,
    APIStatusError,
    APIConnectionError,
    APITimeoutError,
)

_URL_RE = re.compile(r"https?://\S+", re.IGNORECASE)
_IP_RE = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")
_GENERIC_LABELS = {
    "api", "sub", "www", "inference", "integrate", "free", "cloud", "prod", "app", "gateway",
}
_TRANSIENT_ERRORS = {
    "429", "HTTP-429", "Timeout", "ConnError", "WAF/HTML", "APIError",
    "HTTP-500", "HTTP-502", "HTTP-503", "HTTP-504",
}


class _ResponsesHTTPError(Exception):
    def __init__(self, status_code: int, body: str):
        super().__init__(f"HTTP-{status_code}")
        self.status_code = status_code
        self.body = body


class _BridgeError(Exception):
    pass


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


def _classify_http(status_code: int, body: str) -> str:
    low = (body or "").lower()
    if status_code == 451 or (
        status_code == 403
        and any(k in low for k in ("region", "country", "geo", "location", "not available", "not supported", "mainland"))
    ):
        return "GEO/IP-403"
    if any(m in low for m in ("just a moment", "cloudflare", "<!doctype html", "<html", "attention required")):
        return "WAF/HTML"
    return f"HTTP-{status_code}"


def _extract_usage(usage_obj) -> tuple[int, int]:
    if usage_obj is None:
        return 0, 0
    if isinstance(usage_obj, dict):
        u = usage_obj
    elif hasattr(usage_obj, "model_dump"):
        u = usage_obj.model_dump()
    else:
        u = {}
        for k in (
            "prompt_tokens", "input_tokens", "prompt_cache_hit_tokens",
            "cache_read_input_tokens", "prompt_tokens_details", "input_tokens_details",
        ):
            val = getattr(usage_obj, k, None)
            if val is not None:
                u[k] = val
    prompt_tok = int(u.get("prompt_tokens") or u.get("input_tokens") or 0)
    cached_tok = 0
    for details_key in ("prompt_tokens_details", "input_tokens_details"):
        det = u.get(details_key)
        if isinstance(det, dict) and det.get("cached_tokens"):
            cached_tok = int(det["cached_tokens"])
            break
        if det is not None and getattr(det, "cached_tokens", None):
            cached_tok = int(getattr(det, "cached_tokens"))
            break
    if not cached_tok:
        cached_tok = int(u.get("prompt_cache_hit_tokens") or u.get("cache_read_input_tokens") or 0)
    return max(0, prompt_tok), max(0, min(cached_tok, prompt_tok) if prompt_tok else cached_tok)


def _sanitize_json_candidate(raw: str) -> str:
    s = raw.replace("\ufeff", "").replace("\u00a0", " ").strip()
    s = re.sub(r",\s*([}\]])", r"\1", s)
    s = re.sub(
        r'\\(["\\/bfnrt]|u[0-9a-fA-F]{4})|\\',
        lambda m: m.group(0) if m.group(1) else r"\\",
        s,
    )
    return s


def _try_parse_dict(raw: str) -> dict | None:
    for candidate, strict in (
        (raw, True),
        (raw, False),
        (_sanitize_json_candidate(raw), False),
    ):
        try:
            obj = json.loads(candidate, strict=strict)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass
    return None


def _extract_json(text: str) -> dict:
    cleaned = re.sub(r"<think>.*?</think>", "", text or "", flags=re.DOTALL).strip()
    if not cleaned:
        raise json.JSONDecodeError("Empty response", "", 0)

    expected = {"tasks", "injection_or_tampering_detected", "buggy_code", "fixed_code", "score"}

    fences = re.findall(r"```(?:json)?\s*\n(.*?)```", cleaned, flags=re.DOTALL | re.IGNORECASE)
    fence_objs = []
    for block in reversed(fences):
        obj = _try_parse_dict(block.strip())
        if obj is not None:
            if expected.intersection(obj.keys()):
                return obj
            fence_objs.append(obj)
    if fence_objs:
        return fence_objs[0]

    if cleaned.startswith("```"):
        unfenced = re.sub(r"^```(?:json)?\s*\n?", "", cleaned, flags=re.IGNORECASE).strip()
        obj = _try_parse_dict(unfenced)
        if obj is not None:
            return obj

    obj = _try_parse_dict(cleaned)
    if obj is not None:
        return obj

    candidates = []
    for source, strict in (
        (cleaned, True),
        (cleaned, False),
        (_sanitize_json_candidate(cleaned), False),
    ):
        decoder = json.JSONDecoder(strict=strict)
        pos = 0
        while pos < len(source):
            idx = source.find("{", pos)
            if idx == -1:
                break
            try:
                parsed, end_idx = decoder.raw_decode(source, idx)
                if isinstance(parsed, dict):
                    candidates.append(parsed)
                    pos = end_idx
                    continue
            except json.JSONDecodeError:
                pass
            pos = idx + 1
        if candidates:
            break

    if candidates:
        for cand in reversed(candidates):
            if expected.intersection(cand.keys()):
                return cand
        return max(candidates, key=lambda d: len(json.dumps(d)))

    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end > start:
        sliced = _sanitize_json_candidate(cleaned[start : end + 1])
        parsed = json.loads(sliced, strict=False)
        if isinstance(parsed, dict):
            return parsed

    raise json.JSONDecodeError("No valid JSON object found", cleaned[:120], 0)


def _extract_chat_id(obj) -> str | None:
    cid = getattr(obj, "chat_id", None)
    if isinstance(cid, str) and cid.strip():
        return cid.strip()
    extra = getattr(obj, "model_extra", None)
    if isinstance(extra, dict):
        cid = extra.get("chat_id")
        if isinstance(cid, str) and cid.strip():
            return cid.strip()
    return None


def _extract_responses_text(obj: dict) -> str:
    if isinstance(obj.get("output_text"), str) and obj["output_text"].strip():
        return obj["output_text"].strip()
    parts = []
    for item in obj.get("output") or []:
        if not isinstance(item, dict):
            continue
        for c in item.get("content") or []:
            if isinstance(c, dict) and c.get("text"):
                parts.append(c["text"])
    return "".join(parts).strip()


def _call_responses_sse(
    entry: dict,
    system_prompt: str,
    user_prompt: str,
    extra_messages: list[dict] | None = None,
    cache_key: str | None = None,
) -> tuple[str, int, int]:
    url = entry["base_url"].rstrip("/") + "/responses"
    headers = {
        "Authorization": f"Bearer {entry['api_key']}",
        "Content-Type": "application/json",
        "Accept": "text/event-stream",
        **entry["extra_headers"],
    }
    input_msgs = [{"role": "user", "content": user_prompt}]
    if extra_messages:
        input_msgs.extend(extra_messages)
    payload = {
        "model": entry["model"],
        "instructions": system_prompt,
        "input": input_msgs,
        "store": False,
        "stream": True,
    }
    if entry.get("reasoning_effort"):
        payload["reasoning"] = {"effort": entry["reasoning_effort"]}
    if cache_key and entry.get("supports_cache_key", True):
        payload["prompt_cache_key"] = cache_key

    deadline = time.monotonic() + entry["timeout"]
    http_timeout = httpx.Timeout(
        connect=20.0,
        read=min(entry["timeout"], 190.0),
        write=30.0,
        pool=20.0,
    )
    with httpx.Client(timeout=http_timeout, follow_redirects=True) as client:
        for attempt in range(2):
            with client.stream("POST", url, headers=headers, json=payload) as resp:
                ctype = (resp.headers.get("content-type") or "").lower()
                if resp.status_code >= 400 or "text/html" in ctype:
                    body = resp.read().decode("utf-8", errors="replace")[:350]
                    if (
                        attempt == 0
                        and resp.status_code == 400
                        and "prompt_cache_key" in payload
                        and "cache" in body.lower()
                    ):
                        entry["supports_cache_key"] = False
                        payload.pop("prompt_cache_key", None)
                        continue
                    raise _ResponsesHTTPError(resp.status_code, body)

                if "text/event-stream" not in ctype:
                    raw_body = resp.read().decode("utf-8", errors="replace")
                    if any(m in raw_body.lower() for m in ("<!doctype html", "<html", "just a moment", "cloudflare")):
                        raise _ResponsesHTTPError(resp.status_code, raw_body[:350])
                    data = json.loads(raw_body)
                    pt, ct = _extract_usage(data.get("usage"))
                    return _extract_responses_text(data), pt, ct

                deltas = []
                final_text = ""
                prompt_tok = 0
                cached_tok = 0
                for line in resp.iter_lines():
                    if time.monotonic() > deadline:
                        raise httpx.ReadTimeout("Total stream wall-clock timeout exceeded")
                    if not line or not line.startswith("data:"):
                        continue
                    raw = line[5:].strip()
                    if not raw or raw == "[DONE]":
                        continue
                    try:
                        ev = json.loads(raw)
                    except json.JSONDecodeError:
                        continue
                    etype = ev.get("type", "")
                    if etype == "response.output_text.delta":
                        deltas.append(ev.get("delta", ""))
                    elif etype == "response.output_text.done" and ev.get("text"):
                        final_text = ev["text"]
                    elif etype == "response.completed":
                        resp_obj = ev.get("response") or ev
                        extracted = _extract_responses_text(resp_obj)
                        if extracted:
                            final_text = extracted
                        pt, ct = _extract_usage(resp_obj.get("usage"))
                        if pt or ct:
                            prompt_tok, cached_tok = pt, ct
                    elif etype in ("error", "response.failed"):
                        err_obj = (ev.get("response") or {}).get("error") or ev.get("error") or ev
                        raise _ResponsesHTTPError(500, json.dumps(err_obj)[:350])

                return "".join(deltas).strip() or final_text.strip(), prompt_tok, cached_tok
    return "", 0, 0


class ModelRouter:
    """
    Priority-ordered waterfall router supporting /v1/chat/completions (sync or streaming)
    and /v1/responses SSE, with JSON or fenced-text output parsing, escalating cooldowns,
    prompt-cache tracking, optional same-chat continuity, and per-run worker benching.
    """

    def __init__(
        self,
        env_var: str,
        timeout: float = 90.0,
        fallback: "ModelRouter | None" = None,
        one_strike_bench: bool = False,
        bench_exempt_groups: tuple[str, ...] = (),
        group_strike_limits: dict[str, int] | None = None,
    ):
        raw = os.environ.get(env_var, "").strip() or "[]"
        configs = json.loads(raw)
        self.fallback = fallback
        self.one_strike_bench = one_strike_bench
        self.bench_exempt_groups = set(bench_exempt_groups)
        self.group_strike_limits = {k: max(1, int(v)) for k, v in (group_strike_limits or {}).items()}
        self._lock = threading.Lock()
        self.entries = []
        self._groups: dict[str, dict] = {}
        self._private_tokens: set[str] = set()

        for idx, cfg in enumerate(configs):
            base_url = cfg["base_url"].strip()
            api_key = cfg["api_key"].strip()
            extra_headers = cfg.get("extra_headers") or {}
            prov_timeout = float(cfg.get("timeout", timeout))
            api_mode = cfg.get("api", "chat")
            self._private_tokens.update(_collect_private_tokens(base_url))

            group_name = cfg.get("provider_group") or f"g{idx}"
            group_cap = max(1, int(cfg.get("provider_max_inflight", 99)))
            if group_name not in self._groups:
                self._groups[group_name] = {
                    "name": group_name,
                    "inflight": 0,
                    "max_inflight": group_cap,
                    "cooldown_until": 0.0,
                }
            else:
                self._groups[group_name]["max_inflight"] = min(
                    self._groups[group_name]["max_inflight"], group_cap
                )
            group = self._groups[group_name]

            model_list = cfg.get("models") or [
                {"name": cfg["name"], "id": cfg["model"], "max_inflight": cfg.get("max_inflight", 2)}
            ]
            for m in model_list:
                m_api = m.get("api", api_mode)
                m_timeout = float(m.get("timeout", prov_timeout))
                m_stream = bool(m.get("stream", cfg.get("stream", False)))
                m_client = None
                if m_api == "chat":
                    m_client = OpenAI(
                        base_url=base_url,
                        api_key=api_key,
                        timeout=m_timeout,
                        max_retries=0,
                        default_headers=extra_headers,
                    )
                self.entries.append(
                    {
                        "name": m["name"],
                        "model": m["id"],
                        "api": m_api,
                        "base_url": base_url,
                        "api_key": api_key,
                        "extra_headers": extra_headers,
                        "timeout": m_timeout,
                        "client": m_client,
                        "group": group,
                        "max_inflight": max(1, int(m.get("max_inflight", group_cap))),
                        "inflight": 0,
                        "cooldown_until": 0.0,
                        "benched": False,
                        "supports_json_mode": bool(m.get("supports_json_mode", cfg.get("supports_json_mode", True))),
                        "supports_stream_usage": True,
                        "supports_cache_key": m_api == "responses",
                        "supports_chat_id": bool(m.get("supports_chat_id", cfg.get("supports_chat_id", False))),
                        "stream": m_stream,
                        "reasoning_effort": m.get("reasoning_effort"),
                        "max_tokens": m.get("max_tokens"),
                        "extra_body": m.get("extra_body"),
                        "bench_reason": "",
                        "consec_server_errors": 0,
                        "consec_waves": 0,
                        "stats": {
                            "calls": 0,
                            "ok": 0,
                            "fails": 0,
                            "ok_latencies": [],
                            "max_latency": 0.0,
                            "prompt_tokens": 0,
                            "cached_tokens": 0,
                            "errors": {},
                            "last_error": "",
                        },
                    }
                )

        self._sorted_private_tokens = sorted(self._private_tokens, key=len, reverse=True)

    def _scrub(self, text: str) -> str:
        return _scrub_private(text, self._sorted_private_tokens)

    def _maybe_bench(self, entry: dict, reason: str, is_server_error: bool = True) -> bool:
        gname = entry["group"]["name"]
        if gname in self.group_strike_limits:
            if not is_server_error:
                return False
            limit = self.group_strike_limits[gname]
            with self._lock:
                entry["consec_server_errors"] += 1
                strikes = entry["consec_server_errors"]
                if strikes < limit:
                    return False
                if reason in _TRANSIENT_ERRORS:
                    entry["consec_waves"] += 1
                    wave = entry["consec_waves"]
                    entry["consec_server_errors"] = 0
                    tag = f"{gname}/{entry['name']}"
                    if wave == 1:
                        entry["cooldown_until"] = max(entry["cooldown_until"], time.monotonic() + 90.0)
                        print(f"  [router-cooldown] {tag} cooling down 90s (wave 1: {strikes}x {reason})", flush=True)
                        return True
                    if wave == 2:
                        entry["cooldown_until"] = max(entry["cooldown_until"], time.monotonic() + 300.0)
                        print(f"  [router-cooldown] {tag} cooling down 300s (wave 2: {strikes}x {reason})", flush=True)
                        return True
                    already = entry["benched"]
                    entry["benched"] = True
                    entry["bench_reason"] = f"{reason} ({wave * limit}x)"
                    entry["cooldown_until"] = time.monotonic() + 86400.0
                    if not already:
                        print(f"  [router-bench] {tag} disabled for rest of run ({reason}, 3 failed waves)", flush=True)
                    return True
                already = entry["benched"]
                entry["benched"] = True
                entry["bench_reason"] = f"{reason} ({strikes}x)"
                entry["cooldown_until"] = time.monotonic() + 86400.0
            if not already:
                tag = f"{gname}/{entry['name']}"
                print(
                    f"  [router-bench] {tag} disabled for rest of run ({reason}, {strikes}/{limit} hard errors)",
                    flush=True,
                )
            return True

        if not self.one_strike_bench:
            return False
        if gname in self.bench_exempt_groups:
            return False
        if not is_server_error:
            return False
        with self._lock:
            already = entry["benched"]
            entry["benched"] = True
            entry["bench_reason"] = reason
            entry["cooldown_until"] = time.monotonic() + 86400.0
        if not already:
            tag = f"{gname}/{entry['name']}"
            print(f"  [router-bench] {tag} disabled for rest of run ({reason})", flush=True)
        return True

    def _acquire(
        self,
        tried_ids: set[int],
        prefer_chat_id: bool = False,
        only_tags: tuple[str, ...] | None = None,
    ):
        wait_limit = 240.0 if (prefer_chat_id or self.one_strike_bench or only_tags) else 60.0
        deadline = time.monotonic() + wait_limit
        while True:
            with self._lock:
                now = time.monotonic()
                candidates = [
                    e for e in self.entries if id(e) not in tried_ids and not e["benched"]
                ]
                if only_tags is not None:
                    order_map = {t: i for i, t in enumerate(only_tags)}
                    candidates = [
                        e
                        for e in candidates
                        if f"{e['group']['name']}/{e['name']}" in order_map
                    ]
                    candidates.sort(key=lambda e: order_map[f"{e['group']['name']}/{e['name']}"])
                if not candidates:
                    return None, 0.0

                if prefer_chat_id:
                    sticky = [
                        e
                        for e in candidates
                        if e.get("supports_chat_id")
                        and e["cooldown_until"] <= now
                        and e["group"]["cooldown_until"] <= now
                    ]
                    if sticky:
                        for e in sticky:
                            g = e["group"]
                            if e["inflight"] < e["max_inflight"] and g["inflight"] < g["max_inflight"]:
                                e["inflight"] += 1
                                g["inflight"] += 1
                                return e, 0.0
                        if time.monotonic() >= deadline:
                            sticky = []
                    if not sticky:
                        prefer_chat_id = False

                if not prefer_chat_id:
                    for e in candidates:
                        g = e["group"]
                        if (
                            e["cooldown_until"] <= now
                            and g["cooldown_until"] <= now
                            and e["inflight"] < e["max_inflight"]
                            and g["inflight"] < g["max_inflight"]
                        ):
                            e["inflight"] += 1
                            g["inflight"] += 1
                            return e, 0.0

                    soonest = min(max(x["cooldown_until"], x["group"]["cooldown_until"]) for x in candidates)
                    if soonest > deadline:
                        return None, 0.0

            if time.monotonic() >= deadline:
                return None, 0.0
            time.sleep(0.5)

    def _release(self, entry: dict):
        with self._lock:
            entry["inflight"] = max(0, entry["inflight"] - 1)
            entry["group"]["inflight"] = max(0, entry["group"]["inflight"] - 1)

    def _record(
        self,
        entry: dict,
        ok: bool,
        dt: float,
        err_key: str = "",
        detail: str = "",
        prompt_tokens: int = 0,
        cached_tokens: int = 0,
    ):
        clean_detail = re.sub(r"\s+", " ", self._scrub(detail)).strip()[:180].replace("|", "/") if detail else ""
        with self._lock:
            st = entry["stats"]
            st["calls"] += 1
            st["max_latency"] = max(st["max_latency"], dt)
            if prompt_tokens > 0:
                st["prompt_tokens"] += prompt_tokens
                st["cached_tokens"] += cached_tokens
            if ok:
                entry["consec_server_errors"] = 0
                entry["consec_waves"] = 0
                st["ok"] += 1
                st["ok_latencies"].append(dt)
            else:
                st["fails"] += 1
                if err_key:
                    st["errors"][err_key] = st["errors"].get(err_key, 0) + 1
                if clean_detail:
                    st["last_error"] = clean_detail

    def report_rows(self, role: str) -> list[dict]:
        rows = []
        with self._lock:
            for e in self.entries:
                st = e["stats"]
                avg_s = sum(st["ok_latencies"]) / len(st["ok_latencies"]) if st["ok_latencies"] else 0.0
                pt = st["prompt_tokens"]
                ct = st["cached_tokens"]
                cache_pct = (100.0 * ct / pt) if pt > 0 else 0.0
                rows.append(
                    {
                        "role": role,
                        "tag": f"{e['group']['name']}/{e['name']}",
                        "calls": st["calls"],
                        "ok": st["ok"],
                        "fails": st["fails"],
                        "avg_s": avg_s,
                        "max_s": st["max_latency"],
                        "prompt_tokens": pt,
                        "cached_tokens": ct,
                        "cache_pct": cache_pct,
                        "benched": e["bench_reason"] if e["benched"] else "",
                        "errors": dict(st["errors"]),
                        "last_error": st["last_error"],
                    }
                )
        return rows

    def chat_json(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.7,
        chat_id: str | None = None,
        only_tags: tuple[str, ...] | None = None,
        extra_messages: list[dict] | None = None,
        cache_key: str | None = None,
    ) -> tuple[dict, str]:
        data, tag, _ = self.chat_json_with_meta(
            system_prompt,
            user_prompt,
            temperature,
            chat_id=chat_id,
            only_tags=only_tags,
            extra_messages=extra_messages,
            cache_key=cache_key,
        )
        return data, tag

    def chat_json_with_meta(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.7,
        chat_id: str | None = None,
        only_tags: tuple[str, ...] | None = None,
        extra_messages: list[dict] | None = None,
        cache_key: str | None = None,
    ) -> tuple[dict, str, str | None]:
        return self._run_request(
            system_prompt,
            user_prompt,
            temperature=temperature,
            chat_id=chat_id,
            only_tags=only_tags,
            extra_messages=extra_messages,
            cache_key=cache_key,
            parser=_extract_json,
            force_json=True,
        )

    def chat_text(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.7,
        chat_id: str | None = None,
        only_tags: tuple[str, ...] | None = None,
        extra_messages: list[dict] | None = None,
        cache_key: str | None = None,
        parser=None,
    ) -> tuple[object, str]:
        data, tag, _ = self.chat_text_with_meta(
            system_prompt,
            user_prompt,
            temperature=temperature,
            chat_id=chat_id,
            only_tags=only_tags,
            extra_messages=extra_messages,
            cache_key=cache_key,
            parser=parser,
        )
        return data, tag

    def chat_text_with_meta(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.7,
        chat_id: str | None = None,
        only_tags: tuple[str, ...] | None = None,
        extra_messages: list[dict] | None = None,
        cache_key: str | None = None,
        parser=None,
    ) -> tuple[object, str, str | None]:
        return self._run_request(
            system_prompt,
            user_prompt,
            temperature=temperature,
            chat_id=chat_id,
            only_tags=only_tags,
            extra_messages=extra_messages,
            cache_key=cache_key,
            parser=parser,
            force_json=False,
        )

    def _run_request(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.7,
        chat_id: str | None = None,
        only_tags: tuple[str, ...] | None = None,
        extra_messages: list[dict] | None = None,
        cache_key: str | None = None,
        parser=None,
        force_json: bool = True,
    ):
        if not self.entries:
            if self.fallback and only_tags is None:
                return self.fallback._run_request(
                    system_prompt,
                    user_prompt,
                    temperature=temperature,
                    chat_id=chat_id,
                    extra_messages=extra_messages,
                    cache_key=cache_key,
                    parser=parser,
                    force_json=force_json,
                )
            raise RuntimeError("No slots configured.")

        tried: set[int] = set()
        errors: list[str] = []
        max_tries = len(only_tags) if only_tags is not None else min(len(self.entries), 12)

        for _ in range(max_tries):
            entry, wait = self._acquire(tried, prefer_chat_id=bool(chat_id), only_tags=only_tags)
            if entry is None:
                break
            tried.add(id(entry))
            if wait > 0:
                time.sleep(wait)

            tag = f"{entry['group']['name']}/{entry['name']}"
            returned_chat_id: str | None = None
            content = ""
            prompt_tok = 0
            cached_tok = 0
            t0 = time.monotonic()
            try:
                if entry["api"] == "responses":
                    eff_key = cache_key or f"hf-worker-{entry['group']['name']}-v1"
                    content, prompt_tok, cached_tok = _call_responses_sse(
                        entry,
                        system_prompt,
                        user_prompt,
                        extra_messages=extra_messages,
                        cache_key=eff_key,
                    )
                else:
                    msgs = [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ]
                    if extra_messages:
                        msgs.extend(extra_messages)
                    kwargs = {
                        "model": entry["model"],
                        "temperature": temperature,
                        "messages": msgs,
                    }
                    if force_json and entry["supports_json_mode"]:
                        kwargs["response_format"] = {"type": "json_object"}
                    if entry["reasoning_effort"]:
                        kwargs["reasoning_effort"] = entry["reasoning_effort"]
                    if entry["max_tokens"]:
                        kwargs["max_tokens"] = int(entry["max_tokens"])

                    req_extra_body = dict(entry["extra_body"] or {})
                    if chat_id and entry.get("supports_chat_id"):
                        req_extra_body["chat_id"] = chat_id
                        kwargs["extra_headers"] = {"X-Gemini-Chat-ID": chat_id}
                    if req_extra_body:
                        kwargs["extra_body"] = req_extra_body
                    if entry["stream"]:
                        kwargs["stream"] = True
                        if entry["supports_stream_usage"]:
                            kwargs["stream_options"] = {"include_usage": True}

                    if entry["stream"]:
                        resp = None
                        for _attempt in range(3):
                            try:
                                resp = entry["client"].chat.completions.create(**kwargs)
                                break
                            except BadRequestError:
                                if "stream_options" in kwargs:
                                    entry["supports_stream_usage"] = False
                                    kwargs.pop("stream_options", None)
                                elif "response_format" in kwargs:
                                    entry["supports_json_mode"] = False
                                    kwargs.pop("response_format", None)
                                else:
                                    raise

                        deadline = time.monotonic() + entry["timeout"]
                        parts = []
                        for chunk in resp:
                            if time.monotonic() > deadline:
                                raise httpx.ReadTimeout("Total stream wall-clock timeout exceeded")
                            cid = _extract_chat_id(chunk)
                            if cid:
                                returned_chat_id = cid
                            if getattr(chunk, "usage", None) is not None:
                                pt, ct = _extract_usage(chunk.usage)
                                if pt or ct:
                                    prompt_tok, cached_tok = pt, ct
                            choices = getattr(chunk, "choices", None) or []
                            if choices and getattr(choices[0], "delta", None) and choices[0].delta.content:
                                parts.append(choices[0].delta.content)
                        content = "".join(parts)
                    else:
                        try:
                            raw_resp = entry["client"].chat.completions.with_raw_response.create(**kwargs)
                        except BadRequestError:
                            if "response_format" in kwargs:
                                entry["supports_json_mode"] = False
                                kwargs.pop("response_format", None)
                                raw_resp = entry["client"].chat.completions.with_raw_response.create(**kwargs)
                            else:
                                raise
                        resp = raw_resp.parse()
                        returned_chat_id = (
                            raw_resp.headers.get("x-gemini-chat-id") or _extract_chat_id(resp)
                        )
                        prompt_tok, cached_tok = _extract_usage(getattr(resp, "usage", None))
                        choices = getattr(resp, "choices", None) or []
                        if not choices or not getattr(choices[0], "message", None):
                            raise ValueError("Empty choices in response")
                        content = choices[0].message.content or ""

                stripped = (content or "").strip()
                if stripped.lstrip(" [*#`").startswith(("Bridge Error", "Bridge Timeout")):
                    raise _BridgeError(stripped[:160])

                result = parser(content) if parser is not None else content
                self._record(
                    entry,
                    True,
                    time.monotonic() - t0,
                    prompt_tokens=prompt_tok,
                    cached_tokens=cached_tok,
                )
                return result, tag, returned_chat_id

            except _BridgeError as e:
                safe_e = self._scrub(str(e))
                self._record(entry, False, time.monotonic() - t0, "BridgeError", safe_e)
                low_e = safe_e.lower()
                if "limit resets" in low_e or "not in menu" in low_e:
                    entry["group"]["cooldown_until"] = time.monotonic() + 1800.0
                    print(f"  [router-cooldown] {tag} quota exhausted -> cooling down 30m", flush=True)
                else:
                    entry["group"]["cooldown_until"] = time.monotonic() + (
                        45.0 if "timeout" in low_e else 60.0
                    )
                msg = f"{tag}:BridgeError ({safe_e})"
                print(f"  [router-skip] {msg}", flush=True)
                errors.append(msg)
            except _ResponsesHTTPError as e:
                err_key = _classify_http(e.status_code, e.body)
                self._record(entry, False, time.monotonic() - t0, err_key, e.body)
                if not self._maybe_bench(entry, err_key):
                    body_lower = e.body.lower()
                    if e.status_code == 403 and "region" in body_lower:
                        entry["group"]["cooldown_until"] = time.monotonic() + 3600.0
                    elif e.status_code in (401, 403, 404):
                        entry["cooldown_until"] = time.monotonic() + 300.0
                    elif e.status_code in (500, 502, 503, 504):
                        entry["cooldown_until"] = time.monotonic() + 30.0
                    elif e.status_code == 429:
                        entry["cooldown_until"] = time.monotonic() + 45.0
                    elif e.status_code == 400 and "concurren" in body_lower:
                        entry["group"]["cooldown_until"] = time.monotonic() + 15.0
                    else:
                        entry["cooldown_until"] = time.monotonic() + 25.0
                msg = f"{tag}:{err_key}"
                print(f"  [router-skip] {msg}", flush=True)
                errors.append(msg)
            except RateLimitError as e:
                self._record(entry, False, time.monotonic() - t0, "429", str(e))
                if not self._maybe_bench(entry, "429"):
                    entry["cooldown_until"] = time.monotonic() + 45.0
                msg = f"{tag}:429"
                print(f"  [router-skip] {msg}", flush=True)
                errors.append(msg)
            except APIStatusError as e:
                raw_body = ""
                if getattr(e, "response", None) is not None:
                    try:
                        raw_body = e.response.text or ""
                    except Exception:
                        raw_body = str(e)
                else:
                    raw_body = str(e)
                err_key = _classify_http(e.status_code, raw_body)
                self._record(entry, False, time.monotonic() - t0, err_key, raw_body)
                if not self._maybe_bench(entry, err_key):
                    if e.status_code in (500, 502, 503, 504):
                        entry["cooldown_until"] = time.monotonic() + 30.0
                    elif e.status_code in (401, 403, 404):
                        entry["cooldown_until"] = time.monotonic() + 300.0
                    else:
                        entry["cooldown_until"] = time.monotonic() + 25.0
                msg = f"{tag}:{err_key}"
                print(f"  [router-skip] {msg}", flush=True)
                errors.append(msg)
            except (APITimeoutError, httpx.TimeoutException) as e:
                self._record(entry, False, time.monotonic() - t0, "Timeout", str(e))
                if not self._maybe_bench(entry, "Timeout"):
                    entry["cooldown_until"] = time.monotonic() + 25.0
                msg = f"{tag}:Timeout"
                print(f"  [router-skip] {msg}", flush=True)
                errors.append(msg)
            except (APIConnectionError, httpx.ConnectError) as e:
                self._record(entry, False, time.monotonic() - t0, "ConnError", str(e))
                if not self._maybe_bench(entry, "ConnError"):
                    entry["cooldown_until"] = time.monotonic() + 30.0
                msg = f"{tag}:ConnError"
                print(f"  [router-skip] {msg}", flush=True)
                errors.append(msg)
            except Exception as e:
                is_format_err = isinstance(e, (json.JSONDecodeError, ValueError))
                if is_format_err:
                    flat = re.sub(r"\s+", " ", self._scrub(content or "")).strip()
                    preview = "<empty>" if not flat else (flat if len(flat) <= 160 else f"{flat[:80]} ... {flat[-80:]}")
                    detail = f"{e} | {preview}"
                    err_label = "FormatError" if isinstance(e, ValueError) else "JSONDecodeError"
                    msg = f"{tag}:{err_label} ({detail[:140]})"
                else:
                    detail = self._scrub(str(e))
                    err_label = type(e).__name__
                    msg = f"{tag}:{err_label}"
                self._record(entry, False, time.monotonic() - t0, err_label, detail)
                if not self._maybe_bench(entry, err_label, is_server_error=not is_format_err):
                    entry["cooldown_until"] = time.monotonic() + 20.0
                print(f"  [router-skip] {msg}", flush=True)
                errors.append(msg)
            finally:
                self._release(entry)

        if self.fallback and only_tags is None:
            return self.fallback._run_request(
                system_prompt,
                user_prompt,
                temperature=temperature,
                chat_id=chat_id,
                extra_messages=extra_messages,
                cache_key=cache_key,
                parser=parser,
                force_json=force_json,
            )
        raise RuntimeError(" | ".join(errors[-5:]) or "All worker slots busy or cooling down")
