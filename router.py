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


class _ResponsesHTTPError(Exception):
    def __init__(self, status_code: int, body: str):
        super().__init__(f"HTTP-{status_code}")
        self.status_code = status_code
        self.body = body


def _extract_json(text: str) -> dict:
    cleaned = re.sub(r"<think>.*?</think>", "", text or "", flags=re.DOTALL).strip()
    if not cleaned:
        raise json.JSONDecodeError("Empty response", "", 0)

    expected = {"tasks", "buggy_code", "fixed_code", "injection_or_tampering_detected", "score", "keep"}

    # 1. Check fenced ```json or ``` blocks (last first)
    fences = re.findall(r"```(?:json)?\s*\n(.*?)```", cleaned, flags=re.DOTALL | re.IGNORECASE)
    fence_objs = []
    for block in reversed(fences):
        block = block.strip()
        for strict in (True, False):
            try:
                obj = json.loads(block, strict=strict)
                if isinstance(obj, dict):
                    if expected.intersection(obj.keys()):
                        return obj
                    fence_objs.append(obj)
                    break
            except json.JSONDecodeError:
                pass
    if fence_objs:
        return fence_objs[0]

    # 2. Try direct parse of full response
    for strict in (True, False):
        try:
            obj = json.loads(cleaned, strict=strict)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass

    # 3. Scan for top-level JSON objects while ignoring surrounding prose
    candidates = []
    for strict in (True, False):
        decoder = json.JSONDecoder(strict=strict)
        pos = 0
        while pos < len(cleaned):
            idx = cleaned.find("{", pos)
            if idx == -1:
                break
            try:
                obj, end_idx = decoder.raw_decode(cleaned, idx)
                if isinstance(obj, dict):
                    candidates.append(obj)
                    pos = end_idx
                    continue
            except json.JSONDecodeError:
                pass
            pos = idx + 1
        if candidates:
            break

    if candidates:
        for obj in reversed(candidates):
            if expected.intersection(obj.keys()):
                return obj
        return max(candidates, key=lambda d: len(json.dumps(d)))

    # 4. Final fallback slice
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end > start:
        obj = json.loads(cleaned[start : end + 1], strict=False)
        if isinstance(obj, dict):
            return obj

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


def _call_responses_sse(entry: dict, system_prompt: str, user_prompt: str) -> str:
    url = entry["base_url"].rstrip("/") + "/responses"
    headers = {
        "Authorization": f"Bearer {entry['api_key']}",
        "Content-Type": "application/json",
        "Accept": "text/event-stream",
        **entry["extra_headers"],
    }
    payload = {
        "model": entry["model"],
        "instructions": system_prompt,
        "input": [{"role": "user", "content": user_prompt}],
        "store": False,
        "stream": True,
    }
    deadline = time.monotonic() + entry["timeout"]
    http_timeout = httpx.Timeout(
        connect=20.0,
        read=min(entry["timeout"], 150.0),
        write=30.0,
        pool=20.0,
    )
    with httpx.Client(timeout=http_timeout, follow_redirects=True) as client:
        with client.stream("POST", url, headers=headers, json=payload) as resp:
            if resp.status_code >= 400:
                body = resp.read().decode("utf-8", errors="replace")[:160]
                raise _ResponsesHTTPError(resp.status_code, body)

            ctype = resp.headers.get("content-type", "")
            if "text/event-stream" not in ctype:
                data = json.loads(resp.read().decode("utf-8", errors="replace"))
                return _extract_responses_text(data)

            deltas = []
            final_text = ""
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
                    extracted = _extract_responses_text(ev.get("response") or ev)
                    if extracted:
                        final_text = extracted
                elif etype in ("error", "response.failed"):
                    raise _ResponsesHTTPError(500, "stream_error")

            return "".join(deltas).strip() or final_text.strip()


class ModelRouter:
    """
    Priority-ordered waterfall router supporting /v1/chat/completions (sync or streaming)
    and /v1/responses SSE, with whole-group cooldowns and optional same-chat continuity.
    """

    def __init__(self, env_var: str, timeout: float = 90.0, fallback: "ModelRouter | None" = None):
        raw = os.environ.get(env_var, "").strip() or "[]"
        configs = json.loads(raw)
        self.fallback = fallback
        self._lock = threading.Lock()
        self.entries = []
        self._groups: dict[str, dict] = {}

        for idx, cfg in enumerate(configs):
            base_url = cfg["base_url"].strip()
            api_key = cfg["api_key"].strip()
            extra_headers = cfg.get("extra_headers") or {}
            prov_timeout = float(cfg.get("timeout", timeout))
            api_mode = cfg.get("api", "chat")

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
                        "supports_json_mode": True,
                        "supports_chat_id": bool(m.get("supports_chat_id", cfg.get("supports_chat_id", False))),
                        "stream": m_stream,
                        "reasoning_effort": m.get("reasoning_effort"),
                        "max_tokens": m.get("max_tokens"),
                        "extra_body": m.get("extra_body"),
                    }
                )

    def _acquire(self, tried_ids: set[int], prefer_chat_id: bool = False):
        wait_limit = 240.0 if prefer_chat_id else 60.0
        deadline = time.monotonic() + wait_limit
        while True:
            with self._lock:
                now = time.monotonic()
                candidates = [e for e in self.entries if id(e) not in tried_ids]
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

                    any_ready_but_busy = any(
                        e["cooldown_until"] <= now and e["group"]["cooldown_until"] <= now
                        for e in candidates
                    )
                    if not any_ready_but_busy:
                        chosen = min(
                            candidates,
                            key=lambda x: max(x["cooldown_until"], x["group"]["cooldown_until"]),
                        )
                        g = chosen["group"]
                        if g["inflight"] < g["max_inflight"]:
                            wait = max(0.0, max(chosen["cooldown_until"], g["cooldown_until"]) - now)
                            chosen["inflight"] += 1
                            g["inflight"] += 1
                            return chosen, min(wait, 10.0)

            if time.monotonic() >= deadline:
                return None, 0.0
            time.sleep(0.3)

    def _release(self, entry: dict):
        with self._lock:
            entry["inflight"] = max(0, entry["inflight"] - 1)
            entry["group"]["inflight"] = max(0, entry["group"]["inflight"] - 1)

    def chat_json(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.7,
        chat_id: str | None = None,
    ) -> tuple[dict, str]:
        data, tag, _ = self.chat_json_with_meta(system_prompt, user_prompt, temperature, chat_id=chat_id)
        return data, tag

    def chat_json_with_meta(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.7,
        chat_id: str | None = None,
    ) -> tuple[dict, str, str | None]:
        if not self.entries:
            if self.fallback:
                return self.fallback.chat_json_with_meta(system_prompt, user_prompt, temperature, chat_id=chat_id)
            raise RuntimeError("No providers configured.")

        tried: set[int] = set()
        errors: list[str] = []
        max_tries = min(len(self.entries), 6)

        for _ in range(max_tries):
            entry, wait = self._acquire(tried, prefer_chat_id=bool(chat_id))
            if entry is None:
                break
            tried.add(id(entry))
            if wait > 0:
                time.sleep(wait)

            tag = f"{entry['group']['name']}/{entry['name']}"
            returned_chat_id: str | None = None
            content = ""
            try:
                if entry["api"] == "responses":
                    content = _call_responses_sse(entry, system_prompt, user_prompt)
                else:
                    kwargs = {
                        "model": entry["model"],
                        "temperature": temperature,
                        "messages": [
                            {"role": "system", "content": system_prompt},
                            {"role": "user", "content": user_prompt},
                        ],
                    }
                    if entry["supports_json_mode"]:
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

                    if entry["stream"]:
                        try:
                            resp = entry["client"].chat.completions.create(**kwargs)
                        except BadRequestError:
                            if entry["supports_json_mode"]:
                                entry["supports_json_mode"] = False
                                kwargs.pop("response_format", None)
                                resp = entry["client"].chat.completions.create(**kwargs)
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
                            choices = getattr(chunk, "choices", None) or []
                            if choices and getattr(choices[0], "delta", None) and choices[0].delta.content:
                                parts.append(choices[0].delta.content)
                        content = "".join(parts)
                    else:
                        try:
                            raw_resp = entry["client"].chat.completions.with_raw_response.create(**kwargs)
                        except BadRequestError:
                            if entry["supports_json_mode"]:
                                entry["supports_json_mode"] = False
                                kwargs.pop("response_format", None)
                                raw_resp = entry["client"].chat.completions.with_raw_response.create(**kwargs)
                            else:
                                raise
                        resp = raw_resp.parse()
                        returned_chat_id = (
                            raw_resp.headers.get("x-gemini-chat-id") or _extract_chat_id(resp)
                        )
                        choices = getattr(resp, "choices", None) or []
                        if not choices or not getattr(choices[0], "message", None):
                            raise ValueError("Empty choices in response")
                        content = choices[0].message.content or ""

                return _extract_json(content), tag, returned_chat_id

            except _ResponsesHTTPError as e:
                body_lower = e.body.lower()
                if e.status_code == 403 and "region" in body_lower:
                    entry["group"]["cooldown_until"] = time.monotonic() + 3600.0
                elif e.status_code in (401, 403, 404):
                    entry["cooldown_until"] = time.monotonic() + 600.0
                elif e.status_code in (500, 502, 503, 504):
                    entry["group"]["cooldown_until"] = time.monotonic() + 180.0
                elif e.status_code == 429:
                    entry["cooldown_until"] = time.monotonic() + 60.0
                elif e.status_code == 400 and "concurren" in body_lower:
                    entry["group"]["cooldown_until"] = time.monotonic() + 20.0
                else:
                    entry["cooldown_until"] = time.monotonic() + 45.0
                msg = f"{tag}:HTTP-{e.status_code}"
                print(f"  [router-skip] {msg}", flush=True)
                errors.append(msg)
            except RateLimitError:
                entry["cooldown_until"] = time.monotonic() + 60.0
                msg = f"{tag}:429"
                print(f"  [router-skip] {msg}", flush=True)
                errors.append(msg)
            except APIStatusError as e:
                if e.status_code in (500, 502, 503, 504):
                    entry["group"]["cooldown_until"] = time.monotonic() + 180.0
                elif e.status_code in (401, 403, 404):
                    entry["cooldown_until"] = time.monotonic() + 600.0
                else:
                    entry["cooldown_until"] = time.monotonic() + 35.0
                msg = f"{tag}:HTTP-{e.status_code}"
                print(f"  [router-skip] {msg}", flush=True)
                errors.append(msg)
            except (APITimeoutError, httpx.TimeoutException):
                entry["group"]["cooldown_until"] = time.monotonic() + 120.0
                msg = f"{tag}:Timeout"
                print(f"  [router-skip] {msg}", flush=True)
                errors.append(msg)
            except (APIConnectionError, httpx.ConnectError):
                entry["group"]["cooldown_until"] = time.monotonic() + 120.0
                msg = f"{tag}:ConnError"
                print(f"  [router-skip] {msg}", flush=True)
                errors.append(msg)
            except Exception as e:
                entry["cooldown_until"] = time.monotonic() + 25.0
                if isinstance(e, json.JSONDecodeError):
                    preview = re.sub(r"\s+", " ", (content or "")).strip()[:120] or "<empty>"
                    msg = f"{tag}:JSONDecodeError ({preview})"
                else:
                    msg = f"{tag}:{type(e).__name__}"
                print(f"  [router-skip] {msg}", flush=True)
                errors.append(msg)
            finally:
                self._release(entry)

        if self.fallback:
            return self.fallback.chat_json_with_meta(system_prompt, user_prompt, temperature, chat_id=chat_id)
        raise RuntimeError(" | ".join(errors[-5:]) or "All worker slots busy or cooling down")
