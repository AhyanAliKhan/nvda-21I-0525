"""Authenticated client for the instructor market API (contract v1 + agent-events v2).

- Bearer token on every request; the token is never logged, returned or put in errors.
- Transient failures (transport errors, timeouts, 429, 503, 5xx) are retried only within the
  caller's deadline, observing Retry-After. 401/403/409/413/422 are not retried blindly.
- POST retries always resend the *same* serialized payload (idempotent by server design).
- Server time is authoritative: the HTTP Date header is used to estimate the clock offset.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Any, Callable

import requests

TRANSIENT = {429, 500, 502, 503, 504}


@dataclass
class ApiResponse:
    status: int | None          # None = transport error
    body: Any                   # parsed JSON (or None)
    raw: bytes                  # exact response body
    error: str | None = None
    retry_after: float | None = None


class ApiError(RuntimeError):
    def __init__(self, resp: ApiResponse, what: str):
        self.resp = resp
        code = (resp.body or {}).get("error_code") if isinstance(resp.body, dict) else None
        super().__init__(f"{what}: http={resp.status} error_code={code} {resp.error or ''}".strip())


def parse_utc(s: str | None) -> float | None:
    """RFC 3339 UTC -> epoch seconds."""
    if not s:
        return None
    return datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp()


class MarketClient:
    def __init__(self, base_url: str, token: str, timeout: float = 8.0,
                 session: requests.Session | None = None, sleep: Callable[[float], None] = time.sleep):
        self.base = base_url.rstrip("/")
        self._token = token
        self.timeout = timeout
        self.http = session or requests.Session()
        self.sleep = sleep
        self.clock_offset = 0.0     # server_time - local_time (seconds)

    def __repr__(self) -> str:  # never expose the token
        return f"MarketClient(base={self.base!r})"

    # ------------------------------------------------------------------ time
    def server_now(self) -> float:
        return time.time() + self.clock_offset

    def _observe_date(self, headers: Any) -> None:
        try:
            d = headers.get("Date")
            if d:
                self.clock_offset = parsedate_to_datetime(d).timestamp() - time.time()
        except Exception:
            pass

    # ------------------------------------------------------------------ raw request
    def _request(self, method: str, path: str, body: bytes | None = None,
                 params: dict | None = None) -> ApiResponse:
        headers = {"Authorization": f"Bearer {self._token}", "Accept": "application/json"}
        if body is not None:
            headers["Content-Type"] = "application/json"
        try:
            r = self.http.request(method, self.base + path, data=body, params=params,
                                  headers=headers, timeout=self.timeout)
        except requests.RequestException as exc:
            return ApiResponse(None, None, b"", f"transport: {type(exc).__name__}")
        self._observe_date(r.headers)
        try:
            parsed = r.json()
        except ValueError:
            parsed = None
        ra = None
        if r.headers.get("Retry-After"):
            try:
                ra = float(r.headers["Retry-After"])
            except ValueError:
                ra = None
        err = None
        if r.status_code >= 400:
            msg = parsed.get("message") if isinstance(parsed, dict) else None
            err = f"{(parsed or {}).get('error_code') if isinstance(parsed, dict) else ''}: {msg or r.reason}"[:300]
        return ApiResponse(r.status_code, parsed, r.content, err, ra)

    def _with_retry(self, fn: Callable[[], ApiResponse], deadline: float | None,
                    on_attempt: Callable[[int, ApiResponse], None] | None = None,
                    max_attempts: int = 50) -> ApiResponse:
        """Retry transient failures until success, a non-retryable status or the deadline."""
        delay = 0.5
        resp = ApiResponse(None, None, b"", "not attempted")
        for attempt in range(1, max_attempts + 1):
            resp = fn()
            if on_attempt:
                on_attempt(attempt, resp)
            if resp.status is not None and resp.status not in TRANSIENT:
                return resp
            wait = resp.retry_after if resp.retry_after is not None else delay
            delay = min(delay * 2, 4.0)
            if deadline is not None and self.server_now() + wait >= deadline:
                return resp
            self.sleep(wait)
        return resp

    # ------------------------------------------------------------------ endpoints
    def get_session(self, deadline: float | None = None) -> ApiResponse:
        return self._with_retry(lambda: self._request("GET", "/v1/session"),
                                deadline or self.server_now() + 15, max_attempts=6)

    def get_bars(self, limit: int, deadline: float | None = None) -> ApiResponse:
        return self._with_retry(lambda: self._request("GET", "/v1/bars", params={"limit": limit}),
                                deadline or self.server_now() + 15, max_attempts=6)

    @staticmethod
    def serialize(payload: dict[str, Any]) -> bytes:
        return json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")

    def post_prediction(self, payload: dict[str, Any], deadline: float | None,
                        on_attempt: Callable[[int, ApiResponse], None] | None = None) -> ApiResponse:
        body = self.serialize(payload)   # serialized once: every retry is byte-identical
        return self._with_retry(lambda: self._request("POST", "/v1/predictions", body),
                                deadline, on_attempt)

    def post_agent_event(self, payload: dict[str, Any], deadline: float | None,
                         on_attempt: Callable[[int, ApiResponse], None] | None = None) -> ApiResponse:
        body = self.serialize(payload)
        return self._with_retry(lambda: self._request("POST", "/v1/agent-events", body),
                                deadline, on_attempt, max_attempts=8)


def utc_iso(ts: float | None = None) -> str:
    return datetime.fromtimestamp(time.time() if ts is None else ts, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
