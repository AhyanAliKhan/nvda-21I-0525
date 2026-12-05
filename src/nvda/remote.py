"""Remote machine connection: lets the instructor point the deployed agent at his own API.

The cloud backend (not the browser) talks to the remote machine, using the same authenticated
MarketClient the replay agent uses. Safety rules:
  * The URL must be absolute http(s), carry no embedded credentials, query or fragment, and
    resolve only to public addresses. Loopback, private, link-local (e.g. the EC2 metadata
    service), multicast and reserved ranges are refused, so the console cannot be used to
    reach the host or its VPC, and "localhost" cannot stand in for a remote endpoint.
    REMOTE_ALLOW_PRIVATE=1 lifts this for local development only.
  * Changing the connection requires the operator's CONSOLE_ACCESS_KEY (constant-time check).
  * The API token is never returned by any endpoint or written to logs. It is persisted only in
    a 0600 file on the private evidence volume so replay resumes after a restart.
"""
from __future__ import annotations

import hmac
import ipaddress
import json
import os
import socket
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from nvda.client import MarketClient, utc_iso

MAX_URL = 2048
MAX_TOKEN = 4096
MAX_SESSION = 128


class RemoteError(ValueError):
    """Invalid input for a remote connection (reported to the user as 400)."""


def allow_private() -> bool:
    return os.environ.get("REMOTE_ALLOW_PRIVATE", "").strip().lower() in ("1", "true", "yes")


def _blocked(ip: ipaddress._BaseAddress) -> bool:
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped:
        ip = ip.ipv4_mapped
    return (ip.is_loopback or ip.is_private or ip.is_link_local or ip.is_multicast
            or ip.is_reserved or ip.is_unspecified)


def validate_url(raw: str, private_ok: bool | None = None) -> str:
    """Normalize and check a remote API base URL. Returns the base URL without /v1."""
    private_ok = allow_private() if private_ok is None else private_ok
    url = (raw or "").strip()
    if not url:
        raise RemoteError("API URL is required")
    if len(url) > MAX_URL:
        raise RemoteError("API URL is too long")
    parts = urlsplit(url)
    if parts.scheme not in ("http", "https"):
        raise RemoteError("API URL must start with http:// or https://")
    if not parts.hostname:
        raise RemoteError("API URL has no host")
    if parts.username or parts.password:
        raise RemoteError("Do not put credentials in the URL; use the API key field")
    if parts.query or parts.fragment:
        raise RemoteError("API URL must not contain a query string or fragment")
    try:
        parts.port
    except ValueError:
        raise RemoteError("API URL has an invalid port") from None
    host = parts.hostname.lower()
    if not private_ok:
        if host == "localhost" or host.endswith(".localhost") or host.endswith(".local"):
            raise RemoteError("localhost is not reachable from the cloud server; give a public URL "
                              "for your machine (public IP, DNS name or a tunnel such as ngrok)")
        try:
            infos = socket.getaddrinfo(host, parts.port or (443 if parts.scheme == "https" else 80),
                                       proto=socket.IPPROTO_TCP)
        except socket.gaierror:
            raise RemoteError(f"Host '{host}' could not be resolved (DNS lookup failed)") from None
        addrs = {ipaddress.ip_address(i[4][0].split("%")[0]) for i in infos}
        bad = sorted(str(a) for a in addrs if _blocked(a))
        if bad:
            raise RemoteError(f"Host '{host}' resolves to a private/loopback/link-local address "
                              f"({', '.join(bad)}); the cloud server can only reach public endpoints")
    path = parts.path.rstrip("/")
    if path.endswith("/v1"):
        path = path[:-3]
    netloc = parts.netloc.lower()
    return f"{parts.scheme}://{netloc}{path}"


def check_fields(token: str, session_id: str) -> tuple[str, str]:
    token, session_id = (token or "").strip(), (session_id or "").strip()
    if len(token) > MAX_TOKEN or any(c in token for c in "\r\n"):
        raise RemoteError("API key is invalid")
    if len(session_id) > MAX_SESSION:
        raise RemoteError("Session ID is too long")
    return token, session_id


def key_ok(provided: str | None) -> tuple[bool, str]:
    """Operator access key check. Disabled (refused) if no key is configured."""
    expected = os.environ.get("CONSOLE_ACCESS_KEY", "")
    if not expected:
        return False, "Remote connection is disabled: CONSOLE_ACCESS_KEY is not set on the server"
    if not provided or not hmac.compare_digest(provided.encode(), expected.encode()):
        return False, "Invalid console access key"
    return True, ""


def test_connection(base_url: str, token: str, session_id: str, timeout: float = 8.0) -> dict[str, Any]:
    """Call the remote machine from the cloud backend: GET /v1/session, then GET /v1/bars."""
    client = MarketClient(base_url, token, timeout=timeout)
    t0 = time.perf_counter()
    resp = client.get_session(deadline=client.server_now() + timeout + 2)
    ms = round((time.perf_counter() - t0) * 1000)
    out: dict[str, Any] = {"ok": False, "status": "FAILED", "url": base_url, "tested_utc": utc_iso(),
                           "latency_ms": ms, "session_http": resp.status}
    if resp.status is None:
        out["message"] = (f"Could not reach {base_url} ({resp.error}). Check that the machine is "
                          "running, the port is open to the internet and the URL is public.")
        return out
    if resp.status in (401, 403):
        out["message"] = f"Authentication failed (HTTP {resp.status}): check the API key"
        return out
    if resp.status == 404:
        out["message"] = "Endpoint not found (HTTP 404): the base URL must serve /v1/session (do not include /v1)"
        return out
    if resp.status != 200 or not isinstance(resp.body, dict):
        out["message"] = f"Unexpected response from /v1/session (HTTP {resp.status}) {resp.error or ''}".strip()
        return out
    sess = resp.body
    out["remote_session"] = {k: sess.get(k) for k in ("session_id", "phase", "event_id", "as_of",
                                                      "next_session", "deadline_utc", "poll_seconds")}
    remote_sid = sess.get("session_id")
    if session_id and remote_sid and remote_sid != session_id:
        out["message"] = f"Connected, but the session ID does not match (remote: {remote_sid})"
        return out
    bars = client.get_bars(5, deadline=client.server_now() + timeout + 2)
    out["bars_http"] = bars.status
    if bars.status != 200:
        out["message"] = f"/v1/session works but /v1/bars failed (HTTP {bars.status}) {bars.error or ''}".strip()
        return out
    body = bars.body
    rows = body.get("bars") if isinstance(body, dict) else body
    out["bars_received"] = len(rows) if isinstance(rows, list) else None
    out.update(ok=True, status="CONNECTED", session_id=remote_sid or session_id,
               message=f"Connected: phase {sess.get('phase')}, {out['bars_received']} bars received")
    return out


@dataclass
class SavedConnection:
    url: str
    token: str
    session_id: str
    connected_utc: str

    def public(self) -> dict[str, Any]:
        return {"url": self.url, "session_id": self.session_id, "connected_utc": self.connected_utc,
                "token_configured": bool(self.token)}


class ConnectionStore:
    """The console-made connection, persisted privately so replay resumes after restarts."""

    def __init__(self, evidence: Path):
        self.path = Path(evidence) / "state" / "remote_connection.json"

    def load(self) -> SavedConnection | None:
        try:
            d = json.loads(self.path.read_text(encoding="utf-8"))
            return SavedConnection(d["url"], d["token"], d["session_id"], d["connected_utc"])
        except (OSError, ValueError, KeyError):
            return None

    def save(self, c: SavedConnection) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(c.__dict__, f)
        os.replace(tmp, self.path)
        try:
            os.chmod(self.path, 0o600)
        except OSError:
            pass

    def clear(self) -> None:
        try:
            self.path.unlink()
        except FileNotFoundError:
            pass
