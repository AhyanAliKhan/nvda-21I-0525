"""Authenticated submission, duplicate/idempotent handling, retry policy and secret hygiene."""
from __future__ import annotations

import json

import pytest
import requests

from nvda.client import ApiResponse, MarketClient
from nvda.config import ConfigError, load_settings


class FakeHTTP:
    """requests.Session stand-in that replays scripted responses and records requests."""

    def __init__(self, script):
        self.script = list(script)
        self.calls = []

    def request(self, method, url, data=None, params=None, headers=None, timeout=None):
        self.calls.append({"method": method, "url": url, "data": data, "headers": dict(headers)})
        item = self.script.pop(0)
        if isinstance(item, Exception):
            raise item
        status, body, hdrs = item
        r = requests.Response()
        r.status_code, r._content = status, json.dumps(body).encode()
        r.headers.update(hdrs or {})
        return r


def client(script, sleeps=None):
    http = FakeHTTP(script)
    c = MarketClient("http://api.test", "s3cret-token", session=http,
                     sleep=(sleeps.append if sleeps is not None else lambda s: None))
    return c, http


RECEIPT = {"receipt_id": "r1", "accepted_at": "2026-12-05T10:00:12Z", "status": "ACCEPTED"}
PAYLOAD = {"event_id": "evt-0001", "probability_up": 0.6}


def test_bearer_auth_on_every_request_and_json_content_type():
    c, http = client([(200, {"phase": "WAITING"}, None), (201, RECEIPT, None)])
    c.get_session()
    c.post_prediction(PAYLOAD, None)
    assert all(x["headers"]["Authorization"] == "Bearer s3cret-token" for x in http.calls)
    assert http.calls[1]["headers"]["Content-Type"] == "application/json"
    assert http.calls[0]["url"] == "http://api.test/v1/session"


def test_transient_failures_retried_with_identical_bytes_and_retry_after():
    sleeps = []
    c, http = client([requests.ConnectTimeout("t"), (503, {"error_code": "UNAVAILABLE"}, None),
                      (429, {"error_code": "RATE_LIMITED"}, {"Retry-After": "2"}), (201, RECEIPT, None)], sleeps)
    attempts = []
    resp = c.post_prediction(PAYLOAD, c.server_now() + 60, lambda n, r: attempts.append((n, r.status)))
    assert resp.status == 201 and resp.body == RECEIPT
    assert [a[1] for a in attempts] == [None, 503, 429, 201]
    assert len({x["data"] for x in http.calls}) == 1          # byte-identical retries
    assert 2.0 in sleeps                                      # Retry-After observed


@pytest.mark.parametrize("status", [401, 403, 409, 422])
def test_non_transient_errors_are_not_retried(status):
    c, http = client([(status, {"error_code": "X", "message": "no"}, None)])
    assert c.post_prediction(PAYLOAD, c.server_now() + 60).status == status
    assert len(http.calls) == 1


def test_retries_stop_at_the_deadline():
    c, http = client([(503, {}, None)] * 50)
    resp = c.post_prediction(PAYLOAD, c.server_now() + 0.1)
    assert resp.status == 503 and len(http.calls) == 1


def test_token_never_in_repr_or_errors():
    c, _ = client([requests.ConnectionError("boom")])
    r = c.get_session(c.server_now() + 0.01)
    assert "s3cret" not in repr(c) and "s3cret" not in (r.error or "")


def test_mock_idempotency_identical_retry_200_conflict_409(mock_api):
    url, market = mock_api(MOCK_WARMUP_ROWS=480, MOCK_EVENTS=3, MOCK_AUTO=0, MOCK_WINDOW_SECONDS=60)
    market.tick(force=True)                                    # open evt-0001
    s = market.session_doc()
    env = {"schema_version": "1.0", "roll_no": "21I-0525", "session_id": "test-01", "event_id": s["event_id"],
           "symbol": "NVDA", "as_of": s["as_of"], "target_date": s["next_session"], "status": "ABSTAINED",
           "direction": None, "probability_up": None, "model_version": None, "model_sha256": None,
           "trained_through": None, "data_sha256": None, "drift_detected": False, "reason_code": "INVALID_DATA"}
    c = MarketClient(url, "test-token")
    first = c.post_prediction(env, None)
    again = c.post_prediction(env, None)
    conflict = c.post_prediction(env | {"drift_detected": True}, None)
    assert (first.status, again.status, conflict.status) == (201, 200, 409)
    assert again.body["receipt_id"] == first.body["receipt_id"]
    assert MarketClient(url, "wrong").get_session().status == 401


def test_replay_requires_credentials_and_offline_does_not(tmp_path):
    base = {"ROLL_NO": "21I-0525", "EVIDENCE_PATH": str(tmp_path)}
    with pytest.raises(ConfigError, match="MARKET_API_TOKEN"):
        load_settings(base | {"DATA_MODE": "replay", "MARKET_API_URL": "http://x", "SESSION_ID": "s"})
    with pytest.raises(ConfigError, match="without /v1"):
        load_settings(base | {"DATA_MODE": "replay", "MARKET_API_URL": "http://x/v1", "MARKET_API_TOKEN": "t",
                              "SESSION_ID": "s"})
    assert load_settings(base).data_mode == "offline"
    assert load_settings(base | {"ROLL_NO": "0012"}).roll_no == "0012"   # string, leading zeros kept
    with pytest.raises(ConfigError):
        load_settings(base | {"BARS_LIMIT": "2000"})
    s = load_settings(base | {"DATA_MODE": "replay", "MARKET_API_URL": "http://x", "MARKET_API_TOKEN": "zq-secret-91",
                              "SESSION_ID": "s"})
    assert "zq-secret-91" not in json.dumps(s.public())


def test_api_response_dataclass_defaults():
    assert ApiResponse(None, None, b"").retry_after is None
