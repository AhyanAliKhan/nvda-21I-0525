"""Operator console: remote machine connection (URL safety, access key, real connect) and demos."""
from __future__ import annotations

import time

import pytest
from fastapi.testclient import TestClient

from conftest import make_bars, write_csv
from nvda.api import create_app
from nvda.remote import ConnectionStore, RemoteError, validate_url

BARS = make_bars(530, seed=3)
DEV = BARS[:480]
KEY = "console-key-for-tests"


@pytest.mark.parametrize("url", [
    "http://localhost:9000", "http://127.0.0.1:9000", "http://10.0.0.5", "http://192.168.1.10:8080",
    "http://169.254.169.254/latest/meta-data", "http://[::1]:9000", "http://0.0.0.0", "http://my-pc.local",
])
def test_private_loopback_and_metadata_targets_are_refused(url, monkeypatch):
    monkeypatch.delenv("REMOTE_ALLOW_PRIVATE", raising=False)
    with pytest.raises(RemoteError):
        validate_url(url)


@pytest.mark.parametrize("url,msg", [
    ("", "required"), ("ftp://8.8.8.8", "http"), ("8.8.8.8:9000", "http"),
    ("http://user:pw@8.8.8.8", "credentials"), ("http://8.8.8.8/?x=1", "query"), ("http://8.8.8.8:99999", "port"),
])
def test_malformed_urls_are_refused(url, msg):
    with pytest.raises(RemoteError, match=msg):
        validate_url(url, private_ok=False)


def test_public_ip_url_is_normalized_and_v1_stripped():
    assert validate_url("HTTPS://8.8.8.8:9000/v1/", private_ok=False) == "https://8.8.8.8:9000"


@pytest.fixture
def console_app(settings_factory, tmp_path, monkeypatch):
    write_csv(tmp_path / "dev.csv", DEV)
    monkeypatch.setenv("CONSOLE_ACCESS_KEY", KEY)
    monkeypatch.setenv("REMOTE_ALLOW_PRIVATE", "1")   # the in-process mock listens on 127.0.0.1
    s = settings_factory()

    def make():
        return create_app(s, start_agent=True)
    return make, s


def test_console_requires_access_key(console_app):
    make, _ = console_app
    with TestClient(make()) as c:
        assert c.get("/").status_code == 200 and "Connect remote machine" in c.get("/").text
        body = {"url": "http://8.8.8.8", "api_key": "x"}
        assert c.post("/console/test", json=body).status_code == 403
        assert c.post("/console/test", json=body, headers={"X-Console-Key": "wrong"}).status_code == 403
        assert c.post("/console/connect", json=body, headers={"X-Console-Key": "wrong"}).status_code == 403
        assert c.post("/console/retrain").status_code == 403
        assert c.post("/console/disconnect").status_code == 403


def test_console_disabled_without_configured_key(console_app, monkeypatch):
    make, _ = console_app
    monkeypatch.delenv("CONSOLE_ACCESS_KEY")
    with TestClient(make()) as c:
        r = c.post("/console/test", json={"url": "http://8.8.8.8"}, headers={"X-Console-Key": ""})
        assert r.status_code == 403 and "disabled" in r.json()["message"]
        assert c.get("/console/state").json()["console_enabled"] is False


def test_test_connect_disconnect_against_remote_machine(console_app, mock_api, tmp_path):
    base, market = mock_api(bars=BARS, MOCK_WARMUP_ROWS=480, MOCK_EVENTS=3)
    make, s = console_app
    h = {"X-Console-Key": KEY}
    with TestClient(make()) as c:
        bad = c.post("/console/test", json={"url": base, "api_key": "wrong-token"}, headers=h).json()
        assert bad["ok"] is False and bad["status"] == "FAILED" and "Authentication failed" in bad["message"]
        down = c.post("/console/test", json={"url": "http://127.0.0.1:1", "api_key": "t"}, headers=h).json()
        assert down["ok"] is False and "Could not reach" in down["message"]

        ok = c.post("/console/test", json={"url": base + "/v1", "api_key": "test-token"}, headers=h).json()
        assert ok["ok"] is True and ok["status"] == "CONNECTED" and ok["remote_session"]["session_id"] == "test-01"
        assert ok["bars_received"] and "test-token" not in str(ok)

        r = c.post("/console/connect", json={"url": base, "api_key": "test-token"}, headers=h)
        assert r.status_code == 200 and r.json()["connected"] is True and r.json()["session_id"] == "test-01"
        st = c.get("/console/state").json()
        assert st["mode"] == "replay" and st["source"] == "console" and st["remote"]["url"] == base
        assert "test-token" not in c.get("/console/state").text
        # the cloud agent now actually works the remote machine's events
        deadline = time.time() + 60
        while time.time() < deadline and not market.predictions:
            time.sleep(0.3)
        assert market.predictions, "agent did not submit to the connected machine"
        assert c.get("/agent/status").json()["mode"] == "replay"
        saved = ConnectionStore(s.evidence_path)
        assert saved.load() is not None and saved.load().url == base

    # restart: the saved console connection is resumed automatically
    with TestClient(make()) as c:
        assert c.get("/console/state").json()["mode"] == "replay"
        r = c.post("/console/disconnect", headers=h)
        assert r.status_code == 200 and c.get("/console/state").json()["mode"] == "offline"
    assert ConnectionStore(s.evidence_path).load() is None


def test_data_quality_and_drift_demos(console_app):
    make, _ = console_app
    with TestClient(make()) as c:
        dq = c.post("/console/demo/data-quality").json()
        verdict = {x["case"]: x["valid"] for x in dq["samples"]}
        assert verdict.pop("valid bar") is True and not any(verdict.values())
        reasons = " ".join(" ".join(x["reasons"]) for x in dq["samples"])
        assert "duplicate_date" in reasons
        dd = c.post("/console/demo/drift?sessions=8&vol=2&volume=3").json()
        assert dd["shifted"]["detected"] is True
        assert dd["shifted"]["statistic"] > dd["clean"]["statistic"]


def test_manual_retrain_goes_through_the_gate(console_app):
    make, s = console_app
    with TestClient(make()) as c:
        deadline = time.time() + 60
        while time.time() < deadline and not c.get("/ready").json()["ready"]:
            time.sleep(0.3)
        r = c.post("/console/retrain", headers={"X-Console-Key": KEY}).json()
        assert r["started"] is True
        deadline = time.time() + 90
        while time.time() < deadline:
            acts = [e["action"] for e in c.get("/console/events?limit=50").json()["events"]]
            if "PROMOTE" in acts[:3] or "REJECT" in acts[:3]:
                break
            time.sleep(0.5)
        acts = [e["action"] for e in c.get("/console/events?limit=50").json()["events"]]
        assert "RETRAIN_REQUESTED" in acts and "QUALITY_CHECK" in acts
        models = c.get("/console/models").json()
        assert len(models["models"]) >= 2 and models["serving"]
