import pytest
from fastapi.testclient import TestClient

from app.domain import Incident

BASE = {
    "service": "checkout",
    "question": "Check checkout errors",
    "requests": 1000,
    "errors": 1,
    "p95_ms": 100,
}


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setenv("RELAY_TOKEN", "demo-operator-change-me")
    monkeypatch.setenv("REVIEW_TOKEN", "demo-reviewer-change-me")
    monkeypatch.setenv(
        "DATABASE_URL", "postgresql://relay:localonly@127.0.0.1:5432/relay"
    )
    from app import api, store

    monkeypatch.setattr(store, "init", lambda: None)
    store_rows = {}

    def submit(key, incident):
        store_rows[key] = {
            "id": "run1",
            "incident": incident,
            "status": "queued",
            "report": None,
            "review": None,
            "interrupt": None,
        }
        return "run1"

    monkeypatch.setattr(store, "submit", submit)
    monkeypatch.setattr(
        store, "recent", lambda: [{"id": "run1", "service": "checkout"}]
    )
    monkeypatch.setattr(
        store,
        "get",
        lambda key: (
            None
            if key == "missing"
            else {
                "id": key,
                "incident": BASE,
                "status": "review",
                "report": {"decision": "investigate"},
                "review": None,
                "interrupt": {"need": "review"},
                "lease": "secret",
                "request_key": "k",
                "due": None,
                "expires": None,
            }
        ),
    )
    monkeypatch.setattr(store, "begin_resume", lambda key, review: 1)
    monkeypatch.setattr(store, "resolve", lambda key, review: 0)
    monkeypatch.setattr(api.audit, "record", lambda *args, **kwargs: None)
    monkeypatch.setattr(api.audit, "history", lambda key: [{"action": "submit"}])
    with TestClient(api.app) as test_client:
        yield test_client


def auth(token="demo-operator-change-me"):
    return {"Authorization": "Bearer " + token, "Idempotency-Key": "abc"}


def test_auth_and_pages(client):
    assert client.get("/").status_code == 200
    assert client.get("/replay").status_code == 200
    assert client.get("/observatory").status_code == 200
    assert client.get("/metrics").status_code == 200
    assert client.get("/runs").status_code == 401
    assert client.get("/runs", headers=auth()).status_code == 200


def test_create_read_review(client):
    created = client.post("/runs", headers=auth(), json=BASE)
    assert created.status_code == 202 and created.json()["id"] == "run1"
    row = client.get("/runs/run1", headers=auth()).json()
    assert "lease" not in row
    assert client.get("/runs/missing", headers=auth()).status_code == 404
    denied = client.post(
        "/runs/run1/review",
        headers=auth(),
        json={"decision": "investigate", "note": "Need another window."},
    )
    assert denied.status_code == 401
    accepted = client.post(
        "/runs/run1/review",
        headers=auth("demo-reviewer-change-me"),
        json={
            "decision": "investigate",
            "note": "Need another window.",
            "action": "approve",
        },
    )
    assert accepted.status_code == 200
    assert (
        client.get("/runs/run1/audit", headers=auth()).json()[0]["action"] == "submit"
    )


def test_schema_reject(client):
    bad = dict(BASE, errors=5000)
    assert client.post("/runs", headers=auth(), json=bad).status_code == 422
    Incident(**BASE)
