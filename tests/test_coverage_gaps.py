import os
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from app.checkpoint import memory_saver, open_checkpointer
from app.domain import Incident
from app.retry import retry
from app.runtime import config_for, models_for, settings
from tests.test_graph import BASE

os.environ.setdefault("REDIS_URL", "redis://127.0.0.1:6379/0")


def test_retry_exhausts():
    with pytest.raises(ConnectionError):
        retry(
            lambda: (_ for _ in ()).throw(ConnectionError("down")),
            attempts=2,
            sleeper=lambda _: None,
        )
    with pytest.raises(ValueError):
        retry(lambda: None, attempts=0)


def test_runtime_settings(monkeypatch):
    settings.cache_clear()
    monkeypatch.setenv("MODE", "replay")
    monkeypatch.delenv("RELAY_PROBE_BUDGET", raising=False)
    mode, budget, interrupt = settings()
    assert mode == "replay" and budget is None
    assert models_for("rules") is None
    assert models_for("replay").__class__.__name__ == "ReplayModels"
    assert config_for("abc")["configurable"]["thread_id"] == "abc"
    settings.cache_clear()
    monkeypatch.setenv("MODE", "nope")
    with pytest.raises(ValueError):
        settings()
    settings.cache_clear()


def test_checkpointer_memory():
    saver = memory_saver()
    assert saver is not None
    with open_checkpointer("memory") as opened:
        assert opened is not None


def test_api_conflicts_and_watches(monkeypatch):
    monkeypatch.setenv("RELAY_TOKEN", "demo-operator-change-me")
    monkeypatch.setenv("REVIEW_TOKEN", "demo-reviewer-change-me")
    from app import api, store, watches

    monkeypatch.setattr(store, "init", lambda: None)
    monkeypatch.setattr(store, "submit", lambda key, incident: None)
    monkeypatch.setattr(store, "get", lambda key: None)
    monkeypatch.setattr(store, "begin_resume", lambda key, review: 0)
    monkeypatch.setattr(store, "resolve", lambda key, review: 0)
    monkeypatch.setattr(api.audit, "record", lambda *a, **k: None)
    monkeypatch.setattr(api.audit, "history", lambda key: [])
    monkeypatch.setattr(watches, "read", lambda key: None)

    def boom(key, batch):
        raise watches.Conflict("gap")

    monkeypatch.setattr(watches, "append", boom)
    headers = {
        "Authorization": "Bearer demo-operator-change-me",
        "Idempotency-Key": "k",
    }
    with TestClient(api.app) as client:
        assert client.post("/runs", headers=headers, json=BASE).status_code == 409
        assert client.get("/runs/x/audit", headers=headers).status_code == 404
        review = client.post(
            "/runs/x/review",
            headers={"Authorization": "Bearer demo-reviewer-change-me"},
            json={"decision": "investigate", "note": "Need another window."},
        )
        assert review.status_code == 404
        assert client.get("/watches/missing", headers=headers).status_code == 404
        from tests.test_sequential import batch

        assert (
            client.post(
                "/watches/demo/batches", headers=headers, json=batch(1).model_dump()
            ).status_code
            == 409
        )


def test_watch_append_conflict(monkeypatch):
    from app.sequential import Batch
    from tests.test_sequential import batch

    class Conn:
        def __init__(self):
            self.row = {"batches": [], "state": {}}

        def execute(self, sql, params=None):
            self.sql = sql
            return self

        def fetchone(self):
            return self.row

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return None

    conn = Conn()
    monkeypatch.setattr("app.watches.store.db", lambda: conn)
    from app import watches

    state = watches.append("w1", batch(1))
    assert state["action"] == "collect"
    conn.row = {"batches": [batch(1).model_dump()], "state": state}
    with pytest.raises(watches.Conflict):
        watches.append("w1", batch(3))
    Incident(**BASE)
    Batch.model_validate(batch(1).model_dump())


def test_worker_failure_and_index(monkeypatch):
    from app import worker

    monkeypatch.setattr(
        worker.store,
        "claim",
        lambda run_id: {
            "id": run_id,
            "lease": "L",
            "attempts": 4,
            "incident": BASE,
            "watch": None,
            "created": SimpleNamespace(isoformat=lambda: "2026-01-01T00:00:00+00:00"),
            "review": None,
            "interrupt": None,
        },
    )
    finished = {}
    monkeypatch.setattr(
        worker.store, "finish", lambda row, report, ms: finished.update(report) or 1
    )
    worker.execute("abc")
    assert finished["status"] == "review"
    monkeypatch.setattr(
        worker.memory, "index", lambda run_id: finished.update(indexed=run_id)
    )
    worker.index("abc")
    assert finished["indexed"] == "abc"
