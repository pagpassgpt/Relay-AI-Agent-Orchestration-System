import os
from types import SimpleNamespace

os.environ.setdefault("REDIS_URL", "redis://127.0.0.1:6379/0")
os.environ.setdefault("RELAY_CHECKPOINT", "memory")
os.environ.setdefault("RELAY_INTERRUPT", "0")

from app import worker


def test_execute_success(monkeypatch):
    finished = {}
    monkeypatch.setattr(
        worker.store,
        "claim",
        lambda run_id: {
            "id": run_id,
            "lease": "L",
            "attempts": 1,
            "incident": {"service": "checkout"},
            "watch": None,
            "created": SimpleNamespace(isoformat=lambda: "2026-01-01T00:00:00"),
            "review": None,
            "interrupt": None,
        },
    )
    monkeypatch.setattr(
        worker,
        "graph",
        lambda: SimpleNamespace(
            invoke=lambda payload, config: {
                "report": {
                    "status": "completed",
                    "decision": "monitor",
                    "results": [],
                    "summary": "ok",
                    "reasons": [],
                }
            }
        ),
    )
    monkeypatch.setattr(
        worker.store,
        "finish",
        lambda row, report, ms: finished.update(report=report) or 1,
    )
    worker.execute("abc")
    assert finished["report"]["status"] == "completed"


def test_execute_interrupt(monkeypatch):
    marked = {}
    monkeypatch.setattr(
        worker.store,
        "claim",
        lambda run_id: {
            "id": run_id,
            "lease": "L",
            "attempts": 1,
            "incident": {"service": "checkout"},
            "watch": None,
            "created": SimpleNamespace(isoformat=lambda: "2026-01-01T00:00:00"),
            "review": None,
            "interrupt": None,
        },
    )

    class Interrupt:
        value = {
            "report": {
                "status": "review",
                "decision": "investigate",
                "results": [],
                "summary": "hold",
                "reasons": ["thin"],
            }
        }

    monkeypatch.setattr(
        worker,
        "graph",
        lambda: SimpleNamespace(
            invoke=lambda payload, config: {"__interrupt__": [Interrupt()]}
        ),
    )
    monkeypatch.setattr(
        worker.store,
        "mark_interrupt",
        lambda row, report, payload, ms: marked.update(report=report) or 1,
    )
    worker.execute("abc")
    assert marked["report"]["interrupt"] is True


def test_dispatch_routes(monkeypatch):
    delayed = []
    monkeypatch.setattr(
        worker.store,
        "pending",
        lambda: [{"id": "a", "status": "queued"}, {"id": "b", "status": "completed"}],
    )
    monkeypatch.setattr(
        worker.execute, "delay", lambda run_id: delayed.append(("run", run_id))
    )
    monkeypatch.setattr(
        worker.index, "delay", lambda run_id: delayed.append(("index", run_id))
    )
    worker.dispatch()
    assert delayed == [("run", "a"), ("index", "b")]


def test_execute_skips_unclaimed(monkeypatch):
    monkeypatch.setattr(worker.store, "claim", lambda run_id: None)
    worker.execute("missing")
