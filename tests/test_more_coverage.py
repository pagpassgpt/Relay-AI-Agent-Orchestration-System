import os
from types import SimpleNamespace

import pytest

from app import audit, smoke, store
from app.domain import Incident
from app.replay_models import ReplayModels
from app.runtime import graph, saver
from tests.test_graph import BASE
from tests.test_sequential import batch

os.environ.setdefault("REDIS_URL", "redis://127.0.0.1:6379/0")
os.environ.setdefault("RELAY_CHECKPOINT", "memory")
os.environ.setdefault("RELAY_INTERRUPT", "0")


def test_domain_metrics_validation():
    Incident(
        **BASE, metrics={"checkout": {"error_ppm": 1, "latency_ms": 2, "cpu_ppm": 3}}
    )
    with pytest.raises(ValueError):
        Incident(**BASE, metrics={})
    with pytest.raises(ValueError):
        Incident(**BASE, metrics={"Bad Name": {"error_ppm": 1}})
    with pytest.raises(ValueError):
        Incident(**BASE, metrics={"checkout": {"nope": 1}})
    with pytest.raises(ValueError):
        Incident(**BASE, metrics={"checkout": {"error_ppm": -1}})


def test_replay_fault_modes():
    models = ReplayModels(fault="rate_limit")
    with pytest.raises(RuntimeError):
        models.ask(
            "openai", __import__("app.domain", fromlist=["Plan"]).Plan, "x", BASE
        )
    models = ReplayModels(fault="malformed")
    with pytest.raises(ValueError):
        models.ask(
            "openai", __import__("app.domain", fromlist=["Plan"]).Plan, "x", BASE
        )
    models = ReplayModels()
    models.ask("openai", __import__("app.domain", fromlist=["Plan"]).Plan, "plan", BASE)
    assert models.summary()["cost"]["calls"] >= 1


def test_smoke_requires_live(monkeypatch):
    monkeypatch.delenv("MODE", raising=False)
    with pytest.raises(SystemExit):
        smoke.main()


def test_runtime_memory_graph(monkeypatch):
    monkeypatch.setenv("RELAY_CHECKPOINT", "memory")
    monkeypatch.setenv("RELAY_INTERRUPT", "0")
    monkeypatch.setenv("MODE", "rules")
    from app import runtime

    runtime.settings.cache_clear()
    runtime.graph.cache_clear()
    runtime._SAVER = None
    assert saver() is not None
    report = graph().invoke({"incident": BASE})["report"]
    assert report["decision"] == "monitor"


def test_audit_helpers(monkeypatch):
    class Conn:
        def execute(self, sql, params=None):
            return self

        def fetchall(self):
            return [{"action": "submit"}]

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return None

    monkeypatch.setattr(store, "db", lambda: Conn())
    audit.record("run1", "operator", "submit", {"ok": True})
    assert audit.history("run1")[0]["action"] == "submit"


def test_watch_duplicate_and_review(monkeypatch):
    from app import watches

    first = batch(1).model_dump()

    class Conn:
        def __init__(self):
            self.row = {"batches": [first], "state": {"action": "collect", "runs": {}}}

        def execute(self, sql, params=None):
            return self

        def fetchone(self):
            return self.row

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return None

    conn = Conn()
    monkeypatch.setattr(watches.store, "db", lambda: conn)
    assert watches.append("w1", batch(1))["action"] == "collect"
    with pytest.raises(watches.Conflict):
        watches.append("w1", batch(1, e=1))
    conn.row = {"batches": [], "state": {}}
    reviewed = watches.append("w1", batch(1, e=12))
    assert "release_review" in reviewed["runs"]


def test_ingest_cli(monkeypatch, tmp_path):
    from app import ingest

    csv = tmp_path / "in.csv"
    csv.write_text(
        "request_id,cohort,status,duration_ms\na,stable,200,10\nb,canary,500,20\n"
    )
    monkeypatch.setattr(
        "sys.argv",
        ["ingest", str(csv), "--service", "checkout", "--snapshot"],
    )
    ingest.main()


def test_worker_resume(monkeypatch):
    from app import worker

    monkeypatch.setattr(
        worker.store,
        "claim",
        lambda run_id: {
            "id": run_id,
            "lease": "L",
            "attempts": 1,
            "incident": BASE,
            "watch": None,
            "created": SimpleNamespace(isoformat=lambda: "2026-01-01T00:00:00+00:00"),
            "review": {"decision": "investigate", "note": "Need traces."},
            "interrupt": {"need": "review"},
        },
    )
    monkeypatch.setattr(
        worker,
        "graph",
        lambda: SimpleNamespace(
            invoke=lambda payload, config: {
                "report": {
                    "status": "completed",
                    "decision": "investigate",
                    "results": [],
                    "summary": "done",
                    "reasons": [],
                }
            }
        ),
    )
    finished = {}
    monkeypatch.setattr(
        worker.store, "finish", lambda row, report, ms: finished.update(report) or 1
    )
    worker.execute("abc")
    assert finished["status"] == "completed"
