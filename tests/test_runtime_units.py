from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest

from app import memory, store, watches
from app.checkpoint import memory_saver
from app.cost import summarize
from app.domain import Incident
from app.graph import build
from app.observe import prometheus, span
from app.rca import rank
from app.replay_models import ReplayModels
from app.retry import retry
from app.telemetry import collect, parse_prometheus, simulate
from app.tools import ToolError, run
from tests.test_graph import BASE


def test_retry_eventually_succeeds():
    state = {"n": 0}

    def flaky():
        state["n"] += 1
        if state["n"] < 3:
            raise ConnectionError("down")
        return "ok"

    assert retry(flaky, attempts=4, sleeper=lambda _: None) == "ok"


def test_tools_and_telemetry():
    fact = run("telemetry.snapshot", {"incident": BASE})
    assert fact["id"] == "T1"
    with pytest.raises(ToolError):
        run("os.system", {"incident": BASE})
    item = Incident(**BASE)
    assert simulate(item)["checkout"]["error_ppm"] >= 0
    parsed = parse_prometheus(
        'http_error_ratio{service="checkout"} 0.02\n'
        'http_latency_p95_ms{service="checkout"} 800\n'
    )
    assert parsed["checkout"]["error_ppm"] == 20000
    assert collect("checkout", None, item)["id"] == "M1"
    ranked = rank("checkout", item.metrics, item)
    assert ranked["id"] == "A1" and ranked["ranking"]


def test_replay_and_checkpoint_resume():
    models = ReplayModels()
    saver = memory_saver()
    graph = build(models, lambda _: [], checkpointer=saver, interrupt_review=True)
    config = {"configurable": {"thread_id": "t-review"}}
    first = graph.invoke(
        {
            "incident": {
                **BASE,
                "errors": 60,
                "deploy_minutes_ago": 14,
                "onset_minutes_ago": 6,
            }
        },
        config,
    )
    assert first.get("__interrupt__")
    calls = len(models.calls)
    resumed = graph.invoke(
        __import__("langgraph.types", fromlist=["Command"]).Command(
            resume={
                "decision": "investigate",
                "note": "Need traces.",
                "action": "approve",
            }
        ),
        config,
    )
    assert resumed["report"]["status"] == "completed"
    assert len(models.calls) == calls


def test_replay_faults_fail_closed():
    report = build(ReplayModels(fault="timeout"), lambda _: []).invoke(
        {"incident": BASE}
    )["report"]
    assert report["status"] == "review"


def test_cost_observe_embed():
    cost = summarize(
        {
            "supervisor": {
                "provider": "openai",
                "input_tokens": 1000,
                "output_tokens": 100,
            }
        }
    )
    assert cost["usd"] > 0
    with span("unit"):
        pass
    assert "relay_" in prometheus()
    assert memory.dense("checkout errors") != memory.dense("payments latency")
    assert memory.rrf([["a", "b"], ["b", "c"]])[0] == "b"


def test_memory_index_and_recall(monkeypatch):
    stored = {}

    class Fake:
        def upsert(self, **kwargs):
            stored["upsert"] = kwargs

        def query(self, **kwargs):
            return {
                "ids": [["run-a"]],
                "distances": [[0.2]],
                "metadatas": [
                    [{"service": "checkout", "lexical": "Check checkout errors"}]
                ],
            }

    monkeypatch.setattr(memory, "collection", lambda: Fake())
    monkeypatch.setattr(
        memory.store,
        "get",
        lambda key: {
            "incident": BASE,
            "review": {"decision": "monitor", "note": "Reviewed checkout window."},
            "reviewed_at": datetime.now(UTC) - timedelta(days=1),
            "indexed": False,
        },
    )

    class DB:
        def __enter__(self):
            return SimpleNamespace(execute=lambda *a, **k: None)

        def __exit__(self, *args):
            return None

    monkeypatch.setattr(memory.store, "db", lambda: DB())
    memory.index("run-a")
    matches = memory.recall(Incident(**BASE))
    assert matches and matches[0]["id"] == "run-a"


def test_store_helpers(monkeypatch):
    class Conn:
        def execute(self, sql, params=None):
            self.sql = sql
            return self

        def fetchone(self):
            return {"id": "run1", "incident": BASE}

        def fetchall(self):
            return [{"id": "run1", "status": "queued"}]

        @property
        def rowcount(self):
            return 1

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return None

    monkeypatch.setenv("DATABASE_URL", "postgresql://example")
    monkeypatch.setattr(store, "db", lambda: Conn())
    monkeypatch.setattr(store, "wait_until_ready", lambda: None)
    store.init()
    assert store.submit("k", BASE) == "run1"
    assert store.get("run1")["id"] == "run1"
    assert store.recent()
    assert store.resolve("run1", {"decision": "dismiss", "note": "Not an incident."})
    assert store.begin_resume(
        "run1", {"decision": "investigate", "note": "Need traces."}
    )
    assert store.pending()
    assert store.claim("run1")
    assert store.finish({"id": "run1", "lease": "L"}, {"status": "completed"}, 3)
    assert store.mark_interrupt(
        {"id": "run1", "lease": "L"}, {"status": "review"}, {"need": 1}, 3
    )


def test_watch_read(monkeypatch):
    class Conn:
        def execute(self, sql, params=None):
            return self

        def fetchone(self):
            return {"state": {"action": "collect"}}

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return None

    monkeypatch.setattr(watches.store, "db", lambda: Conn())
    assert watches.read("w1")["action"] == "collect"
