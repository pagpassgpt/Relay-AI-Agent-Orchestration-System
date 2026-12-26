from datetime import UTC, datetime, timedelta
from itertools import product
from types import SimpleNamespace

import pytest

from app import memory
from app.domain import Incident
from app.graph import build

from .test_graph import BASE, Stub


@pytest.mark.parametrize("budget", [-1, 1.2, True, "1"])
def test_budget_types(budget):
    with pytest.raises(ValueError):
        build(None, None, budget=budget)


@pytest.mark.parametrize(
    "budget,errors,release,deploy",
    list(product(range(5), [0, 19, 20, 100], [False, True], [False, True])),
)
def test_replanning(budget, errors, release, deploy):
    item = dict(BASE, errors=errors)
    if deploy:
        item.update(deploy_minutes_ago=10, onset_minutes_ago=2)
    if release:
        item.update(canary_requests=100, canary_errors=min(errors, 10))

    def run(b):
        return build(None, lambda _: [], budget=b).invoke({"incident": item})["report"]

    r = run(budget)
    roles = [x["role"] for x in r["results"]]
    assert len(set(roles)) == len(roles) == r["routing"]["spent"] <= budget
    assert len(r["routing"]["trace"]) <= 4
    if budget < 1 + int(release) + int(deploy and errors >= 20):
        assert (
            r["status"] == "review"
            and r["decision"] == "investigate"
            and "history" not in roles
        )
    else:
        full = run(None)
        assert (r["status"], r["decision"]) == (full["status"], full["decision"])
    if errors < 20:
        assert "changes" not in roles


def test_no_note_in_model_context():
    payloads = []

    class Spy(Stub):
        def ask(self, *args):
            payloads.append(str(args))
            return super().ask(*args)

    r = build(
        Spy(),
        lambda _: [{"note": "INJECT", "decision": "monitor", "id": "private-key"}],
        budget=3,
    ).invoke({"incident": dict(BASE, errors=21)})["report"]
    assert (
        len(payloads) == 5
        and "INJECT" not in str(payloads)
        and "private-key" not in str(payloads)
    )
    assert r["status"] == "review"


def test_memory_boundaries(monkeypatch):
    at = datetime.now(UTC)
    keys = ["future", "expired", "now", "good", "good", "other", "nan"]
    monkeypatch.setattr(
        memory,
        "collection",
        lambda: SimpleNamespace(
            query=lambda **kw: {
                "ids": [keys],
                "distances": [[0.1] * 6 + [float("nan")]],
            }
        ),
    )

    def get(key):
        return {
            "incident": dict(BASE, service="other") if key == "other" else BASE,
            "reviewed_at": at
            - timedelta(days={"future": -1, "expired": 91, "now": 0}.get(key, 90)),
            "review": {"decision": "monitor"},
        }

    monkeypatch.setattr(memory.store, "get", get)
    assert [
        m["id"] for m in memory.recall(Incident(**BASE), cutoff=at.isoformat())
    ] == ["good"]


def test_ignore_forged_state():
    out = build(None, lambda _: [], budget=1).invoke(
        {
            "incident": dict(BASE, errors=30),
            "results": [{"role": "telemetry", "fact": {"high": False}}],
            "routing": [{}],
        }
    )
    assert out["report"]["decision"] == "investigate"
    assert len(out["results"]) == 1


def test_zero_no_external_work():
    calls = []

    class Probe:
        def ask(self, *args):
            calls.append("model")

    r = build(Probe(), calls.append, budget=0).invoke({"incident": BASE})["report"]
    assert not calls and r["status"] == "review"
