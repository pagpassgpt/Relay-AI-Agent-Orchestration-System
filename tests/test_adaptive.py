from itertools import product

import pytest

from app.adaptive import ROLES, Probe, acquire

IDS = dict(zip(ROLES, ("T1", "C1", "R1", "H1"), strict=False))


@pytest.mark.parametrize(
    "mask,fail,budget", list(product(range(16), range(16), range(9)))
)
def test_budget_and_failure_contract(mask, fail, budget):
    required = {r for i, r in enumerate(ROLES) if mask & (1 << i)}
    calls = []

    def run(r, i):
        calls.append(r)
        if fail & (1 << i):
            raise RuntimeError("outage")
        return {"id": IDS[r]}

    probes = [
        Probe(r, i % 2 + 1, lambda r=r, i=i: run(r, i)) for i, r in enumerate(ROLES)
    ]
    out = acquire(probes, required, budget, lambda r, f: 1)
    assert out.spent <= budget
    assert len(calls) == len(set(calls))
    assert set(out.missing) == required - set(dict(out.facts))
    assert out.escalate == bool(out.missing or out.failures)
    if budget >= sum(p.cost for p in probes if p.role in required):
        assert required <= set(calls)
    assert out.spent == sum(p.cost for p in probes if p.role in calls)


def test_replan():
    p = [Probe(r, 1, lambda r=r: {"id": IDS[r]}) for r in ROLES]
    out = acquire(
        p,
        {"telemetry"},
        4,
        lambda r, f: 1 if r == "changes" and "telemetry" in dict(f) else 0,
    )
    assert [r for r, _, _ in out.trace] == ["telemetry", "changes"]
