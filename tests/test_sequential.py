from io import StringIO
from math import comb, exp, prod

import pytest
from pydantic import ValidationError

from app.sequential import HORIZON, ODDS, Batch, Cell, Detector, analyze, increment
from app.units import collapse


@pytest.mark.parametrize("n,m", [(1, 1), (3, 5), (9, 4), (10, 10), (50, 60)])
def test_martingale_enumeration(n, m):
    # Independent exact combinatorial weights, including all degenerate margins.
    for k in range(n + m + 1):
        support = range(max(0, k - m), min(n, k) + 1)
        pmf = [comb(n, x) * comb(m, k - x) / comb(n + m, k) for x in support]
        logs = [increment(n, m, x, k - x) for x in support]
        for j, r in enumerate(ODDS):
            norm = sum(p * r**x for p, x in zip(pmf, support, strict=True))
            assert sum(
                p * exp(v[j]) for p, v in zip(pmf, logs, strict=True)
            ) == pytest.approx(1, abs=1e-11)
            for x, v in zip(support, logs, strict=True):
                assert exp(v[j]) == pytest.approx(r**x / norm, rel=1e-10)


def test_online_matches_full_start_time_enumeration():
    detector = Detector(["a", "b"])
    history = []
    for t in range(1, HORIZON + 1):
        cells = {"a": (5, 20, t % 4, 2), "b": (5, 10, 1, t % 5)}
        history.append([increment(*c) for c in cells.values()])
        score, _ = detector.step(cells)
        expected = 0
        for start in range(HORIZON):
            for scope, w in [([0, 1], 0.5), ([0], 0.25), ([1], 0.25)]:
                for j in range(len(ODDS)):
                    expected += (
                        w
                        * (0.5 if not start else 0.5 / (HORIZON - 1))
                        / len(ODDS)
                        * prod(exp(row[g][j]) for row in history[start:] for g in scope)
                    )
        assert exp(score) == pytest.approx(expected, rel=1e-10)


def batch(t, n=50, e=0, f=0):
    return Batch(
        service="search",
        number=t,
        independent_units=True,
        p95_ms=200,
        groups={"web": Cell(canary=n, stable=950, canary_failed=e, stable_failed=f)},
    )


@pytest.mark.parametrize(
    "n,e,f,action",
    [
        (50, 0, 0, "collect"),
        (50, 12, 0, "release_review"),
        (50, 0, 25, "service_review"),
    ],
)
def test_actions(n, e, f, action):
    assert analyze([batch(1, n, e, f)])["action"] == action


def test_horizon():
    assert analyze([batch(t) for t in range(1, 13)])["action"] == "no_signal"
    assert (
        analyze([batch(t, 1) for t in range(1, 13)])["action"] == "insufficient_review"
    )
    with pytest.raises(ValueError):
        analyze([batch(2)])
    with pytest.raises(ValueError):
        analyze([batch(1), batch(1)])
    with pytest.raises(ValueError):
        analyze([])
    with pytest.raises(ValueError):
        analyze([batch(1), batch(2).model_copy(update={"service": "other"})])
    with pytest.raises(ValueError):
        Detector(["a"]).step({"b": (2, 2, 0, 0)})


@pytest.mark.parametrize(
    "changes",
    [
        {"independent_units": False},
        {"groups": {}},
        {"number": 13},
        {
            "groups": {
                "a": {"canary": 1, "stable": 10, "canary_failed": 2, "stable_failed": 0}
            }
        },
    ],
)
def test_input_contract(changes):
    with pytest.raises(ValidationError):
        Batch(**{**batch(1).model_dump(), **changes})


def test_collapse_retries():
    data = (
        "batch,unit,group,arm,status,duration_ms\n"
        + "1,id1,us,canary,500,20\n" * 5
        + "1,id2,us,stable,200,30\n"
    )
    rows = collapse(StringIO(data), "web")
    cell = rows[0].groups["us"]
    assert (cell.canary, cell.canary_failed, cell.stable) == (1, 1, 1)
    assert "id1" not in rows[0].model_dump_json()
    for row in [
        "2,id1,us,canary,200,40",
        "1,id1,us,stable,200,40",
        "1,id1,uk,canary,200,40",
    ]:
        with pytest.raises(ValueError):
            collapse(StringIO(data + row), "web")
