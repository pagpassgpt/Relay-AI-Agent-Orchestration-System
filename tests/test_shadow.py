import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest

from app.router import Specialist
from app.shadow import Bank, Shadow
from learn import COST, ROLES, simulate


@pytest.fixture(scope="module")
def bank():
    return Bank(Path("results/full-bank.json.gz"))


def tools(values):
    return [
        Specialist(r, int(c), lambda out=int(v): out)
        for r, c, v in zip(ROLES, COST, values, strict=True)
    ]


def test_resume(bank):
    baseline = Shadow(bank, "alpha")
    candidate = Shadow(bank, "alpha")
    for segment in range(3):
        _, s, x = simulate(90, 131 + segment, segment)
        for symptom, values in zip(s, x, strict=True):
            n = baseline.seq
            if n % 37 == 0:
                candidate = Shadow(
                    bank, "alpha", json.loads(json.dumps(candidate.checkpoint()))
                )
            r = baseline.observe(n, int(symptom), tools(values))
            assert candidate.observe(n, int(symptom), tools(values)) == r
            assert not r["authorized"] and 0 <= r["remaining"] <= 3
    assert candidate.checkpoint() == baseline.checkpoint()
    with pytest.raises(ValueError):
        Shadow(bank, "beta", candidate.checkpoint())


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -1, 0, 2])
def test_corruption(bank, bad):
    c = Shadow(bank, "a").checkpoint()
    c["weights"][0] = bad
    with pytest.raises(ValueError):
        Shadow(bank, "a", c)


def test_contention(bank):
    state = Shadow(bank, "a")

    def race(_):
        try:
            return state.observe(0, 0, tools([1] * 4))
        except ValueError:
            return None

    with ThreadPoolExecutor(12) as pool:
        assert sum(bool(x) for x in pool.map(race, range(100))) == 1
    assert state.seq == 1
    assert np.isclose(state.mass.sum(), 1)


def test_distinct_banks(bank):
    mixed = Bank(Path("results/full-bank.json.gz"), joint="results/joint.npy")
    s = Shadow(mixed, "s")
    result = s.observe(0, 0, tools([1, 2, 1, 3]))
    assert 0 <= result["confidence"] <= 1 and not result["authorized"]
    with pytest.raises(ValueError):
        Shadow(bank, "s", s.checkpoint())
    with pytest.raises(ValueError):
        s.observe(1, True, tools([1] * 4))
    assert s.seq == 1
