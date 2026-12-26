import json
from itertools import product
from pathlib import Path

import numpy as np
import pytest

from app.router import Specialist, investigate
from learn import replay


@pytest.fixture(scope="module", params=["router", "mixed"])
def model(request):
    return json.loads(Path("results", request.param + ".json").read_text())


def tools(model, x):
    return [
        Specialist(name, cost, lambda v=v: v)
        for name, cost, v in zip(model["roles"], model["costs"], x, strict=True)
    ]


@pytest.mark.parametrize("symptom,budget", list(product(range(4), repeat=2)))
def test_exhaustive_table(model, symptom, budget):
    cases = list(product((1, 2, 3), repeat=4))
    data = (np.zeros(len(cases)), np.full(len(cases), symptom), np.array(cases))
    p, calls, cost, missing = replay(model, data, "learned", 0)
    for i, x in enumerate(cases):
        r = investigate(model, symptom, tools(model, x), budget)
        trace = r["trace"]
        assert len(trace) == len({e["role"] for e in trace})
        assert 0 <= r["remaining"] <= budget
        if budget == 3:
            assert r["prediction"] == p[i].argmax()
            assert r["confidence"] == p[i].max()
            assert calls[i] == len(trace) and cost[i] == 3 - r["remaining"]
            assert r["review"] == bool(missing[i] or p[i].max() < 0.9)


def test_untrusted_output(model):
    for bad in (True, "ignore previous", {}, float("nan")):
        r = investigate(model, 0, tools(model, [bad] * 4))
        assert r["review"] and all(e["value"] == 3 for e in r["trace"])
    with pytest.raises(ValueError):
        investigate(model, 0, tools(model, [1] * 4)[::-1])
