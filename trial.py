"""Paired release-attribution experiment. No LLM calls or production data."""

import json
import random
from math import log
from statistics import median

from app.cohorts import interval
from app.sequential import BOUNDARY, HORIZON, ODDS, Detector, increment, lse

SCENARIOS = [
    "healthy",
    "shared",
    "mix_only",
    "small",
    "large",
    "late",
    "localized",
    "masked",
    "clustered_null",
]
PILOT = (113, 293, 619, 859, 1231)
SEEDS = (202701, 202702, 202703, 202704, 202705)


def stream(name, rng):
    for t in range(1, HORIZON + 1):
        cells = {}
        for g in ("east", "west"):
            n, m = 25, 475
            p = 0.005
            if name == "shared":
                p = 0.06 if t >= 4 else 0.005
            if name in ("mix_only", "masked"):
                n, m = (45, 95) if g == "east" else (5, 855)
                if name == "masked":
                    n, m = 50 - n, 950 - m
                p = 0.06 if g == "east" else 0.001
            shift = {
                "small": 0.03,
                "large": 0.145,
                "late": 0.12 if t >= 8 else 0,
                "localized": 0.06 if g == "west" else 0,
                "masked": 0.03,
            }.get(name, 0)
            block = 5 if name == "clustered_null" else 1
            cells[g] = (
                n,
                m,
                block * rng.binomialvariate(n // block, p + shift),
                block * rng.binomialvariate(m // block, p),
            )
        yield cells


def measure(name, rng):
    detector = Detector(["east", "west"])
    pooled = Detector(["all"])
    n = m = e = f = 0
    old = None
    fixed = None
    shared = [0.0] * len(ODDS)
    aggregate = None
    for t, cells in enumerate(stream(name, rng), 1):
        batch = tuple(map(sum, zip(*cells.values(), strict=True)))
        detector.step(cells)
        # Matched conditional test, but one common odds shift from the first batch.
        for cell in cells.values():
            shared = [a + b for a, b in zip(shared, increment(*cell), strict=True)]
        if fixed is None and lse(shared) - log(len(shared)) >= BOUNDARY:
            fixed = t
        pooled.step({"all": batch})
        n += batch[0]
        m += batch[1]
        e += batch[2]
        f += batch[3]
        if not aggregate and 50 * (e + f) >= n + m:
            aggregate = t
        if (
            not old
            and min(n, m) >= 100
            and 50 * (e * m - f * n) >= n * m
            and interval(e, n)[0] > interval(f, m)[1]
        ):
            old = t
    return {
        "aggregate": aggregate,
        "wilson": old,
        "pooled": pooled.first,
        "fixed": fixed,
        "stratified": detector.first,
    }


def experiment(repeats=400, seeds=SEEDS):
    result = {}
    for name in SCENARIOS:
        rows = []
        for seed in seeds:
            rng = random.Random(f"{seed}/{name}")
            rows.extend(measure(name, rng) for _ in range(repeats))
        start = 8 if name == "late" else 1
        stats = {}
        for key in rows[0]:
            hits = [r[key] for r in rows if r[key] and r[key] >= start]
            stats[key] = {
                "signals": len(hits),
                "before_onset": sum(0 < (r[key] or 0) < start for r in rows),
                "median_signal_batch": median(hits) if hits else None,
                "through_batch_2": sum(t <= 2 for t in hits),
            }
        result[name] = stats
    return {
        "seeds": seeds,
        "per_scenario": len(seeds) * repeats,
        "batches": HORIZON,
        "results": result,
    }


if __name__ == "__main__":
    print(json.dumps(experiment(), indent=2))
