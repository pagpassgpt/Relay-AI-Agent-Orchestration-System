"""Paired graph parity test, empty memory and no inference."""

import json
import random
import statistics
import time

from app.graph import build
from tests.test_graph import BASE


def main():
    rng = random.Random(705)
    graphs = [build(None, lambda _: [], budget=b) for b in (None, 4)]
    elapsed = [[], []]
    delta = []
    counts = [0, 0]
    mismatches = 0
    for i in range(600):
        errors = rng.choice([0, 1, 18, 19, 20, 21, 50, 100])
        item = dict(BASE, errors=errors, p95_ms=rng.choice([100, 400, 749, 750, None]))
        if rng.random() < 0.7:
            item.update(deploy_minutes_ago=rng.randrange(60), onset_minutes_ago=5)
        if rng.random() < 0.5:
            item.update(
                canary_requests=rng.choice([50, 100, 300]),
                canary_errors=rng.randint(0, min(errors, 50)),
            )
        reports = {}
        for j in (i % 2, 1 - i % 2):
            start = time.perf_counter()
            reports[j] = graphs[j].invoke({"incident": item})["report"]
            elapsed[j].append((time.perf_counter() - start) * 1000)
            counts[j] += len(reports[j]["results"])
        mismatches += any(
            reports[0][k] != reports[1][k] for k in ("decision", "status", "reasons")
        )
        delta.append(len(reports[0]["results"]) - len(reports[1]["results"]))
    samples = sorted(
        statistics.mean(rng.choices(delta, k=len(delta))) for _ in range(2000)
    )
    print(
        json.dumps(
            {
                "seed": 705,
                "pairs": len(delta),
                "order": ["static", "adaptive"],
                "probes": counts,
                "mismatches": mismatches,
                "mean_saved": statistics.mean(delta),
                "bootstrap95": [samples[50], samples[1949]],
                "ms": [
                    {str(p): sorted(a)[len(a) * p // 100 - 1] for p in (50, 95, 99)}
                    for a in elapsed
                ],
            },
            indent=2,
        )
    )
    assert not mismatches


if __name__ == "__main__":
    main()
