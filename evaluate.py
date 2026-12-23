"""Exhaustive synthetic boundary grid with a separate table of expected labels."""

import json
from collections import Counter
from itertools import product
from statistics import median, quantiles
from time import perf_counter

from app.graph import build


def evaluate():
    graph = build(None, lambda item: [])
    durations = []
    counts = Counter()
    failures = []
    for (n, errors, breach, thin), (latency, slow), (deploy, linked) in product(
        [
            (0, 0, False, True),
            (99, 0, False, True),
            (100, 1, False, False),
            (100, 2, True, False),
            (100, 3, True, False),
            (10000, 199, False, False),
            (10000, 200, True, False),
            (10000, 201, True, False),
        ],
        [(None, False), (0, False), (749, False), (750, True), (751, True)],
        [
            (None, False),
            (4, False),
            (5, True),
            (6, True),
            (34, True),
            (35, True),
            (36, False),
            (100, False),
        ],
    ):
        case = {
            "service": "search",
            "requests": n,
            "errors": errors,
            "p95_ms": latency,
            "deploy_minutes_ago": deploy,
            "onset_minutes_ago": 5,
            "question": "Check search health",
        }
        risk = linked and (breach or slow)
        gap = thin or latency is None
        expected = (
            "review" if gap or risk else "completed",
            "rollback_review"
            if risk
            else "investigate"
            if gap or breach or slow
            else "monitor",
        )
        start = perf_counter()
        r = graph.invoke({"incident": case})["report"]
        durations.append((perf_counter() - start) * 1000)
        counts[r["status"]] += 1
        if (r["status"], r["decision"]) != expected:
            failures.append(case)
    print(
        json.dumps(
            {
                "mode": "rules, empty history stub, in-process graph only",
                "cases": len(durations),
                "mismatches": len(failures),
                "counts": counts,
                "p50_ms": round(median(durations), 3),
                "p95_ms": round(quantiles(durations, n=100)[94], 3),
            },
            indent=2,
        )
    )
    if failures:
        raise AssertionError(failures[:3])


if __name__ == "__main__":
    evaluate()
