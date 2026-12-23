"""Paired simulation. Labels come from generating distributions, independent of observed counts."""

import json
import random

from app.cohorts import compare
from app.domain import Incident, changes, policy, telemetry


def simulate(seed=701, repeats=250):
    rng = random.Random(seed)
    metrics = {}
    for name, p, q in [
        ("healthy", 0.005, 0.005),
        ("small_shift", 0.005, 0.035),
        ("large_shift", 0.005, 0.15),
        ("shared_outage", 0.06, 0.06),
    ]:
        for n in [50, 100, 500, 2000]:
            m = 10000 - n
            row = {"aggregate_review": 0, "cohort_review": 0, "release_trigger": 0}
            for _ in range(repeats):
                e = rng.binomialvariate(n, q)
                f = rng.binomialvariate(m, p)
                i = Incident(
                    service="checkout",
                    question="Assess rollout",
                    requests=m + n,
                    errors=e + f,
                    p95_ms=320,
                    deploy_minutes_ago=18,
                    onset_minutes_ago=9,
                    canary_requests=n,
                    canary_errors=e,
                )
                facts = [telemetry(i), changes(i)]
                release = compare(i)
                row["aggregate_review"] += bool(policy(facts)[1])
                row["cohort_review"] += bool(policy([*facts, release])[1])
                row["release_trigger"] += release["regression"]
            metrics[f"{name}/{n}"] = row
    return {
        "seed": seed,
        "trials_per_cell": repeats,
        "windows": len(metrics) * repeats,
        "results": metrics,
    }


if __name__ == "__main__":
    print(json.dumps(simulate(), indent=2))
