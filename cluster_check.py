"""Reproduce the clustered null, comparing request and independent-unit counts."""

import json
import random

from app.sequential import Detector
from trial import SEEDS, stream


def paired(repeats=400):
    raw = corrected = 0
    for seed in SEEDS:
        rng = random.Random(f"{seed}/clustered_null")
        for _ in range(repeats):
            requests = Detector(["east", "west"])
            units = Detector(["east", "west"])
            for groups in stream("clustered_null", rng):
                requests.step(groups)
                # Generator produced five identical requests per independent unit.
                units.step(
                    {
                        key: tuple(v // 5 for v in counts)
                        for key, counts in groups.items()
                    }
                )
            raw += requests.first is not None
            corrected += units.first is not None
    return {
        "rollouts": len(SEEDS) * repeats,
        "request_flags": raw,
        "unit_flags": corrected,
    }


if __name__ == "__main__":
    print(json.dumps(paired(), indent=2))
