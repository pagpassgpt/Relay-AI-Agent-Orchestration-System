"""Follow-up after observing the original shift failure. Fresh evaluation streams."""

import json
from itertools import combinations
from pathlib import Path

import numpy as np

from learn import BITS, COST, metrics, replay, simulate, train


def main():
    nominal = train(simulate(100000, 812))
    mixed = train(
        tuple(
            np.concatenate(a)
            for a in zip(
                simulate(50000, 1021), simulate(50000, 1022, True), strict=True
            )
        )
    )
    Path("results/mixed.json").write_text(json.dumps(mixed, separators=(",", ":")))
    out = {}
    for domain, offset in [("iid", 0), ("known_shift", 1), ("reverse", 2)]:
        for seed in [2310, 2311, 2312]:
            data = simulate(20000, seed + 100 * offset, offset)
            y, s, x = data
            rows = {}
            hits = {}
            for name, model in [("nominal", nominal), ("mixed", mixed)]:
                rows[name], hits[name] = metrics(
                    y, replay(model, data, "learned", seed)
                )
            # Exhaust all affordable fixed subsets using the same mixed posterior.
            post = np.array([r["posterior"] for r in mixed["states"]])
            upper = np.zeros(len(y), bool)
            for size in range(3):
                for ids in combinations(range(4), size):
                    a = list(ids)
                    cost = COST[a].sum()
                    if cost > 3:
                        continue
                    p = post[256 * s + x[:, a] @ BITS[a]]
                    key = "fixed_" + "".join(map(str, a))
                    rows[key], hits[key] = metrics(
                        y,
                        (
                            p,
                            np.full(len(y), size),
                            np.full(len(y), cost),
                            (x[:, a] == 3).any(1),
                        ),
                    )
                    upper |= hits[key]
            for name, r in rows.items():
                diff = hits["mixed"].astype(float) - hits[name]
                margin = 1.96 * diff.std(ddof=1) / len(diff) ** 0.5
                r["paired_mixed_gain95"] = [diff.mean() - margin, diff.mean() + margin]
            out[f"{domain}-{seed}"] = {
                "hindsight_any_correct": upper.mean(),
                "policies": rows,
            }
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
