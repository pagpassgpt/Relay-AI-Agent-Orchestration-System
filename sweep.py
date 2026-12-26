"""All 81 directed no-self-loop mappings, three independent histories per mapping."""

import gzip
import json
from pathlib import Path

import numpy as np

from learn import COST, replay, simulate
from transfer import bank, identify, prefix


def run():
    b = bank(True)
    old = json.loads(Path("results/mixed.json").read_text())
    b["likelihood"] = np.array(b["likelihood"]).tolist()
    Path("results/full-bank.json.gz").write_bytes(
        gzip.compress(json.dumps(b, separators=(",", ":")).encode(), mtime=0)
    )
    rows = []
    for k, e in enumerate(b["edges"]):
        for seed in range(3):
            base = 210000 + k * 10 + seed
            s, j, v = prefix(simulate(500, base, 1, edges=e), base + 1000)
            data = simulate(2000, base + 2000, 1, edges=e)
            r = {
                "edges": e,
                "seed": base,
                "class": "source"
                if len({(a - i) % 4 for i, a in enumerate(e)}) == 1
                else "permutation"
                if len(set(e)) == 4
                else "fanin",
            }
            models = {"old": old, "pooled": b["pooled"], "oracle": b["experts"][k + 1]}
            for n in (50, 500):
                idx = identify(b["likelihood"], s[:n], j[:n], v[:n])
                models[str(n)] = b["experts"][idx]
                r[f"history_{n}"] = int(COST[j[:n]].sum())
                r[f"correct_map_{n}"] = idx == k + 1
            cache = {}
            for m, model in models.items():
                if id(model) not in cache:
                    p, _, cost, _ = replay(model, data, "learned", 0)
                    cache[id(model)] = {
                        "acc": (p.argmax(1) == data[0]).mean(),
                        "cost": cost.mean(),
                        "brier": ((p - np.eye(4)[data[0]]) ** 2).sum(1).mean(),
                    }
                r[m] = cache[id(model)]
            rows.append(r)
    for group in ("source", "permutation", "fanin", "all"):
        subset = [r for r in rows if group == "all" or r["class"] == group]
        print(
            group,
            len(subset),
            {
                m: round(float(np.mean([r[m]["acc"] for r in subset])), 4)
                for m in models
            },
        )
    Path("results/sweep.json").write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    run()
