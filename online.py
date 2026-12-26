"""Prequential policy selection. Only prior batches' first tool outputs inform selection."""

import gzip
import json
from pathlib import Path

import numpy as np

from learn import BITS, COST, simulate


def compile_tables(models):
    first = np.array(
        [[m["states"][s * 256]["actions"][3] for s in range(4)] for m in models]
    )
    return (
        first,
        np.array([[v["actions"] for v in m["states"]] for m in models]),
        np.array([[v["posterior"] for v in m["states"]] for m in models]),
    )


def execute(tables, idx, s, x):
    first, act, post = tables
    i = np.arange(len(s))
    j = first[idx, s]
    active = j >= 0
    v = np.zeros_like(j)
    v[active] = x[i[active], j[active]]
    keys = 256 * s + BITS[j] * v
    b = 3 - COST[j] * active
    second = act[idx, keys, b]
    q = second >= 0
    a = second[q]
    assert (a != j[q]).all() and (COST[a] <= b[q]).all()
    keys[q] += BITS[a] * x[i[q], a]
    b[q] -= COST[a]
    assert (act[idx, keys, b] == -1).all()
    return post[idx, keys].argmax(1), 3 - b, j, v


def run():
    b = json.loads(gzip.decompress(Path("results/full-bank.json.gz").read_bytes()))
    old = json.loads(Path("results/mixed.json").read_text())
    logp = np.log(b["likelihood"])
    symptom_logp = np.log(np.asarray(b["likelihood"])[:, :, 0, :].sum(2))
    tables = compile_tables(b["experts"] + [b["pooled"], old])
    rows = []
    for k, e in enumerate(b["edges"]):
        for seed in range(3):
            base = 342000 + 10 * k + seed
            y, s, x = simulate(2000, base, 1, edges=e)
            r = {"edges": e, "seed": base}
            for name, idx in [("old", -1), ("pooled", -2), ("oracle", k + 1)]:
                p, c, _, _ = execute(tables, idx, s, x)
                r[name] = {"acc": (p == y).mean(), "cost": c.mean()}
            scores = np.zeros(len(logp))
            correct = []
            cost = []
            for start in range(0, len(s), 50):
                z = slice(start, start + 50)
                idx = int(scores.argmax()) if start else -2
                p, c, j, v = execute(tables, idx, s[z], x[z])
                active = j >= 0
                scores += logp[:, s[z][active], j[active], v[active] - 1].sum(
                    1
                ) + symptom_logp[:, s[z][~active]].sum(1)
                correct.append((p == y[z]).mean())
                cost.append(c.mean())
            r["online"] = {
                "acc": np.mean(correct),
                "cost": np.mean(cost),
                "last500": np.mean(correct[-10:]),
            }
            rows.append(r)
    Path("results/online.json").write_text(json.dumps(rows, indent=2))
    for m in ("old", "pooled", "online", "oracle"):
        print(m, *(np.mean([r[m][k] for r in rows]) for k in ("acc", "cost")))


if __name__ == "__main__":
    run()
