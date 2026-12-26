"""Model averaging with joint likelihood for only those probes already acquired."""

import gzip
import json
from pathlib import Path

import numpy as np

from learn import BITS, COST
from online import compile_tables
from switching import generate, score
from transfer import bank


def fit():
    groups = bank(True, groups_only=True)
    evidence = np.empty((1024, len(groups)))
    for expert, (y, s, x) in enumerate(groups):
        for mask in range(16):
            chosen = (mask & (1 << np.arange(4))) != 0
            keys = s * 256 + x @ (BITS * chosen)
            possible = (((np.arange(1024)[:, None] // BITS) % 4 > 0) == chosen).all(1)
            counts = np.bincount(keys, minlength=1024)
            evidence[possible, expert] = (counts[possible] + 4) / (
                len(y) + 4 * possible.sum()
            )
    return evidence


def evaluate(data, tables, evidence, observer=None):
    y, s, x, truth = data
    n, length = y.shape
    first, act, post = tables
    i = np.arange(n)
    history = np.full((n, evidence.shape[1]), 1 / evidence.shape[1])
    hits = np.empty_like(s, bool)
    costs = np.empty_like(s)
    posterior = post[:-1].transpose(1, 0, 2).copy()
    for t in range(length):
        prior = (1 - 1 / 300) * history + (1 / 300) / history.shape[1]
        key = 256 * s[:, t]
        idx = (prior * evidence[key]).argmax(1)
        j = first[idx, s[:, t]]
        active = j >= 0
        key[active] += BITS[j[active]] * x[i[active], t, j[active]]
        budget = 3 - COST[j] * active
        a = act[idx, key, budget]
        q = a >= 0
        assert (j[q] != a[q]).all() and (COST[a[q]] <= budget[q]).all()
        key[q] += BITS[a[q]] * x[i[q], t, a[q]]
        costs[:, t] = 3 - budget + COST[a] * q
        history = prior * evidence[key]
        history /= history.sum(1, keepdims=True)
        p = np.einsum("ij,ijk->ik", history, posterior[key])
        if observer is not None:
            observer(t, idx, p.argmax(1), costs[:, t])
        hits[:, t] = p.argmax(1) == y[:, t]
    jump = np.zeros_like(hits)
    jump[:, 1:] = truth[:, 1:] != truth[:, :-1]
    age = np.arange(length) - np.maximum.accumulate(
        np.where(jump, np.arange(length), -length), axis=1
    )
    return {
        "accuracy": hits.mean(),
        "cost": costs.mean(),
        "early": hits[age < 50].mean() if jump.any() else None,
        "stream_accuracy": hits.mean(1).tolist(),
    }


def main():
    b = json.loads(gzip.decompress(Path("results/full-bank.json.gz").read_bytes()))
    tables = compile_tables(b["experts"] + [b["pooled"]])
    likelihood = np.array(b["likelihood"])
    evidence = fit()
    np.save("results/joint.npy", evidence, allow_pickle=False)
    out = {}
    for kind in ["stable", "abrupt", "recurring", "contaminated", "fast"]:
        data = generate(b["edges"], kind, seed=438219)
        rows = {
            mode: score(data, tables, likelihood, mode)
            for mode in ["cumulative", "switch", "pooled", "oracle"]
        }
        rows["joint"] = evaluate(data, tables, evidence)
        for _m, r in rows.items():
            delta = np.asarray(rows["joint"]["stream_accuracy"]) - r["stream_accuracy"]
            r["joint_gain95"] = np.quantile(
                np.random.default_rng(36).choice(delta, (5000, len(delta))).mean(1),
                [0.025, 0.975],
            ).tolist()
        out[kind] = rows
        print(
            kind,
            {k: float(round(r["accuracy"], 4)) for k, r in rows.items()},
            flush=True,
        )
    Path("results/averaging.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
