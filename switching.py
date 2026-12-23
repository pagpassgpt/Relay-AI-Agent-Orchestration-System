"""Replay stable, abrupt, recurring and contaminated streams without reset signals."""

import gzip
import json
from pathlib import Path

import numpy as np

from learn import BITS, COST, simulate
from online import compile_tables


def generate(edges, kind, n=64, length=2000, seed=75203):
    rng = np.random.default_rng(
        seed + ["stable", "abrupt", "recurring", "contaminated", "fast"].index(kind)
    )
    maps = rng.integers(len(edges), size=(n, 2))
    ids = np.empty((n, length), int)
    for i in range(n):
        start = 0
        part = 0
        while start < length:
            end = start + (
                length
                if kind == "stable"
                else int(
                    rng.integers(40, 90) if kind == "fast" else rng.integers(220, 481)
                )
            )
            ids[i, start:end] = (
                maps[i, part % 2] if kind == "recurring" else rng.integers(len(edges))
            )
            part += 1
            start = end
    y = np.empty_like(ids)
    s = np.empty_like(ids)
    x = np.empty((*ids.shape, 4), int)
    for k, e in enumerate(edges):
        mask = ids == k
        y[mask], s[mask], x[mask] = simulate(
            int(mask.sum()), int(rng.integers(10**9)), 1, edges=e
        )
    if kind == "contaminated":
        # Unexpected simultaneous faults, correlated dropout and noisy symptoms.
        extra = (y + rng.integers(1, 4, size=y.shape)) % 4
        a, b = np.where(rng.random(y.shape) < 0.3)
        x[a, b, extra[a, b]] = 2
        x[rng.random(y.shape) < 0.1] = 3
        noisy = rng.random(y.shape) < 0.2
        s[noisy] = rng.integers(4, size=noisy.sum())
    return y, s, x, ids + 1


def score(data, tables, lik, mode, observer=None):
    y, s, x, true = data
    n, length = s.shape
    i = np.arange(n)
    first, act, post = tables
    mass = np.ones((n, len(lik))) / len(lik)
    nominal = mass.copy()
    hist = np.zeros_like(mass)
    symptom = lik[:, :, 0].sum(2)
    hits = np.empty_like(y, bool)
    costs = np.empty_like(y)
    for t in range(length):
        obs = s[:, t]
        if mode == "pooled":
            idx = np.full(n, -1)
        elif mode == "oracle":
            idx = true[:, t]
        elif mode == "cumulative":
            if t % 50 == 0:
                idx = hist.argmax(1) if t else np.full(n, -1)
        else:
            hazard = 1 / 300
            mass = (1 - hazard) * mass + hazard * nominal
            idx = (
                (mass * symptom[:, obs].T).argmax(1)
                if mode == "switch"
                else mass.argmax(1)
            )
        j = first[idx, obs]
        active = j >= 0
        evidence = symptom[:, obs].T.copy()
        z = np.zeros(n, int)
        z[active] = x[i[active], t, j[active]]
        evidence[active] = lik[:, obs[active], j[active], z[active] - 1].T
        keys = 256 * obs + BITS[j] * z
        budget = 3 - COST[j] * active
        a = act[idx, keys, budget]
        q = a >= 0
        assert (a[q] != j[q]).all() and (budget[q] >= COST[a[q]]).all()
        keys[q] += BITS[a[q]] * x[i[q], t, a[q]]
        costs[:, t] = 3 - budget + COST[a] * q
        pred = post[idx, keys].argmax(1)
        if observer is not None:
            observer(t, idx, pred, costs[:, t])
        hits[:, t] = pred == y[:, t]
        if mode == "cumulative":
            hist += np.log(evidence)
        else:
            mass *= evidence
            mass /= mass.sum(1, keepdims=True)
    jump = np.zeros_like(hits)
    jump[:, 1:] = true[:, 1:] != true[:, :-1]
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
    lik = np.array(b["likelihood"])
    out = {}
    for kind in ["stable", "abrupt", "recurring", "contaminated", "fast"]:
        data = generate(b["edges"], kind)
        rows = {
            m: score(data, tables, lik, m)
            for m in ["pooled", "cumulative", "oracle", "prior", "switch"]
        }
        for _m, r in rows.items():
            delta = np.array(rows["switch"]["stream_accuracy"]) - r["stream_accuracy"]
            r["switch_gain95"] = np.quantile(
                np.random.default_rng(96)
                .choice(delta, size=(5000, len(delta)))
                .mean(1),
                [0.025, 0.975],
            ).tolist()
        print(kind, {k: round(r["accuracy"], 4) for k, r in rows.items()}, flush=True)
        out[kind] = rows
    Path("results/switching.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
