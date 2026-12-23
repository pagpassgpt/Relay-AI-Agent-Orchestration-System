"""Full-information simulator and finite-horizon expected value of information."""

import json
from pathlib import Path

import numpy as np

ROLES = ["database", "network", "cpu", "deploy"]
COST = np.array([2, 1, 1, 2])
BITS = 4 ** np.arange(4)


def simulate(n, seed, shift=False, *, edges=None):
    rng = np.random.default_rng(seed)
    cause = rng.choice(
        4, n, p=[0.15, 0.4, 0.3, 0.15] if shift else [0.38, 0.23, 0.21, 0.18]
    )
    # A shared incident drives downstream symptoms, noise and correlated probe failures.
    downstream = (cause + (3 if shift == 2 else 2 if shift else 1)) % 4
    if edges is not None:
        downstream = np.asarray(edges)[cause]
    symptom = np.where(rng.random(n) < (0.38 if shift else 0.57), cause, downstream)
    symptom = np.where(rng.random(n) < 0.18, rng.integers(4, size=n), symptom)
    cascade = rng.random(n) < (0.48 if shift else 0.21)
    outage = rng.random(n) < (0.12 if shift else 0.025)
    positive = np.where(cause[:, None] == np.arange(4), [0.95, 0.83, 0.81, 0.94], 0.05)
    positive = np.where(
        cascade[:, None] & (downstream[:, None] == np.arange(4)), 0.76, positive
    )
    response = 1 + (rng.random((n, 4)) < positive).astype(int)
    response[outage[:, None] | (rng.random((n, 4)) < 0.06)] = 3
    return cause, symptom, response


def train(data):
    y, s, x = data
    counts = np.zeros((1024, 4))
    for mask in range(16):
        keys = s * 256 + x @ (BITS * ((mask & (1 << np.arange(4))) > 0))
        np.add.at(counts, (keys, y), 1)
    support = counts.sum(1)
    post = (counts + 1) / (support[:, None] + 4)
    value = np.repeat(post.max(1)[:, None], 4, axis=1)
    actions = np.full((1024, 4), -1)
    # Bellman backup over budget. Subtract two accuracy points per cost unit.
    for b in range(1, 4):
        for j, c in enumerate(COST):
            if c > b:
                continue
            idx = np.where((np.arange(1024) // BITS[j] % 4 == 0) & (support >= 50))[0]
            child = idx[:, None] + BITS[j] * np.arange(1, 4)
            q = (value[child, b - c] * support[child]).sum(1) / support[idx] - 0.02 * c
            better = q > value[idx, b]
            actions[idx[better], b] = j
            value[idx[better], b] = q[better]
    return {
        "roles": ROLES,
        "costs": COST.tolist(),
        "states": [
            {
                "posterior": p.tolist(),
                "actions": a.tolist(),
                "gain": (v - p.max()).tolist(),
            }
            for p, a, v in zip(post, actions, value, strict=True)
        ],
    }


def replay(model, data, mode, seed):
    y, s, x = data
    rng = np.random.default_rng(seed)
    n = len(y)
    keys = s * 256
    b = np.full(n, 3)
    calls = np.zeros(n, int)
    missing = np.zeros(n, bool)
    states = model["states"]
    table = np.array([r["actions"] for r in states])
    post = np.array([r["posterior"] for r in states])
    priority = rng.random((n, 4))
    for step in range(3):
        allowed = (keys[:, None] // BITS % 4 == 0) & (COST <= b[:, None])
        if mode == "learned":
            j = table[keys, b]
        elif mode == "symptom":
            break
        elif mode == "single":
            j = s if not step else np.full(n, -1)
        elif mode == "fixed":
            j = np.full(n, [0, 1, -1][step])
        elif mode == "cheap":
            j = np.full(n, [1, 2, -1][step])
        elif mode == "random":
            j = np.where(allowed.any(1), np.where(allowed, priority, -1).argmax(1), -1)
        else:
            raise ValueError(mode)
        i = np.where(j >= 0)[0]
        if not len(i):
            break
        a = j[i]
        assert allowed[i, a].all()
        b[i] -= COST[a]
        calls[i] += 1
        missing[i] |= x[i, a] == 3
        keys[i] += BITS[a] * x[i, a]
    return post[keys], calls, 3 - b, missing


def metrics(y, result):
    p, calls, cost, missing = result
    correct = p.argmax(1) == y
    conf = p.max(1)
    ece = sum(
        abs((conf[m] - correct[m]).sum())
        for i in range(10)
        if (m := (conf * 10).astype(int) == i).any()
    ) / len(y)
    curve = {}
    for t in [0.5, 0.7, 0.8, 0.9, 0.95]:
        kept = (conf >= t) & ~missing
        curve[str(t)] = {
            "coverage": kept.mean(),
            "risk": 1 - correct[kept].mean() if kept.any() else None,
            "errors": int((kept & ~correct).sum()),
        }
    return {
        "accuracy": correct.mean(),
        "calls": calls.mean(),
        "cost": cost.mean(),
        "brier": ((p - np.eye(4)[y]) ** 2).sum(1).mean(),
        "ece": ece,
        "selective": curve,
    }, correct


def main():
    model = train(simulate(100000, 812))
    Path("results/router.json").write_text(json.dumps(model, separators=(",", ":")))
    out = {}
    for shifted in [False, True]:
        for seed in [903, 904, 905]:
            data = simulate(20000, seed, shifted)
            rows = {}
            hits = {}
            for mode in ["symptom", "single", "fixed", "cheap", "random", "learned"]:
                rows[mode], hits[mode] = metrics(
                    data[0], replay(model, data, mode, seed + 123)
                )
            for mode, r in rows.items():
                diff = hits["learned"].astype(float) - hits[mode]
                margin = 1.96 * diff.std(ddof=1) / len(diff) ** 0.5
                r["paired_accuracy_gain_95_normal"] = [
                    diff.mean() - margin,
                    diff.mean() + margin,
                ]
            out[f"{'shift' if shifted else 'iid'}-{seed}"] = rows
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
