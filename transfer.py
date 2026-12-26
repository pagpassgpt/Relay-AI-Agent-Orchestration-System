"""Compose local causal mechanisms and select a policy from unlabeled probe histories."""

import itertools
import json
from pathlib import Path

import numpy as np

from learn import COST, metrics, replay, simulate, train


def bank(expand=False, *, groups_only=False):
    # Equal total full-information training budget to the prior mixed model.
    src = [simulate(25000, 7100 + i, i) for i in range(3)]
    src.append(simulate(25000, 7103, 1, edges=[1, 2, 3, 0]))
    edges = [
        e
        for e in itertools.permutations(range(4))
        if all(i != j for i, j in enumerate(e))
    ]
    if expand:
        edges = list(
            itertools.product(*[[j for j in range(4) if j != i] for i in range(4)])
        )
    groups = [src[0]]
    for e in edges:
        blocks = []
        for i, j in enumerate(e):
            data = src[{1: 3, 2: 1, 3: 2}[(j - i) % 4]]
            blocks.append(tuple(v[data[0] == i] for v in data))
        groups.append(tuple(np.concatenate(v) for v in zip(*blocks, strict=True)))
    if groups_only:
        return groups
    experts = [train(g) for g in groups]
    likelihood = []
    for _, s, x in groups:
        h = np.ones((4, 4, 3))
        for j in range(4):
            np.add.at(h[:, j, :], (s, x[:, j] - 1), 1)
        likelihood.append(
            h / (h.sum((0, 2), keepdims=True) if expand else h.sum(2, keepdims=True))
        )
    pooled = train(tuple(np.concatenate(v) for v in zip(*src, strict=True)))
    return {
        "experts": experts,
        "likelihood": likelihood,
        "pooled": pooled,
        "edges": edges,
    }


def identify(likelihood, s, actions, observed):
    logp = np.log(np.asarray(likelihood)[:, s, actions, observed - 1]).sum(1)
    return int(logp.argmax())


def prefix(data, seed):
    _, s, x = data
    j = np.random.default_rng(seed).integers(4, size=len(s))
    return s, j, x[np.arange(len(s)), j]


def run():
    b = bank()
    mixed = json.loads(Path("results/mixed.json").read_text())
    cases = {"standard": (0, None), "known": (1, None), "reverse_retrained": (2, None)}
    for e in b["edges"]:
        if len({(j - i) % 4 for i, j in enumerate(e)}) > 1:
            cases["composition_" + "".join(map(str, e))] = (1, e)
    for e in [(1, 0, 0, 0), (2, 2, 1, 1), (3, 0, 3, 2)]:
        cases["fanin_" + "".join(map(str, e))] = (1, e)
    out = {}
    for k, (name, (shift, edges)) in enumerate(cases.items()):
        out[name] = []
        for seed in range(10):
            base = 90000 + 100 * k + seed
            history = simulate(500, base, shift, edges=edges)
            s, j, v = prefix(history, base + 3000)
            expert = identify(b["likelihood"], s, j, v)
            data = simulate(3000, base + 6000, shift, edges=edges)
            row = {"seed": base, "expert": expert, "history_cost": int(COST[j].sum())}
            for label, model in [
                ("old", mixed),
                ("pooled", b["pooled"]),
                ("selected", b["experts"][expert]),
            ]:
                m, _ = metrics(data[0], replay(model, data, "learned", base))
                row[label] = {
                    key: m[key] for key in ("accuracy", "cost", "ece", "brier")
                }
            out[name].append(row)
    b["likelihood"] = np.array(b["likelihood"]).tolist()
    Path("results/bank.json").write_text(json.dumps(b, separators=(",", ":")))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    run()
