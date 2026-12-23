"""Offline release checks against the independent scalar callback interface."""

import gzip
import itertools
import json
from pathlib import Path

import numpy as np

from app.router import Specialist, investigate
from online import compile_tables, execute


def main():
    b = json.loads(gzip.decompress(Path("results/full-bank.json.gz").read_bytes()))
    models = b["experts"] + [
        b["pooled"],
        json.loads(Path("results/mixed.json").read_text()),
    ]
    tables = compile_tables(models)
    cases = list(itertools.product(range(4), itertools.product((1, 2, 3), repeat=4)))
    s = np.array([c for c, _ in cases])
    x = np.array([v for _, v in cases])
    for i, m in enumerate(models):
        p, c, j, v = execute(tables, i, s, x)
        for a, (sym, vals) in enumerate(cases):
            tools = [
                Specialist(role, cost, lambda out=out: out)
                for role, cost, out in zip(m["roles"], m["costs"], vals, strict=True)
            ]
            r = investigate(m, sym, tools)
            assert r["prediction"] == p[a] and 3 - r["remaining"] == c[a]
            if r["trace"]:
                assert (
                    r["trace"][0]["role"] == m["roles"][j[a]]
                    and r["trace"][0]["value"] == v[a]
                )
            else:
                assert j[a] == -1 and v[a] == 0
    print(len(cases) * len(models), "scalar comparisons passed")
    rows = json.loads(Path("results/online.json").read_text())
    for mode in ["old", "pooled", "oracle"]:
        d = (
            np.array([r["online"]["acc"] - r[mode]["acc"] for r in rows])
            .reshape(81, 3)
            .mean(1)
        )
        boot = np.random.default_rng(725).choice(d, size=(10000, 81)).mean(1)
        print(
            mode,
            d.mean(),
            np.quantile(boot, [0.025, 0.975]),
            "wins",
            sum(d > 0),
            "worst",
            min(d),
        )


if __name__ == "__main__":
    main()
