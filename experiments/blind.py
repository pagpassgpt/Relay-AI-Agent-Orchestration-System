"""Offline one-change search. The search sees no fault time, label or filename."""

import json
import sys
import warnings
from pathlib import Path

import numpy as np
from localize import predict
from rca import cases, features, pq, rank, summarize


def onset(table):
    # Full-incident retrospective scan. Compare consecutive windows on a 10 s grid.
    clock = table["time"].to_numpy()
    if not np.all(np.diff(clock) == 1):
        raise ValueError("expected one-second intervals")
    x = np.column_stack([table[k].to_numpy() for k in table.column_names if "_" in k])
    n = len(x) // 10
    if n < 48:
        raise ValueError("too short")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        blocks = np.nanmedian(x[: n * 10].reshape(n, 10, -1), axis=1)
        blocks = np.where(np.isfinite(blocks), blocks, np.nanmedian(blocks, axis=0))
    blocks = np.nan_to_num(blocks)

    def sums(a):
        return np.vstack((np.zeros(a.shape[1]), np.cumsum(a, axis=0)))

    p = sums(blocks)
    ps = sums(blocks**2)
    step = np.arange(30, n - 17)
    before = (p[step] - p[step - 30]) / 30
    after = (p[step + 18] - p[step]) / 18
    var0 = np.maximum((ps[step] - ps[step - 30]) / 30 - before**2, 0)
    var1 = np.maximum((ps[step + 18] - ps[step]) / 18 - after**2, 0)
    shift = abs(after - before) / (
        np.sqrt(var0 + 0.1 * var1) + 0.01 * abs(before) + 1e-8
    )
    strongest = np.sort(np.log1p(shift), axis=1)[:, -3:]
    score = strongest @ np.array([0.15, 0.25, 0.6])[-strongest.shape[1] :]
    return int(clock[step[score.argmax()] * 10])


def run(root):
    rows = []
    for case in cases(root):
        t = pq.read_table(root / (case["case"] + ".parquet"), use_threads=False)
        predicted = onset(t)
        names, x, _, _ = features(t, predicted)
        scores = predict(Path("results") / ("holdout-" + case["system"] + ".npz"), x)
        rows.append(
            {
                "case": case["case"],
                "system": case["system"],
                "delta_seconds": predicted - case["inject_time"],
                **rank(scores, names, case["root_cause_service"]),
            }
        )
    report = {}
    for k in ["all", "ob", "ss", "tt"]:
        group = [r for r in rows if k == "all" or r["system"] == k]
        errors = abs(np.array([r["delta_seconds"] for r in group]))
        report[k] = {
            **summarize(group),
            "median_absolute_seconds": float(np.median(errors)),
            "within_30s": (errors <= 30).mean(),
        }
    print(report)
    Path("results/blind.json").write_text(
        json.dumps({"summary": report, "cases": rows}, indent=2)
    )


if __name__ == "__main__":
    run(Path(sys.argv[1]))
