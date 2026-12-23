"""Rank service prefixes in a trusted, local RCAEval-style Parquet window."""

import argparse
import json
from pathlib import Path

import numpy as np
from rca import features, pq


def export(model, path):
    parts = []
    offsets = []
    cursor = 0
    for tree in model.estimators_:
        t = tree.tree_
        offsets.append(cursor)
        prob = t.value[:, 0, 1] / t.value[:, 0, :].sum(1)
        parts.append(
            np.column_stack(
                [
                    t.children_left + cursor,
                    t.children_right + cursor,
                    t.feature,
                    t.threshold,
                    prob,
                ]
            )
        )
        cursor += t.node_count
    nodes = np.concatenate(parts)
    np.savez_compressed(
        path,
        roots=np.array(offsets),
        children=nodes[:, :2].astype(np.int32),
        feature=nodes[:, 2].astype(np.int32),
        threshold=nodes[:, 3],
        prob=nodes[:, 4],
    )


def predict(path, x):
    with np.load(path, allow_pickle=False) as data:
        roots, children, feature, threshold, prob = (
            data[k] for k in ("roots", "children", "feature", "threshold", "prob")
        )
    if not np.all(np.isfinite(x)) or x.ndim != 2:
        raise ValueError("invalid feature matrix")
    x = x.astype(np.float32)
    pos = np.tile(roots, (len(x), 1))
    for _ in range(128):
        active = feature[pos] >= 0
        i, j = np.nonzero(active)
        if len(i) == 0:
            return prob[pos].mean(axis=1)
        node = pos[i, j]
        right = x[i, feature[node]] > threshold[node]
        pos[i, j] = children[node, right.astype(int)]
    raise ValueError("invalid tree depth")


def localize(table, onset, fold):
    if fold not in ("ob", "ss", "tt"):
        raise ValueError("unknown model")
    if (
        "time" not in table.column_names
        or len(set(table.column_names)) != table.num_columns
    ):
        raise ValueError("invalid schema")
    if not any("_" in name for name in table.column_names):
        raise ValueError("missing service metrics")
    clock = table["time"].to_numpy()
    if clock.dtype.kind not in "iu" or not np.all(np.diff(clock) == 1):
        raise ValueError("expected monotone 1s timestamps")
    automatic = onset is None
    if automatic:
        from blind import onset as scan

        onset = scan(table)
    if len(clock) < 480 or onset < clock[0] + 300 or onset > clock[-1] - 179:
        raise ValueError("a complete 480 second window is required")
    names, x, z, robust = features(table, onset)
    scores = predict(Path("results") / ("holdout-" + fold + ".npz"), x)
    order = np.argsort(-scores, kind="stable")[:3]
    return {
        "review_required": True,
        "mode": "testbed",
        "held_out": fold,
        "onset_source": "retrospective scan" if automatic else "supplied",
        "window": [onset - 300, onset + 180],
        "ranking": [
            {
                "service": names[i],
                "score": float(scores[i]),
                "log_robust_deviation": float(robust[i]),
                "log_mean_shift": float(z[i]),
            }
            for i in order
        ],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("file", type=Path)
    parser.add_argument("--onset", type=int)
    parser.add_argument("--fold", choices=["ss", "ob", "tt"], required=True)
    args = parser.parse_args()
    print(
        json.dumps(localize(pq.read_table(args.file), args.onset, args.fold), indent=2)
    )
