"""Cross-application service ranking. Injection time is known to every method."""

import hashlib
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from fetch import cases
from sklearn.ensemble import ExtraTreesClassifier

METRICS = [
    "cpu",
    "mem",
    "diskio",
    "socket",
    "latency-50",
    "latency-90",
    "error",
    "workload",
]
ALIASES = {"latency": "latency-90", "load": "workload"}


def features(table, onset):
    # No filename, label, absolute clock, repetition, service ID or fault type as a feature.
    time = table["time"].to_numpy() - onset
    cols = [c for c in table.column_names if "_" in c]
    pairs = [c.split("_", 1) for c in cols]
    names = sorted({name for name, _ in pairs})
    x = np.column_stack([table[c].to_numpy() for c in cols]).astype(float)
    x[~np.isfinite(x)] = np.nan
    before = x[(time >= -300) & (time < 0)]
    after = x[(time >= 0) & (time < 180)]
    if len(before) < 200 or len(after) < 120:
        raise ValueError("insufficient window")
    percentile = np.percentile if np.isfinite(before).all() else np.nanpercentile
    after_pct = np.percentile if np.isfinite(after).all() else np.nanpercentile
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        q10, med, q90 = percentile(before, [10, 50, 90], axis=0)
        avg = np.nanmean(before, axis=0)
        std = np.nanstd(before, axis=0)
        floor = np.maximum(1e-8, 0.01 * np.abs(med))
        scale = np.maximum((q90 - q10) / 2.56, floor)
        z = (after - med) / scale
        dif = (np.nanmean(after, axis=0) - avg) / np.maximum(std, 1e-8)
        robust = after_pct(abs(z), 90, axis=0)
        summary = [
            dif,
            robust,
            np.nanmedian(z, axis=0),
            np.nanmean(z[:30], axis=0),
            np.nanmean(z[-60:], axis=0),
            np.nanstd(after, axis=0) / scale,
            np.nanmean(abs(z) > 3, axis=0),
            np.nanmean(abs(z) > 10, axis=0),
            (np.nanmedian(after, axis=0) - med) / (np.abs(med) + floor),
            np.nanmean(after > np.nanmax(before, axis=0), axis=0),
            np.nanmean(after < np.nanmin(before, axis=0), axis=0),
        ]
    summary = np.nan_to_num(np.stack(summary, axis=1), nan=0, posinf=1e9, neginf=-1e9)
    summary = np.sign(summary) * np.log1p(abs(summary))
    f = np.zeros((len(names), len(METRICS), len(summary[0])))
    for row, (name, m) in enumerate(pairs):
        m = ALIASES.get(m, m)
        if m not in METRICS:
            raise ValueError(m)
        f[names.index(name), METRICS.index(m)] = summary[row]
    relative = abs(f) / np.maximum(abs(f).max(0), 1e-8)
    a = np.concatenate([f, relative], axis=2)
    return (
        names,
        np.column_stack([a.reshape(len(names), -1), abs(a).max(1)]),
        abs(f[:, :, 0]).max(1),
        f[:, :, 1].max(1),
    )


def summarize(rows):
    return {
        key: float(np.mean([r[key] for r in rows])) for key in ["top1", "top3", "mrr"]
    }


def rank(scores, names, target):
    if target not in names:
        return {"top1": 0, "top3": 0, "mrr": 0}
    score = scores[names.index(target)]
    start = int(np.sum(scores > score))
    ties = int(np.sum(scores == score))
    ranks = np.arange(start + 1, start + ties + 1)
    return {
        "top1": float(np.mean(ranks == 1)),
        "top3": float(np.mean(ranks <= 3)),
        "mrr": float(np.mean(1 / ranks)),
    }


def main(root):
    from localize import export, predict

    data = []
    manifest = {}
    for label in cases(root):
        case = label["case"]
        path = root / (case + ".parquet")
        manifest[case] = hashlib.sha256(path.read_bytes()).hexdigest()
        t = pq.read_table(path, use_threads=False)
        assert (
            t.num_rows == label["n_timesteps"]
            and t.num_columns == label["n_metrics"] + 1
        )
        names, x, z, r = features(t, label["inject_time"])
        data.append((label, names, x, z, r))
    assert len(set(manifest.values())) == len(data) == 735
    rows = []
    for system in ("ob", "ss", "tt"):
        train = [d for d in data if d[0]["system"] != system]
        x = np.concatenate([d[2] for d in train])
        y = np.concatenate(
            [np.array(d[1]) == d[0]["root_cause_service"] for d in train]
        )
        weights = np.concatenate([np.full(len(d[1]), 1 / len(d[1])) for d in train])
        model = ExtraTreesClassifier(
            n_estimators=160,
            min_samples_leaf=3,
            class_weight="balanced",
            random_state=81,
            n_jobs=2,
        )
        model.fit(x, y, sample_weight=weights)
        test = [d for d in data if d[0]["system"] == system]
        all_scores = model.predict_proba(np.concatenate([d[2] for d in test]))[:, 1]
        model_path = Path("results") / ("holdout-" + system + ".npz")
        export(model, model_path)
        xx = np.concatenate([d[2] for d in test])
        restored = np.concatenate(
            [predict(model_path, xx[i : i + 400]) for i in range(0, len(xx), 400)]
        )
        np.testing.assert_allclose(restored, all_scores, atol=1e-12, rtol=0)
        print(system, "verified", len(restored), "candidate scores", flush=True)
        off = 0
        for label, names, _, z, r in test:
            score = all_scores[off : off + len(names)]
            off += len(names)
            target = label["root_cause_service"]
            row = {
                "case": label["case"],
                "system": system,
                "suite": label["suite"],
                "fault": label["fault"],
                "candidates": len(names),
                "present": target in names,
                "first": names[score.argmax()],
            }
            for k, s in [("mean_z", z), ("robust", r), ("trees", score)]:
                row[k] = rank(s, names, target)
            rows.append(row)
    out = {}
    for k in ["all", "ob", "ss", "tt", "RE1", "RE2", "RE3"]:
        subset = [r for r in rows if k in ("all", r["system"], r["suite"])]
        out[k] = {
            m: summarize([r[m] for r in subset]) for m in ("mean_z", "robust", "trees")
        }
        out[k]["cases"] = len(subset)
        out[k]["unavailable"] = sum(not r["present"] for r in subset)
        print(k, out[k], flush=True)
    Path("results/rca.json").write_text(
        json.dumps({"summary": out, "cases": rows, "sha256": manifest}, indent=2)
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
