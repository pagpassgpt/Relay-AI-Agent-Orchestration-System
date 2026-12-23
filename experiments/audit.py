"""Falsification controls and stricter out-of-distribution splits."""

import json
import sys
from pathlib import Path

import numpy as np
from rca import ExtraTreesClassifier, cases, features, pq, rank, summarize


def build(root):
    reference = json.loads(Path("results/rca.json").read_text())["cases"]
    expected = {r["case"]: r for r in reference}
    data = []
    for case in cases(root):
        t = pq.read_table(root / (case["case"] + ".parquet"), use_threads=False)
        time = case["inject_time"]
        names, x, _, _ = features(t, time)
        y = np.array(names) == case["root_cause_service"]
        assert y.sum() == 1
        # Repeat a normal segment to preserve schema without post-event observations.
        before = t.filter(
            (t["time"].to_numpy() >= time - 300) & (t["time"].to_numpy() < time)
        )
        import pyarrow as pa

        tiles = pa.concat_tables([before, before])
        tiles = tiles.set_column(
            0, "time", pa.array(np.arange(len(tiles)) - len(before))
        )
        pre = features(tiles, 0)[1]
        variants = {"original": x, "repeat_normal": pre}
        for shift in [-60, 60]:
            variants[str(shift)] = features(t, time + shift)[1]
        # Pure pre-event comparison, independent windows, rescaled to fill 480 positions.
        good = t.filter(
            (t["time"].to_numpy() >= time - 360) & (t["time"].to_numpy() < time)
        )
        idx = np.floor(np.arange(480) * len(good) / 480).astype(int)
        normal = good.take(idx).set_column(0, "time", pa.array(np.arange(480) - 300))
        variants["pre_only"] = features(normal, 0)[1]
        data.append((case, names, variants, y))
    rows = {r["case"]: {} for r in reference}

    def test(system, fault=None):
        train = [
            d
            for d in data
            if d[0]["system"] != system and (fault is None or d[0]["fault"] != fault)
        ]
        valid = [
            d
            for d in data
            if d[0]["system"] == system and (fault is None or d[0]["fault"] == fault)
        ]
        if not valid:
            return
        x = np.concatenate([d[2]["original"] for d in train])
        y = np.concatenate([d[3] for d in train])
        w = np.concatenate([np.full(len(d[1]), 1 / len(d[1])) for d in train])
        model = ExtraTreesClassifier(
            n_estimators=160,
            min_samples_leaf=3,
            class_weight="balanced",
            random_state=81,
            n_jobs=2,
        )
        model.fit(x, y, sample_weight=w)
        for mode in ["unseen_fault"] if fault else list(data[0][2]):
            feat = "original" if fault else mode
            scores = model.predict_proba(np.concatenate([d[2][feat] for d in valid]))[
                :, 1
            ]
            offset = 0
            for d, names, _, _ in valid:
                case = d["case"]
                score = scores[offset : offset + len(names)]
                offset += len(names)
                result = rank(score, names, d["root_cause_service"])
                if mode == "original":
                    assert result == expected[case]["trees"]
                rows[case][mode] = result

    for system in ["ob", "ss", "tt"]:
        test(system)
        for fault in sorted({d[0]["fault"] for d in data}):
            test(system, fault)
        print(system, flush=True)
    summary = {
        m: summarize([r[m] for r in rows.values()]) for m in next(iter(rows.values()))
    }
    print(summary)
    Path("results/controls.json").write_text(
        json.dumps({"summary": summary, "cases": rows}, indent=2)
    )


if __name__ == "__main__":
    build(Path(sys.argv[1]))
