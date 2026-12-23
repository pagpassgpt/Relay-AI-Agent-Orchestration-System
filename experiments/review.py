"""Retrospective review-load analysis. Agreement is not independent verification."""

import json
import sys
from pathlib import Path

import numpy as np
from localize import predict
from rca import cases, features, pq


def run(root):
    by_system = {}
    for case in cases(root):
        table = pq.read_table(root / (case["case"] + ".parquet"), use_threads=False)
        names, x, z, r = features(table, case["inject_time"])
        score = predict(Path("results") / ("holdout-" + case["system"] + ".npz"), x)
        best = score.argmax()
        margin = np.sort(score)[-1] - np.sort(score)[-2]
        row = {
            "case": case["case"],
            "right": names[best] == case["root_cause_service"],
            "margin": float(margin),
            "agreement": bool(r.argmax() == best),
            "triple": bool(r.argmax() == z.argmax() == best),
        }
        by_system.setdefault(case["system"], []).append(row)
    allrows = sum(by_system.values(), [])

    def stats(rows):
        out = {}
        for key in [
            "all",
            "agreement",
            "triple",
            "margin_0.1",
            "margin_0.25",
            "margin_0.5",
        ]:
            if key == "all":
                kept = rows
            elif key.startswith("margin"):
                kept = [r for r in rows if r["margin"] >= float(key.split("_")[1])]
            else:
                kept = [r for r in rows if r[key]]
            out[key] = {
                "kept": len(kept),
                "reviews": len(rows) - len(kept),
                "retained_errors": sum(not r["right"] for r in kept),
                "total_errors": sum(not r["right"] for r in rows),
            }
        return out

    summary = {k: stats(v) for k, v in {**by_system, "all": allrows}.items()}
    print(summary["all"])
    Path("results/review.json").write_text(
        json.dumps({"summary": summary, "cases": allrows}, indent=2)
    )


if __name__ == "__main__":
    run(Path(sys.argv[1]))
