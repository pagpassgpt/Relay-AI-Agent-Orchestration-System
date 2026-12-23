"""Audit archived evidence with the standard library. No model training or network."""

import json
import sys
from collections import Counter
from hashlib import sha256
from math import isclose
from pathlib import Path

ROOT = Path(__file__).resolve().parent / "results"


def check(ok, label):
    if not ok:
        raise ValueError(label)


def audit(root=ROOT, raw=None):
    def read(key):
        return json.loads((root / f"{key}.json").read_text())

    rca = read("rca")
    rows = rca["cases"]
    blind = read("blind")
    scan = {r["case"]: r for r in blind["cases"]}
    ctl = read("controls")
    ids = {r["case"] for r in rows}
    check(
        len(ids) == len(rows) == len(blind["cases"]) == 735,
        "duplicate or missing cases",
    )
    check(ids == set(scan) == set(ctl["cases"]) == set(rca["sha256"]), "case alignment")
    check(len(set(rca["sha256"].values())) == 735, "duplicate file")
    check(
        Counter(r["system"] for r in rows) == {"ob": 245, "ss": 245, "tt": 245},
        "system balance",
    )
    if raw is not None:
        for cid in ids:
            check(Path(cid).name == cid, "invalid identifier")
            check(
                sha256((raw / (cid + ".parquet")).read_bytes()).hexdigest()
                == rca["sha256"][cid],
                cid,
            )
    pairs = Counter()
    faults = Counter()
    for r in rows:
        cid = r["case"]
        check(r["trees"] == ctl["cases"][cid]["original"], cid)
        check(scan[cid]["system"] == r["system"] and r["present"], cid)
        for pred in [r["trees"], scan[cid], r["robust"]]:
            check(0 <= pred["top1"] <= pred["top3"] <= 1 and 0 <= pred["mrr"] <= 1, cid)
        a, b = r["trees"]["top1"], r["robust"]["top1"]
        pairs["win" if a > b else "loss" if b > a else "tie"] += 1
        faults[r["fault"]] += int(a == 0)
    for name, summary, records in [
        ("Known time", rca["summary"]["all"]["trees"], [r["trees"] for r in rows]),
        (
            "Robust baseline",
            rca["summary"]["all"]["robust"],
            [r["robust"] for r in rows],
        ),
        ("Estimated time", blind["summary"]["all"], list(scan.values())),
        (
            "Application + fault held out",
            ctl["summary"]["unseen_fault"],
            [r["unseen_fault"] for r in ctl["cases"].values()],
        ),
    ]:
        for metric in ("top1", "top3", "mrr"):
            check(
                isclose(sum(r[metric] for r in records) / len(rows), summary[metric]),
                name + " " + metric,
            )
        print(f"{name:30} top-1 {summary['top1']:6.2%}   top-3 {summary['top3']:6.2%}")
    print("Ranker vs robust baseline, paired top-1 credit", dict(pairs))
    print("Known-time misses by fault", {k: v for k, v in faults.most_common() if v})
    if raw is not None:
        print("735 raw telemetry checksums verified")
    print("Archived consistency checks passed. This does not rerun training.")


if __name__ == "__main__":
    audit(raw=Path(sys.argv[1]) if len(sys.argv) > 1 else None)
