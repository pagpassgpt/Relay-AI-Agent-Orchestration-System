"""Embed measured results and full sample trajectories in a network-free lab."""

import json
import random
from math import log
from pathlib import Path

from app.sequential import Batch, Cell, Detector, analyze
from trial import SCENARIOS, stream


def example(name):
    rng = random.Random(f"demo/{name}")
    batches = []
    pooled = Detector(["all"])
    curve = []
    for t, groups in enumerate(stream(name, rng), 1):
        rows = {
            k: Cell(canary=n, stable=m, canary_failed=e, stable_failed=f)
            for k, (n, m, e, f) in groups.items()
        }
        batches.append(
            Batch(
                independent_units=True,
                number=t,
                service="checkout",
                groups=rows,
                p95_ms=320,
            )
        )
        all_counts = tuple(map(sum, zip(*groups.values(), strict=True)))
        score, _ = pooled.step({"all": all_counts})

        curve.append(round(score / log(10), 6))
    result = analyze(batches)
    return {
        "batches": [b.model_dump() for b in batches],
        "pooled": curve,
        "trace": result["trace"],
    }


def build():
    data = json.loads(Path("docs/heldout.json").read_text())
    data["cluster"] = json.loads(Path("docs/cluster.json").read_text())
    data["demo"] = {
        name: example(name) for name in SCENARIOS if name != "clustered_null"
    }
    template = Path("examples/watch.template.html").read_text()
    return template.replace(
        "/*RESULTS*/", json.dumps(data).replace("<", r"\u003c")
    ), data


if __name__ == "__main__":
    page, data = build()
    Path("app/watch.html").write_text(page)
    for key in ("masked", "mix_only", "late"):
        Path(f"examples/{key}.jsonl").write_text(
            "".join(json.dumps(b) + "\n" for b in data["demo"][key]["batches"])
        )
