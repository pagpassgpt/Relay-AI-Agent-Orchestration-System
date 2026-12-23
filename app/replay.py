"""Generate a fully offline replay from deterministic LangGraph runs."""

import json
from pathlib import Path

from .graph import build
from .ingest import aggregate

ROOT = Path(__file__).resolve().parents[1]


def unavailable(_):
    raise ConnectionError("Injected outage")


def records():
    with (ROOT / "examples/checkout.csv").open() as f:
        base = aggregate(
            f, "checkout", "Is the new release safe to expand?", 18, 9
        ).model_dump()
    cases = [
        ("Hidden regression", base),
        ("Healthy rollout", {**base, "errors": 50, "canary_errors": 3}),
        (
            "Sparse traffic",
            {**base, "errors": 54, "canary_requests": 20, "canary_errors": 4},
        ),
        (
            "Shared failure",
            {**base, "errors": 600, "canary_errors": 30, "onset_minutes_ago": 25},
        ),
    ]
    graphs = [build(None, lambda _: []), build(None, unavailable)]
    data = []
    for name, item in cases:
        outputs = []
        for graph in graphs:
            for cohorts in [False, True]:
                snapshot = (
                    item
                    if cohorts
                    else {k: v for k, v in item.items() if not k.startswith("canary_")}
                )
                report = graph.invoke({"incident": snapshot})["report"]
                for row in report["results"]:
                    del row["elapsed_ms"]
                outputs.append(report)
        data.append({"name": name, "input": item, "outputs": outputs})
    return data


def render():
    template = (ROOT / "examples/replay.template.html").read_text()
    return template.replace(
        "/*DATA*/", json.dumps(records(), sort_keys=True).replace("<", r"\u003c")
    )


if __name__ == "__main__":
    (ROOT / "app/replay.html").write_text(render())
