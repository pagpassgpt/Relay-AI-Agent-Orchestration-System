"""Offline demo of separate deterministic and experimental decisions."""

import json
from pathlib import Path

from app.graph import build
from app.router import Specialist, investigate


def main():
    item = {
        "service": "checkout",
        "question": "Is this deploy contributing to failures?",
        "requests": 10000,
        "errors": 150,
        "p95_ms": 384,
        "deploy_minutes_ago": 18,
        "onset_minutes_ago": 9,
        "canary_requests": 500,
        "canary_errors": 100,
    }
    graph = build(None, lambda _: [], budget=4)
    result = graph.invoke({"incident": item})["report"]
    model = json.loads(Path("results/mixed.json").read_text())
    tools = [
        Specialist(name, c, lambda value=v: value)
        for name, c, v in zip(model["roles"], model["costs"], [1, 2, 1, 3], strict=True)
    ]
    print(
        json.dumps(
            {"incident": result, "separate_simulation": investigate(model, 1, tools)},
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
