"""Offline demo of rules, recorded multi-agent traces and the research router."""

import json
from pathlib import Path

from app.graph import build
from app.replay_models import ReplayModels
from app.router import Specialist, investigate

ITEM = {
    "service": "checkout",
    "question": "Is this deploy contributing to failures?",
    "requests": 10000,
    "errors": 150,
    "p95_ms": 384,
    "deploy_minutes_ago": 18,
    "onset_minutes_ago": 9,
    "canary_requests": 500,
    "canary_errors": 100,
    "metrics": {
        "checkout": {"error_ppm": 200000, "latency_ms": 384, "cpu_ppm": 810000},
        "payments": {"error_ppm": 4000, "latency_ms": 180, "cpu_ppm": 220000},
        "catalog": {"error_ppm": 3000, "latency_ms": 140, "cpu_ppm": 180000},
    },
}


def main():
    rules = build(None, lambda _: [], budget=4).invoke({"incident": ITEM})["report"]
    replay = ReplayModels()
    traced = build(replay, lambda _: []).invoke({"incident": ITEM})["report"]
    model = json.loads(Path("results/mixed.json").read_text())
    tools = [
        Specialist(name, c, lambda value=v: value)
        for name, c, v in zip(model["roles"], model["costs"], [1, 2, 1, 3], strict=True)
    ]
    print(
        json.dumps(
            {
                "rules": rules,
                "replay": traced,
                "replay_calls": len(replay.calls),
                "separate_simulation": investigate(model, 1, tools),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
