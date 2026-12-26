"""Explicitly billable dual-provider check. Never run by CI."""

import json
import os

from .graph import build
from .models import Models


def main():
    if os.getenv("MODE") != "live" or not all(
        os.getenv(k + suffix)
        for k in ("OPENAI", "ANTHROPIC")
        for suffix in ("_MODEL", "_API_KEY")
    ):
        raise SystemExit("Set MODE=live and both model names and keys first.")
    models = Models()
    g = build(models, lambda item: [])
    report = g.invoke(
        {
            "incident": {
                "service": "synthetic-checkout",
                "question": "Is a release review warranted?",
                "requests": 1000,
                "errors": 100,
                "p95_ms": 900,
                "deploy_minutes_ago": 12,
                "onset_minutes_ago": 5,
            }
        }
    )["report"]
    print(json.dumps({"models": models.names, "report": report}, indent=2))
    if (
        not report["proposal"]
        or len(report["results"]) != 3
        or not all(row["interpretation"] for row in report["results"])
        or report["status"] != "review"
        or report["decision"] != "rollback_review"
        or any("unavailable" in reason for reason in report["reasons"])
    ):
        raise SystemExit("Provider contract or policy check failed.")


if __name__ == "__main__":
    main()
