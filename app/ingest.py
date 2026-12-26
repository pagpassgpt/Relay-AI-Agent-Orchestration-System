"""Convert one local request window to a minimal incident snapshot."""

import argparse
import csv
import json
from math import ceil

from .domain import Incident
from .graph import build


def aggregate(stream, service, question, deploy=None, onset=None):
    reader = csv.DictReader(stream)
    if reader.fieldnames != ["request_id", "cohort", "status", "duration_ms"]:
        raise ValueError("Expected request_id,cohort,status,duration_ms")
    ids = set()
    durations = []
    canary = failed = canary_failed = 0
    for row in reader:
        key = row["request_id"].strip()
        if not key or key in ids or None in row or None in row.values():
            raise ValueError(
                f"Missing, duplicate or malformed request at row {reader.line_num}"
            )
        ids.add(key)
        status = int(row["status"])
        duration = int(row["duration_ms"])
        if (
            row["cohort"] not in ("stable", "canary")
            or not 100 <= status <= 599
            or not 0 <= duration <= 3600000
        ):
            raise ValueError(f"Invalid observation at row {reader.line_num}")
        durations.append(duration)
        is_new = row["cohort"] == "canary"
        canary += is_new
        failed += status >= 500
        canary_failed += is_new and status >= 500
    if not durations or not 0 < canary < len(durations):
        raise ValueError("Include both release cohorts")
    return Incident(
        service=service,
        question=question,
        requests=len(ids),
        errors=failed,
        p95_ms=sorted(durations)[ceil(0.95 * len(ids)) - 1],
        canary_requests=canary,
        canary_errors=canary_failed,
        deploy_minutes_ago=deploy,
        onset_minutes_ago=onset,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=argparse.FileType("r"))
    parser.add_argument("--service", required=True)
    parser.add_argument("--question", default="Does this rollout need human review?")
    parser.add_argument("--deploy", type=int)
    parser.add_argument("--onset", type=int)
    parser.add_argument(
        "--snapshot", action="store_true", help="Emit API input instead of a local run"
    )
    args = parser.parse_args()
    try:
        item = aggregate(args.csv, args.service, args.question, args.deploy, args.onset)
    except (ValueError, csv.Error) as exc:
        parser.error(str(exc))
    data = item.model_dump()
    if not args.snapshot:
        data = build(None, lambda _: []).invoke({"incident": data})["report"]
    print(json.dumps(data, indent=2))


if __name__ == "__main__":
    main()
