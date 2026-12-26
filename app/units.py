"""Local unit-level importer for disjoint randomized traffic blocks."""

import argparse
import csv
import json
from collections import defaultdict
from math import ceil

from .sequential import Batch, Cell, analyze


def collapse(stream, service):
    """A randomized unit fails if any request failed in its observation window."""
    reader = csv.DictReader(stream)
    if reader.fieldnames != ["batch", "unit", "group", "arm", "status", "duration_ms"]:
        raise ValueError("Expected batch,unit,group,arm,status,duration_ms")
    assignments = {}
    durations = defaultdict(list)
    for row in reader:
        if None in row or any(not v or v.strip() != v for v in row.values()):
            raise ValueError(f"Malformed row {reader.line_num}")
        number = int(row["batch"])
        unit = row["unit"]
        key = (number, row["group"], row["arm"])
        status = int(row["status"])
        duration = int(row["duration_ms"])
        if (
            row["arm"] not in ("stable", "canary")
            or not 100 <= status <= 599
            or not 0 <= duration <= 3600000
        ):
            raise ValueError("Invalid request")
        old, failed = assignments.get(unit, (key, False))
        if old != key:
            raise ValueError("Unit repeated across batches, arms or strata")
        assignments[unit] = (key, failed or status >= 500)
        durations[number].append(duration)
    windows = defaultdict(
        lambda: defaultdict(
            lambda: {"canary": 0, "stable": 0, "canary_failed": 0, "stable_failed": 0}
        )
    )
    for (number, group, arm), failed in assignments.values():
        counts = windows[number][group]
        counts[arm] += 1
        counts[arm + "_failed"] += int(failed)
    batches = [
        Batch(
            independent_units=True,
            service=service,
            number=t,
            p95_ms=sorted(durations[t])[ceil(0.95 * len(durations[t])) - 1],
            groups={g: Cell(**counts) for g, counts in windows[t].items()},
        )
        for t in sorted(windows)
    ]
    analyze(batches)
    return batches


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=argparse.FileType("r"))
    parser.add_argument("--service", required=True)
    args = parser.parse_args()
    for batch in collapse(args.path, args.service):
        print(json.dumps(batch.model_dump()))
