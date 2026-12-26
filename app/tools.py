"""Allowlisted, schema-checked tools. No eval, exec or network side effects."""

from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from .cohorts import compare
from .domain import Incident, changes, telemetry
from .rca import rank
from .sequential import evidence
from .telemetry import collect


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class SnapshotArgs(Strict):
    incident: dict


class WatchArgs(Strict):
    watch: dict


class MetricsArgs(Strict):
    service: str = Field(pattern=r"^[a-z][a-z0-9-]{0,47}$")
    metrics: dict[str, dict[str, int]] | None = None
    incident: dict


class ToolError(ValueError):
    pass


def _incident(payload):
    return Incident(**payload)


TOOLS = {
    "telemetry.snapshot": (
        SnapshotArgs,
        lambda args: telemetry(_incident(args.incident)),
    ),
    "changes.timing": (SnapshotArgs, lambda args: changes(_incident(args.incident))),
    "release.compare": (SnapshotArgs, lambda args: compare(_incident(args.incident))),
    "release.sequential": (WatchArgs, lambda args: evidence(args.watch)),
    "rca.rank": (
        MetricsArgs,
        lambda args: rank(args.service, args.metrics, _incident(args.incident)),
    ),
    "telemetry.collect": (
        MetricsArgs,
        lambda args: collect(args.service, args.metrics, _incident(args.incident)),
    ),
}


def run(name, payload, *, timeout=1.5):
    if name not in TOOLS:
        raise ToolError("tool is not allowlisted")
    schema, handler = TOOLS[name]
    try:
        args = schema.model_validate(payload)
    except ValidationError as exc:
        raise ToolError("tool arguments failed validation") from exc
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(handler, args)
        try:
            result = future.result(timeout=timeout)
        except FutureTimeout as exc:
            future.cancel()
            raise ToolError("tool timed out") from exc
    if not isinstance(result, dict) or "id" not in result:
        raise ToolError("tool returned an invalid evidence object")
    return result
