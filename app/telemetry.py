"""Deterministic telemetry ingest with an optional Prometheus text snapshot."""

from .domain import Incident


def simulate(incident: Incident):
    error_ppm = (
        int(1_000_000 * incident.errors / incident.requests) if incident.requests else 0
    )
    latency = incident.p95_ms or 0
    rows = {
        incident.service: {
            "error_ppm": error_ppm,
            "latency_ms": latency,
            "cpu_ppm": min(1_000_000, 200_000 + error_ppm * 2),
        },
        "payments": {"error_ppm": 4_000, "latency_ms": 180, "cpu_ppm": 220_000},
        "catalog": {"error_ppm": 3_000, "latency_ms": 140, "cpu_ppm": 180_000},
    }
    if incident.canary_errors and incident.canary_requests:
        canary_ppm = int(1_000_000 * incident.canary_errors / incident.canary_requests)
        rows[incident.service]["error_ppm"] = max(error_ppm, canary_ppm)
        rows[incident.service]["cpu_ppm"] = min(1_000_000, 250_000 + canary_ppm)
    return rows


def parse_prometheus(text):
    rows = {}
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if " " not in line:
            raise ValueError("invalid prometheus sample")
        name, value = line.rsplit(" ", 1)
        service = "unknown"
        if "{" in name and 'service="' in name:
            service = name.split('service="', 1)[1].split('"', 1)[0]
        metric = name.split("{", 1)[0]
        bucket = rows.setdefault(service, {})
        number = float(value)
        if metric.endswith("error_ratio"):
            bucket["error_ppm"] = int(number * 1_000_000)
        elif metric.endswith("latency_p95_ms"):
            bucket["latency_ms"] = int(number)
        elif metric.endswith("cpu_ratio"):
            bucket["cpu_ppm"] = int(number * 1_000_000)
    if not rows:
        raise ValueError("no usable prometheus samples")
    return rows


def collect(service, metrics, incident: Incident):
    rows = metrics or simulate(incident)
    focus = rows.get(service) or next(iter(rows.values()))
    return {
        "id": "M1",
        "source": "supplied" if metrics else "simulator",
        "services": sorted(rows),
        "focus": focus,
        "text": (
            f"{service} snapshot error {focus.get('error_ppm', 0) / 10000:.2f}% "
            f"p95 {focus.get('latency_ms', 0)} ms across {len(rows)} services."
        ),
    }
