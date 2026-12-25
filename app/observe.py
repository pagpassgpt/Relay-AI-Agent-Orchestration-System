"""Optional OpenTelemetry spans, Prometheus counters and process metrics."""

from collections import Counter
from contextlib import contextmanager
from time import perf_counter

COUNTS: Counter[str] = Counter()
LATENCIES: list[tuple[str, float]] = []


def inc(name, amount=1):
    COUNTS[name] += amount


def observe_ms(name, elapsed_ms):
    LATENCIES.append((name, elapsed_ms))
    COUNTS[name + "_count"] += 1
    COUNTS[name + "_ms_sum"] += elapsed_ms


@contextmanager
def span(name, **attrs):
    start = perf_counter()
    tracer = _tracer()
    if tracer is None:
        try:
            yield
        finally:
            observe_ms(name, round((perf_counter() - start) * 1000, 3))
            inc(name)
        return
    with tracer.start_as_current_span(name) as current:
        for key, value in attrs.items():
            current.set_attribute(key, str(value))
        try:
            yield
        finally:
            observe_ms(name, round((perf_counter() - start) * 1000, 3))
            inc(name)


def _tracer():
    try:
        from opentelemetry import trace

        return trace.get_tracer("relay")
    except Exception:
        return None


def prometheus():
    lines = [
        "# HELP relay_events_total Relay process counters.",
        "# TYPE relay_events_total counter",
    ]
    for key, value in sorted(COUNTS.items()):
        metric = "relay_" + "".join(ch if ch.isalnum() else "_" for ch in key)
        lines.append(f"{metric} {value}")
    return "\n".join(lines) + "\n"
