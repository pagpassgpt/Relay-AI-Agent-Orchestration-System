"""Conditional likelihood ratios for pre-specified release strata and fixed batches."""

from functools import lru_cache
from math import exp, log

from pydantic import Field, model_validator

from .domain import Strict

HORIZON = 12
ODDS = (1.5, 3.0, 7.0, 20.0)
LOG_ODDS = tuple(map(log, ODDS))
BOUNDARY = log(100)
NEG = float("-inf")


class Cell(Strict):
    canary: int = Field(ge=1, le=2000)
    stable: int = Field(ge=1, le=20000)
    canary_failed: int = Field(ge=0)
    stable_failed: int = Field(ge=0)

    @model_validator(mode="after")
    def valid_counts(self):
        if self.canary_failed > self.canary or self.stable_failed > self.stable:
            raise ValueError("Failures exceed observations")
        return self


class Batch(Strict):
    independent_units: bool = Field(
        description="Confirm randomized, disjoint observation units within each group. Repeated requests must be grouped first."
    )
    number: int = Field(ge=1, le=HORIZON)
    service: str = Field(pattern=r"^[a-z][a-z0-9-]{0,47}$")
    p95_ms: int = Field(ge=0, le=3600000)
    groups: dict[str, Cell] = Field(min_length=1, max_length=8)

    @model_validator(mode="after")
    def valid_groups(self):
        if not self.independent_units:
            raise ValueError("Independent observation units are required")
        if any(
            not key.isascii() or not key.replace("-", "").isalnum() or len(key) > 32
            for key in self.groups
        ):
            raise ValueError("Use short alphanumeric segment names")
        return self


def lse(values):
    peak = max(values)
    if peak == NEG:
        return NEG
    return peak + log(sum(exp(v - peak) for v in values))


@lru_cache(maxsize=4096)
def partition(n, m, k):
    """log E_0[r^X | total failures=k]. Recurrence avoids factorials."""
    lo = max(0, k - m)
    hi = min(n, k)
    weights = [0.0]
    for x in range(lo, hi):
        weights.append(
            weights[-1] + log((n - x) * (k - x) / ((x + 1) * (m - k + x + 1)))
        )
    norm = lse(weights)
    return tuple(
        lse([v + (lo + j) * b for j, v in enumerate(weights)]) - norm for b in LOG_ODDS
    )


def increment(n, m, e, f):
    return tuple(
        e * b - z for b, z in zip(LOG_ODDS, partition(n, m, e + f), strict=True)
    )


class Detector:
    """Mixture over shared and segment-local shifts, odds ratios and start times."""

    def __init__(self, groups):
        self.names = sorted(groups)
        self.active = [[NEG] * len(ODDS) for _ in range(len(self.names) + 1)]
        self.t = 0
        self.first = None

    def step(self, groups):
        if self.t >= HORIZON or sorted(groups) != self.names:
            raise ValueError("Horizon reached or stratum definition changed")
        self.t += 1
        local = [increment(*groups[key]) for key in self.names]
        common = tuple(map(sum, zip(*local, strict=True)))
        # Half of the start mass is on window one. Future bets remain at one.
        weight = log(0.5 if self.t == 1 else 0.5 / (HORIZON - 1))
        future = (HORIZON - self.t) * 0.5 / (HORIZON - 1)
        scores = []
        for active, delta in zip(self.active, [common, *local], strict=True):
            for j, value in enumerate(delta):
                active[j] = lse((active[j], weight)) + value
            scores.append(
                lse((lse(active) - log(len(ODDS)), log(future) if future else NEG))
            )
        score = lse((scores[0], lse(scores[1:]) - log(len(local)))) - log(2)
        if score >= BOUNDARY and self.first is None:
            self.first = self.t
        return score, scores


def analyze(batches):
    if not batches:
        raise ValueError("Empty watch")
    first = batches[0]
    detector = Detector(first.groups)
    trace = []
    totals = [0] * 4
    service_alert = False
    for t, batch in enumerate(batches, 1):
        if t != batch.number or batch.service != first.service:
            raise ValueError("Expected consecutive batches for the same service")
        groups = {
            name: (c.canary, c.stable, c.canary_failed, c.stable_failed)
            for name, c in batch.groups.items()
        }
        score, components = detector.step(groups)
        n, m, e, f = map(sum, zip(*groups.values(), strict=True))
        totals = [a + b for a, b in zip(totals, (n, m, e, f), strict=True)]
        service_alert |= 50 * (e + f) >= n + m or batch.p95_ms >= 750
        trace.append(
            {
                "batch": t,
                "log10_e": round(score / log(10), 6),
                "components_log10": {
                    name: round(v / log(10), 6)
                    for name, v in zip(["*", *detector.names], components, strict=True)
                },
                "canary_errors": e,
                "stable_errors": f,
                "canary": n,
                "stable": m,
            }
        )
    n, m, e, f = totals
    thin = min(n, m) < 100
    if detector.first:
        action = "release_review"
    elif service_alert:
        action = "service_review"
    elif len(trace) < HORIZON:
        action = "collect"
    elif thin:
        action = "insufficient_review"
    else:
        action = "no_signal"
    return {
        "action": action,
        "first_crossing": detector.first,
        "service_alert": service_alert,
        "trace": trace,
        "totals": {
            "requests": n + m,
            "errors": e + f,
            "canary_requests": n,
            "canary_errors": e,
        },
    }


if __name__ == "__main__":
    import json
    import sys

    with open(sys.argv[1]) as stream:
        batches = [Batch.model_validate_json(line) for line in stream if line.strip()]
    print(json.dumps(analyze(batches), indent=2))


def evidence(watch):
    """Recompute the watch from committed counts before handing it to a specialist."""
    result = analyze([Batch(**row) for row in watch["batches"]])
    last = result["trace"][-1]
    return {
        "id": "R1",
        "sequential": True,
        "action": result["action"],
        "log10_e": last["log10_e"],
        "first_crossing": result["first_crossing"],
        "service_alert": result["service_alert"],
        "text": f"Batch {last['batch']}: log10 evidence {last['log10_e']:.3f} vs threshold 2. "
        f"Disposition: {result['action']}. No causal inference.",
    }
