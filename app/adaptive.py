"""Budgeted evidence acquisition. Offline policy; never authorizes remediation."""

from dataclasses import dataclass
from math import isfinite
from typing import Callable

ROLES = ("telemetry", "changes", "release", "history")
GRAPH_ROLES = ROLES + ("rca",)


@dataclass(frozen=True)
class Probe:
    role: str
    cost: int
    run: Callable[[], dict]


@dataclass(frozen=True)
class Outcome:
    facts: tuple
    missing: tuple
    failures: tuple
    spent: int
    trace: tuple
    escalate: bool


def acquire(probes, required, budget, utility):
    """Re-rank after each observation; reserve budget for mandatory evidence.

    Optional probes cannot displace mandatory probes. Failures consume budget.
    Utility receives only acquired evidence, never future tool outputs.
    """
    probes = tuple(probes)
    required = frozenset(required)
    pending = {p.role: p for p in probes}
    if type(budget) is not int or budget < 0 or len(pending) != len(probes):
        raise ValueError("invalid budget or duplicate probe")
    if any(
        p.role not in ROLES or type(p.cost) is not int or p.cost <= 0 for p in probes
    ):
        raise ValueError("invalid probe")
    if not required <= set(pending):
        raise ValueError("missing mandatory probe definition")
    facts, failures, trace = {}, [], []
    spent = 0
    while pending:
        reserve = sum(p.cost for r, p in pending.items() if r in required)
        candidates = []
        for r, p in pending.items():
            if p.cost > budget - spent or (
                r not in required and p.cost + reserve > budget - spent
            ):
                continue
            score = float(utility(r, tuple(facts.items())))
            if not isfinite(score):
                raise ValueError("nonfinite utility")
            if r in required or score > 0:
                candidates.append((r in required, score / p.cost, r))
        if not candidates:
            break
        _, _, r = max(candidates)
        p = pending.pop(r)
        spent += p.cost
        try:
            result = p.run()
            if (
                not isinstance(result, dict)
                or result.get("id")
                != {
                    "telemetry": "T1",
                    "changes": "C1",
                    "release": "R1",
                    "history": "H1",
                    "rca": "A1",
                }[r]
            ):
                raise ValueError("invalid evidence identity")
            facts[r] = result
            trace.append((r, "ok", spent))
        except Exception:
            failures.append(r)
            trace.append((r, "failed", spent))
    missing = tuple(sorted(required - set(facts)))
    return Outcome(
        tuple(facts.items()),
        missing,
        tuple(failures),
        spent,
        tuple(trace),
        bool(missing or failures),
    )


def select_wave(tasks, results, budget):
    """Unit-cost incident probes. Policy inputs take priority over advisory context."""
    if type(budget) is not int or budget < 0:
        raise ValueError("invalid budget")
    if not set(tasks) <= set(GRAPH_ROLES) or "telemetry" not in tasks:
        raise ValueError("invalid specialist set")
    seen = {r["role"]: r["fact"] for r in results}
    if (
        len(seen) != len(results)
        or not seen.keys() <= tasks.keys()
        or len(seen) > budget
    ):
        raise ValueError("inconsistent evidence")
    remaining = budget - len(seen)
    mandatory = ["telemetry"]
    if "release" in tasks:
        mandatory.append("release")
    t = seen.get("telemetry")
    if t and t["high"] and "changes" in tasks:
        mandatory.append("changes")
    missing = [role for role in mandatory if role not in seen]
    if missing:
        return missing[:remaining], missing, "policy evidence"
    release = seen.get("release", {})
    elevated = (
        t["high"]
        or t["incomplete"]
        or any(release.get(k) for k in ("thin", "regression", "sequential"))
    )
    if elevated and "history" in tasks and "history" not in seen and remaining:
        return ["history"], [], "advisory context"
    if elevated and "rca" in tasks and "rca" not in seen and remaining:
        return ["rca"], [], "advisory ranking"
    return [], [], "stop"
