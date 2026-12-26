"""Controlled LangGraph comparison with local, scripted provider latency."""

import json
import threading
import time
from statistics import median, quantiles

from app.domain import Assessment, Plan, Verdict
from app.graph import build

ITEM = {
    "service": "checkout",
    "question": "Should we expand this deployment?",
    "requests": 10000,
    "errors": 50,
    "p95_ms": 300,
    "deploy_minutes_ago": 18,
    "onset_minutes_ago": 9,
    "canary_requests": 500,
    "canary_errors": 3,
}


class Script:
    def __init__(self, delay=0, fault="none"):
        self.delay = delay
        self.fault = fault
        self.lock = threading.Lock()
        self.active = self.peak = 0

    def ask(self, provider, contract, instruction, data):
        with self.lock:
            self.active += 1
            self.peak = max(self.active, self.peak)
        try:
            time.sleep(self.delay)
            if contract == Plan:
                if self.fault == "planner_timeout":
                    raise TimeoutError
                return Plan(
                    tasks={"changes": "Assess release timing"},
                    unsure=self.fault == "plan_unsure",
                )
            if contract == Assessment:
                key = data["fact"]["id"]
                if key == "R1" and self.fault == "tool_timeout":
                    raise TimeoutError
                return Assessment(
                    fact_id="BAD"
                    if key == "R1" and self.fault == "wrong_source"
                    else key,
                    finding={
                        "T1": "within_limits",
                        "H1": "no_match",
                        "R1": "no_release_trigger",
                        "C1": "timing_link",
                    }[key],
                    unsure=self.fault == "specialist_unsure" and key == "C1",
                )
            if self.fault == "invalid_response":
                raise ValueError("Invalid JSON")
            return Verdict(
                citations=[
                    "C1",
                    "T1",
                    "H1",
                    "H1" if self.fault == "duplicate" else "R1",
                ],
                decision="investigate" if self.fault == "disagreement" else "monitor",
                unsure=self.fault == "verdict_unsure",
            )
        finally:
            with self.lock:
                self.active -= 1


def faults():
    rows = {}
    for name in [
        "none",
        "planner_timeout",
        "plan_unsure",
        "tool_timeout",
        "wrong_source",
        "specialist_unsure",
        "invalid_response",
        "duplicate",
        "disagreement",
        "verdict_unsure",
        "memory_outage",
        "unsupported_claim",
    ]:

        class Probe(Script):
            def ask(self, provider, contract, instruction, data):
                response = super().ask(provider, contract, instruction, data)
                if self.fault == "unsupported_claim" and contract == Verdict:
                    return Verdict.model_validate(
                        {
                            **response.model_dump(),
                            "summary": "The database team confirmed a hardware issue.",
                        }
                    )
                return response

        def recall(_, case=name):
            if case == "memory_outage":
                raise ConnectionError
            return []

        r = build(Probe(fault=name), recall).invoke({"incident": ITEM})["report"]
        rows[name] = {
            "status": r["status"],
            "reasons": r["reasons"],
            "proposal": r["proposal"],
        }
    return rows


def compare(repeats=30, delay=0.04):
    script = Script(delay)
    flow = build(script, lambda _: [])
    modes = {"serial": 1, "parallel": 4}
    durations = {name: [] for name in modes}
    peaks = dict.fromkeys(modes, 0)
    for i in range(repeats + 1):
        reports = []
        for name in list(modes) if i % 2 else list(reversed(modes)):
            script.peak = 0
            before = time.perf_counter()
            r = flow.invoke(
                {"incident": ITEM}, config={"max_concurrency": modes[name]}
            )["report"]
            ms = 1000 * (time.perf_counter() - before)
            if i:
                durations[name].append(ms)
            peaks[name] = max(peaks[name], script.peak)
            for row in r["results"]:
                del row["elapsed_ms"]
            reports.append(r)
        assert reports[0] == reports[1] and reports[0]["status"] == "completed"
    return {
        "pairs": repeats,
        "scripted_ms_per_call": delay * 1000,
        "peak_concurrent_calls": peaks,
        "p50_ms": {k: round(median(v), 2) for k, v in durations.items()},
        "p95_ms": {
            k: round(quantiles(v, n=100, method="inclusive")[94], 2)
            for k, v in durations.items()
        },
        "paired_speedup": round(
            median(
                a / b
                for a, b in zip(durations["serial"], durations["parallel"], strict=True)
            ),
            2,
        ),
        "samples_ms": {k: [round(n, 2) for n in v] for k, v in durations.items()},
    }


if __name__ == "__main__":
    print(json.dumps({"timing": compare(), "injections": faults()}, indent=2))
