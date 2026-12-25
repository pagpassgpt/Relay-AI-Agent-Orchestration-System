"""Recorded or generated multi-agent traces for keyless demos and evals."""

import json
from pathlib import Path

from .cost import summarize
from .domain import Assessment, Plan, Verdict, observation, policy

ROOT = Path(__file__).resolve().parents[1]
TRACE_PATH = ROOT / "fixtures" / "llm_traces.json"


class ReplayModels:
    """Deterministic stand-in for OpenAI + Anthropic. Never opens a network socket."""

    def __init__(self, traces=None, fault=""):
        self.fault = fault
        self.calls = []
        self.traces = traces if traces is not None else _load_traces()

    def ask(self, provider, contract, instruction, data):
        self.calls.append(
            {"provider": provider, "contract": contract.__name__, "data": data}
        )
        if self.fault == "timeout":
            raise TimeoutError("recorded timeout")
        if self.fault == "rate_limit":
            raise RuntimeError("429")
        if self.fault == "malformed":
            raise ValueError("malformed JSON")
        recorded = _match(self.traces, provider, contract, data)
        parsed = None
        if recorded is not None:
            parsed = contract.model_validate(recorded["output"])
            if contract is Assessment and parsed.finding != observation(data["fact"]):
                recorded = None
                parsed = None
        if parsed is None and contract is Plan:
            tasks = {"telemetry": "Check error rate, sample size and latency."}
            incident = data if "service" in data else data.get("incident", data)
            if incident.get("canary_requests") is not None:
                tasks["release"] = "Compare canary and stable error proportions."
            if incident.get("deploy_minutes_ago") is not None:
                tasks["changes"] = "Compare deployment and incident timing."
            if incident.get("metrics"):
                tasks["rca"] = "Rank services from the metric snapshot."
            parsed = Plan(tasks=tasks, unsure=False)
        elif parsed is None and contract is Assessment:
            fact = data["fact"]
            parsed = Assessment(
                fact_id="BAD" if self.fault == "citation" else fact["id"],
                finding=observation(fact),
                unsure=self.fault == "unsure",
            )
        elif parsed is None and contract is Verdict:
            ids = [row["fact"]["id"] for row in data["results"]]
            try:
                decision, _ = policy(
                    [
                        row["fact"]
                        for row in data["results"]
                        if row["fact"]["id"] != "A1"
                    ]
                )
            except Exception:
                decision = "investigate"
            parsed = Verdict(
                decision=decision,
                citations=ids,
                unsure=self.fault == "unsure",
            )
        elif parsed is None:
            raise ValueError("unsupported contract")
        parsed._usage = {
            "model": "replay-trace",
            "provider": "replay",
            "input_tokens": 80 + 10 * len(self.calls),
            "output_tokens": 24,
        }
        parsed._trace = {
            "provider": provider,
            "contract": contract.__name__,
            "reasoning": (recorded or {}).get(
                "reasoning",
                "Ground the finding in the tool result and cite the evidence id.",
            ),
            "instruction": instruction[:240],
        }
        return parsed

    def summary(self):
        usage = {
            f"call{index}": {
                "provider": "replay",
                "input_tokens": 80,
                "output_tokens": 24,
            }
            for index, _ in enumerate(self.calls, 1)
        }
        return {"calls": list(self.calls), "cost": summarize(usage, "replay")}


def _load_traces():
    if TRACE_PATH.exists():
        return json.loads(TRACE_PATH.read_text())
    return {"cases": []}


def _match(traces, provider, contract, data):
    for case in traces.get("cases", []):
        if case.get("contract") != contract.__name__:
            continue
        if case.get("provider") not in (None, provider):
            continue
        needle = case.get("match") or {}
        if all(data.get(key) == value for key, value in needle.items()):
            return case
        fact = data.get("fact") or {}
        if needle.get("fact_id") and fact.get("id") == needle["fact_id"]:
            return case
    return None
