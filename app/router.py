"""Experimental offline policy. Its output never grants approval."""

from dataclasses import dataclass
from typing import Callable


@dataclass(frozen=True)
class Specialist:
    name: str
    cost: int
    run: Callable[[], int]


def investigate(policy, symptom, specialists, budget=3, threshold=0.9):
    """The table indexes only acquired facts. Values 1/2/3 mean negative/positive/missing."""
    tools = tuple(specialists)
    if (
        type(symptom) is not int
        or not 0 <= symptom < 4
        or type(budget) is not int
        or not 0 <= budget <= 3
        or not 0 <= threshold <= 1
    ):
        raise ValueError("invalid context")
    if [(t.name, t.cost) for t in tools] != list(
        zip(policy["roles"], policy["costs"], strict=True)
    ):
        raise ValueError("specialist schema mismatch")
    key = symptom * 256
    trace = []
    while True:
        state = policy["states"][key]
        choice = state["actions"][budget]
        prob = state["posterior"]
        if choice == -1:
            return {
                "prediction": prob.index(max(prob)),
                "confidence": max(prob),
                "review": max(prob) < threshold or any(e["value"] == 3 for e in trace),
                "remaining": budget,
                "trace": trace,
            }
        if (
            type(choice) is not int
            or not 0 <= choice < len(tools)
            or (key // 4**choice) % 4
        ):
            raise ValueError("invalid or repeated action")
        tool = tools[choice]
        if type(tool.cost) is not int or not 0 < tool.cost <= budget:
            raise ValueError("invalid cost")
        budget -= tool.cost
        try:
            value = tool.run()
            if type(value) is not int or value not in (1, 2, 3):
                value = 3
        except Exception:
            value = 3
        trace.append(
            {
                "role": tool.name,
                "value": value,
                "remaining": budget,
                "expected_gain": state["gain"][budget + tool.cost],
            }
        )
        key += value * 4**choice
