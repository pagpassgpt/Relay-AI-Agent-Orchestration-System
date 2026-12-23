"""Parallel static or budgeted adaptive execution. Only the deterministic gate can authorize completion."""

from operator import add
from time import perf_counter
from typing import Annotated, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import Send

from .adaptive import select_wave
from .cohorts import compare
from .domain import (
    Assessment,
    Incident,
    Plan,
    Verdict,
    changes,
    observation,
    policy,
    telemetry,
)
from .sequential import evidence

JOBS = {
    "telemetry": "Check error rate, sample size and latency.",
    "changes": "Compare deployment and incident timing.",
    "release": "Compare canary and stable error proportions with Wilson intervals.",
    "history": "Find related reviewed incidents for this service.",
}


class Request(TypedDict, total=False):
    cutoff: str
    incident: dict
    watch: dict | None


class State(Request, total=False):
    plan_usage: dict | None
    tasks: dict
    concerns: Annotated[list, add]
    results: Annotated[list, add]
    report: dict
    wave: list
    missing: list
    routing: Annotated[list, add]


def build(models, recall, *, budget=None):
    if budget is not None and (type(budget) is not int or budget < 0):
        raise ValueError("invalid budget")

    def route(state):
        rows = state.get("results", [])
        wave, missing, why = select_wave(state["tasks"], rows, budget)
        event = {
            "selected": wave,
            "reason": why,
            "remaining": budget - len(rows),
            "required": missing,
        }
        return {"wave": wave, "missing": missing, "routing": [event]}

    def supervise(state):
        plan_usage = None
        item = Incident(**state["incident"])
        tasks = {"telemetry": JOBS["telemetry"], "history": JOBS["history"]}
        if item.deploy_minutes_ago is not None or "deploy" in item.question.lower():
            tasks["changes"] = JOBS["changes"]
        if item.canary_requests is not None:
            tasks["release"] = JOBS["release"]
        concerns = []
        if models and budget != 0:
            try:
                plan = models.ask(
                    "openai",
                    Plan,
                    "Assign focused subtasks. Use release only if canary counts exist. "
                    + str(JOBS),
                    state["incident"],
                )
                plan_usage = plan._usage
                if plan.unsure:
                    concerns.append("Supervisor unsure about scope.")
                tasks.update(
                    {
                        role: q[:240]
                        for role, q in plan.tasks.items()
                        if role != "release" or item.canary_requests is not None
                    }
                )
            except Exception:
                concerns.append("Supervisor unavailable or returned an invalid plan.")
        if state.get("watch"):
            tasks["release"] = (
                "Interpret the stratified sequential evidence and separate service alarms from release evidence."
            )
        return {"plan_usage": plan_usage, "tasks": tasks, "concerns": concerns}

    def dispatch(state):
        if budget is not None and not state["wave"]:
            return "gate"
        return [
            Send(
                "specialist",
                {
                    "role": k,
                    "task": v,
                    "incident": state["incident"],
                    "watch": state.get("watch"),
                    "cutoff": state.get("cutoff"),
                },
            )
            for k, v in state["tasks"].items()
            if budget is None or k in state["wave"]
        ]

    def public_fact(fact):
        if "matches" not in fact:
            return fact
        return {
            **fact,
            "matches": [{"decision": m["decision"]} for m in fact["matches"]],
        }

    def specialist(job):
        start = perf_counter()
        role = job["role"]
        item = Incident(**job["incident"])
        concerns = []
        if role == "history":
            try:
                matches = (
                    recall(item, cutoff=job["cutoff"])
                    if job.get("cutoff")
                    else recall(item)
                )
                fact = {
                    "id": "H1",
                    "matches": matches,
                    "text": f"{len(matches)} related reviewed incidents.",
                }
            except Exception:
                fact = {"id": "H1", "matches": [], "text": "Memory unavailable."}
                concerns.append("History lookup failed.")
        elif role == "release" and job.get("watch"):
            fact = evidence(job["watch"])
        else:
            fact = {"telemetry": telemetry, "changes": changes, "release": compare}[
                role
            ](item)
        if job.get("watch") and role == "telemetry":
            fact["text"] = (
                "Cumulative failed units, latest batch latency: " + fact["text"]
            )
        usage = None
        interpretation = None
        if models and not concerns:
            try:
                answer = models.ask(
                    "anthropic",
                    Assessment,
                    f"You are the {role} specialist. Interpret only the supplied tool result. "
                    "Copy id to fact_id. T1: incomplete overrides high (breach), otherwise within_limits. "
                    "C1: timing_link if linked else no_timing_link. H1: prior_cases if matches else no_match. "
                    "R1: use action if given, otherwise incomplete if thin, release_review if regression else no_release_trigger.",
                    {
                        "task": job["task"],
                        "fact": public_fact(fact),
                        "question": item.question,
                    },
                )
                usage = answer._usage
                if answer.fact_id != fact["id"]:
                    raise ValueError("invalid citation")
                if answer.finding != observation(fact):
                    raise ValueError("Conflicting observation")
                interpretation = answer.finding.replace("_", " ")
                if answer.unsure:
                    concerns.append(role + " specialist unsure.")
            except Exception:
                concerns.append(
                    role + " assessment failed validation or model unavailable."
                )
        result = {
            "role": role,
            "task": job["task"],
            "fact": fact,
            "interpretation": interpretation,
            "elapsed_ms": round(1000 * (perf_counter() - start), 2),
        }
        if usage:
            result["usage"] = usage
        return {"results": [result], "concerns": concerns}

    def reconcile(state):
        rows = sorted(
            [dict(row) for row in state.get("results", [])], key=lambda r: r["role"]
        )
        if state.get("missing"):
            decision, flags = (
                "investigate",
                ["Missing mandatory evidence: " + ", ".join(state["missing"])],
            )
        else:
            decision, flags = policy([r["fact"] for r in rows])
        flags += state["concerns"]
        ids = [r["fact"]["id"] for r in rows]
        summary = {
            "monitor": "Within demo thresholds. Continue monitoring.",
            "investigate": "Inspect traces and collect another measurement window.",
            "rollback_review": "Compare the canary with the previous release before any rollback.",
        }[decision]
        usage = {}
        if state.get("plan_usage"):
            usage["supervisor"] = state["plan_usage"]
        for row in rows:
            if "usage" in row:
                usage[row["role"]] = row.pop("usage")
        proposal = None
        if models and not state.get("missing"):
            try:
                reply = models.ask(
                    "openai",
                    Verdict,
                    "Rank all supplied fact IDs by relevance in citations, each exactly once. "
                    "Monitor below 2% errors and 750ms p95, investigate breaches, "
                    "recommend rollback_review for a breach within 0–30 minutes after deployment. "
                    "A release regression or release_review requires rollback_review. For service_review or insufficient_review choose investigate. Investigate thin samples. History is advisory.",
                    {
                        "question": state["incident"]["question"],
                        "results": [
                            {**r, "fact": public_fact(r["fact"])} for r in rows
                        ],
                    },
                )
                if reply._usage:
                    usage["synthesis"] = reply._usage
                if sorted(ids) != sorted(reply.citations):
                    raise ValueError("citation mismatch")
                proposal = reply.model_dump()
                texts = {r["fact"]["id"]: r["fact"]["text"] for r in rows}
                proposal["summary"] = " ".join(
                    f"[{key}] {texts[key]}" for key in reply.citations[:2]
                )
                if reply.unsure or decision != reply.decision:
                    flags.append("Model uncertain or disagrees with policy.")
            except Exception:
                flags.append("Synthesis unavailable or invalid citations.")
        return {
            "report": {
                "status": "review" if flags else "completed",
                "decision": decision,
                "reasons": sorted(set(flags)),
                "results": rows,
                "summary": summary,
                "proposal": proposal,
                **({"usage": usage} if usage else {}),
                **(
                    {
                        "routing": {
                            "budget": budget,
                            "spent": len(rows),
                            "trace": state["routing"],
                            "skipped": sorted(
                                set(state["tasks"]) - {r["role"] for r in rows}
                            ),
                        }
                    }
                    if budget is not None
                    else {}
                ),
                "mode": "live" if models else "rules",
            }
        }

    flow = StateGraph(State, input_schema=Request)
    flow.add_node("supervisor", supervise)
    flow.add_node("specialist", specialist)
    flow.add_node("gate", reconcile)
    flow.add_edge(START, "supervisor")
    if budget is None:
        flow.add_conditional_edges("supervisor", dispatch, ["specialist"])
        flow.add_edge("specialist", "gate")
    else:
        flow.add_node("route", route)
        flow.add_edge("supervisor", "route")
        flow.add_conditional_edges("route", dispatch, ["specialist", "gate"])
        flow.add_edge("specialist", "route")
    flow.add_edge("gate", END)
    return flow.compile()
