"""Parallel static or budgeted adaptive execution. Only the deterministic gate can authorize completion."""

from operator import add
from time import perf_counter
from typing import Annotated, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import Send, interrupt

from .adaptive import select_wave
from .cost import summarize
from .domain import (
    Assessment,
    Incident,
    Plan,
    Verdict,
    observation,
    policy,
)
from .observe import span
from .rca import rank
from .tools import run as run_tool

JOBS = {
    "telemetry": "Check error rate, sample size and latency.",
    "changes": "Compare deployment and incident timing.",
    "release": "Compare canary and stable error proportions with Wilson intervals.",
    "history": "Find related reviewed incidents for this service.",
    "rca": "Rank candidate services from the metric snapshot.",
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
    traces: Annotated[list, add]


def build(
    models,
    recall,
    *,
    budget=None,
    checkpointer=None,
    interrupt_review=False,
    guarded=True,
):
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
        if item.metrics:
            tasks["rca"] = JOBS["rca"]
        concerns = []
        traces = []
        if models and budget != 0:
            try:
                with span("supervisor.plan"):
                    plan = models.ask(
                        "openai",
                        Plan,
                        "Assign focused subtasks. Use release only if canary counts exist. "
                        + str(JOBS),
                        state["incident"],
                    )
                plan_usage = plan._usage
                if getattr(plan, "_trace", None):
                    traces.append(plan._trace)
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
        return {
            "plan_usage": plan_usage,
            "tasks": tasks,
            "concerns": concerns,
            "traces": traces,
        }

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
        tool_trace = []
        if role == "history":
            try:
                with span("memory.recall", role=role):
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
                tool_trace.append({"tool": "memory.recall", "id": "H1"})
            except Exception:
                fact = {"id": "H1", "matches": [], "text": "Memory unavailable."}
                concerns.append("History lookup failed.")
        elif role == "release" and job.get("watch"):
            fact = run_tool("release.sequential", {"watch": job["watch"]})
            tool_trace.append({"tool": "release.sequential", "id": fact["id"]})
        elif role == "rca":
            fact = run_tool(
                "rca.rank",
                {
                    "service": item.service,
                    "metrics": item.metrics,
                    "incident": item.model_dump(),
                },
            )
            tool_trace.append({"tool": "rca.rank", "id": fact["id"]})
        else:
            tool = {
                "telemetry": "telemetry.snapshot",
                "changes": "changes.timing",
                "release": "release.compare",
            }[role]
            fact = run_tool(tool, {"incident": item.model_dump()})
            tool_trace.append({"tool": tool, "id": fact["id"]})
            if role == "telemetry":
                extra = run_tool(
                    "telemetry.collect",
                    {
                        "service": item.service,
                        "metrics": item.metrics,
                        "incident": item.model_dump(),
                    },
                )
                tool_trace.append({"tool": "telemetry.collect", "id": extra["id"]})
                fact = {**fact, "snapshot": extra}
        if job.get("watch") and role == "telemetry":
            fact["text"] = (
                "Cumulative failed units, latest batch latency: " + fact["text"]
            )
        usage = None
        interpretation = None
        traces = []
        if models and not concerns:
            try:
                with span("specialist.assess", role=role):
                    answer = models.ask(
                        "anthropic",
                        Assessment,
                        f"You are the {role} specialist. Interpret only the supplied tool result. "
                        "Copy id to fact_id. T1: incomplete overrides high (breach), otherwise within_limits. "
                        "C1: timing_link if linked else no_timing_link. H1: prior_cases if matches else no_match. "
                        "R1: use action if given, otherwise incomplete if thin, release_review if regression else no_release_trigger. "
                        "A1: ranked if ranking else unranked.",
                        {
                            "task": job["task"],
                            "fact": public_fact(fact),
                            "question": item.question,
                        },
                    )
                usage = answer._usage
                if getattr(answer, "_trace", None):
                    traces.append(answer._trace)
                if guarded and answer.fact_id != fact["id"]:
                    raise ValueError("invalid citation")
                if guarded and answer.finding != observation(fact):
                    raise ValueError("Conflicting observation")
                interpretation = answer.finding.replace("_", " ")
                if guarded and answer.unsure:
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
            "tools": tool_trace,
            "elapsed_ms": round(1000 * (perf_counter() - start), 2),
        }
        if usage:
            result["usage"] = usage
        return {"results": [result], "concerns": concerns, "traces": traces}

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
            decision, flags = policy(
                [r["fact"] for r in rows if r["fact"]["id"] != "A1"]
            )
        if guarded:
            flags += state["concerns"]
        else:
            flags = []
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
        traces = list(state.get("traces") or [])
        if models and not state.get("missing"):
            try:
                with span("gate.synthesis"):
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
                if getattr(reply, "_trace", None):
                    traces.append(reply._trace)
                if guarded and sorted(ids) != sorted(reply.citations):
                    raise ValueError("citation mismatch")
                proposal = reply.model_dump()
                texts = {r["fact"]["id"]: r["fact"]["text"] for r in rows}
                proposal["summary"] = " ".join(
                    f"[{key}] {texts.get(key, key)}" for key in reply.citations[:2]
                )
                if guarded and (reply.unsure or decision != reply.decision):
                    flags.append("Model uncertain or disagrees with policy.")
            except Exception:
                flags.append("Synthesis unavailable or invalid citations.")
        item = Incident(**state["incident"])
        ranking = rank(item.service, item.metrics, item)
        sequential = next(
            (r["fact"] for r in rows if r["fact"].get("sequential")), None
        )
        mode = "rules"
        if models:
            mode = "replay" if models.__class__.__name__ == "ReplayModels" else "live"
        confidence = _confidence(flags, rows)
        report = {
            "status": "review" if flags and guarded else "completed",
            "decision": decision,
            "reasons": sorted(set(flags)),
            "results": rows,
            "summary": summary,
            "proposal": proposal,
            "ranking": ranking["ranking"],
            "confidence": confidence,
            **({"sequential": sequential} if sequential else {}),
            **({"usage": usage} if usage else {}),
            **({"cost": summarize(usage, mode)} if usage else {}),
            **({"traces": traces} if traces else {}),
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
            "mode": mode,
        }
        return {"report": report}

    def hold(state):
        report = dict(state["report"])
        if report.get("status") != "review":
            return {"report": report}
        answer = interrupt(
            {
                "report": report,
                "reasons": report.get("reasons", []),
                "decision": report.get("decision"),
            }
        )
        report["human"] = answer
        report["status"] = "completed"
        if isinstance(answer, dict) and answer.get("decision") in {
            "monitor",
            "investigate",
            "rollback_review",
            "dismiss",
        }:
            if answer.get("action") == "redirect":
                report["decision"] = answer["decision"]
        return {"report": report}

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
    if interrupt_review:
        flow.add_node("hold", hold)
        flow.add_edge("gate", "hold")
        flow.add_edge("hold", END)
    else:
        flow.add_edge("gate", END)
    return flow.compile(checkpointer=checkpointer)


def _confidence(flags, rows):
    score = 0.18
    if flags:
        score += min(0.7, 0.14 * len(flags))
    if any(row["fact"].get("incomplete") or row["fact"].get("thin") for row in rows):
        score += 0.12
    return round(max(0.05, min(0.99, score)), 3)
