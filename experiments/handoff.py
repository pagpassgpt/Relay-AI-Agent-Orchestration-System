"""Local, single-operator LangGraph review of archived metrics."""

import argparse
import json
import uuid
from typing import TypedDict

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt
from localize import localize, pq


class State(TypedDict, total=False):
    file: str
    fold: str
    onset: int | None
    evidence: dict
    priority: str
    decision: str


def rank(state):
    report = localize(pq.read_table(state["file"]), state.get("onset"), state["fold"])
    return {"evidence": report}


def triage(state):
    rows = state["evidence"]["ranking"]
    ambiguous = len(rows) < 2 or rows[0]["score"] - rows[1]["score"] < 0.25
    return {
        "priority": "inspect alternatives" if ambiguous else "verify leading service"
    }


def review(state):
    answer = interrupt({"evidence": state["evidence"], "priority": state["priority"]})
    if answer not in ("acknowledge", "investigate"):
        raise ValueError("invalid decision")
    return {"decision": answer}


def run(db, file=None, fold=None, onset=None, token=None, decision=None):
    if decision is None:
        if not file or fold not in ("ob", "ss", "tt") or token is not None:
            raise ValueError("provide file and fold")
        token = uuid.uuid4().hex
    elif (
        not token
        or decision not in ("acknowledge", "investigate")
        or any(x is not None for x in (file, fold, onset))
    ):
        raise ValueError("resume with only token and decision")
    with SqliteSaver.from_conn_string(db) as saver:
        flow = StateGraph(State)
        flow.add_sequence([rank, triage, review])
        flow.add_edge(START, "rank")
        flow.add_edge("review", END)
        graph = flow.compile(checkpointer=saver)
        config = {"configurable": {"thread_id": token}}
        if decision is None:
            arg = {"file": str(file), "fold": fold, "onset": onset}
        else:
            if not graph.get_state(config).interrupts:
                raise ValueError("no pending review")
            arg = Command(resume=decision)
        out = graph.invoke(arg, config)
        return {
            "token": token,
            "pending": bool(out.get("__interrupt__")),
            "decision": out.get("decision"),
            "priority": out["priority"],
            "evidence": out["evidence"],
            "authorized": False,
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", default="review.sqlite")
    for field in ["file", "fold", "token", "decision"]:
        parser.add_argument("--" + field)
    parser.add_argument("--onset", type=int)
    print(json.dumps(run(**vars(parser.parse_args())), indent=2))
