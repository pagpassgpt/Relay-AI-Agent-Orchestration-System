"""Shared graph factory for workers and checkpoint resume."""

import os
from functools import lru_cache

from . import memory
from .checkpoint import memory_saver
from .graph import build


@lru_cache
def settings():
    mode = os.getenv("MODE", "rules")
    if mode not in ("rules", "live", "replay"):
        raise ValueError("invalid MODE")
    budget = (
        int(os.environ["RELAY_PROBE_BUDGET"])
        if os.getenv("RELAY_PROBE_BUDGET")
        else None
    )
    interrupt = os.getenv("RELAY_INTERRUPT", "1") != "0"
    return mode, budget, interrupt


def models_for(mode):
    if mode == "live":
        from .models import Models

        return Models()
    if mode == "replay":
        from .replay_models import ReplayModels

        return ReplayModels()
    return None


_SAVER = None


def saver():
    global _SAVER
    if _SAVER is None:
        kind = os.getenv("RELAY_CHECKPOINT", "")
        if kind == "memory" or not os.getenv("DATABASE_URL"):
            _SAVER = memory_saver()
        elif kind == "sqlite":
            from langgraph.checkpoint.sqlite import SqliteSaver

            _SAVER = SqliteSaver.from_conn_string(
                os.getenv("RELAY_SQLITE", "relay-checkpoints.sqlite")
            ).__enter__()
        else:
            from langgraph.checkpoint.postgres import PostgresSaver

            cm = PostgresSaver.from_conn_string(os.environ["DATABASE_URL"])
            _SAVER = cm.__enter__()
            _SAVER.setup()
            _SAVER._relay_cm = cm
    return _SAVER


@lru_cache
def graph():
    mode, budget, interrupt = settings()
    checkpointer = saver() if interrupt else None
    return build(
        models_for(mode),
        memory.recall,
        budget=budget,
        checkpointer=checkpointer,
        interrupt_review=interrupt,
    )


def config_for(run_id):
    return {"configurable": {"thread_id": run_id}}
