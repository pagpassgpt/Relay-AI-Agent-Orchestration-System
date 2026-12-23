import logging
import os
import time
from functools import lru_cache

from celery import Celery

from . import memory, store
from .graph import build

queue = Celery("relay", broker=os.environ["REDIS_URL"])
queue.conf.update(
    task_ignore_result=True,
    task_acks_late=True,
    worker_prefetch_multiplier=1,
    task_reject_on_worker_lost=True,
    task_time_limit=240,
    broker_connection_retry_on_startup=True,
)


@lru_cache
def graph():
    mode = os.getenv("MODE", "rules")
    budget = (
        int(os.environ["RELAY_PROBE_BUDGET"])
        if os.getenv("RELAY_PROBE_BUDGET")
        else None
    )
    if mode not in ("rules", "live"):
        raise ValueError("invalid MODE")
    if mode == "live":
        from .models import Models

        return build(Models(), memory.recall, budget=budget)
    return build(None, memory.recall, budget=budget)


@queue.task(name="relay.run")
def execute(run_id):
    row = store.claim(run_id)
    if not row:
        return
    start = time.monotonic()
    try:
        if row["attempts"] > 3:
            raise RuntimeError("lease retry limit")
        report = graph().invoke(
            {
                "incident": row["incident"],
                "watch": row.get("watch"),
                "cutoff": row["created"].isoformat(),
            }
        )["report"]
    except Exception as exc:
        logging.error("run %s failed: %s", run_id, type(exc).__name__)
        report = {
            "status": "review",
            "decision": "investigate",
            "results": [],
            "summary": "Manual diagnosis needed.",
            "reasons": ["Orchestration failed. Inspect worker logs."],
        }
    store.finish(row, report, round((time.monotonic() - start) * 1000))


@queue.task(name="relay.index")
def index(run_id):
    memory.index(run_id)


def dispatch():
    for job in store.pending():
        task = index if job["status"] == "completed" else execute
        task.delay(job["id"])


if __name__ == "__main__":
    store.init()
    while True:
        try:
            dispatch()
        except Exception as exc:
            logging.warning("dispatch: %s", type(exc).__name__)
        time.sleep(1)
