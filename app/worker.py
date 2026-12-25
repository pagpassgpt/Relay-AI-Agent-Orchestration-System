import logging
import os
import time

from celery import Celery
from langgraph.types import Command

from . import memory, store
from .observe import span
from .runtime import config_for, graph

queue = Celery("relay", broker=os.environ["REDIS_URL"])
queue.conf.update(
    task_ignore_result=True,
    task_acks_late=True,
    worker_prefetch_multiplier=1,
    task_reject_on_worker_lost=True,
    task_time_limit=240,
    broker_connection_retry_on_startup=True,
)


def _report_from(output):
    if output.get("__interrupt__"):
        payload = output["__interrupt__"][0].value
        report = dict(payload["report"])
        report["status"] = "review"
        report["interrupt"] = True
        return report, payload
    report = output["report"]
    return report, None


@queue.task(name="relay.run")
def execute(run_id):
    row = store.claim(run_id)
    if not row:
        return
    start = time.monotonic()
    try:
        if row["attempts"] > 3:
            raise RuntimeError("lease retry limit")
        with span("worker.execute", run_id=run_id):
            if row.get("review") and row.get("interrupt"):
                output = graph().invoke(
                    Command(resume=row["review"]), config_for(run_id)
                )
            else:
                output = graph().invoke(
                    {
                        "incident": row["incident"],
                        "watch": row.get("watch"),
                        "cutoff": row["created"].isoformat(),
                    },
                    config_for(run_id),
                )
        report, payload = _report_from(output)
    except Exception as exc:
        logging.error("run %s failed: %s", run_id, type(exc).__name__)
        report, payload = (
            {
                "status": "review",
                "decision": "investigate",
                "results": [],
                "summary": "Manual diagnosis needed.",
                "reasons": ["Orchestration failed. Inspect worker logs."],
            },
            None,
        )
    elapsed = round((time.monotonic() - start) * 1000)
    if payload:
        store.mark_interrupt(row, report, payload, elapsed)
    else:
        if report.get("status") == "review" and row.get("review"):
            report = {**report, "status": "completed"}
        store.finish(row, report, elapsed)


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
