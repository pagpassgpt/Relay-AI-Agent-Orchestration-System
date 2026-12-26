"""Durable, ordered rollout watches. Commit evidence and any queue entries together."""

import uuid

from psycopg.types.json import Jsonb

from . import store
from .domain import Incident
from .sequential import HORIZON, Batch, analyze


class Conflict(ValueError):
    pass


def read(key):
    with store.db() as c:
        row = c.execute("SELECT state FROM watches WHERE id=%s", (key,)).fetchone()
        return row["state"] if row else None


def append(key, batch):
    with store.db() as c:
        c.execute("INSERT INTO watches(id) VALUES(%s) ON CONFLICT DO NOTHING", (key,))
        row = c.execute(
            "SELECT * FROM watches WHERE id=%s FOR UPDATE", (key,)
        ).fetchone()
        records = row["batches"]
        old = row["state"]
        if batch.number <= len(records):
            if records[batch.number - 1] != batch.model_dump():
                raise Conflict(
                    "Different observations already committed for this batch"
                )
            return old
        if old.get("closed") or batch.number != len(records) + 1:
            raise Conflict("Closed watch or missing earlier batch")
        records.append(batch.model_dump())
        try:
            result = analyze([Batch(**item) for item in records])
        except ValueError as exc:
            raise Conflict(str(exc)) from exc
        tickets = old.get("runs", {})
        action = result["action"]
        if action.endswith("_review") and action not in tickets:
            run_id = uuid.uuid4().hex
            tickets[action] = run_id
            incident = Incident(
                service=batch.service,
                question=f"Investigate rollout evidence through batch {batch.number}.",
                p95_ms=batch.p95_ms,
                **result["totals"],
            )
            c.execute(
                """INSERT INTO runs(id,request_key,incident,watch)
                VALUES(%s,%s,%s,%s)""",
                (
                    run_id,
                    "watch:" + run_id,
                    Jsonb(incident.model_dump()),
                    Jsonb({"key": key, "batches": records}),
                ),
            )
        state = {
            **result,
            "runs": tickets,
            "service": batch.service,
            "closed": bool(result["first_crossing"] or batch.number == HORIZON),
        }
        c.execute(
            "UPDATE watches SET state=%s,batches=%s WHERE id=%s",
            (Jsonb(state), Jsonb(records), key),
        )
        return state
