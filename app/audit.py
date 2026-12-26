"""Append-only decision log. Rows are inserted, never updated."""

from psycopg.types.json import Jsonb

from . import store


def record(run_id, actor, action, payload):
    with store.db() as c:
        c.execute(
            """INSERT INTO audit (run_id, actor, action, payload)
               VALUES (%s, %s, %s, %s)""",
            (run_id, actor, action, Jsonb(payload)),
        )


def history(run_id):
    with store.db() as c:
        return c.execute(
            """SELECT id, created, actor, action, payload
               FROM audit WHERE run_id=%s ORDER BY id""",
            (run_id,),
        ).fetchall()
