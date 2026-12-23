"""Postgres owns run state. Broker messages are disposable delivery hints."""

import os
import uuid

import psycopg
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb


def db():
    return psycopg.connect(
        os.environ["DATABASE_URL"], row_factory=dict_row, connect_timeout=4
    )


def init():
    with db() as c:
        c.execute("SELECT pg_advisory_xact_lock(7192352)")
        c.execute("""CREATE TABLE IF NOT EXISTS runs (
          id text primary key, request_key text unique not null, incident jsonb not null,
          status text not null default 'queued', created timestamptz default now(),
          report jsonb, review jsonb, reviewed_at timestamptz,
          indexed boolean default false, lease text, expires timestamptz, due timestamptz default now(),
          attempts int default 0, elapsed_ms int);
          ALTER TABLE runs ADD COLUMN IF NOT EXISTS watch jsonb;
          CREATE TABLE IF NOT EXISTS watches(
            id text primary key,batches jsonb not null default '[]',state jsonb not null default '{}');
          CREATE INDEX IF NOT EXISTS ready_jobs ON runs(due)
          WHERE status IN ('queued','running') OR (review IS NOT NULL AND NOT indexed)""")


def submit(key, incident):
    with db() as c:
        row = c.execute(
            """INSERT INTO runs (id,request_key,incident) VALUES (%s,%s,%s)
         ON CONFLICT(request_key) DO UPDATE SET request_key=excluded.request_key
         RETURNING id,incident""",
            (uuid.uuid4().hex, key, Jsonb(incident)),
        ).fetchone()
        if row["incident"] != incident:
            return None
        return row["id"]


def get(run_id):
    with db() as c:
        return c.execute("SELECT * FROM runs WHERE id=%s", (run_id,)).fetchone()


def recent():
    with db() as c:
        return c.execute("""SELECT id,created,status,incident->>'service' AS service
            FROM runs ORDER BY created DESC LIMIT 40""").fetchall()


def resolve(run_id, review):
    with db() as c:
        return c.execute(
            """UPDATE runs SET status='completed',review=%s,reviewed_at=now(),
          due=now(),indexed=%s WHERE id=%s AND status='review'""",
            (Jsonb(review), review["decision"] == "dismiss", run_id),
        ).rowcount


def pending():
    with db() as c:
        return c.execute("""UPDATE runs SET due=now()+interval '30 seconds' WHERE id IN
        (SELECT id FROM runs WHERE due<=now() AND ((status='queued' OR (status='running' AND expires<=now()))
        OR (review IS NOT NULL AND NOT indexed)) ORDER BY due LIMIT 25 FOR UPDATE SKIP LOCKED)
        RETURNING id,status""").fetchall()


def claim(run_id):
    with db() as c:
        return c.execute(
            """UPDATE runs SET status='running',lease=%s,attempts=attempts+1,
          expires=now()+interval '5 minutes' WHERE id=%s AND
          (status='queued' OR (status='running' AND expires<=now()))
          RETURNING *""",
            (uuid.uuid4().hex, run_id),
        ).fetchone()


def finish(row, report, ms):
    with db() as c:
        return c.execute(
            """UPDATE runs SET status=%s,report=%s,elapsed_ms=%s,lease=NULL
          WHERE id=%s AND lease=%s AND status='running' AND expires>clock_timestamp()""",
            (report["status"], Jsonb(report), ms, row["id"], row["lease"]),
        ).rowcount
