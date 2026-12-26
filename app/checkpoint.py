"""LangGraph checkpointer selection: Postgres, SQLite, then in-memory."""

import os
from contextlib import contextmanager


@contextmanager
def open_checkpointer(kind=None):
    kind = kind or os.getenv("RELAY_CHECKPOINT", "")
    if not kind:
        if os.getenv("DATABASE_URL"):
            kind = "postgres"
        elif os.getenv("RELAY_SQLITE"):
            kind = "sqlite"
        else:
            kind = "memory"
    if kind == "postgres":
        from langgraph.checkpoint.postgres import PostgresSaver

        with PostgresSaver.from_conn_string(os.environ["DATABASE_URL"]) as saver:
            saver.setup()
            yield saver
        return
    if kind == "sqlite":
        from langgraph.checkpoint.sqlite import SqliteSaver

        path = os.getenv("RELAY_SQLITE", "relay-checkpoints.sqlite")
        with SqliteSaver.from_conn_string(path) as saver:
            yield saver
        return
    from langgraph.checkpoint.memory import InMemorySaver

    yield InMemorySaver()


def memory_saver():
    from langgraph.checkpoint.memory import InMemorySaver

    return InMemorySaver()
