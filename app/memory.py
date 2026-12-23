"""Deterministic hashed bag-of-words vectors. Chroma stores no raw notes."""

import hashlib
import math
import os
import re
from datetime import datetime, timedelta
from functools import lru_cache

from . import store


def vector(text):
    values = [0.0] * 512
    for token in set(re.findall(r"\w+", text.casefold())):
        idx = int.from_bytes(
            hashlib.blake2s(token.encode(), digest_size=4).digest(), "big"
        )
        values[idx % 512] += 1
    norm = math.sqrt(sum(x * x for x in values)) or 1
    return [v / norm for v in values]


@lru_cache
def collection():
    import chromadb

    client = chromadb.HttpClient(
        host=os.getenv("CHROMA_HOST", "127.0.0.1"),
        port=int(os.getenv("CHROMA_PORT", "8000")),
    )
    return client.get_or_create_collection("reviewed_v1", embedding_function=None)


def index(run_id):
    row = store.get(run_id)
    if not row or not row["review"] or row["indexed"]:
        return
    item = row["incident"]
    collection().upsert(
        ids=[run_id],
        embeddings=[vector(item["question"])],
        metadatas=[{"service": item["service"]}],
    )
    with store.db() as c:
        c.execute("UPDATE runs SET indexed=true WHERE id=%s", (run_id,))


def recall(item, *, cutoff=None):
    at = datetime.fromisoformat(cutoff) if cutoff else None
    used = set()
    found = collection().query(
        query_embeddings=[vector(item.question)],
        where={"service": item.service},
        n_results=3,
        include=["distances"],
    )
    matches = []
    for key, distance in zip(found["ids"][0], found["distances"][0], strict=False):
        if key in used or not 0 <= distance <= 1.4:
            continue
        row = store.get(key)
        if (
            row
            and row["incident"]["service"] == item.service
            and row["review"]
            and (
                at is None
                or (
                    row["reviewed_at"]
                    and at - timedelta(days=90) <= row["reviewed_at"] < at
                )
            )
            and row["review"]["decision"] != "dismiss"
        ):
            used.add(key)
            matches.append(dict(id=key, distance=round(distance, 3), **row["review"]))
    return matches
