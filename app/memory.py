"""Hybrid lexical + dense retrieval. Chroma stores vectors, never raw notes."""

import hashlib
import math
import os
import re
from datetime import datetime, timedelta
from functools import lru_cache

from . import store

DIM = 256


def vector(text):
    values = [0.0] * 512
    for token in set(re.findall(r"\w+", text.casefold())):
        idx = int.from_bytes(
            hashlib.blake2s(token.encode(), digest_size=4).digest(), "big"
        )
        values[idx % 512] += 1
    norm = math.sqrt(sum(x * x for x in values)) or 1
    return [v / norm for v in values]


def dense(text):
    values = [0.0] * DIM
    folded = text.casefold()
    tokens = re.findall(r"\w+", folded)
    grams = tokens + [folded[i : i + 3] for i in range(max(0, len(folded) - 2))]
    for gram in grams:
        digest = hashlib.blake2s(gram.encode(), digest_size=8).digest()
        idx = int.from_bytes(digest[:4], "big") % DIM
        sign = 1.0 if digest[4] % 2 == 0 else -1.0
        values[idx] += sign
    norm = math.sqrt(sum(x * x for x in values)) or 1
    return [v / norm for v in values]


def embed(text):
    mode = os.getenv("RELAY_EMBEDDING", "hybrid")
    if mode == "openai" and os.getenv("OPENAI_API_KEY"):
        return _openai(text)
    if mode == "local":
        local = _local(text)
        if local is not None:
            return local
    return dense(text)


def _openai(text):
    from openai import OpenAI

    client = OpenAI(timeout=15, max_retries=1)
    model = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")
    row = client.embeddings.create(model=model, input=text).data[0].embedding
    return _fit(row)


def _local(text):
    try:
        from sentence_transformers import SentenceTransformer
    except Exception:
        return None
    model = SentenceTransformer(os.getenv("RELAY_ST_MODEL", "all-MiniLM-L6-v2"))
    return _fit(model.encode(text).tolist())


def _fit(values):
    fitted = [0.0] * DIM
    for index, value in enumerate(values):
        fitted[index % DIM] += float(value)
    norm = math.sqrt(sum(x * x for x in fitted)) or 1
    return [v / norm for v in fitted]


def rrf(rankings, k=60):
    scores = {}
    for ranking in rankings:
        for rank, key in enumerate(ranking, 1):
            scores[key] = scores.get(key, 0.0) + 1.0 / (k + rank)
    return [
        key for key, _ in sorted(scores.items(), key=lambda item: (-item[1], item[0]))
    ]


@lru_cache
def collection():
    import chromadb

    client = chromadb.HttpClient(
        host=os.getenv("CHROMA_HOST", "127.0.0.1"),
        port=int(os.getenv("CHROMA_PORT", "8000")),
    )
    return client.get_or_create_collection("reviewed_v2", embedding_function=None)


def index(run_id):
    row = store.get(run_id)
    if not row or not row["review"] or row["indexed"]:
        return
    item = row["incident"]
    collection().upsert(
        ids=[run_id],
        embeddings=[embed(item["question"] + " " + item["service"])],
        metadatas=[{"service": item["service"], "lexical": item["question"][:200]}],
    )
    with store.db() as c:
        c.execute("UPDATE runs SET indexed=true WHERE id=%s", (run_id,))


def recall(item, *, cutoff=None):
    at = datetime.fromisoformat(cutoff) if cutoff else None
    found = collection().query(
        query_embeddings=[embed(item.question + " " + item.service)],
        where={"service": item.service},
        n_results=8,
        include=["distances", "metadatas"],
    )
    dense_ids = list(found["ids"][0])
    lexical = sorted(
        dense_ids,
        key=lambda key: _lexical(item.question, _meta(found, key).get("lexical", "")),
        reverse=True,
    )
    fused = rrf([dense_ids, lexical])
    matches = []
    used = set()
    distances = dict(zip(found["ids"][0], found["distances"][0], strict=False))
    for key in fused:
        if len(matches) == 3:
            break
        distance = distances.get(key, 9)
        if key in used or not 0 <= distance <= 1.6:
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


def _meta(found, key):
    ids = found["ids"][0]
    metas = found.get("metadatas", [[]])[0]
    if key in ids and metas:
        return metas[ids.index(key)] or {}
    return {}


def _lexical(query, document):
    left = set(re.findall(r"\w+", query.casefold()))
    right = set(re.findall(r"\w+", document.casefold()))
    if not left or not right:
        return 0.0
    return len(left & right) / len(left | right)
