import os
import secrets
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi import Path as RoutePath
from fastapi.responses import FileResponse, PlainTextResponse

from . import audit, store, watches
from .domain import Incident, Review
from .observe import prometheus
from .sequential import Batch


@asynccontextmanager
async def lifespan(app):
    keys = [os.environ[k] for k in ("RELAY_TOKEN", "REVIEW_TOKEN")]
    if min(map(len, keys)) < 16 or keys[0] == keys[1]:
        raise RuntimeError("Set two different tokens (16+ characters)")
    store.init()
    yield


app = FastAPI(title="Relay incident desk", lifespan=lifespan)


def require(name):
    def check(authorization: str = Header(default="")):
        expected = ("Bearer " + os.environ[name]).encode()
        got = authorization.encode()
        if len(got) != len(expected) or not secrets.compare_digest(got, expected):
            raise HTTPException(401, "Invalid access token")

    return Depends(check)


@app.get("/", include_in_schema=False)
def desk():
    return FileResponse(Path(__file__).with_name("index.html"))


@app.get("/replay", include_in_schema=False)
def replay():
    return FileResponse(Path(__file__).with_name("replay.html"))


@app.get("/metrics", include_in_schema=False)
def metrics():
    return PlainTextResponse(prometheus(), media_type="text/plain")


@app.post("/runs", status_code=202, dependencies=[require("RELAY_TOKEN")])
def create(item: Incident, idempotency_key: str = Header(min_length=1, max_length=100)):
    key = store.submit(idempotency_key, item.model_dump())
    if not key:
        raise HTTPException(409, "Key already used with different input")
    try:
        audit.record(key, "operator", "submit", {"service": item.service})
    except Exception:
        pass
    return {"id": key}


@app.get("/runs", dependencies=[require("RELAY_TOKEN")])
def recent():
    return store.recent()


@app.get("/runs/{key}", dependencies=[require("RELAY_TOKEN")])
def read(key: str):
    row = store.get(key)
    if not row:
        raise HTTPException(404, "Unknown run")
    return {
        k: v
        for k, v in row.items()
        if k not in ("lease", "request_key", "due", "expires")
    }


@app.get("/runs/{key}/audit", dependencies=[require("RELAY_TOKEN")])
def run_audit(key: str):
    if not store.get(key):
        raise HTTPException(404, "Unknown run")
    return audit.history(key)


@app.post("/runs/{key}/review", dependencies=[require("REVIEW_TOKEN")])
def review(key: str, item: Review):
    row = store.get(key)
    if not row:
        raise HTTPException(404, "Unknown run")
    payload = item.model_dump(exclude_unset=True)
    changed = (
        store.begin_resume(key, payload)
        if row.get("interrupt")
        else store.resolve(key, payload)
    )
    if not changed:
        raise HTTPException(409, "Run is not awaiting review")
    try:
        audit.record(key, "reviewer", item.action, payload)
    except Exception:
        pass
    return {"id": key, "status": "resuming" if row.get("interrupt") else "completed"}


@app.post("/watches/{key}/batches", dependencies=[require("RELAY_TOKEN")])
def append_batch(batch: Batch, key: str = RoutePath(pattern=r"^[a-zA-Z0-9_-]{1,64}$")):
    try:
        return watches.append(key, batch)
    except watches.Conflict as exc:
        raise HTTPException(409, str(exc)) from exc


@app.get("/watches/{key}", dependencies=[require("RELAY_TOKEN")])
def watch_state(key: str):
    state = watches.read(key)
    if not state:
        raise HTTPException(404, "Unknown watch")
    return state


@app.get("/observatory", include_in_schema=False)
def observatory():
    return FileResponse(Path(__file__).with_name("watch.html"))
