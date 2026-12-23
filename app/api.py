import os
import secrets
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi import Path as RoutePath
from fastapi.responses import FileResponse

from . import store, watches
from .domain import Incident, Review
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
        if not secrets.compare_digest(
            authorization.encode(), ("Bearer " + os.environ[name]).encode()
        ):
            raise HTTPException(401, "Invalid access token")

    return Depends(check)


@app.get("/", include_in_schema=False)
def desk():
    return FileResponse(Path(__file__).with_name("index.html"))


@app.get("/replay", include_in_schema=False)
def replay():
    return FileResponse(Path(__file__).with_name("replay.html"))


@app.post("/runs", status_code=202, dependencies=[require("RELAY_TOKEN")])
def create(item: Incident, idempotency_key: str = Header(min_length=1, max_length=100)):
    key = store.submit(idempotency_key, item.model_dump())
    if not key:
        raise HTTPException(409, "Key already used with different input")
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


@app.post("/runs/{key}/review", dependencies=[require("REVIEW_TOKEN")])
def review(key: str, item: Review):
    if not store.resolve(key, item.model_dump()):
        raise HTTPException(409, "Run is not awaiting review")
    return {"id": key, "status": "completed"}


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
