"""Opt in against a disposable rules-mode environment with a running worker and dispatcher."""

import os
import time
import uuid
from concurrent.futures import ThreadPoolExecutor

import httpx
import pytest

from app import store

from .test_graph import BASE

pytestmark = pytest.mark.skipif(
    "STACK_URL" not in os.environ, reason="requires isolated stack"
)


def wait(fetch, predicate):
    for _ in range(240):
        row = fetch()
        if predicate(row):
            return row
        time.sleep(0.5)
    raise AssertionError(row)


def test_journey():
    with httpx.Client(
        base_url=os.environ["STACK_URL"], trust_env=False, timeout=15
    ) as api:
        user = {"Authorization": "Bearer " + os.environ["RELAY_TOKEN"]}
        reviewer = {"Authorization": "Bearer " + os.environ["REVIEW_TOKEN"]}
        incident = {
            **BASE,
            "service": "cart-" + uuid.uuid4().hex[:8],
            "errors": 60,
            "deploy_minutes_ago": 14,
            "onset_minutes_ago": 6,
        }
        assert api.get("/runs").status_code == 401

        def submit(key, body):
            return api.post(
                "/runs", headers={**user, "Idempotency-Key": key}, json=body
            )

        key = uuid.uuid4().hex
        assert submit(key, dict(incident, errors=2000)).status_code == 422
        with ThreadPoolExecutor(6) as pool:
            ids = list(pool.map(lambda _: submit(key, incident).json()["id"], range(6)))
        assert len(set(ids)) == 1
        assert submit(key, BASE).status_code == 409
        path = "/runs/" + ids[0]

        def fetch():
            return api.get(path, headers=user).json()

        row = wait(fetch, lambda r: r["status"] == "review")
        assert (
            row["report"]["decision"] == "rollback_review"
            and len(row["report"]["reasons"]) == 1
        ), row
        review = {
            "decision": "investigate",
            "note": "Compare canary traces before any rollback.",
        }
        assert api.post(path + "/review", headers=user, json=review).status_code == 401
        with ThreadPoolExecutor(4) as pool:
            codes = list(
                pool.map(
                    lambda _: (
                        api.post(
                            path + "/review", headers=reviewer, json=review
                        ).status_code
                    ),
                    range(4),
                )
            )
        assert sorted(codes) == [200, 409, 409, 409]
        assert wait(fetch, lambda r: r["indexed"])["review"] == review
        for service, expected in [
            (incident["service"], 1),
            ("other-" + uuid.uuid4().hex[:6], 0),
        ]:
            rid = submit(
                uuid.uuid4().hex, dict(BASE, service=service, errors=30)
            ).json()["id"]
            result = wait(
                lambda rid=rid: api.get("/runs/" + rid, headers=user).json(),
                lambda r: r["status"] == "completed",
            )
            history = next(
                r for r in result["report"]["results"] if r["role"] == "history"
            )
            if os.getenv("RELAY_PROBE_BUDGET"):
                assert result["report"]["routing"]["spent"] == 2
            assert len(history["fact"]["matches"]) == expected
            if expected:
                assert history["fact"]["matches"][0]["id"] == ids[0]


def test_fencing():
    rid = uuid.uuid4().hex
    with store.db() as c:
        import json

        c.execute(
            "INSERT INTO runs (id,request_key,incident,due) VALUES (%s,%s,%s,now()+interval '1 hour')",
            (rid, rid, json.dumps(BASE)),
        )
    original = store.claim(rid)
    assert original and not store.claim(rid)
    with store.db() as c:
        c.execute(
            "UPDATE runs SET expires=now()-interval '1 second' WHERE id=%s", (rid,)
        )
    assert not store.finish(original, {"status": "completed"}, 41)
    replacement = store.claim(rid)
    assert replacement["attempts"] == 2
    assert not store.finish(original, {"status": "review"}, 42)
    assert store.finish(replacement, {"status": "review"}, 43)
    assert store.resolve(rid, {"decision": "dismiss", "note": "Lease test fixture"})


def test_watch_race_and_handoff():
    from .test_sequential import batch

    token = {"Authorization": "Bearer " + os.environ["RELAY_TOKEN"]}
    path = "/watches/" + uuid.uuid4().hex
    with httpx.Client(
        base_url=os.environ["STACK_URL"], trust_env=False, timeout=20
    ) as api:

        def send(item):
            return api.post(path + "/batches", json=item.model_dump(), headers=token)

        assert api.get(path).status_code == 401
        assert send(batch(2)).status_code == 409
        assert send(batch(1)).json()["action"] == "collect"
        assert send(batch(1, e=1)).status_code == 409
        with ThreadPoolExecutor(5) as pool:
            replies = list(pool.map(lambda _: send(batch(2, e=12)).json(), range(5)))
        assert len({r["runs"]["release_review"] for r in replies}) == 1
        assert send(batch(3)).status_code == 409
        state = api.get(path, headers=token).json()
        assert state["closed"] and state["first_crossing"] == 2
        run_path = "/runs/" + state["runs"]["release_review"]
        row = wait(
            lambda: api.get(run_path, headers=token).json(),
            lambda r: r["status"] == "review",
        )
        assert row["report"]["decision"] == "rollback_review"
        assert any(r["fact"].get("sequential") for r in row["report"]["results"])


def test_separate_service_alarm():
    from .test_sequential import batch

    token = {"Authorization": "Bearer " + os.environ["RELAY_TOKEN"]}
    with httpx.Client(
        base_url=os.environ["STACK_URL"], trust_env=False, headers=token
    ) as api:
        path = "/watches/" + uuid.uuid4().hex + "/batches"
        state = api.post(path, json=batch(1, f=40).model_dump()).json()
        assert state["action"] == "service_review" and not state["closed"]
        rid = state["runs"]["service_review"]
        state = api.post(path, json=batch(2, f=45).model_dump()).json()
        assert state["runs"] == {"service_review": rid}
        row = wait(
            lambda: api.get("/runs/" + rid).json(), lambda r: r["status"] == "review"
        )
        assert row["report"]["decision"] == "investigate"


def test_contention():
    """Race a lease and genuinely conflicting decisions on an isolated run."""
    from psycopg.types.json import Jsonb

    rid = uuid.uuid4().hex
    with store.db() as c:
        c.execute(
            "INSERT INTO runs (id,request_key,incident,due) VALUES (%s,%s,%s,now()+interval '1 hour')",
            (rid, rid, Jsonb(BASE)),
        )
    with ThreadPoolExecutor(12) as pool:
        winners = [r for r in pool.map(store.claim, [rid] * 48) if r]
        assert len(winners) == 1
        row = winners[0]
        assert store.finish(row, {"status": "review"}, 1)
        assert not store.finish(row, {"status": "completed"}, 1)
        choices = [
            {"decision": d, "note": f"Contender {i}"}
            for i, d in enumerate(["investigate", "dismiss", "monitor"] * 16)
        ]
        accepted = list(pool.map(lambda v: store.resolve(rid, v), choices))
        assert sum(accepted) == 1
        assert store.get(rid)["review"] == choices[accepted.index(1)]
