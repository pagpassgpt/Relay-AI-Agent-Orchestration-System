import json
import threading
from io import StringIO

import pytest
from pydantic import ValidationError

from app.cohorts import compare, interval
from app.domain import Assessment, Incident, Verdict
from app.ingest import aggregate
from app.replay import ROOT, render
from study import simulate

from .test_graph import BASE, Stub, run

HEADER = "request_id,cohort,status,duration_ms\n"
CASE = {
    "requests": 10000,
    "errors": 150,
    "canary_requests": 500,
    "canary_errors": 100,
    "deploy_minutes_ago": 18,
    "onset_minutes_ago": 9,
}


def test_wilson():
    assert interval(0, 100) == pytest.approx((0, 0.0369934982))
    assert interval(100, 100) == pytest.approx((0.9630065018, 1))
    assert interval(50, 100) == pytest.approx((0.40383153, 0.59616847))


@pytest.mark.parametrize(
    "n,e",
    [(None, 2), (20, None), (0, 0), (1000, 1), (20, 21), (2, 2), (3, -1), (True, 1)],
)
def test_invalid_cohorts(n, e):
    with pytest.raises(ValidationError):
        Incident(**BASE, canary_requests=n, canary_errors=e)


@pytest.mark.parametrize(
    "n,e,flag",
    [(10000, 199, False), (10000, 200, True), (10000, 201, True), (99, 30, False)],
)
def test_gap_boundary(n, e, flag):
    item = Incident(
        **{
            **BASE,
            "requests": n + 10000,
            "errors": e,
            "canary_requests": n,
            "canary_errors": e,
        }
    )
    assert compare(item)["regression"] == flag


def test_small_canary_and_overlap():
    assert (
        run(requests=1000, errors=3, canary_requests=20, canary_errors=2)["status"]
        == "review"
    )
    assert not compare(
        Incident(
            **{
                **BASE,
                "errors": 12,
                "requests": 200,
                "canary_requests": 100,
                "canary_errors": 7,
            }
        )
    )["regression"]


def test_hidden_failure():
    with (ROOT / "examples/checkout.csv").open() as file:
        i = aggregate(file, "checkout", "Evaluate deployment", 18, 9)
    assert (i.requests, i.errors, i.canary_requests, i.canary_errors, i.p95_ms) == (
        10000,
        150,
        500,
        100,
        384,
    )
    assert run(**CASE)["decision"] == "rollback_review"
    assert (
        run(**{k: v for k, v in CASE.items() if not k.startswith("canary")})["decision"]
        == "monitor"
    )


@pytest.mark.parametrize(
    "rows",
    [
        "",
        "a,stable,200,1",
        "a,stable,200,1\na,canary,500,2",
        "a,other,200,3",
        "a,stable,600,1",
        "a,stable,200,-1",
        "a,stable,200",
        "a,stable,200,1,extra",
    ],
)
def test_csv_errors(rows):
    with pytest.raises(ValueError):
        aggregate(StringIO(HEADER + rows), "web", "Review deployment")


def test_four_way_fanout():
    class Four(Stub):
        def ask(self, provider, contract, instruction, data):
            if contract == Verdict:
                assert len(data["results"]) == 4
                return Verdict(
                    decision="rollback_review",
                    unsure=False,
                    citations=["C1", "R1", "T1", "H1"],
                )
            if contract == Assessment:
                assert provider == "anthropic"
            return super().ask(provider, contract, instruction, data)

    report = run(Four(barrier=threading.Barrier(4)), **CASE)
    assert report["proposal"] and len(report["reasons"]) == 1
    assert all(r["interpretation"] for r in report["results"])


def test_replay_is_current():
    assert render() == (ROOT / "app/replay.html").read_text()


def test_study_is_current():
    assert simulate() == json.loads((ROOT / "docs/study.json").read_text())
