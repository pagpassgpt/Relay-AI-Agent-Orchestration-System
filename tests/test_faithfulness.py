from app.faithfulness import verify

T1 = {
    "id": "T1",
    "high": True,
    "incomplete": False,
    "text": "60/1000 errors (6.00%), p95 920 ms.",
}
R1 = {
    "id": "R1",
    "thin": False,
    "regression": True,
    "text": "Canary 100/500 (20.00%) vs stable 50/9500 (0.53%). Release discrepancy.",
}


def test_unknown_fact_id_is_unfaithful():
    report = {
        "results": [{"fact": T1, "interpretation": "breach"}],
        "proposal": {
            "citations": ["Z9"],
            "summary": "[Z9] the database team confirmed a hardware issue.",
        },
    }
    out = verify(report, {"T1": T1})
    assert out["faithful"] is False
    assert any("Z9" in reason for reason in out["reasons"])


def test_contradicting_claim_on_real_id_is_unfaithful():
    report = {
        "results": [
            {
                "fact": T1,
                "interpretation": "within limits and healthy",
            }
        ],
        "citations": ["T1"],
    }
    out = verify(report, {"T1": T1})
    assert out["faithful"] is False


def test_grounded_claim_is_faithful():
    report = {
        "results": [
            {"fact": T1, "interpretation": "breach"},
            {"fact": R1, "interpretation": "release review"},
        ],
        "proposal": {
            "citations": ["T1", "R1"],
            "summary": "[T1] 60/1000 errors (6.00%), p95 920 ms.",
        },
        "citations": ["T1", "R1"],
    }
    out = verify(report, {"T1": T1, "R1": R1})
    assert out["faithful"] is True


def test_uncited_factual_claim_is_unfaithful():
    report = {
        "results": [{"fact": T1}],
        "summary": "The canary regression is confirmed and checkout is healthy.",
    }
    out = verify(report, {"T1": T1})
    assert out["faithful"] is False
    assert any("uncited" in reason for reason in out["reasons"])
