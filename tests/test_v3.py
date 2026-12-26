import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from app.domain import Assessment, Verdict
from app.graph import build
from build_lab import build as lab
from orchestration_bench import ITEM, Script, faults


def test_injected_failures():
    results = faults()
    assert results.pop("none")["status"] == "completed"
    assert len(results) == 11
    for name, row in results.items():
        assert row["status"] == "review" and row["reasons"], name
    assert results["unsupported_claim"]["proposal"] is None


def test_unsupported_diagnosis():
    with pytest.raises(ValidationError):
        Verdict(
            decision="monitor",
            citations=["T1"],
            unsure=False,
            summary="A hardware fault was confirmed.",
        )


def test_wrong_semantic_label():
    class Bad(Script):
        def ask(self, provider, contract, instruction, data):
            result = super().ask(provider, contract, instruction, data)
            if contract == Assessment and result.fact_id == "T1":
                result.finding = "breach"
            return result

    report = build(Bad(), lambda _: []).invoke({"incident": ITEM})["report"]
    assert report["status"] == "review"
    assert any("telemetry assessment failed" in s for s in report["reasons"])


def test_observatory_is_current():
    page, data = lab()
    assert page == Path("app/watch.html").read_text()
    for name in ["mix_only", "masked", "late"]:
        assert [
            json.loads(line)
            for line in Path(f"examples/{name}.jsonl").read_text().splitlines()
        ] == data["demo"][name]["batches"]
