"""Input contracts and pure, reproducible incident tools."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, model_validator

Role = Literal["telemetry", "changes", "history", "release", "rca"]
Decision = Literal["monitor", "investigate", "rollback_review"]
ReviewAction = Literal["approve", "reject", "redirect", "context"]


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, strict=True)


class Incident(Strict):
    service: str = Field(pattern=r"^[a-z][a-z0-9-]{0,47}$")
    question: str = Field(min_length=5, max_length=800)
    requests: int = Field(ge=0, le=10**9)
    errors: int = Field(ge=0)
    p95_ms: int | None = Field(default=None, ge=0, le=3600000)
    canary_requests: int | None = Field(default=None, ge=1)
    canary_errors: int | None = Field(default=None, ge=0)
    deploy_minutes_ago: int | None = Field(default=None, ge=0, le=525600)
    onset_minutes_ago: int | None = Field(default=None, ge=0, le=525600)
    metrics: dict[str, dict[str, int]] | None = None

    @model_validator(mode="after")
    def check_counts(self):
        if self.errors > self.requests:
            raise ValueError("errors cannot exceed requests")
        n, e = self.canary_requests, self.canary_errors
        if (n is None) != (e is None):
            raise ValueError("Provide both canary counts")
        if n is not None and (
            n >= self.requests or e > n or not 0 <= self.errors - e <= self.requests - n
        ):
            raise ValueError(
                "Canary and stable cohorts must be nonempty and consistent with totals"
            )
        if self.metrics is not None:
            if not 1 <= len(self.metrics) <= 32:
                raise ValueError("Provide 1 to 32 service metric rows")
            for name, row in self.metrics.items():
                if not name.isascii() or not name.replace("-", "").isalnum():
                    raise ValueError("Use short alphanumeric service names in metrics")
                if set(row) - {"error_ppm", "latency_ms", "cpu_ppm"} or not row:
                    raise ValueError(
                        "Metric rows need error_ppm, latency_ms or cpu_ppm"
                    )
                if any(type(v) is not int or v < 0 for v in row.values()):
                    raise ValueError("Metric values must be nonnegative integers")
        return self


class Review(Strict):
    decision: Decision | Literal["dismiss"]
    note: str = Field(min_length=8, max_length=500)
    action: ReviewAction = "approve"
    context: str | None = Field(default=None, max_length=500)


class ModelOutput(Strict):
    # Only the SDK adapter can attach usage. Model-supplied extras are rejected.
    _usage: dict | None = PrivateAttr(default=None)


class Plan(ModelOutput):
    tasks: dict[Role, str] = Field(min_length=1, max_length=6)
    unsure: bool


class Assessment(ModelOutput):
    fact_id: str
    finding: Literal[
        "incomplete",
        "breach",
        "within_limits",
        "timing_link",
        "no_timing_link",
        "prior_cases",
        "no_match",
        "release_review",
        "service_review",
        "insufficient_review",
        "no_release_trigger",
        "ranked",
        "unranked",
    ]
    unsure: bool


class Verdict(ModelOutput):
    decision: Decision
    citations: list[str] = Field(min_length=1, max_length=6)
    unsure: bool


def telemetry(i):
    rate = i.errors / i.requests if i.requests else None
    high = (rate is not None and rate >= 0.02) or (i.p95_ms or 0) >= 750
    incomplete = i.requests < 100 or i.p95_ms is None
    percent = f"{rate:.2%}" if rate is not None else "unknown"
    return {
        "id": "T1",
        "high": high,
        "incomplete": incomplete,
        "text": f"{i.errors}/{i.requests} errors ({percent}), p95 {i.p95_ms if i.p95_ms is not None else 'unknown'} ms.",
    }


def changes(i):
    delta = None
    if i.deploy_minutes_ago is not None and i.onset_minutes_ago is not None:
        delta = i.deploy_minutes_ago - i.onset_minutes_ago
    linked = delta is not None and 0 <= delta <= 30
    detail = (
        "Timing unavailable."
        if delta is None
        else f"Onset {abs(delta)} min {'after' if delta >= 0 else 'before'} deployment."
    )
    return {
        "id": "C1",
        "linked": linked,
        "text": detail + " Timing alone cannot establish cause.",
    }


def policy(facts):
    by_id = {f["id"]: f for f in facts}
    t = by_id["T1"]
    reasons = []
    if t["incomplete"]:
        reasons.append("Need at least 100 requests and a p95 measurement.")
    release = by_id.get("R1", {})
    if release.get("sequential"):
        if release["action"] == "release_review":
            return "rollback_review", [
                "Sequential release evidence crossed the review boundary."
            ]
        return "investigate", [
            "Review the service alarm or insufficient evidence independently of release attribution."
        ]
    if release.get("thin"):
        reasons.append("Need at least 100 requests in each release cohort.")
    if release.get("regression"):
        reasons.append("Canary error gap meets the release review criteria.")
        return "rollback_review", reasons
    if t["high"] and by_id.get("C1", {}).get("linked"):
        reasons.append("Potential release impact requires human authorization.")
        return "rollback_review", reasons
    if t["high"] or t["incomplete"] or reasons:
        return "investigate", reasons
    return "monitor", reasons


def observation(fact):
    """Derive the only finding consistent with a tool's typed fields."""
    if fact["id"] == "T1":
        return (
            "incomplete"
            if fact["incomplete"]
            else "breach"
            if fact["high"]
            else "within_limits"
        )
    if fact["id"] == "C1":
        return "timing_link" if fact["linked"] else "no_timing_link"
    if fact["id"] == "H1":
        return "prior_cases" if fact["matches"] else "no_match"
    if fact["id"] == "A1":
        return "ranked" if fact.get("ranking") else "unranked"
    if fact["id"] == "R1":
        if fact.get("sequential"):
            return fact["action"]
        return (
            "incomplete"
            if fact["thin"]
            else "release_review"
            if fact["regression"]
            else "no_release_trigger"
        )
    raise ValueError("Unknown evidence")
