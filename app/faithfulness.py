"""Strict citation and claim grounding against a run's retrieved evidence."""

import re

from .domain import observation

FACT_ID = re.compile(r"\b([TCRHA]\d)\b")
CLAIMISH = re.compile(
    r"\b(error|errors|canary|latency|p95|rollback|breach|healthy|regression|cause)\b",
    re.I,
)


def registry_from_report(report):
    facts = {}
    for row in report.get("results") or []:
        fact = row.get("fact") or {}
        if fact.get("id"):
            facts[fact["id"]] = fact
    for key, fact in (report.get("evidence_facts") or {}).items():
        facts[key] = fact
    return facts


def _supported(claim, fact):
    text = (claim or "").lower().replace("_", " ")
    try:
        expected = observation(fact).replace("_", " ")
    except Exception:
        expected = ""
    if expected and expected in text:
        return True
    blob = " ".join(
        str(fact.get(key, "")) for key in ("text", "finding", "lead", "action", "id")
    ).lower()
    if fact.get("id") == "T1":
        if "within" in text and fact.get("high"):
            return False
        if "breach" in text and not fact.get("high") and not fact.get("incomplete"):
            return False
    if fact.get("id") == "R1":
        if "no release" in text and fact.get("regression"):
            return False
        if (
            "regression" in text
            and not fact.get("regression")
            and not fact.get("sequential")
        ):
            return False
    if (
        fact.get("id") == "A1"
        and fact.get("lead")
        and fact["lead"] not in text
        and "rank" not in text
    ):
        return "rank" in blob or fact["lead"] in blob
    tokens = [tok for tok in re.findall(r"[a-z0-9.]+", text) if len(tok) > 3]
    if not tokens:
        return True
    return any(tok in blob for tok in tokens) or not CLAIMISH.search(text)


def verify(report, evidence_facts=None):
    facts = dict(evidence_facts or registry_from_report(report))
    citations = []
    claims = []
    proposal = report.get("proposal") or {}
    citations.extend(proposal.get("citations") or [])
    citations.extend(report.get("citations") or [])
    for row in report.get("results") or []:
        if row.get("interpretation"):
            claims.append((row["fact"]["id"], row["interpretation"]))
        if row.get("claim"):
            claims.append((row.get("fact_id") or row["fact"]["id"], row["claim"]))
    if proposal.get("summary"):
        claims.append((None, proposal["summary"]))
    if report.get("summary") and report.get("results"):
        claims.append((None, report["summary"]))
    for fact_id, claim in claims:
        citations.extend(FACT_ID.findall(claim or ""))
        if fact_id:
            citations.append(fact_id)
    citations = [item for item in citations if item]
    report_citations = list(report.get("citations") or []) + list(
        (report.get("proposal") or {}).get("citations") or []
    )
    if not citations and not claims:
        return {"faithful": True, "reasons": []}
    reasons = []
    for fact_id in citations:
        if fact_id not in facts:
            reasons.append(f"unknown fact id {fact_id}")
    for fact_id, claim in claims:
        mentioned = FACT_ID.findall(claim or "")
        if (
            CLAIMISH.search(claim or "")
            and not mentioned
            and not fact_id
            and not report_citations
        ):
            reasons.append("uncited factual claim")
            continue
        targets = mentioned or ([fact_id] if fact_id else [])
        if not targets and CLAIMISH.search(claim or ""):
            if report_citations:
                targets = list(report_citations)
            else:
                reasons.append("uncited factual claim")
                continue
        known = []
        for target in targets:
            fact = facts.get(target)
            if fact is None:
                reasons.append(f"unknown fact id {target}")
            else:
                known.append(fact)
        if known and not any(_supported(claim, fact) for fact in known):
            reasons.append(
                "unsupported claim for " + ",".join(fact["id"] for fact in known)
            )
    return {"faithful": not reasons, "reasons": sorted(set(reasons))}
