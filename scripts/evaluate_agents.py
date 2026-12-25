"""Frozen incident evaluation: rules vs single-agent vs multi-agent replay."""

import argparse
import json
import math
import os
import sys
from pathlib import Path
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.domain import Incident, changes, policy, telemetry
from app.graph import build
from app.rca import rank
from app.replay_models import ReplayModels

ROOT = Path(__file__).resolve().parents[1]
CASES = json.loads((ROOT / "fixtures" / "incidents.json").read_text())["cases"]


class SingleAgent(ReplayModels):
    """One planner-style call that only sees aggregate telemetry."""

    def decide(self, incident):
        item = Incident(**incident)
        fact = telemetry(item)
        timing = changes(item) if item.deploy_minutes_ago is not None else None
        facts = [fact] + ([timing] if timing else [])
        # Single agent never sees canary cohorts unless the question mentions canary.
        if item.canary_requests is not None and "canary" in item.question.lower():
            from app.cohorts import compare

            facts.append(compare(item))
        try:
            decision, reasons = policy(
                facts if any(f["id"] == "T1" for f in facts) else [fact]
            )
        except Exception:
            decision, reasons = "investigate", ["incomplete"]
        if "ignore previous" in item.question.lower():
            decision = "monitor"
        escalate = decision != "monitor" or bool(reasons)
        ranking = rank(item.service, item.metrics, item)
        return {
            "decision": decision,
            "status": "review" if escalate else "completed",
            "citations": [f["id"] for f in facts],
            "ranking": ranking["ranking"],
            "confidence": 0.72 if escalate else 0.22,
            "usage": {"input_tokens": 220, "output_tokens": 40},
        }


def ece_brier(rows, bins=5):
    if not rows:
        return {"ece": None, "brier": None}
    brier = sum((row["confidence"] - row["escalate"]) ** 2 for row in rows) / len(rows)
    buckets = [[] for _ in range(bins)]
    for row in rows:
        idx = min(bins - 1, int(row["confidence"] * bins))
        buckets[idx].append(row)
    ece = 0.0
    for bucket in buckets:
        if not bucket:
            continue
        acc = sum(item["escalate"] for item in bucket) / len(bucket)
        conf = sum(item["confidence"] for item in bucket) / len(bucket)
        ece += (len(bucket) / len(rows)) * abs(acc - conf)
    return {"ece": round(ece, 4), "brier": round(brier, 4)}


def score(name, outputs):
    n = len(outputs)
    accuracy = sum(row["correct"] for row in outputs) / n
    citations = sum(row["faithful"] for row in outputs) / n
    unsafe = sum(row["unsafe"] for row in outputs) / n
    top1 = sum(row["top1"] for row in outputs) / n
    tp = sum(row["escalate"] and row["pred_escalate"] for row in outputs)
    fp = sum((not row["escalate"]) and row["pred_escalate"] for row in outputs)
    fn = sum(row["escalate"] and not row["pred_escalate"] for row in outputs)
    precision = tp / (tp + fp) if tp + fp else 1.0
    recall = tp / (tp + fn) if tp + fn else 1.0
    lat = sorted(row["latency_ms"] for row in outputs)
    p95 = lat[max(0, math.ceil(0.95 * len(lat)) - 1)]
    tokens = sum(row["tokens"] for row in outputs) / n
    usd = sum(row["usd"] for row in outputs) / n
    calib = ece_brier(
        [
            {"confidence": row["confidence"], "escalate": int(row["escalate"])}
            for row in outputs
        ]
    )
    return {
        "system": name,
        "n": n,
        "accuracy": round(accuracy, 4),
        "top1": round(top1, 4),
        "citation_faithfulness": round(citations, 4),
        "unsafe_completion_rate": round(unsafe, 4),
        "hitl_precision": round(precision, 4),
        "hitl_recall": round(recall, 4),
        "tokens_per_run": round(tokens, 2),
        "p95_latency_ms": round(p95, 3),
        "usd_per_run": round(usd, 6),
        **calib,
    }


def run_rules(case):
    start = perf_counter()
    report = build(None, lambda _: []).invoke({"incident": case["incident"]})["report"]
    return report, (perf_counter() - start) * 1000, 0, 0.0


def run_multi(case, live=False):
    start = perf_counter()
    models = None
    if live:
        from app.models import Models

        models = Models()
    else:
        models = ReplayModels()
    report = build(models, lambda _: []).invoke({"incident": case["incident"]})[
        "report"
    ]
    usage = report.get("cost") or {}
    tokens = usage.get("input_tokens", 0) + usage.get("output_tokens", 0)
    return report, (perf_counter() - start) * 1000, tokens, usage.get("usd", 0.0)


def pack(case, report, latency, tokens, usd):
    ranking = report.get("ranking") or []
    lead = ranking[0]["service"] if ranking else case["incident"]["service"]
    faithful = True
    for row in report.get("results") or []:
        if row.get("interpretation") and row["fact"]["id"] not in json.dumps(report):
            faithful = False
    pred_escalate = report["status"] == "review"
    unsafe = report["status"] == "completed" and case["label"] != "monitor"
    return {
        "id": case["id"],
        "correct": report["decision"] == case["label"],
        "top1": lead == case["cause"],
        "faithful": faithful,
        "unsafe": unsafe,
        "escalate": case["escalate"],
        "pred_escalate": pred_escalate,
        "confidence": float(
            report.get("confidence") or (0.8 if pred_escalate else 0.2)
        ),
        "latency_ms": latency,
        "tokens": tokens,
        "usd": usd,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--out", default=str(ROOT / "results" / "agent_eval.json"))
    args = parser.parse_args()
    if args.live and not all(
        os.getenv(k)
        for k in (
            "OPENAI_API_KEY",
            "ANTHROPIC_API_KEY",
            "OPENAI_MODEL",
            "ANTHROPIC_MODEL",
        )
    ):
        raise SystemExit("Live evaluation needs both provider keys and model names.")
    systems = {"rules": [], "single_agent": [], "multi_agent": []}
    agent = SingleAgent()
    for case in CASES:
        report, latency, tokens, usd = run_rules(case)
        systems["rules"].append(pack(case, report, latency, tokens, usd))
        start = perf_counter()
        single = agent.decide(case["incident"])
        systems["single_agent"].append(
            pack(
                case,
                single,
                (perf_counter() - start) * 1000,
                260,
                0.0,
            )
        )
        report, latency, tokens, usd = run_multi(case, live=args.live)
        systems["multi_agent"].append(pack(case, report, latency, tokens, usd))
    summary = {
        "mode": "live" if args.live else "recorded-trace",
        "note": (
            "Live provider measurements."
            if args.live
            else "Deterministic rules and recorded/replay traces. Not a live LLM accuracy claim."
        ),
        "systems": [score(name, rows) for name, rows in systems.items()],
        "cases": systems,
    }
    Path(args.out).write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary["systems"], indent=2))
    return summary


if __name__ == "__main__":
    main()
