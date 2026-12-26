# Ablation study · Can aggregate monitoring hide a bad rollout?

The intervention is giving the policy a matched canary and stable breakdown. We hold total volume, observed failures, deployment timing, latency and thresholds fixed within each pair. This isolates a tool and its decision rule. The experiment uses no model calls.

Run `python study.py` under Python 3.12. [Raw counts](study.json) are checked in and compared during testing. Seed 701 generates 250 independent binomial samples per cell, four canary allocations and four response distributions. Each window contains 10,000 requests with 320 ms p95 and symptom onset nine minutes after deployment. This deliberately favors the aggregate baseline when errors cross 2%, because the temporal association qualifies every breach for review.

| Canary requests | Healthy | Small shift | Large shift | Shared outage |
| ---: | ---: | ---: | ---: | ---: |
| 50 | 0 → 250 | 0 → 250 | 0 → 250 | 250 → 250 |
| 100 | 0 → 4 | 0 → 171 | 0 → 250 | 250 → 250 |
| 500 | 0 → 0 | 0 → 229 | 0 → 250 | 250 → 250 |
| 2,000 | 0 → 0 | 0 → 249 | 250 → 250 | 250 → 250 |

Cells show aggregate → enhanced human reviews out of 250. Healthy, small and large shifts use 0.5% stable traffic failure probability and 0.5%, 3.5% and 15% canary probability respectively. Shared outages use 6% for both.

## How to interpret the comparison

- At 50 requests, all 1,000 windows go to review for sparse evidence. None meets the release-specific test. Counting these as successful diagnoses would overstate performance.
- At 100 requests, sampling variation triggered four unnecessary reviews out of 250 healthy windows. Large regressions are easier to distinguish.
- All shared outages trigger review under both policies. The release-specific rule also fires in 11 shared-outage windows across the entire grid, despite identical underlying rates. Attribution needs independent evidence.
- Each Wilson interval describes one proportion. Their non-overlap plus an absolute effect-size threshold is a conservative heuristic. It does not give a calibrated confidence score for the difference or for causality.

## Before deployment

Compare against temporally held-out incidents, stratify by request type and region, and model correlated retries. Repeated inspection of overlapping windows changes false-alarm behavior. Set minimum traffic and escalation cost with the on-call team. Compare policy-only, one-model and multi-agent explanations under blinded human review before making claims about LLM value.
