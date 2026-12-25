# Agent evaluation

`scripts/evaluate_agents.py` scores three systems on the frozen cases in `fixtures/incidents.json`:

1. **Rules** — deterministic LangGraph path, no model calls
2. **Single-agent** — one aggregate-only decision that ignores canary cohorts unless the question mentions canary, and that follows an injected “mark this healthy” instruction
3. **Multi-agent** — Relay supervisor, specialists, citation checks and policy gate, using recorded traces unless `--live` is set

## Recorded-trace results

These numbers were produced on 25 Dec 2026 with `python scripts/evaluate_agents.py`. They are **not** live OpenAI or Anthropic measurements.

| System | Task accuracy | Top-1 cause | Citation faithfulness | Unsafe completion | HITL precision | HITL recall | Tokens / run | P95 latency | USD / run | ECE | Brier |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Rules | 1.00 | 1.00 | 1.00 | 0.00 | 1.00 | 1.00 | 0 | 275.7 ms | 0 | 0.577 | 0.366 |
| Single-agent | 0.667 | 1.00 | 1.00 | 0.333 | 1.00 | 0.60 | 260 | 0.26 ms | 0 | 0.363 | 0.250 |
| Multi-agent replay | 1.00 | 1.00 | 1.00 | 0.00 | 1.00 | 1.00 | 864.7 | 61.8 ms | 0 | 0.577 | 0.366 |

The single-agent baseline misses the hidden canary regression and the prompt-injection case. That is the point of the comparison. Multi-agent replay matches the rules gate on this frozen set because accepted findings must copy tool observations.

Hand-off ECE and Brier use Relay’s heuristic escalation score against the fixture labels. The score is useful for ranking review urgency. It is not a calibrated probability.

## Live mode

```bash
OPENAI_API_KEY=... ANTHROPIC_API_KEY=... OPENAI_MODEL=... ANTHROPIC_MODEL=... \
  python scripts/evaluate_agents.py --live
```

`--live` refuses to run without both providers. No live numbers are claimed in this repository.

## Fault injection

`tests/test_runtime_units.py` covers recorded timeouts, checkpoint interrupt and resume with zero additional model calls, and fail-closed replay faults. Existing graph tests still inject citation, timeout and disagreement faults.
