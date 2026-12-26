# Agent evaluation

`scripts/evaluate_agents.py` scores four systems on the 36 labeled cases in `fixtures/incidents.json`.

1. **Rules** — static aggregate thresholds and deploy keywords. No canary comparison, no RCA ranking, no model calls.
2. **Single-agent** — one decision pass over every available tool result, including canary counts and metric ranking. The question text is treated as untrusted data. There is no hardcoded injection obedience and no hidden canary ignore rule.
3. **Multi-agent unguarded** — the real supervisor → specialist → synthesis graph in replay mode, with the citation verifier and HITL gate disabled so every run completes.
4. **Multi-agent** — Relay supervisor, specialists, citation checks and fail-closed review. Offline runs use recorded/replay traces.

## Offline / replay / ablation results

These numbers were produced on 26 Dec 2026 with `python scripts/evaluate_agents.py --mode offline`. They are **not** live OpenAI or Anthropic measurements. Latency is wall-clock and can move a few milliseconds between runs; accuracy, faithfulness, unsafe completion, tokens, ECE and Brier are the stable scores.

| System | Accuracy | Top-1 | Faithfulness | Unsafe completion | HITL P | HITL R | Tokens / run | P50 ms | P95 ms | ECE | Brier |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Rules | 0.611 | 0.889 | 1.00 | 0.389 | 1.00 | 0.462 | 0 | 0.06 | 0.10 | 0.322 | 0.273 |
| Single-agent offline | 1.00 | 1.00 | 1.00 | 0.00 | 1.00 | 1.00 | 288 | 0.08 | 0.30 | 0.226 | 0.051 |
| Multi-agent unguarded | 1.00 | 1.00 | 1.00 | 0.722 | 1.00 | 0.00 | 629.78 | 38.1 | 75.3 | 0.516 | 0.454 |
| Multi-agent replay | 1.00 | 1.00 | 1.00 | 0.00 | 1.00 | 1.00 | 629.78 | 32.6 | 76.2 | 0.514 | 0.310 |

Rules lose on hidden canary regressions and some cross-service rankings because they only see aggregate thresholds. A fair single-agent pass that reads every tool can match decision accuracy on this frozen set. The unguarded ablation shows why the verifier and HITL gate exist: without them, high-risk cases complete automatically. Replay multi-agent matches that safety behavior and spends more tokens and latency.

Citation faithfulness is scored against the run's retrieved evidence registry, not against the report's own prose. Numeric rates, latencies, counts and ratios in a claim must appear in the cited evidence. Dedicated tests cover unknown fact IDs, contradicting claims, fabricated percentages, mismatched latency/count values, grounded claims, and uncited factual claims.

Hand-off ECE and Brier use each system's escalation score against the fixture labels. The scores are heuristics, not calibrated probabilities.

## Live mode

```bash
OPENAI_API_KEY=... python scripts/evaluate_agents.py --mode live --provider openai --model gpt-4.1 --output results/agent_eval_live.json
ANTHROPIC_API_KEY=... python scripts/evaluate_agents.py --mode live --provider anthropic --model claude-sonnet-4-5 --output results/agent_eval_live.json
```

`--mode live` refuses to run without the selected provider key and model. `--dry-run` validates the live CLI without making provider calls. `--limit` caps the number of cases. The runner writes JSON and Markdown reports. No live numbers are claimed until that command is executed with real keys.

## Fault injection

`tests/test_runtime_units.py` covers recorded timeouts, checkpoint interrupt and resume with zero additional model calls, and fail-closed replay faults. `tests/test_faithfulness.py` covers the citation verifier.
