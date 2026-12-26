# Agent evaluation (offline)

Offline/replay/ablation only. Not a live LLM accuracy claim.

| System | Accuracy | Top-1 | Faithfulness | Unsafe | HITL P | HITL R | Tokens | P50 ms | P95 ms | USD | ECE | Brier |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| rules | 0.6111 | 0.8889 | 1.0 | 0.3889 | 1.0 | 0.4615 | 0.0 | 0.063 | 0.186 | 0.0 | 0.3222 | 0.2733 |
| single_agent | 1.0 | 1.0 | 1.0 | 0.0 | 1.0 | 1.0 | 288.0 | 0.074 | 0.144 | 0.0 | 0.2256 | 0.051 |
| multi_agent_unguarded | 1.0 | 1.0 | 1.0 | 0.7222 | 1.0 | 0.0 | 0.0 | 0.049 | 0.067 | 0.0 | 0.3722 | 0.3392 |
| multi_agent | 1.0 | 1.0 | 1.0 | 0.0 | 1.0 | 1.0 | 647.11 | 34.299 | 63.261 | 0.0 | 0.5144 | 0.3099 |
