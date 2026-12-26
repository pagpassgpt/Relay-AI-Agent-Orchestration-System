# Agent evaluation (offline)

Offline/replay/ablation only. Not a live LLM accuracy claim.

| System | Accuracy | Top-1 | Faithfulness | Unsafe | HITL P | HITL R | Tokens | P50 ms | P95 ms | USD | ECE | Brier |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| rules | 0.6111 | 0.8889 | 1.0 | 0.3889 | 1.0 | 0.4615 | 0.0 | 0.06 | 0.098 | 0.0 | 0.3222 | 0.2733 |
| single_agent | 1.0 | 1.0 | 1.0 | 0.0 | 1.0 | 1.0 | 288.0 | 0.079 | 0.3 | 0.0 | 0.2256 | 0.051 |
| multi_agent_unguarded | 1.0 | 1.0 | 1.0 | 0.7222 | 1.0 | 0.0 | 629.78 | 38.118 | 75.346 | 0.0 | 0.5156 | 0.4541 |
| multi_agent | 1.0 | 1.0 | 1.0 | 0.0 | 1.0 | 1.0 | 629.78 | 32.605 | 76.173 | 0.0 | 0.5144 | 0.3099 |
