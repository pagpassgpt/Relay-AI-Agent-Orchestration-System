# Relay design

Relay investigates a release or service snapshot, cites deterministic evidence, and stops for a human when the policy gate is unsure. The language models never authorize a rollback.

## What the policy gate owns

`app/domain.py` computes the only decision the desk may complete automatically:

- `monitor` when traffic is sufficient and no breach is present
- `investigate` when the sample is thin or a service alarm fired
- `rollback_review` when a canary regression or a timed breach requires a human

A run completes without review only when the gate has no flags. Missing evidence, tool failure, citation mismatch, model disagreement, and prompt-injection attempts fail closed to review.

## What the models may do

In `live` mode an OpenAI supervisor proposes the specialist set and an OpenAI synthesis ranks citations. Anthropic specialists interpret one tool result. Every accepted finding must equal the deterministic observation for that evidence id. In `replay` mode the same contracts are filled from recorded traces in `fixtures/llm_traces.json` or from a grounded generator. Replay is a demonstration path, not a measurement of hosted model quality.

## Checkpointed human hand-off

When `RELAY_INTERRUPT=1`, the serving graph compiles with a checkpointer:

1. Supervisor, specialists and the gate run once.
2. If the report needs review, LangGraph `interrupt()` persists the thread.
3. The worker stores `status=review` and the interrupt payload.
4. A reviewer approves, rejects, redirects, or adds context through the API and desk.
5. The worker resumes the same thread with `Command(resume=...)`. Completed specialist nodes are not re-executed.

Unit tests compile the graph without a checkpointer and keep the older synchronous report path. SQLite and in-memory savers cover keyless tests. Production uses Postgres.

## Tools and memory

Specialists call an allowlisted sandbox in `app/tools.py`. Arguments are schema-checked. There is no `eval` or `exec`. Telemetry comes from a supplied snapshot, a local simulator, or Prometheus text.

Memory writes hashed-plus-dense hybrid vectors to Chroma collection `reviewed_v2`. Postgres remains the source of truth for review notes. Notes stay out of model payloads.

## Remaining limitations

- Default Compose mode is still `rules` so CI stays keyless and deterministic.
- Replay traces are fixtures. Live accuracy is unmeasured until `--live` evaluation is run with both provider keys.
- Shared demo tokens, no tenant isolation, and public `/docs` remain local-only.
- The RCAEval Extra Trees study is still an offline research path. The desk ranker is a transparent metric score, not that trained forest.
- Hand-off confidence is a heuristic. The frozen-set ECE shows it is not yet a calibrated probability.
- Crash recovery can still repeat a provider call if a worker dies before the checkpoint is written.
