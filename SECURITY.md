# Deployment boundary

Use the project on an isolated development machine with synthetic inputs. Keep rules mode enabled unless both providers, data-sharing permissions, credentials and spending controls are configured. Never expose the demo tokens, internal databases, task broker or dashboard publicly. Use distinct operator and reviewer secrets. The shared tokens grant team-wide access. Service filtering is not tenant authorization.

The graph has an allowlist of read-only roles. Treat incident fields, stored text and model output as untrusted. Model assessments must match deterministic observations and fact IDs. Reviews change stored state only. No endpoint performs a rollback. The graph omits retrieved notes from provider payloads but incident questions still reach providers in live mode. Remove sensitive material upstream. Trust the code and policy files only after verifying their origin. A specialist callback executes local Python and requires the same trust as any dependency.

For local Compose deployment follow README.md. For the alternative Linux integration harness use a disposable, single-user machine with no existing services on ports 15432, 16379, 18080 or 18081. It starts temporary loopback-only services with local trust authentication. Never run it on shared infrastructure. Install the full requirements, pytest, pgserver==0.1.4, redislite==6.2.912183 and Playwright, then install Chromium. Set CHROMIUM_PATH to an executable if necessary.

```bash
bash scripts/local-stack.sh
RELAY_PROBE_BUDGET=4 bash scripts/local-stack.sh
```

Stop the worker and dispatcher before maintenance. PostgreSQL owns the review and incident records. Preserve it before changing schemas. Chroma stores search vectors and service metadata. To rebuild in an isolated environment, stop indexing, restore the matching PostgreSQL snapshot, provision a fresh index, mark reviewed non-dismissed runs unindexed and restart the dispatcher and workers. Validate retrieval against known historical records. This recovery procedure has not been tested against a production backup.

Require authenticated transport, per-tenant authorization, rate limits, retention controls, encrypted backups, audit logging and secret rotation before any external exposure. Agent budgets cover probes only. Leases protect database commits, with possible repeated provider charges after crashes. Report security concerns privately to the repository owner with redacted reproduction steps.
