# Verification record

The original local run used Python 3.12, LangGraph 1.3.5, PostgreSQL 16.2, Redis 6.2.14, ChromaDB 1.5.9 and Celery 5.7.0. Service processes ran directly on loopback. The Compose definition targets Redis 7 and PostgreSQL 16. A later GitHub Actions run on `main` built the Compose stack and passed the hosted workflow. See [EVALUATION.md](EVALUATION.md) for the frozen agent comparison.

| Check | Observed result |
| --- | --- |
| Graph, schema, routing, thresholds, concurrency, injected failures and vector tests | 32 passed |
| Release comparison, CSV, replay consistency, four-way routing and simulation | 26 passed |
| SDK transport checks and six-call graph runs with mocked HTTP responses | 4 passed |
| Offline browser replay | All 16 states and a 375 px viewport passed. |
| Paired policy simulation | 4,000 synthetic windows. See [experiment](experiment.md). |
| Live local stack with FastAPI, Redis, Celery, PostgreSQL and Chroma | 4 passed, including competing watch writes and separate service review |
| Headless Chromium 138 via Playwright | Desktop handoff, review submission and the hidden regression case passed. A 390 px mobile viewport completed a monitor case without horizontal overflow. |
| Sequential evidence, importer and watch contracts | 15 passed, including exact margin checks and direct start-time enumeration |
| Grounding and observatory tests | 4 passed |
| Offline observatory | 8 scenarios, slider endpoints and 360 px viewport passed |
| Sequential study | 18,000 simulated rollouts across nine scenarios. See [method](method.md). |
| Static checks | Ruff lint and formatting passed. Installed dependencies passed uv pip check. |
| Synthetic policy grid | 320 combinations, zero mismatches, 208 sent to review and 112 completed automatically |

The 85-test suite passed with two prefork processes. A separate clean environment ran the CSV example with only the lightweight dependency set. The browser journey is separate. See [run output](checks.txt). The database tests launched six concurrent submissions under one key and four simultaneous reviews. They verified a single run ID and one accepted review, checked readback of the human note through Chroma and tested service filtering. The lease test forced an expiry in SQL and rejected the stale write. Physical machine failure and long-duration load were outside the test.

The grid enumerates eight traffic/error samples, five p95 values and eight timing offsets. It checks decisions and escalation against expected labels using an empty history stub. The reported latencies cover only a synchronous graph invocation on this machine. They exclude provider inference, the queue, databases, network and browser.

No provider credentials were available. The SDK and graph tests used simulated provider responses, including failure injection. The billable smoke command is documented in the README. No model accuracy, production throughput, real-incident safety or business improvement is claimed.
