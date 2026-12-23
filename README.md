# Relay

**Investigate a risky release, trace every recommendation to evidence and hand uncertain cases to a human.**

[Quick start](#quick-start) · [Operator guide](docs/GUIDE.md) · [Benchmark methods](docs/FIELD.md) · [Security](SECURITY.md) · [Contributing](CONTRIBUTING.md)

A checkout service reports 150 errors across 10,000 requests. The overall error rate is **1.5%**, below the demo alarm threshold. But the new release handled 500 requests and failed 100 of them. Relay compares the **20% canary error rate** with **0.53% on stable** and requests a rollback review. The operator decides what happens next.

![Relay review desk displaying an incident with specialist evidence](docs/desk.png)

## Quick start

Use Python 3.12. The demo runs locally without provider keys, Docker or a database.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-lite.txt
python demo.py
python evidence.py
```

Look for `rollback_review` and the specialist evidence in the first output. The second command checks the archived benchmark records against the reported scores. It does not retrain a model.

**No installation** · Download the repository and open [the benchmark explorer](results/field.html) locally. Change the application, onset assumptions and review rules. [Incident replay](app/replay.html) lets you simulate a memory outage and inspect each recorded tool response.

## What the experiments show

| Question | Result | Scope |
|---|---|---|
| Can the supervisor skip work? | 1,914 → 1,625 specialist calls, **15.1% fewer** | 600 paired synthetic snapshots with identical decisions, review status and reasons. Median latency rose from 10.66 to 11.07 ms. [Measurements](results/paired.json) |
| Can the ranker identify a faulty service in a held-out application? | **691 / 735** first choices correct with supplied onset, **642 / 735** with estimated onset | Three application holdouts on RCAEval testbeds. The time estimate scans the full recording. [Evaluation](docs/FIELD.md) |
| Can the router recover when dependencies change? | **56.46% → 73.98%** cause accuracy under abrupt changes | Cumulative history vs model averaging in one of five synthetic conditions. [Results](results/averaging.json) |

The measured gains come from separate experiments. The service ranker uses Extra Trees. The switching router runs in shadow mode. Neither result measures hosted LLM accuracy. Packet loss and delay account for 43 of 44 known-onset ranking errors.

## How an incident moves through Relay

```mermaid
flowchart TD
    A[FastAPI intake] --> B[(PostgreSQL run state)]
    B --> C[Dispatcher and Redis]
    C --> D[Celery worker]
    D --> E[LangGraph supervisor]
    E --> F[Telemetry and release evidence]
    F --> G{Additional evidence needed?}
    G -->|Yes| H[Timing or reviewed history]
    H --> I[Evidence and policy checks]
    G -->|No| I
    I -->|Uncertain or high risk| J[Human review]
    I -->|Resolved| K[Completed report]
    J --> K
    K --> B
```

- **Routing** · Static execution is the default. Set `RELAY_PROBE_BUDGET=4` in the Compose environment to enable adaptive waves. Missing mandatory evidence forces review.
- **Reliability** · PostgreSQL owns run state. Conditional updates reject stale workers and conflicting reviews. Provider calls may repeat after a crash.
- **Memory** · Chroma retrieves related records. PostgreSQL validates the service, review and time window. Retrieved reviewer notes stay out of model inputs.
- **Safety** · The system produces recommendations. It has no infrastructure remediation tool. Shared demo tokens are for isolated local use only.

## Run a persistent human handoff

Use a separate virtual environment for the research dependencies.

```bash
python3.12 -m venv .metrics
.metrics/bin/python -m pip install -r requirements-handoff.txt
.metrics/bin/python experiments/check_handoff.py
```

The smoke test creates synthetic metrics, pauses the graph, removes the input file and resumes from a new SQLite connection. It checks that evidence survives and duplicate decisions fail. For an archived case, [download the verified metrics](docs/FIELD.md#reproduce-the-experiments) and run the following commands. Replace TOKEN with the identifier from the first command.

```bash
.metrics/bin/python experiments/handoff.py --file /tmp/relay-metrics/re1ob_adservice_cpu_1.parquet --fold ob
.metrics/bin/python experiments/handoff.py --token TOKEN --decision investigate
```

The SQLite demonstration is single-operator. For the distributed workflow, follow [the Compose instructions](docs/GUIDE.md#run-the-full-desk).

## Verify or extend

| Resource | What to inspect |
|---|---|
| [Graph](app/graph.py) and [gate](app/domain.py) | Specialist selection, citation checks and review decisions |
| [Offline evaluation](docs/RESEARCH.md) | Paired costs, held-out simulations and negative results |
| [Transfer study](docs/TRANSFER.md) | How historical observations select a routing policy |
| [Test results](results/current.txt) and [stack checks](results/field-stack.txt) | 6,013 in-process passes and five separately exercised integration cases |
| [CI workflow](.github/workflows/verify.yml) | Lint, tests, offline browser checks and Compose integration |
| [Security boundaries](SECURITY.md) | Credentials, data exposure and deployment limitations |

RCAEval credit goes to Luan Pham and colleagues, [WWW Companion 2025](https://doi.org/10.5281/zenodo.14590730). See [data sources and scope](docs/FIELD.md#sources-and-scope) and [Loghub attribution](docs/RESEARCH.md#real-logs). The repository includes derived models and measurements. Download source telemetry separately under its upstream terms.

**Project status** · Research prototype. Hosted inference, public deployment and hosted CI results are unverified. No project license has been selected.
