# Relay

**Investigate a risky release, trace every recommendation to evidence and hand uncertain cases to a human.**

[Quick start](#quick-start) · [Design](docs/DESIGN.md) · [Evaluation](docs/EVALUATION.md) · [Operator guide](docs/GUIDE.md) · [Security](SECURITY.md) · [Contributing](CONTRIBUTING.md)

A checkout service reports 150 errors across 10,000 requests. The overall error rate is **1.5%**, below the demo alarm threshold. But the new release handled 500 requests and failed 100 of them. Relay compares the **20% canary error rate** with **0.53% on stable** and requests a rollback review. The operator decides what happens next.

![Relay review desk displaying an incident with specialist evidence](docs/desk.png)

## Quick start

Use Python 3.12. The demo runs locally without provider keys, Docker or a database.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python demo.py
python scripts/evaluate_agents.py
```

`demo.py` prints a rules-mode investigation and a recorded multi-agent trace. Replay mode is a keyless demonstration of the supervisor/specialist contracts. It is not a live model benchmark.

**No installation** · Download the repository and open [the benchmark explorer](results/field.html) locally. [Incident replay](app/replay.html) lets you simulate a memory outage and inspect each recorded tool response.

## What the experiments show

| Question | Result | Scope |
|---|---|---|
| Can the supervisor skip work? | 1,914 → 1,625 specialist calls, **15.1% fewer** | 600 paired synthetic snapshots. [Measurements](results/paired.json) |
| Can the offline ranker identify a faulty service? | **691 / 735** first choices with supplied onset | RCAEval holdouts. [Evaluation](docs/FIELD.md) |
| Do static aggregate rules solve the frozen desk set? | **61.1%** task accuracy | 36 unique labeled incidents, offline only. [Agent evaluation](docs/EVALUATION.md) |
| Does a fair tool-using single agent match replay multi-agent accuracy? | **100% vs 100%** | Same 36 incidents. Unguarded multi-agent replay completes **72.2%** of runs unsafely; the guarded graph completes **0%** unsafely. |

![Offline task accuracy for rules, single-agent, unguarded multi-agent and full multi-agent](docs/assets/eval-accuracy.svg)

The measured gains come from separate experiments. Offline/replay numbers are not hosted LLM accuracy. Run live evaluation with:

```bash
OPENAI_API_KEY=... python scripts/evaluate_agents.py --mode live --provider openai --model YOUR_MODEL
```

## How an incident moves through Relay

```mermaid
flowchart TD
    A[FastAPI intake] --> B[(PostgreSQL run state)]
    B --> C[Dispatcher and Redis]
    C --> D[Celery worker]
    D --> E[LangGraph supervisor]
    E --> F[Allowlisted tools and specialists]
    F --> G[Policy gate]
    G -->|Review needed| H[Checkpoint interrupt]
    H --> I[Human review]
    I --> J[Resume from checkpoint]
    G -->|Resolved| K[Completed report]
    J --> K
    K --> B
```

- **Modes** · `rules` is the default. `replay` uses recorded traces. `live` calls OpenAI and Anthropic.
- **Tools** · Specialists use an allowlisted sandbox with schema checks and timeouts.
- **Memory** · Hybrid lexical and dense vectors in Chroma. Postgres validates service, review and time window.
- **Hand-off** · Uncertain runs interrupt, persist graph state, and resume after a reviewer acts.
- **Safety** · Recommendations only. No infrastructure remediation tool.

## Verify

```bash
python -m pip install -r requirements.txt pytest pytest-cov ruff mypy
ruff check app tests scripts demo.py
ruff format --check app tests scripts demo.py
mypy app --ignore-missing-imports
python -m pytest -q --cov=app
python scripts/evaluate_agents.py
```

The default suite has 52 original scenario functions plus later coverage tests, and several thousand parametrized oracle cases for Wilson intervals, likelihood margins and routing budgets. Report those counts separately. Hosted GitHub Actions previously passed the Compose workflow on `main`; this branch should be re-verified by CI after push.

## License

MIT. See [LICENSE](LICENSE).

RCAEval credit goes to Luan Pham and colleagues, [WWW Companion 2025](https://doi.org/10.5281/zenodo.14590730). Download source telemetry separately under its upstream terms.

**Project status** · Research prototype with a durable desk, checkpointed review and a frozen evaluation harness. Not a production control plane.
