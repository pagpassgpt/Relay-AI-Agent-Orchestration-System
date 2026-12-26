# Operator guide

Run commands from the repository root. The original v3 timing measurements below are archived. See [the replication study](RESEARCH.md) for the later run.

## Release monitoring

**Is a release failing, or did it just get harder traffic?** Relay separates service alarms from release evidence. It watches traffic in comparable groups, dispatches a LangGraph investigation when evidence warrants it and leaves the final decision to a human.

![Interactive comparison of two release detectors under a traffic-mix shift](observatory.png)

### Start with the experiment

Open [app/watch.html](../app/watch.html) locally. No installation, keys or network required. Select **Traffic mix only**, then **Hidden regression**. Drag the batch slider to see how the evidence builds. The chart compares pooled and matched sequential evidence. The bars compare four decision rules across paired simulations.

| Held-out scenario | v2 Wilson flags | v3 matched flags |
| --- | ---: | ---: |
| Different traffic mix, identical risk within each region | 2,000 false alarms | 6 false alarms |
| A real regression masked by traffic mix | 2 detections | 1,945 detections |
| A small global regression | 1,937 detections | 1,977 detections |

Each row covers 2,000 simulated rollouts. **The tradeoff is time.** For small global shifts, v3's median signal arrived at batch four versus two for v2. The matched method also requires independent observation units. Counting repeated requests incorrectly produced 758 false flags in a 2,000-rollout stress test. Grouping them by the assigned unit eliminated those flags in this particular test.

[Study design and full results](method.md) · [Raw measurements](heldout.json) · [Verification](verification.md) · [Contributing](../CONTRIBUTING.md)

### What the agents do

An OpenAI supervisor assigns work to Anthropic specialists. Tool results constrain every accepted finding. The final model ranks evidence and proposes a disposition. Python checks the proposal against the policy and renders cited observations directly. When a dependency fails, a finding conflicts or the evidence warrants intervention, the desk preserves the case for human review.

The workflow runs in rules mode without keys. Set `MODE=replay` to exercise recorded supervisor and specialist traces without provider charges. The architecture tests exercise the real graph with scripted model clients. With six simulated 40 ms calls, concurrency four yielded a median **1.80× paired speedup** over serial execution in 30 pairs. All 11 scripted faults reached review. [Timings and fault records](orchestration.json) include raw samples. Live model quality and latency remain unmeasured.

### Follow a rollout

Use Python 3.12 from the repository root. For local analysis, install the lightweight dependency set and replay two streams of aggregate counts.

~~~sh
python -m pip install -r requirements-lite.txt
python -m app.sequential examples/mix_only.jsonl
python -m app.sequential examples/masked.jsonl
~~~

With the full desk running in rules mode and RELAY_TOKEN exported, send the masked example to the local API. Click **Load runs** in the desk. Reuse an ID only when replaying the same observations.

~~~sh
python examples/send_watch.py checkout-demo examples/masked.jsonl
~~~

- POST /watches/{id}/batches accepts numbered JSON batches starting at 1. GET /watches/{id} returns the evidence trajectory and linked run IDs. Both require the operator token. PostgreSQL serializes updates and commits evidence and work together. Exact retries return current state. Conflicting retries, gaps and new data after closure return HTTP 409.
- An error rate of at least 2% in a batch or p95 of at least 750 ms can trigger service review independently. A release threshold crossing triggers release review and closes the watch. If both happen in the same batch, the release case records both. A prior service case stays open for human disposition.
- A watch stops after twelve batches. If neither arm has a problem signal but either total is under 100, an insufficient-evidence case goes to review. No signal is never permission to deploy. The caller must supply batches. A stalled watch has no wall-clock timeout.
- To aggregate repeated requests locally, use a CSV with columns `batch,unit,group,arm,status,duration_ms` and run `python -m app.units input.csv --service checkout > batches.jsonl`. An arm is stable or canary. A unit fails if any of its requests returns 5xx. Latency is the latest batch's request-level p95. The importer rejects unit reuse across batches, regions or arms. It emits group counts without identifiers.
- Only use this path when assignment is randomized within each declared group, the observation units are independent and the windows are disjoint. The importer sets `independent_units` true on this assumption. It cannot establish randomization or identify unobserved dependence. Use the original snapshot path below for descriptive exploration of other data.

## Single-snapshot workflow

**A checkout service looks healthy at 1.5% errors. Its new release is failing one in five requests. Would you expand the rollout?**

Relay investigates release incidents with a LangGraph supervisor, four parallel specialists and a human review desk. The [sample window](../examples/checkout.csv) has 100 errors in 500 canary requests and 50 errors in 9,500 stable requests. The aggregate monitor stays green. The release specialist escalates the discrepancy with the counts and confidence intervals attached.

![Offline replay of a hidden checkout regression](lab.png)

### Try it in under a minute

Download the repository and open [app/replay.html](../app/replay.html) in your browser. Toggle **Aggregate only** and **With release specialist**, then switch to **Healthy rollout** and simulate a memory outage. Expand the trace to see every assignment and tool response. No installation, credentials or network required. These are 16 recorded rules-mode executions. Regenerate them with `python -m app.replay`.

### Analyze your own CSV

Use Python 3.12 in a fresh virtual environment. Run from the project root.

~~~sh
python -m pip install -r requirements-lite.txt
python -m app.ingest examples/checkout.csv --service checkout --deploy 18 --onset 9
~~~

Use one row per unique request in the same observation window. Columns in order are `request_id,cohort,status,duration_ms`. Cohort is `stable` or `canary`. The importer counts HTTP 5xx responses, computes nearest-rank p95 and checks count consistency. Deployment and onset are integer minutes before observation. The CLI runs locally with empty history. Add `--snapshot` to emit the JSON body accepted by POST /runs. Request IDs stay local.

### What does the extra specialist buy?

In a [paired simulation](experiment.md) of 4,000 synthetic windows, each policy saw the same observations. At 500 canary requests per 10,000 requests, these were the observed human-review counts.

| Underlying stable → canary error probability | Aggregate policy | With release comparison |
| --- | ---: | ---: |
| 0.5% → 0.5% | 0 / 250 | 0 / 250 |
| 0.5% → 3.5% | 0 / 250 | 229 / 250 |
| 0.5% → 15% | 0 / 250 | 250 / 250 |
| 6% → 6% | 250 / 250 | 250 / 250 |

There is a cost. At 50 canary requests the policy abstains on all windows, including healthy ones. The experiment isolates the effect of the release comparison. It makes no claim about model quality.

## Run the full desk

Use Docker Compose v2 with a Linux container runtime. The default rules mode exercises the graph, tool calls, queue, database, vector lookup and review desk without provider charges. It uses deterministic routing and summaries. Live mode adds the two LLM providers.

~~~sh
cp .env.example .env
docker compose up --build -d --wait
~~~

![Human review desk](desk.png)

Open [the desk](http://localhost:8080). Demo credentials are for local use only. Use the operator token from .env to submit or inspect runs. Use the reviewer token to record a disposition.

1. Run **Release regression**. The sample shows 312 errors in 4,800 requests, a p95 of 920 ms and onset eight minutes after deployment. Inspect T1, C1 and H1 and expand the raw trace.
2. Choose **investigate**, add a note such as “Compare failed checkout traces with the stable version” and confirm with the reviewer token. The original recommendation stays visible.
3. Wait for indexing and run the same question again. History should show the reviewed decision. Change the service to payments to see the service filter.
4. Run **Healthy window** and **Insufficient traffic**. Compare automatic completion with the request for more evidence.

Use [the API schema](http://localhost:8080/docs) for field definitions. Stop with `docker compose down`. PostgreSQL and Chroma use named volumes. The first worker request can be slower while the client initializes.

## Run the models

Set MODE to live in .env. Supply OPENAI_API_KEY, OPENAI_MODEL, ANTHROPIC_API_KEY and ANTHROPIC_MODEL. Pick an OpenAI Chat Completions model that supports JSON object output and an Anthropic Messages model available to your account. Keep secrets out of Git. Live calls transmit incident data and prior review decisions to external providers. Retrieved notes are filtered from provider inputs. Use synthetic data for demos.

~~~sh
docker compose up -d --force-recreate worker
docker compose exec worker python -m app.smoke
~~~

The second command makes billable requests with synthetic input and an empty memory stub. Inspect the printed proposal, citations and reasons. A live run makes two supervisor calls plus one call per available specialist (up to six logical calls in total), each with one SDK retry allowed. Failures route to review. The smoke check verifies contracts, leaving factual accuracy for human evaluation.

## Architecture

~~~mermaid
flowchart TD
    UI[Desk or API client] --> API[FastAPI]
    API --> DB[(PostgreSQL)]
    API --> M[Sequential evidence]
    M --> DB
    DB --> D[Due job dispatcher]
    D --> Q[Redis broker]
    Q --> W[Celery worker]
    W --> S[LangGraph supervisor]
    S --> T[Telemetry]
    S --> C[Change timing]
    S --> H[Reviewed history]
    S --> B[Release cohorts]
    B --> G
    H --> V[(ChromaDB)]
    T --> G[Evidence and policy gate]
    C --> G
    H --> G
    G --> DB
    DB --> R[Review desk]
    R --> API
    W -->|Index reviewed cases| V
~~~

| Concern | Implementation |
| --- | --- |
| Planning | Static mode retains telemetry and history after planning failures. Adaptive mode treats history as advisory. Deployment evidence triggers change analysis. Supplying canary counts adds the release specialist. The supervisor can add a change check and specialize each assignment. |
| Parallelism | LangGraph Send creates independent jobs in one graph step. Reducers gather results. Barrier tests verify simultaneous progress with three and four specialists. |
| Evidence | Tools compute rates and timing from supplied fields. Pydantic validates model responses. The final citation list must contain every tool ID exactly once. |
| Uncertainty | Missing measurements, provider failures, unsupported citations, model disagreement, uncertainty signals and potential release impact force review. |
| Review | A conditional PostgreSQL update allows a single disposition. Human review is a durable application state after graph completion. Waiting consumes no worker slot. |
| Usage | The live report stores provider, model and input/output tokens per validated response. Malformed replies, retries and provider-specific cache billing can make this differ from invoiced usage. |
| Recovery | Due rows are republished after 30 seconds until claimed. A five-minute lease fences stale workers. A fourth claim after repeated expiry sends the case to review. Retries may repeat model calls. |
| Memory | Reviewed, non-dismissed cases get idempotent vector upserts. The query retrieves up to three service-filtered matches using normalized 512-dimensional hashed word features and a squared L2 cutoff of 1.4. Notes are reloaded from PostgreSQL. |

## Verification

Install Python 3.12 dependencies in a virtual environment. Run the following in the repository root.

~~~sh
python -m pip install -r requirements.txt pytest ruff
ruff check app tests *.py
python -m pytest -q
python evaluate.py
python study.py
~~~

Without STACK_URL, the four stack tests skip. To run them against a fresh disposable Compose deployment in rules mode, use the following commands. The tests create synthetic records.

~~~sh
docker compose exec -T -u root api pip install pytest
docker compose exec -T -e STACK_URL=http://127.0.0.1:8080 api python -m pytest -q tests/test_stack.py
~~~

For the browser test, install Playwright and Chromium and export the same operator and reviewer tokens as the API. Set CHROMIUM_PATH to override the executable.

~~~sh
python -m pip install playwright
python -m playwright install chromium
STACK_URL=http://127.0.0.1:8080 python tests/browser.py
python tests/replay_browser.py
python tests/lab_browser.py
~~~

See [verification notes](verification.md), [measured evaluation](evaluation.json) and [contributor guide](../CONTRIBUTING.md). GitHub Actions is configured to run the stack in rules mode on pushes and pull requests.

## Scope and tradeoffs

The following single-snapshot thresholds are illustrative. A breach means at least 2% errors or p95 at least 750 ms. A breach with onset 0–30 minutes after deployment requires rollback review. Fewer than 100 requests or missing p95 requires manual review. With cohort data, Relay also escalates a gap of at least two percentage points when the canary’s lower 95% Wilson bound exceeds the stable upper bound and both groups have at least 100 requests. Smaller cohorts go to review. A temporal association cannot establish the cause of an incident.

This is a single-team prototype with user-supplied snapshots and rollout streams. It has no live metrics connector, per-user identity, tenant isolation, data retention job or production SLO calibration. Shared tokens, internal services and demo database credentials are intended for a local environment. Replace these with identity-based access, secrets management, TLS, rate limiting and auditing before hosting. Lexical retrieval can miss paraphrases. Citation checks cannot prove a model interpreted evidence correctly. The system never executes infrastructure changes.
