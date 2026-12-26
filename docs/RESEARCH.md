# Relay research checkpoint

## What changed

All 11 supplied checksum entries matched. Five inner ZIP archives were extracted. The adaptive snapshot retained the audit endpoint correction and exhaustive tests. The audit snapshot differed from v3 in cohorts and the audit material. The original personal interview file stays outside the repository. The baseline ran before edits and produced 5,877 passes and four stack skips. The latest results supersede historical counts for this tree.

The graph accepts incident inputs, optional watch state and an internal time cutoff. Its input schema excludes results, routing history and decisions. In adaptive mode each iteration either schedules one or more unseen roles or stops. The four-role bound prevents routing cycles. Telemetry and available release evidence run first. High telemetry requires timing if a change task exists. History is advisory on elevated cases. Missing required evidence selects investigation and human review. Failed attempts consume units. The earlier generic acquisition function remains available for nonuniform costs. The incident graph uses its own unit-cost wave selector because the prior function executes probes serially.

The worker supplies the original creation time for memory lookups, including retries. Reviewed records must predate the run by at most 90 days and match the service. Deduplication happens after retrieval. Filtering the top three may reduce recall when newer or stale hits occupy those slots. Model contexts receive only the prior decision from each match. PostgreSQL checks the active lease, status and expiration on final write. A crash still permits repeated external inference. Checkpointing is at run level.

## Reproductions

The 320-case rules benchmark had zero mismatches. The 4,000-window study reproduced 229 cohort triggers and zero aggregate reviews in the 250 small-shift windows with 500 canary requests. The 18,000-rollout trial and the separate 2,000-rollout cluster comparison matched the archived JSON byte for byte. In 2,000 mix-only cases, Wilson triggered 2,000 times and stratified monitoring six times. In 2,000 masked cases the stratified monitor triggered 1,945 times. These results concern statistical detectors.

Thirty paired trials with 40 ms simulated provider calls produced 1.76× median paired speedup, below the historical 1.80×. The scripted benchmark also exercises invalid citations and outages. It does not estimate hosted provider speed or accuracy.

For adaptive scheduling we alternated execution order over 600 seeded synthetic snapshots with empty history, no provider and up to four probes. Decisions, status and reason lists matched on all inputs. Mean savings were 0.482 probes per input with paired bootstrap 95% interval [0.422, 0.542]. Median elapsed time increased from 10.66 to 11.07 ms. P95 changed from 35.69 to 30.82 ms. Timings are local and noisy. Parity with a deterministic policy cannot establish diagnostic correctness. Live history, failures or different synthesis inputs can alter the results.

## Learned acquisition

Each synthetic draw has one latent cause, a noisy downstream symptom, a shared cascade, outages and noisy binary specialists. Four roles in order are database, network, CPU and deployment, with costs 2, 1, 1 and 2. A budget of three permits at most two different probes given these costs. Repeated observable combinations are expected. These are simulated draws, not unique real incidents.

Training observes all four outcomes for 100,000 draws. It estimates a Laplace-smoothed cause posterior at each of 1,024 partially observed states. Bellman backups compare stopping with expected child value minus 0.02 per cost unit. States with fewer than 50 observations stop. Each saved JSON table includes posterior, action and expected net improvement by remaining budget. Runtime callbacks reveal only selected evidence. Invalid or failed responses become missing observations and force review. The table tests check every symptom, budget and ternary outcome combination for two policies, including scalar versus vectorized parity at full budget.

The initial evaluation uses three seeds, 20,000 draws per seed per domain and six strategies. A changed downstream mapping, cause prevalence, cascade rate and outage frequency led to severe miscalibration. The follow-up deliberately trains on a 50/50 blend of familiar and known-shift draws, again 100,000 total. It evaluates fresh streams and an unseen reverse mapping. Each row below averages 60,000 paired draws. Fixed subsets share the mixed posterior. The best fixed subset is chosen retrospectively per domain. The higher hindsight bound in the JSON credits any affordable subset that got the answer right.

| Domain | Original accuracy | Mixed accuracy | Best fixed | Mixed cost | Mixed ECE |
|---|---:|---:|---:|---:|---:|
| Familiar | 84.17% | 79.86% | 77.01% | 2.60 | 0.069 |
| Known shift | 38.70% | 70.54% | 67.87% | 2.26 | 0.066 |
| Reverse | 29.45% | 27.29% | 38.08% | 2.71 | 0.451 |

ECE uses ten equal probability bins. Brier scores sum squared class errors. Intervals in learning and robust JSON use the paired correctness difference and normal approximation conditional on one trained table. They exclude training uncertainty and multiple-comparison adjustment. Null selective risk means no accepted predictions.

The follow-up drift experiment uses 500-case batches of observed symptom and first probe outcome. It compares total variation distance to the nearer training-domain reference, calibrating a pooled 95th percentile on 200 independent batches. Fresh runs flagged 1/100 familiar, 9/100 known-shift and 100/100 reverse batches. At threshold 0.8 the reverse domain had 70.71% error among retained predictions before the guard. The guard rejected every case there. This trades coverage for review, and offers no assurance for small batches or shifts that preserve observed frequencies. It was designed after seeing the failure.

## Real logs

[Loghub](https://github.com/logpai/loghub) BGL 2k is a research and academic sample of Blue Gene/L logs. Credit Jieming Zhu, Shilin He, Pinjia He, Jinyang Liu and Michael R. Lyu, *Loghub: A Large Collection of System Log Datasets for AI-driven Log Analytics*, ISSRE 2023. See the [upstream terms](https://github.com/logpai/loghub/blob/master/LICENSE). Raw records and trained log text coefficients are excluded. The downloader verifies a SHA-256 digest before parsing.

The first field supplies the alert label and is excluded from features. Timestamp-sorted train, validation and test partitions contain 1,200, 400 and 400 events with no shared boundary timestamps. TF-IDF unigram/bigram logistic regression trains on normalized message text. The router selects text when its validation Brier improvement within severity exceeds 0.005. Unseen severity defaults to text. Test data has 24 alerts. The cascade and full classifier each achieve precision 1.00, recall 0.583 and F1 0.737. The cascade scores 51 messages with text. On 324 messages with normalized strings absent from development both achieve F1 0.80. The FATAL rule catches all 24 alerts with 25 false positives. After inspecting the misses, routing disagreements to review would cover 10 missed alerts in 35 reviews. That observation requires independent validation.

These are historical sampled messages with repeated patterns. They do not establish incident-level independence, root causes or online throughput. No RCAEval, broader Loghub, AIOps, OpenTelemetry or general agent benchmark result is claimed.

## Reproduce from the repository root

Use Python 3.12. Create a separate environment for the BGL dependency pins.

```bash
python -m pip install -r requirements.txt pytest pytest-cov ruff
python -m pytest -q --cov=app
ruff check app tests *.py
ruff format --check app tests *.py
python evaluate.py
python study.py
python trial.py
python cluster_check.py
python orchestration_bench.py
python paired.py
python learn.py > results/learning.json
python robust.py > results/robust.json
python drift.py > results/drift.json
python -m venv /tmp/relay-bgl
/tmp/relay-bgl/bin/python -m pip install -r requirements-research.txt
/tmp/relay-bgl/bin/python bgl.py > results/bgl.json
python report.py
```

The result directory includes pytest JUnit, coverage, stack and browser logs. The five opt-in stack cases run separately in both modes. Browser runs cover static and adaptive review, mobile layout, 16 replays, eight observatory settings and 15 explorer settings. Coverage excludes separate server processes. No live API calls, Docker build or hosted CI execution was verified. Remaining research includes realistic service topologies, causal multi-incident labels, general-purpose workflow registration, per-node durable resume, tenant-aware memory, independent LLM comparisons, calibration under real drift and sustained load. This checkpoint is unsuitable for autonomous remediation.
