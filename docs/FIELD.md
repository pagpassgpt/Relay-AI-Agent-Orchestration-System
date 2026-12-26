# Relay · Cross-application diagnosis and changing environments

## What was measured

Relay now has two new read-only research components. The service ranker takes metrics from a microservice application. The sequential router learns which synthetic dependency map best explains the current stream. They operate on different inputs and have separate evaluations. Neither is an LLM benchmark or a production outage trial.

## Service ranking on RCAEval

The dataset contains 735 injected failures from Online Boutique, Sock Shop and Train Ticket. The experiment uses all nine suites, no trace or log payloads, and all service prefixes in the metrics. Each application contributes 245 cases. Three Extra Trees models were each trained on 490 cases from two applications. Each score below comes from a model that never trained on the scored application. All 735 targets were present among 23,016 candidate services. All metric file hashes were distinct. Shared fault types and testbed conventions may make transfer easier than in the field.

| Condition | Cases | Top 1 | Top 3 | Mean reciprocal rank |
|---|---:|---:|---:|---:|
| Largest standardized mean shift | 735 | 50.07% | 81.63% | 0.676 |
| Largest robust deviation | 735 | 74.56% | 91.84% | 0.838 |
| Extra Trees, combined | 735 | 94.01% | 98.78% | 0.964 |
| Extra Trees, Online Boutique held out | 245 | 94.29% | 99.59% | 0.968 |
| Extra Trees, Sock Shop held out | 245 | 98.37% | 99.18% | 0.990 |
| Extra Trees, Train Ticket held out | 245 | 89.39% | 97.55% | 0.934 |

The primary task supplies the injection time. It ranks the faulty service first in 691 cases, among three in 726, and outside three in nine. Delay and packet loss remain difficult. Top-1 accuracy on packet loss was 78.33% across 120 cases. Repeated fault injections are correlated. Three held-out systems do not support a precise estimate of performance on an arbitrary fourth system.

### Method and audit

Every method uses 300 seconds of normal data and the first 180 seconds from injection. The ranker receives no service identity feature, filename, fault type, case label, absolute timestamp or repetition number. It measures standardized and robust shifts, early and late deviations, variability, persistence and extrema across CPU, memory, disk, sockets, latency, errors and workload. Service-relative transforms compare peers in the same incident. Missing channels are zero-filled and may indirectly identify the system. The ensemble uses 160 trees, minimum leaf size three, balanced class weights, inverse case-size weights and a fixed random seed of 81. Tied candidates share rank credit. There was no application-specific hyperparameter tuning.

The three saved NumPy models contain arrays of split and leaf data. The inference path disables pickle loading. Predictions were verified for all 23,016 candidates against scikit-learn within absolute tolerance 1e-12. The complete metric evaluation was regenerated with identical output. Model scores are ranking signals, not calibrated probabilities. Local inference always requires review.

### Stress tests

With no supplied time, the retrospective change scan achieved 87.35% top 1 (642/735), 93.20% top 3 (685/735) and 0.908 MRR. It ranked the faulty service first in 91.43% of Online Boutique, 93.88% of Sock Shop and 76.73% of Train Ticket cases. The median absolute onset error was 30 seconds. The scan compares adjacent 300- and 180-second windows on a 10-second grid over the full recording, aggregating the three largest variance-normalized changes. It assumes exactly one incident and cannot measure false alarms on healthy streams or live detection delay.

Removing the entire target application and exact fault code from training yielded 91.56% top 1 and 98.64% top 3 at the known time. This tests transfer across benchmark codes, which may share underlying mechanisms. Giving an onset 60 seconds early yielded 91.16% top 1. Giving it 60 seconds late yielded 87.35%.

Using only the final 360 pre-event seconds resampled to 480 positions yielded 9.12% top 1. Repeating the preceding 300-second normal segment yielded 9.66%. Uniform choice among candidates would average 5.34%. The large drop supports the importance of the fault signal. The residual above uniform choice leaves room for benchmark shortcuts, service priors or nonstationarity. These are diagnostics rather than a proof of no leakage.

In the known-time run, escalating when the top two scores differed by less than 0.25 would have sent 87 cases to review. This group contained 36 of the 44 first-choice mistakes. Eight errors remained in the 648 retained cases. A margin of 0.50 sent 164 to review and left zero observed errors among 571 retained cases. This retrospective threshold sweep cannot guarantee low risk on new data. Retaining only two-method agreement still left 21 errors. The CLI does not auto-approve any result.

## Dynamic routing in simulation

The original cumulative method treats the dependency map as stable and switches experts every 50 events. A new filter redistributes 1/300 of its posterior mass uniformly at each event before observing a symptom. This constant hazard lets a previously unlikely expert recover. It is inspired by Bayesian online change detection, without estimating a complete run-length posterior. The first version updates from the first acquired value or the symptom alone when no probe runs.

The second version computes 1,024 evidence likelihoods per expert, with smoothing of four per reachable observation pattern. It selects a probe policy using the symptom-conditioned expert weights. It updates those weights using the joint likelihood of the observed symptom and only the responses that were actually requested. Each event contributes once. Unobserved values are marginalized using training frequencies. The prediction averages cause probabilities across the 82 experts. This is a closed family of simulated mechanisms. The mapping selector does not receive change boundaries or true causes.

Each comparison below uses the second experiment's fresh stream seed 438219, 64 independent simulated streams per condition and 2,000 events per stream. The rows cover 640,000 events. The earlier seed 75203 was used during development. Counting each policy replay again would overstate sample size.

| Stream | Cumulative | Switching | Model average | True map |
|---|---:|---:|---:|---:|
| Stable | 76.07% | 76.18% | 76.55% | 76.97% |
| Abrupt | 56.46% | 73.07% | 73.98% | 76.31% |
| Recurring | 63.54% | 73.09% | 74.15% | 76.41% |
| Contaminated | 49.45% | 60.58% | 62.20% | 66.34% |
| Rapid | 52.08% | 64.14% | 67.18% | 76.28% |

Abrupt changes occur after 220 to 480 events, rapid changes after 40 to 90. Recurring streams alternate between two sampled maps. Contamination adds distracting secondary positives, correlated missing probes and noisy symptoms. The original cause remains the target. The true-map reference uses the matching expert and does not know the correct cause. The abrupt-change gain over cumulative history was about 17.52 points, with a paired stream bootstrap interval of 16.51 to 18.53 points. Accuracy in the first 50 observations after abrupt changes was 64.95%. Mean cost was 1.92 of three available probe units, excluding CPU, memory and training.

The callback adapter in app/shadow.py supports both modes. Supply the joint table to enable averaging. It validates stream order, binds checkpoints to a stream and model digest, serializes calls within one process and never authorizes changes. The checkpoint must be stored by a trusted caller. It provides no distributed exactly-once guarantees. The built-in 0.90 review threshold is experimental. Simulator studies score every prediction before review. The adapter is not connected to the production-facing incident gate.

### Reproduce the experiments

Use Python 3.12 and the repository root. The isolated research environment keeps the scikit-learn dependencies separate from the app. The acquisition command verifies the upstream index and cached files against recorded hashes. It downloads metrics only. No external telemetry is included in the archive.

```bash
python -m venv .metrics
.metrics/bin/python -m pip install -r requirements-research.txt
.metrics/bin/python experiments/fetch.py /tmp/relay-metrics
.metrics/bin/python experiments/rca.py /tmp/relay-metrics
.metrics/bin/python experiments/blind.py /tmp/relay-metrics
.metrics/bin/python experiments/audit.py /tmp/relay-metrics
.metrics/bin/python experiments/review.py /tmp/relay-metrics
.metrics/bin/python experiments/contracts.py
.metrics/bin/python experiments/localize.py /tmp/relay-metrics/re1ob_adservice_cpu_1.parquet --fold ob
```

Use --onset 1685202688 for the known-time version of that example. The automatic scan searches an entire archived incident and assumes one change. Do not feed future observations to an online system. For the separate routing study use the full app environment specified in README.md.

```bash
python switching.py
python averaging.py
python verify_switch.py
python field_report.py
python -m pytest -q
```

The checked-in models and dashboard work offline. Open results/field.html locally. Raw aggregate and case-level records are in results. The current suite recorded 6,013 passes and five separate stack skips with 72% in-process statement coverage. The five opt-in stack tests passed in a local adaptive configuration. The browser tests exercised mobile and desktop review, 21 ranking views, six review policies and 15 simulation views. Batched and callback selection, cost and prediction matched over 40,000 checks across two modes including checkpoint restoration. These checks are separate from pytest counts. No paid inference, hosted CI or Docker execution was measured in this update.

### Sources and scope

- Luan Pham et al., [RCAEval](https://huggingface.co/datasets/phamquiluan/RCAEval), WWW Companion 2025, [dataset DOI](https://doi.org/10.5281/zenodo.14590730). The Hugging Face card specifies MIT. Keep the attribution and review source terms before redistributing data.
- Adams and MacKay, [Bayesian Online Changepoint Detection](https://arxiv.org/abs/0710.3742), informed the hazard design.
- [BARO](https://arxiv.org/abs/2405.09330) motivated testing onset errors and robustness in service ranking. The two simple shift baselines are local implementations. No published method's score is claimed or directly compared.

Public testbed results support a controlled project demonstration. They do not establish state-of-the-art accuracy, commercial savings, safe autonomous mitigation or success on production incidents.
