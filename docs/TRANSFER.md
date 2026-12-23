# Relay · Learning from prior investigations

## Result and scope

On 81 simulated dependency maps, Relay can use evidence already collected during earlier investigations to choose the next routing policy. The online selector averaged 75.72% cause accuracy vs 56.27% for the archived mixed model. The experiment assumes a stable single cause mechanism per stream. The online algorithm is an offline research implementation. The live incident graph continues to use the existing deterministic safety gate.

| Policy | Accuracy | Mean cost per incident |
|---|---:|---:|
| Archived mixed | 56.27% | 2.524 |
| Pool all new training data | 62.32% | 2.119 |
| Online selection | 75.72% | 1.914 |
| Give the matching expert the true map | 76.45% | 1.910 |

The online gain over pooled training was 13.40 percentage points. A paired bootstrap resampling 81 map means 10,000 times gave a 12.38 to 14.44 point interval. Gains over the archived policy averaged 19.45 points, with a 16.86 to 22.21 point interval. These describe variation over simulated maps, excluding training randomness and simulator misspecification. All 81 map means improved over both baselines. The true-map comparator knows the mapping but still estimates the cause from evidence.

## Method

The prior simulator associates four causes with downstream symptoms. For each cause there are three possible destinations. Each of the 81 maps picks one destination per cause. Several causes can share a destination. In transfer.py four 25,000-draw source datasets supply local cause-specific response blocks. Recombination constructs new datasets while reusing source observations. The bank includes a nominal expert plus 81 shifted policies trained with the existing budget-three dynamic program. This increases training computation and stored model size. The source count stays at 100,000. The earlier reverse mapping is now represented in training. This is compositional generalization within an enumerated family.

1. In the initial pilot, conditional likelihood selection over permutations struggled on multiple causes sharing a destination. See results/transfer.json.
2. The expanded sweep estimates smoothed joint likelihoods of symptoms and probe outcomes given the selected action. After 50 or 500 separately sampled unlabeled observations, accuracy reached 70.71% or 76.30% respectively. The sweep records history cost separately.
3. The online replay starts with the pooled policy and uses batches of 50 events. Scores are updated after predicting each batch, using each event's symptom and first requested outcome. If no probe was needed, only the symptom contributes. The next batch uses the highest scoring expert. No ground truth enters this update. All 2,000 predictions count, including the first batch. There are three fresh streams per map, totaling 486,000 cases. Primary outcomes are pre-review accuracy and abstract tool cost. No extra probes are charged or needed for adaptation. Storage and CPU are excluded from tool cost.

Verification found that some policies legitimately stop without calling a tool. The batched implementation handles these cases explicitly. An exhaustive check compared predictions, costs and first actions against scalar callbacks for 84 models times 324 inputs. All 27,216 comparisons passed. The updated suite passed 6,005 cases with five stack cases skipped. Earlier stack logs belong to the preceding checkpoint. Docker and hosted CI have not run here.

## Real-log follow-up

The BGL 2k sample and split are described in RESEARCH.md. This is a retrospective comparison because the prior test set was already inspected. Validation selected balanced character TF-IDF logistic regression at threshold 0.20 from four model variants and 19 thresholds. The validation objective charged five units for each miss and one per false alarm. Applied to all 400 test messages, it missed six alerts and produced 74 false alarms (F1 0.310). Scoring only 51 non-INFO messages reduced false alarms to zero with six misses (F1 0.857). The previous cascade missed ten with zero false alarms (F1 0.737). Severity is closely related to this dataset's labels. Suppressing INFO could miss important events elsewhere. A FATAL-only rule still has better recall on this sample. No new real-world holdout or production readiness claim follows.

## Research influences

- [Tobin et al., domain randomization](https://arxiv.org/abs/1703.06907) motivated varying simulated mechanisms.
- [Sagawa et al., group robustness](https://arxiv.org/abs/1911.08731) motivated reporting map-level outcomes. Relay does not implement group DRO.
- [Lipton et al., label shift](https://arxiv.org/abs/1802.03916) motivated separating unlabeled adaptation from evaluation. The conditional response mechanism here changes, so label-shift assumptions alone would be insufficient.
- [LogELECTRA](https://arxiv.org/abs/2402.10397) and [A Taxonomy of Anomalies in Log Data](https://arxiv.org/abs/2111.13462) provide single-event and anomaly-type context. The local model is classical logistic regression. These are design influences, with no direct paper benchmark comparison or priority claim.

## Reproduce

From the repository root in the full Python 3.12 environment described in RESEARCH.md, run the following commands. The final command uses the separate research environment with the BGL dependency pins.

```bash
python transfer.py > results/transfer.json
python sweep.py > results/sweep.txt
python online.py > results/online.txt
python verify_online.py > results/parity.txt
python -m pytest -q
/tmp/relay-bgl/bin/python logstudy.py > results/logstudy.json
```

The online experiment resets the score vector at each known stream boundary. It has no tested protection against midstream changes, novel mechanisms, multiple simultaneous causes or malicious histories. No claims about LLM performance, autonomous remediation or external deployment are supported. Keep the selector in shadow evaluation until those assumptions are tested independently.
