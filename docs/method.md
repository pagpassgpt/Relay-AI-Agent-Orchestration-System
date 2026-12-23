# Rollout watches · Method and evaluation

## Estimand

Within a predeclared region and time block, is the new release associated with greater binary failure risk than the stable release? We test for elevated odds in any supported group or a shared increase. Timing, effect size, an individual cause and an optimal rollback action are different questions.

A watch uses 12 fixed, disjoint batches. Fix assignment, observation window, failure definition, group membership and intended monitoring schedule before inspecting outcomes. Each unit contributes once. A user may generate many requests. If users are the randomization unit, group by user before counting outcomes. Randomization, complete observation and independence cannot be verified from aggregate counts alone.

## Conditional evidence

Within a group, write n and m for the two arm sizes, k for total failures and x for canary failures. Under exchangeability conditional on the margins and past data,

$$
p_0(x)=\frac{\binom{n}{x}\binom{m}{k-x}}{\binom{n+m}{k}}.
$$

For odds multiplier r, the one-block likelihood ratio is

$$
L_r(x)=\frac{r^x}{\sum_j p_0(j)r^j}.
$$

The sum spans max(0,k−m) through min(n,k). The implementation uses adjacent probability ratios, log-sum-exp and a bounded cache. Unit tests independently enumerate exact integer binomial coefficients and verify that the expected likelihood ratio is one for every tested margin.

We multiply across time from a proposed onset, leaving all earlier factors at one. Under the shared alternative we multiply across conditionally independent groups. Under a local alternative we use one group. We average over four odds ratios (1.5, 3, 7, 20), put half the mass on shared changes and divide the remaining half equally among local changes. Half the onset weight starts at batch one. Each of the remaining eleven start times gets 1/22. A future start holds its weight as cash. The implementation updates active weights incrementally. A second test checks all twelve steps against explicit enumeration over starts, groups and odds.

Each component has conditional mean one under the joint null, assuming the stated conditional allocation and independence. The fixed convex mixture is a nonnegative martingale starting at one. By Ville’s inequality the probability of ever reaching 100 in one such null watch is at most 1%. This applies to the release evidence only. It excludes service alarms, multiple watches, post-hoc selection of groups, correlated units, repeated resets and misspecified assignment. It is neither a posterior probability nor an empirical production guarantee.

Background reading includes [Howard et al. on time-uniform martingale bounds](https://arxiv.org/abs/1808.03204) and the [Fisher noncentral hypergeometric distribution](https://docs.scipy.org/doc/scipy/tutorial/stats/discrete_nchypergeom_fisher.html). Relay implements a particular combination of established techniques. We make no priority claim.

## Evaluation protocol

The initial [pilot](pilot.json) used 1,000 rollouts per scenario across eight scenarios. We then froze the detector, used five fresh seeds with 400 trials per seed per condition and added a misspecification stress test. A fixed-start comparator was added after the first held-out run. Rerunning reproduced all prior counts exactly. The cluster correction was designed after seeing its failure case, so its paired result is diagnostic.

Every rollout has 12 batches of 50 canary and 950 stable observations. The first eight conditions use independent binomial draws. The ninth deliberately violates independence. All methods see the same draws. This compares the decision tools, independent of model calls, network latency and human behavior.

- Wilson is the v2 release trigger recomputed after each cumulative batch, excluding its sparse-sample abstentions and separate temporal alerts.
- Pooled uses the same sequential machinery with region labels removed.
- Fixed matches regions with one common shift starting at the first batch. It mixes the same four odds ratios.
- Flexible is the v3 matched mixture with local and late alternatives.

| Scenario | Wilson | Pooled | Fixed | Flexible | Desired behavior |
|---|---:|---:|---:|---:|---|
| Healthy | 32 | 4 | 4 | 5 | Avoid release flags |
| Shared outage | 118 | 3 | 4 | 6 | Escalate service separately |
| Traffic mix only | 2,000 | 2,000 | 7 | 6 | Avoid release flags |
| Small regression | 1,937 | 1,981 | 1,984 | 1,977 | Detect |
| Large regression | 2,000 | 2,000 | 2,000 | 2,000 | Detect |
| Late regression | 1,971 | 1,997 | 1,996 | 1,998 | Detect at or after onset |
| Regional regression | 1,950 | 1,983 | 1,986 | 1,995 | Detect |
| Masked regression | 2 | 0 | 1,580 | 1,945 | Detect |
| Clustered null, deliberately invalid units | 350 | 616 | 341 | 758 | Avoid release flags |

Counts are first release signals per 2,000 simulated rollouts. For the late change, Wilson fired early 29 times, pooled 3, fixed 4 and flexible 2. Early flags do not count as detections. The [raw data](heldout.json) also records median detection batch conditional on triggering and counts through batch two. The aggregate column in the JSON is an independent cumulative service-rate baseline. It differs from the live per-batch service safeguard.

**Cost of flexibility.** At a small global shift, fixed detects seven more cases than flexible. Median detection for flexible occurs at batch four versus batch two for Wilson. At a late shift the flexible median is batch eight versus nine for fixed. The outputs reflect these specific generators. Choosing only the favorable scenarios would overstate the benefit.

**Traffic model.** Healthy is 0.5% in each region. Shared rises to 6% on both arms at batch four. Small adds three percentage points, large adds 14.5 points, late adds 12 points from batch eight and localized adds six points only in the west. Those conditions split traffic evenly by region. Mix-only has 6% eastern and 0.1% western risk on both versions, with 45 of 50 canary units and 95 of 950 stable units in the east. Masked reverses those regional allocations and adds three points to canary risk within both regions.

**Dependence stress test.** Five identical requests share each independent outcome. The [paired correction](cluster.json) divides generated counts by the known replication factor, recovering the underlying units. The 758 incorrect release flags fall to zero on these 2,000 trials. Real retry groups vary in size. The importer groups by unit identifier and marks any 5xx response as a unit failure. Do not divide real counts by a guessed factor. Unequal follow-up and dependence between units can still bias the result.

## Orchestration measurement

[Recorded timings and fault cases](orchestration.json) compare the same LangGraph flow at concurrency one and four. Each model adapter sleeps 40 ms per logical call, with six calls, empty history, one warm-up pair and 30 measured pairs alternating order. Output equality is checked after removing elapsed times. Median serial and parallel times were 262.37 ms and 146.58 ms. Median paired speedup was 1.80×. The corresponding p95 values were 301.67 and 253.55 ms. These numbers describe scheduling under scripted I/O, with no paid provider requests.

The healthy control completed. All eleven scripted faults routed to review, including wrong evidence IDs, duplicate citations, an ungrounded diagnosis, provider uncertainty and a memory outage. The unsupported diagnosis was accepted in the initial probe. The revised response schema rejects free-text verdicts, checks specialist finding labels against tool fields and renders the first two ranked observations directly. This prevents that specific failure mode. Bad measurements, misleading questions, untrusted review notes and imperfect model prioritization remain possible.

## Reproduction

Use Python 3.12 and the full requirements. Run the commands from the root. The first two scripts use fixed random seeds. Wall-clock timing will vary.

~~~sh
python trial.py > trial-local.json
python cluster_check.py > cluster-local.json
diff -u docs/heldout.json trial-local.json
diff -u docs/cluster.json cluster-local.json
python orchestration_bench.py
python build_lab.py
~~~
