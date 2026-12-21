# Benchmark protocol (pre-registered)

Written before the full run. Changes after a run are recorded as deviations, not
silent edits. Config: `configs/benchmark.yaml`. Runner: `scripts/run_benchmark.py`.

## Design

- Catalog: `data/embeddings/embeddinggemma2_1k_v1/` (1,000 items, 768-d).
- Personas: stable, evolving, narrow, diverse, noisy (`evaluation/domain/personas.py`).
- Policies: Random (baseline), Greedy, LinUCB. Deterministic slates (temperature 0,
  exploration slice rate 0). BT-UCB is not included.
- Units: 200 simulated users per persona for each of 5 seeds, so 1,000 paired units
  per persona. Each unit fixes anchors, user noise seed, recommender seed and item
  bias. Every policy runs the same units (common random numbers).
- Rounds: 30 per unit.
- Ground truth: embedding cosine to latent anchors, plus metadata effects for
  `department` and `clothing_type`, plus fixed per-item nuisance, plus Gumbel choice
  noise (`evaluation/domain/ground_truth.py`).

## Primary metric

Cumulative regret at round 30: the sum over rounds 1 to 30 of (best utility in the
candidate pool minus best utility shown). Lower is better.

## Hypotheses

- H1 (directional): in every persona, Greedy and LinUCB have lower cumulative regret
  at round 30 than Random.
- H2 (no direction stated): LinUCB versus Greedy. The sign is reported either way.

## Statistics

- Comparisons: Greedy-Random, LinUCB-Random and LinUCB-Greedy, in each of 5 personas
  (15 tests).
- Paired percentile bootstrap, 10,000 resamples, 95% CI on the mean difference.
- Two-sided bootstrap p-value. Holm step-down correction across all 15 tests.
- Significance threshold: Holm-adjusted p < 0.05.

## Secondary metrics (reported, not used for decisions)

Mean slate utility, Kendall tau, pairwise accuracy on a fixed 200-item probe set,
recovery cosine, coverage of the catalog, intra-list diversity, and rounds to reach a
mean-utility threshold of 0.5.

## Limitations

- Ground truth is simulated. Results validate the learning loop, not real-user taste.
- The attribute and nuisance terms are our modeling choices. A method that wins here
  may not win on real data.
- The probe set is the first 200 catalog items, so pairwise accuracy measures
  generalization over the catalog, not held-out user ratings.

## Amendment 1 (before the rerun)

The first full run (discarded, no results kept) had two defects found in review:

- The Random arm was not uniform. Its slate came from diversity-ordered MMR argmax with temperature 0. Random now samples uniformly without replacement, with exact propensity 1/(N-k) per slot.
- The recommender RNG was unseeded, so cold-start pools were not reproducible. The recommender now takes the run seed.

Also changed, not affecting hypotheses: learning metrics (pairwise accuracy, recovery cosine) are computed from the decision-time state, so they are held out from the round's feedback, as in the Play page. Rounds are 1-based. The runner pins BLAS to one thread per process. The hypotheses, configuration, metrics and statistics above are unchanged.

## Amendment 2 (after the first valid run, before the rerun with BT-UCB)

The valid run (`results/benchmark-4eeee161184e`, git `3a2a5fb` plus Amendment 1 changes, uncommitted) gave:

- H1 holds: Greedy and LinUCB have lower cumulative regret than Random in all 5 personas (Holm p = 0.0015 each).
- H2: LinUCB has higher regret than Greedy in 4 of 5 personas (difference 0.20 to 0.47), with Holm p between 0.065 and 0.37. None is significant. LinUCB does not beat Greedy.

Plan row 13 says to add BT-UCB when LinUCB does not beat Greedy. This amendment does that and records the following, before the rerun:

- The policy set becomes Random, Greedy, LinUCB and BT-UCB. BT-UCB uses the diagonal approximation (`recommendation/domain/policies/btucb.py`), with alpha = 1.0 and the same regularization as LinUCB.
- H1 and H2 (15 tests) are unchanged in definition.
- BT-UCB comparisons (BT-UCB minus Random, Greedy and LinUCB, plus BT-UCB minus Greedy and LinUCB, in each persona) are reported as an extension, not as part of H1 or H2.
- Holm correction is applied across all 30 comparisons together (`evaluation/application/benchmark.py`). This is more conservative than separate families. Every conclusion in the report holds under it.
- Sensitivity sweeps (`configs/ablation/`, one parameter changed from the default, 100 users, seed 1, personas stable, diverse and noisy) are selection aids. Their winners are not confirmed on the full protocol unless the report says so.
- The runner records a `-dirty` suffix on the git SHA when `src`, `scripts`, `configs` or `app` have uncommitted changes.
- Round-level median time-to-threshold uses a threshold of 0.5 mean utility, which almost every policy reaches in round 1. It is reported but not interpretable, and is not used for any decision.

## Amendment 3 (before the next rerun; supersedes the regret definition)

Regret was measured against the best item in the policy's own candidate pool. That pool
depends on the policy, so regret values were not comparable across policies. The
regret reference is now the best item in the whole catalog for that user at that round.
The reference does not depend on the policy, and shown items are indexed into the same
utility vector, so regret is never negative.

Two further changes take effect in the same rerun. The random arm draws its pool
uniformly, not from the learned preference (the earlier random arm was not a uniform
baseline). Serving applies the hard showing cap (2) and the repeat penalty chosen by
`scripts/sweep_repeat_penalty.py`. The sweep rule was fixed before the sweep ran: lowest
mean regret among penalties with repeat share at most 5%.

Results from the earlier 4-policy run (`docs/results/benchmark-07d400400321`) used the old
regret definition and the non-uniform random arm. They are kept for history and are not
comparable with the rerun.

## Amendment 4 (2026-12-17, pre-registered; before any retention, drift or serving-temperature run)

Adds a retention metric, a learner-drift scenario and gates for the learner's drift away from
the stated preference. Nothing in this amendment has been run when it is written. The protocol
rules below are fixed before any result exists.

**Metrics** (defined in `closet_canvas.evaluation.domain.metrics`, unit-tested on known values):

- `anchor_retention`: anchor = centroid of the user's onboarding picks, fixed after onboarding.
  Threshold tau_u = 10th percentile of catalog cosine to the anchor. Per round, the share of
  shown items with cosine at or above tau_u. Simulation-only: the anchor is the synthetic user's
  stated preference, not a real user's.
- `drift`: mean cosine of each slate's items to the previous round's top-ranked item. Diagnostic
  for H3, not a decision metric.
- `reinforcement_share`: share of rounds where the user's ranking equals the displayed order.
  Diagnostic for H5.
- `target_share`: deferred to the drift scenario (its target set is defined there).

Per-round fields are recorded from C3. Simulator summaries aggregate them from C5 onward.

**Gate S0 (serving temperature).** Grid: tau in {0.05, 0.1, 0.25, 0.5, 1.0, 2.0}, learned arm,
same users and seeds as the primary run. Choose the largest tau whose round-30 regret is within
0.3 of tau = 0 and whose round-30 `anchor_retention` is no lower than at tau = 0. If none
qualifies, the provisional default (1.0) is replaced by the smallest grid value above 0 and the
owner is told. Reported with Holm-corrected paired intervals.

**Gate S1 (fixes).**

1. Baseline: current BT-UCB at the S0 temperature, onboarding on, learner-drift scenario. A fix
   is considered only if `anchor_retention` falls significantly across rounds in the baseline.
   If it does not, no fix is chosen from the plan.
2. Each fix against the baseline, same users and seeds. Primary: `anchor_retention` at round 30.
   Secondary: regret at round 30, noise threshold 0.3. Holm across comparisons.
3. A fix passes only if retention improves significantly and regret does not worsen beyond 0.3.
4. Both scenarios (learner-drift and two-mode) must pass before any default changes.

**Gate S2.** Onboarding enters the simulator once. Results before and after are reported
separately and not compared as one series.

**Power.** Before the baseline run, estimate by simulation the number of users per persona needed
to detect a retention difference of 0.05 with 80% power at the Holm-corrected level. Report the
estimate; the users-per-persona count is set from it only if it is larger than the current 200.

**Scope.** The learner-drift scenario keeps the true taste fixed and removes `drift_rate`. The
existing `evolving` persona (true taste drift) stays as a separate scenario.

## Amendment 5 (2026-12-17, pre-registered; before any S1 run)

Defines the S1 sweep for the three learner fixes. Each factor is varied alone against the
baseline, so the comparisons stay few and interpretable (a full grid is not run).

- Scenarios: `learner_drift` and `two_mode` (`configs/benchmark-drift.yaml`), onboarding on,
  BT-UCB, same users and seeds as the baseline. Temperature: the value set by gate S0.
- Baseline: prior_strength 0, max_step 0, no_change_weight 1.
- Variants (one at a time): prior_strength in {0.5, 2.0} (R1); max_step in {0.05, 0.1} (R2);
  no_change_weight in {0.5, 0.0} (R3).
- Primary metric: `anchor_retention` at round 30, paired against the baseline on the same units.
- Secondary metric: regret at round 30, paired. Noise threshold 0.3.
- Statistics: paired bootstrap CI, paired bootstrap p-value, Holm across all variant
  comparisons within a scenario.
- Decision rule: a variant passes only if its primary difference is positive with Holm-adjusted
  p < 0.05 and its secondary difference is no worse than 0.3. A variant must pass in both
  scenarios before any default changes (gate S1, step 4).
- Scope: the recommender's no-change weight applies to the preference estimator only. The
  BT-UCB policy update is not weighted (stated limitation).
- Not run when written. Results will be appended as a separate section with the run's digest.
