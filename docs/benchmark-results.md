# Benchmark results

Method, metrics and statistics: `docs/evaluation.md`.
Config: `lab/configs/benchmark.yaml`. Full evidence: `docs/results/benchmark-07d400400321/`
(`summary.json`, `manifest.json`). Raw per-round arrays are in the ignored `results/`.

## Provenance of the primary run

`docs/results/benchmark-07d400400321/` holds the rerun recorded by commit 261344a. That
commit overwrote the earlier run in the same directory, recorded by 869ad66, because both
runs had the same config digest; the earlier run exists only in git history. The rerun's
manifest records `725e33d…-dirty`: a commit on no branch, plus uncommitted changes. Since
then `BenchmarkConfig` has gained fields (`pool_strata`, `exposure_penalty`, `slate_method`,
the three `preference_*` learner-fix fields, `onboard`, and the attractor fields of the
ground truth), so `lab/configs/benchmark.yaml` now has a different digest and a new run writes
to a different directory. Whether the current code reproduces these numbers is untested.

## Setting

- Catalog: 1,000 items (500 Men, 500 Women), EmbeddingGemma-2 768-d (`embeddinggemma2_1k_v1`).
- Simulated users: 5 personas x 200 users x 5 seeds = 1,000 paired units per persona, 30 rounds.
- Policies: Random (uniform), Greedy, LinUCB (diagonal), BT-UCB (diagonal approximation).
- Ground truth is simulated (embedding cosine to latent anchors, metadata terms, nuisance, choice noise).
  These results validate the learning loop, not real-user taste.

## Primary metric: cumulative regret at round 30 (lower is better)

Regret is measured against the best item in the whole catalog, the random arm is uniform, and
every policy applies the showing cap (`docs/evaluation.md`). Average over the
5 personas (per-persona values in `summary.json`):

| policy | mean cumulative regret | coverage | intra-list diversity |
|---|---|---|---|
| random | 20.31 | 0.140 | 0.357 |
| greedy | 15.24 | 0.140 | 0.291 |
| linucb | 15.39 | 0.097 | 0.248 |
| btucb | 15.17 | 0.141 | 0.286 |

## Learned policies against Random, and LinUCB against Greedy

- **H1 (Greedy and LinUCB beat Random in every persona): supported.** Greedy minus Random is
  -2.8 to -5.9; LinUCB minus Random is -3.1 to -5.5. Holm p = 0.003 in all 10 tests.
- **H2 (LinUCB vs Greedy, either sign): mixed, no single direction.** LinUCB minus Greedy is
  +0.40 (stable, Holm p = 0.018) and +0.45 (evolving, p = 0.006): Greedy is better there.
  Narrow is +0.36 (p = 0.066, not significant). Diverse (-0.08, p = 1.0) and noisy (-0.37, p = 0.30)
  are not significant. LinUCB does not beat Greedy in any persona with significance. LinUCB also
  has lower coverage (0.097 vs 0.140).

## Extension: BT-UCB (exploratory, same Holm correction across all 30 comparisons)

- BT-UCB vs Greedy: no significant difference in any persona (Holm p >= 0.79). Mean regret
  15.17 vs 15.24. Greedy is not beaten.
- BT-UCB vs LinUCB: BT-UCB lower in stable (-0.40, p = 0.013), evolving (-0.57, p = 0.003) and
  narrow (-0.34, p = 0.036). Diverse and noisy are not significant.
- BT-UCB uses the diagonal approximation. The full-matrix method is not measured here.

Full comparison table: `docs/results/benchmark-07d400400321/summary.json` (`comparisons`).

## Preference-estimator variants and sensitivity (ablation)

`lab/configs/ablation/*.yaml`: one parameter changed from the baseline, 100 users per persona, seed 1,
personas stable, diverse and noisy. Mean cumulative regret at round 30 over those personas, from the
same harness as the primary run. Run by `lab/run_ablations.sh`, summarized by
`lab/src/closet_lab/scripts/summarize_ablation.py`; the table is `docs/results/ablation/summary.txt`. The
summary script finds each run directory by its config digest, so it no longer finds these
runs (see the provenance section).

**These are sensitivity points, not confirmations.** Each point is one seed with no confidence
intervals. Treat differences below about 0.3 as noise.

| point | random | greedy | linucb | btucb |
|---|---|---|---|---|
| baseline (gradient, tau 0, alpha 1, rho 0, div 0.15) | 20.463 | 15.873 | 15.955 | 15.705 |
| alpha 0.5 | 20.463 | 15.873 | 16.061 | 15.714 |
| alpha 2.0 | 20.463 | 15.873 | 16.092 | 15.730 |
| dim 256 | 20.462 | 15.982 | 16.319 | 16.009 |
| diversity 0.0 | 20.463 | 15.534 | 16.194 | 15.752 |
| diversity 0.3 | 20.463 | 15.598 | 16.009 | 15.447 |
| exploration rate 0.2 | 20.455 | 15.638 | 16.097 | 15.733 |
| L2 0.1 | 20.463 | 17.828 | 17.142 | 17.675 |
| lr 0.03 | 20.463 | 15.950 | 15.911 | 16.100 |
| lr 0.3 | 20.463 | 15.408 | 16.414 | 15.360 |
| pool 200 | 20.457 | 15.715 | 16.303 | 15.714 |
| pool 50 | 20.431 | 15.750 | 14.940 | 15.503 |
| steps 20 | 20.463 | 16.005 | 15.734 | 15.810 |
| steps 300 | 20.463 | 15.384 | 16.418 | 15.321 |
| temperature 0.5 | 20.463 | 15.484 | 15.278 | 15.497 |
| temperature 1.0 | 20.463 | 15.462 | 15.565 | 15.555 |
| variant map-refit | 20.463 | 15.793 | 15.710 | 15.771 |
| variant sgd-decay | 20.463 | 15.701 | 15.732 | 15.580 |

Caveat from the baseline run: the baseline row here is 100 users on 3 personas, not the full 5-persona run above.

## Serving temperature sweep

Source: `docs/results/temperature-sweep/summary.json`, from `lab/src/closet_lab/scripts/run_temperature_sweep.py`.
BT-UCB, learner-drift and two-mode personas, onboarding on, 2000 paired units, round 30.

| tau | regret diff vs tau 0 (95% CI) | retention diff | within 0.3 | retention not lower |
|---|---|---|---|---|
| 0.05 | -0.0001 (-0.014, 0.014) | -0.0004 | yes | no |
| 0.10 | -0.013 (-0.027, 0.001) | +0.011 | yes | yes |
| 0.25 | -0.038 (-0.051, -0.024) | +0.016 | yes | yes |
| 0.50 | -0.037 (-0.050, -0.024) | +0.018 | yes | yes |
| 1.00 | -0.035 (-0.048, -0.021) | +0.020 | yes | yes |
| 2.00 | -0.035 (-0.048, -0.022) | +0.018 | yes | yes |

The script's rule selects the largest qualifying value, tau = 2.0, which is the top of the
grid. Sampling reduces regret against tau = 0 at tau >= 0.25 (Holm p = 0.0006). Values above
2.0 are untested. 2.0 is the `CC_TEMPERATURE` default.

## Learner-fix sweep

Source: `docs/results/drift-sweep/summary.json`, from `lab/src/closet_lab/scripts/run_drift_sweep.py`. BT-UCB at
tau = 2.0, learner-drift and two-mode personas, onboarding on, 1000 units per persona,
round 30. Each variant is compared with the baseline on retention. Holm across all
comparisons.

| variant | learner_drift retention diff (95% CI) | two_mode retention diff (95% CI) | regret within noise | passes both |
|---|---|---|---|---|
| prior_0.5 | +0.027 (+0.017, +0.036) | +0.035 (+0.025, +0.045) | yes | yes |
| prior_2.0 | +0.024 (+0.015, +0.034) | +0.035 (+0.026, +0.045) | yes | yes |
| max_step_0.05 | +0.033 (+0.024, +0.042) | +0.041 (+0.031, +0.050) | yes | yes |
| max_step_0.1 | +0.028 (+0.018, +0.037) | +0.035 (+0.026, +0.045) | yes | yes |
| no_change_0.5 | +0.001 (-0.004, +0.006) | +0.003 (-0.002, +0.009) | yes | no |
| no_change_0.0 | -0.001 (-0.005, +0.004) | +0.001 (-0.004, +0.006) | yes | no |

Four variants pass both scenarios. The two no-change variants do not reduce retention
loss on their own. The script changes no default, and no choice between the passing
variants has been made, so the defaults stay prior strength 0, step cap 0 (off) and
no-change weight 1. Regret within noise means a round-30 regret difference (variant minus
baseline, positive means higher regret) of at most 0.3. All variants stay within it.

## Onboarding series and learner-drift scenarios

Both ran from commit `3514546…-dirty` (on no branch, plus uncommitted changes), later code
than the primary run, so neither is a controlled comparison with it. Both have onboarding on
and temperature 0.

- `docs/results/onboarding-series/` (`lab/configs/benchmark-onboard.yaml`, the primary
  configuration with onboarding on). Mean cumulative regret over the 5 personas: random
  20.31, greedy 14.67, linucb 14.46, btucb 14.68. Every learned policy beats random in
  every persona (-3.6 to -6.3, Holm p = 0.003). BT-UCB and Greedy do not differ in any
  persona (Holm p = 1.0). LinUCB beats both in noisy (-0.95 against Greedy, -0.98 against
  BT-UCB, Holm p = 0.003) and differs from neither elsewhere. Round-30 retention: random
  0.89 to 0.90, greedy and btucb 0.88 to 0.92, linucb 0.998 to 0.999.
- `docs/results/drift-baseline/` (`lab/configs/benchmark-drift.yaml`: learner-drift and two-mode
  personas, a 0.3 utility bonus on jackets). Mean cumulative regret, learner-drift and
  two-mode: random 20.74 and 20.51, greedy 13.80 and 13.60, linucb 14.27 and 14.18, btucb
  13.80 and 13.60. BT-UCB and Greedy do not differ (Holm p = 1.0); BT-UCB beats LinUCB by
  0.47 and 0.58 (Holm p = 0.001). Round-30 retention: random 0.89 and 0.90, greedy 0.91 and
  0.92, btucb 0.91 and 0.91, linucb 1.00 and 0.99. The summary holds round-30 retention
  only, so it does not show whether retention falls across rounds; the per-round arrays are
  not in the repository.

## Decisions

- **Preference estimator: keep the gradient variant.** MAP refit and SGD with decay
  are within noise of the baseline (btucb 15.77 and 15.58 vs 15.71; greedy 15.79 and 15.70 vs 15.87).
  No evidence to switch.
- **Serving temperature: 2.0.** The ablation rows at tau 0.5 and 1.0 sample from the softmax over
  the learned policies' scores, and their regret is below the tau 0 baseline for every learned
  policy in that table. The temperature sweep above supersedes them and set the default.
- **Regularisation: keep l2 = 0.01, the default.** l2 0.1 raises regret for every learned policy
  (+1.2 for linucb, +2.0 for greedy and btucb).
- **Serving policy: BT-UCB** (diagonal), kept as default. It is not significantly better than Greedy in any persona. It is significantly better than LinUCB in three personas. Choice is a judgment call, not a proven win over Greedy.
- **Exploration slice (rho) and diversity weight: keep defaults.** Mixed or noisy effects.
- **BT-UCB full-matrix variant: deferred.** The diagonal form is what was measured.

## Limitations

- Simulator ground truth. Results do not show real-user performance (human pilot needed).
- The attribute and nuisance terms are modeling choices. The 256-d variant changes the truth.
- Round-level "rounds to 0.5 mean utility" is reached in round 1 by almost every policy. It is
  reported but not informative.
- Ablation runs use 100 users and one seed, and have no confidence intervals.
- Dependence on the diagonal BT-UCB approximation: the result is for that approximation.
- Rerun: `uv run --locked python -m closet_lab.scripts.run_benchmark lab/configs/benchmark.yaml --workers 16`,
  then compare its `summary.json` with the kept one. The run is deterministic under fixed seeds
  (identical summary and per-round arrays on a repeated slice). It writes to a new directory
  name, and the code that produced the kept run is not on any branch (see the provenance
  section).
