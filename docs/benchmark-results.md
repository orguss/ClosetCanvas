# Benchmark results

Pre-registered protocol: `docs/benchmark-protocol.md` (amendments 1 and 2).
Config: `configs/benchmark.yaml`. Full evidence: `docs/results/benchmark-07d400400321/`
(`summary.json`, `manifest.json`). Raw per-round arrays are in the ignored `results/`.

## Setting

- Catalog: 1,000 items (500 Men, 500 Women), EmbeddingGemma-2 768-d (`embeddinggemma2_1k_v1`).
- Simulated users: 5 personas x 200 users x 5 seeds = 1,000 paired units per persona, 30 rounds.
- Policies: Random (uniform), Greedy, LinUCB (diagonal), BT-UCB (diagonal approximation).
- Ground truth is simulated (embedding cosine to latent anchors, metadata terms, nuisance, choice noise).
  These results validate the learning loop, not real-user taste.

## Primary metric: cumulative regret at round 30 (lower is better)

Re-run after the regret-reference fix (whole-catalog oracle), uniform random arm, and repeat
control (`docs/benchmark-protocol.md` amendment 3). Average over the 5 personas (per-persona values in `summary.json`):

| policy | mean cumulative regret | coverage | intra-list diversity |
|---|---|---|---|
| random | 20.31 | 0.140 | 0.357 |
| greedy | 15.24 | 0.140 | 0.291 |
| linucb | 15.39 | 0.097 | 0.248 |
| btucb | 15.17 | 0.141 | 0.286 |

## Pre-registered hypotheses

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

`configs/ablation/*.yaml`: one parameter changed from the baseline, 100 users per persona, seed 1,
personas stable, diverse and noisy. Mean cumulative regret at round 30 over those personas, from the
fixed harness (regret reference fix, uniform random arm, repeat control). Run by
`scripts/run_ablations.sh`, summarized by `scripts/summarize_ablation.py`.

**These are sensitivity points, not confirmations.** Each point is one seed with no confidence
intervals. Treat differences below about 0.3 as noise. Pool-size rows change the regret oracle, so they
are not comparable to the baseline.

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
| pool 200 (regret oracle changes) | 20.457 | 15.715 | 16.303 | 15.714 |
| pool 50 (regret oracle changes) | 20.431 | 15.750 | 14.940 | 15.503 |
| steps 20 | 20.463 | 16.005 | 15.734 | 15.810 |
| steps 300 | 20.463 | 15.384 | 16.418 | 15.321 |
| temperature 0.5 | 20.463 | 15.484 | 15.278 | 15.497 |
| temperature 1.0 | 20.463 | 15.462 | 15.565 | 15.555 |
| variant map-refit | 20.463 | 15.793 | 15.710 | 15.771 |
| variant sgd-decay | 20.463 | 15.701 | 15.732 | 15.580 |

Caveat from the baseline run: the baseline row here is 100 users on 3 personas, not the full 5-persona run above.

## Serving temperature sweep (S0, pre-registered rule)

Source: `docs/results/temperature-sweep/summary.json`. BT-UCB, learner-drift and two-mode
personas, onboarding on, 2000 paired units, primary round 30.

| tau | regret diff vs tau 0 (95% CI) | retention diff | within 0.3 | retention not lower |
|---|---|---|---|---|
| 0.05 | -0.0001 (-0.014, 0.014) | -0.0004 | yes | no |
| 0.10 | -0.013 (-0.027, 0.001) | +0.011 | yes | yes |
| 0.25 | -0.038 (-0.051, -0.024) | +0.016 | yes | yes |
| 0.50 | -0.037 (-0.050, -0.024) | +0.018 | yes | yes |
| 1.00 | -0.035 (-0.048, -0.021) | +0.020 | yes | yes |
| 2.00 | -0.035 (-0.048, -0.022) | +0.018 | yes | yes |

The pre-registered rule selects the largest qualifying value, tau = 2.0, which is the top of
the grid. Sampling reduces regret against tau = 0 at tau >= 0.25 (Holm p = 0.0006). The
rule does not test values above 2.0; a higher grid would need a new amendment. Set as
`CC_TEMPERATURE` default (plan C8).

## Drift sweep (S1, amendment 5)

Source: `docs/results/drift-sweep/summary.json`. BT-UCB at the S0 temperature (tau = 2.0),
learner-drift and two-mode personas, onboarding on, 1000 units per persona, round 30. Each
variant is compared with the baseline on retention. Holm across all comparisons.

| variant | learner_drift retention diff (95% CI) | two_mode retention diff (95% CI) | regret within noise | passes both |
|---|---|---|---|---|
| prior_0.5 | +0.027 (+0.017, +0.036) | +0.035 (+0.025, +0.045) | yes | yes |
| prior_2.0 | +0.024 (+0.015, +0.034) | +0.035 (+0.026, +0.045) | yes | yes |
| max_step_0.05 | +0.033 (+0.024, +0.042) | +0.041 (+0.031, +0.050) | yes | yes |
| max_step_0.1 | +0.028 (+0.018, +0.037) | +0.035 (+0.026, +0.045) | yes | yes |
| no_change_0.5 | +0.001 (-0.004, +0.006) | +0.003 (-0.002, +0.009) | yes | no |
| no_change_0.0 | -0.001 (-0.005, +0.004) | +0.001 (-0.004, +0.006) | yes | no |

Four variants pass both scenarios. The two no-change variants do not reduce retention
loss on their own. Defaults were not changed by this run: the sweep reports only, and
the choice between passing variants is recorded in ADR 0011 (plan C25), pending owner
review. Regret-within-noise uses the 0.3 tolerance from amendment 4; regret difference is
variant minus baseline (positive means higher regret). All variants stay within the 0.3 tolerance.

## Decisions

- **Preference estimator (plan row 12): keep the gradient variant (A).** MAP refit and SGD with decay
  are within noise of the baseline (btucb 15.77 and 15.58 vs 15.71; greedy 15.79 and 15.70 vs 15.87).
  No evidence to switch.
- **Serving temperature: INVALID, re-run pending (plan C7).** The tau 0.5 and 1.0 rows were produced
  with a sampler bug: learned policies reported selection probability 1.0, so slates were sampled
  uniformly over the candidate pool and ignored scores. Those rows therefore show no effect of
  temperature and do not support "no regret cost". Fixed in the serving revision of ADR 0002. The
  pre-registered sweep (gate S0) replaces these rows.
- **Regularisation: keep l2 = 0.**  l2 0.1 raises regret for every learned policy (about +2).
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
- Reproduce: `uv run --locked python scripts/run_benchmark.py configs/benchmark.yaml --workers 16`,
  then compare `summary.json` digests. The run is deterministic under fixed seeds
  (verified by identical summary and per-round arrays on a repeated slice).
