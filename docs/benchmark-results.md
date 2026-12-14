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

Average over the 5 personas:

| policy | mean cumulative regret | coverage | intra-list diversity |
|---|---|---|---|
| random | 11.02 | 0.116 | 0.315 |
| greedy | 6.44 | 0.038 | 0.276 |
| linucb | 6.83 | 0.027 | 0.226 |
| btucb | 5.78 | 0.038 | 0.261 |

## Pre-registered hypotheses

- **H1 (Greedy and LinUCB beat Random in every persona): supported.** Differences are
  -3.6 to -5.0 (Greedy) and -3.4 to -4.6 (LinUCB), with Holm p = 0.003 in all 10 tests.
  Raw bootstrap p is at its floor, 1/10,001, times 30 Holm steps.
- **H2 (LinUCB vs Greedy, either sign): Greedy has lower regret, not significant.** LinUCB minus
  Greedy is +0.20 to +0.47 in every persona, with Holm p = 0.09 (stable, evolving, narrow,
  diverse) and 0.37 (noisy). LinUCB does not beat Greedy, so the plan's row 13 trigger applies.

## Extension: BT-UCB (exploratory, same Holm correction across all 30 comparisons)

- BT-UCB has lower regret than Greedy in all 5 personas. Holm p = 0.003 in four personas and
  0.09 in noisy. The noisy result is not significant.
- BT-UCB has lower regret than LinUCB in all 5 personas. Holm p = 0.003 in four personas and
  0.007 in noisy.
- BT-UCB uses the diagonal approximation. The full-matrix method is not measured here.

Full comparison table: `docs/results/benchmark-07d400400321/summary.json` (`comparisons`).

## Preference-estimator variants and sensitivity (ablation)

`configs/ablation/*.yaml`: one parameter changed from the default, 100 users per persona, seed 1,
personas stable, diverse and noisy. Mean cumulative regret over those personas. **These are
sensitivity points, not confirmations, and they carry no confidence intervals.** Each line is
a single run, so differences below about 0.3 should be treated as noise.

| point | random | greedy | linucb | btucb |
|---|---|---|---|---|
| baseline (gradient, tau 0, alpha 1, rho 0, div 0.15) | 11.21 | 7.20 | 7.10 | 6.38 |
| variant-map-refit | 10.98 | 7.54 | 7.42 | 6.79 |
| variant-sgd-decay | 11.04 | 7.43 | 7.90 | 6.67 |
| temperature-0.5 | 11.21 | 10.37 | 10.89 | 10.49 |
| temperature-1.0 | 11.21 | 10.95 | 11.15 | 10.91 |
| exploration-rate-0.2 | 11.58 | 6.62 | 7.28 | 5.98 |
| alpha-0.5 / alpha-2.0 | 11.21 | 7.20 | 7.04 / 7.08 | 6.34 / 6.36 |
| diversity-0.0 / 0.3 | 11.21 | 7.07 / 7.19 | 7.04 / 7.34 | 6.27 / 6.03 |
| lr-0.03 / lr-0.3 | 10.91 / 11.58 | 6.81 / 6.84 | 7.47 / 6.71 | 6.52 / 6.29 |
| steps-20 / steps-300 | 11.04 / 11.64 | 7.43 / 6.87 | 7.51 / 6.69 | 6.55 / 6.22 |
| l2-0.1 | 12.23 | 7.06 | 6.86 | 6.66 |
| dim-256 | 11.18 | 7.06 | 7.72 | 6.60 |
| pool-50 / pool-200 | 8.48 / 13.68 | 5.02 / 8.19 | 5.20 / 8.91 | 4.68 / 7.49 |

Pool size changes the regret oracle (best item in the pool), so pool-size rows are not comparable
to the baseline.

## Decisions

- **Preference estimator (plan row 12): keep the gradient variant (A).** MAP refit and SGD with
  decay are both worse for every policy.
- **Serving temperature: keep tau = 0 (argmax).** Stochastic slates (tau 0.5 or 1.0) cost about
  3 to 4 units of regret per user. Logged propensities at tau = 0 are 1.0, so off-policy evaluation
  needs a separate randomized logging experiment. ADR 0002 is revised to say so.
- **Serving policy: BT-UCB** (diagonal). It has the lowest regret in every persona in the full run.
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
