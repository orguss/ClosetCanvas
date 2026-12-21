# ADR 0002: Stochastic slate sampling with exact propensities

Status: Accepted. Revision 1 kept serving deterministic, and ADR 0008 adopted that for the
pilot. Revision 2 (2026-12-17) supersedes both for serving: every slate after the first in a
session is sampled.

## Context

Off-policy evaluation needs overlap and known propensities. An argmax policy logs
propensity 1.0 for the chosen slate, so the logs say nothing about alternatives.

## Decision

- Slates are sampled slot by slot from a softmax over the remaining candidates' MMR scores.
  Temperature `τ` is `SlateConfig.temperature`. MMR scores are recomputed after every pick,
  so the slate is a Plackett-Luce draw (equivalent to Gumbel top-k) only at diversity weight 0.
- `τ = 0` keeps the deterministic argmax used by Greedy and the benchmark.
- Each slot's conditional probability and their product (the slate propensity) are recorded
  in `PolicyDecision` and `RecommendationSlate`.
- Every pool item has strictly positive probability for `τ > 0`.

## Consequences

- Full-slate IPS is valid only with overlap. The simulator check
  (`evaluation/application/ope_validation.py`) shows effective sample size of about 3 of 150 when the target
  is sharper than the logger (τ 0.1 vs 0.5), and about 77 of 150 when it is softer (τ 0.3).
- SNIPS was the most accurate estimator in both regimes. Doubly robust estimation
  depends on the reward model, which here is linear in the mean slate embedding.
- Benchmark runs use `τ = 0`. Stochastic logging is used for the off-policy check only.

## Revision 1 (after the ablation): deterministic serving by default

Superseded by Revision 2.

Serving kept `τ = 0` (argmax) as the default, and sampling was opt-in through
`CC_TEMPERATURE`. The ablation showed no regret cost at τ 0.5 or 1.0
(`docs/results/ablation/summary.txt`), but deterministic serving was the approved pilot
design. Logs at `τ = 0` carry propensity 1.0, so serving logs alone do not support off-policy
evaluation. ADR 0008 recorded this as the pilot's serving rule.

## Revision 2 (2026-12-17): stochastic serving for the learned arm

Supersedes Revision 1 and the serving decision of ADR 0008.

- The first slate of each session is the argmax (no propensity noise before the first ranking).
- Later slates sample slot by slot from the softmax over the MMR scores at `temperature`
  (`CC_TEMPERATURE`). Each slot's probability and the slate propensity are stored with the
  slate in the session data, which Stop deletes. The evaluation log records each round's
  temperature but not the propensities.
- The default temperature was 1.0 until the temperature sweep
  (`docs/results/temperature-sweep/summary.json`) set it to 2.0: the largest value on the grid
  0 to 2 whose round-30 regret stayed within 0.3 of `τ = 0` and whose anchor retention was not
  lower. The sweep supersedes the ablation's τ 0.5 and 1.0 rows, which were single-seed
  softmax runs.
- The random arm is unchanged.

Off-policy evaluation needs logged propensities, and none reach the evaluation log, so pilot
data does not support off-policy evaluation.
