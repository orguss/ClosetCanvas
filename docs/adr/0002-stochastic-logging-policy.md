# ADR 0002: Stochastic slate sampling with exact propensities

Status: accepted, revised after the ablation (see the Revision section). The open serving question is settled by ADR 0008.

## Context

Off-policy evaluation needs overlap and known propensities. An argmax policy logs
propensity 1.0 for the chosen slate, so the logs say nothing about alternatives.

## Decision

- Slates are sampled slot by slot from a softmax over the remaining candidates
  (Plackett-Luce, equivalent to Gumbel top-k). Temperature `τ` is `SlateConfig.temperature`.
- `τ = 0` keeps the deterministic argmax used by Greedy and the benchmark.
- Each slot's conditional probability and the product (slate propensity) are logged in
  `PolicyDecision` and `RecommendationSlate`.
- Every pool item has strictly positive probability for `τ > 0`.

## Consequences

- Full-slate IPS is valid only with overlap. The simulator check
  (`sim/ope_validation.py`) shows effective sample size of about 3 of 150 when the target
  is sharper than the logger (τ 0.1 vs 0.5), and about 77 of 150 when it is softer (τ 0.3).
- SNIPS was the most accurate estimator in both regimes. Doubly robust estimation
  depends on the reward model, which here is linear in the mean slate embedding.
- Benchmark runs use `τ = 0`. Stochastic logging is used for the off-policy check only.

## Revision (after the ablation)

Serving uses tau = 0 (argmax) by default. The first ablation (`docs/benchmark-results.md`)
showed tau 0.5 and 1.0 raising regret by 3 to 4 units. That run used the pre-fix harness. The
re-run under the fixed harness shows no such cost (tau 0.5 and 1.0 within noise of tau 0). The
default is kept only because plan A6 approved deterministic serving. Revisit this default
(see `docs/benchmark-results.md`, Decisions).

So stochastic sampling is opt-in (`CC_TEMPERATURE`, `SlateConfig.temperature`), not the serving
default. Logged propensities at tau = 0 are exactly 1.0, so logs from serving alone do not
support off-policy evaluation. Off-policy evaluation needs a randomized logging experiment
(for example a small share of users at tau > 0). That experiment needs a product decision on
the cost, which is not made here.
