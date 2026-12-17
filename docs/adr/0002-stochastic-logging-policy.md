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

## Revision 2 (2026-12-17): stochastic serving for the learned arm

Supersedes the serving default in the earlier revision and plan A6.

- The first slate of each session is the argmax (no propensity noise before the first ranking).
- Later slates sample slot by slot from the softmax over the candidate scores at
  `temperature` (`CC_TEMPERATURE`). Each slot's probability and the slate propensity are logged.
- The default temperature is provisional (1.0). The pre-registered sweep (benchmark protocol,
  gate S0) sets the final value.
- The random arm is unchanged.

Bug fixed with this revision: `SlateBuilder.sample_candidate` used policy-supplied
`selection_probability` whenever present. Learned policies (BT-UCB, LinUCB, Greedy) report 1.0 as a
marker, so their slates were sampled uniformly and ignored scores. Reproduced in a unit test
(`tests/rl_recommender/test_slate.py`). Only the random policy's probabilities are a real
distribution, and the random arm never reaches this path.

Consequence for earlier evidence: the serving-temperature rows in `docs/benchmark-results.md`
(tau 0.5 and 1.0) were produced with the bug. They measured uniform sampling over the candidate
pool, not softmax sampling. They do not support "no regret cost". They are to be re-run under the
fixed sampler (gate S0).

Off-policy evaluation still needs logged propensities. With this revision, rounds 2 onward log
them. The first slate logs propensity 1.0 by design.
