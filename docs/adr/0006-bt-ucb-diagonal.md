# ADR 0006: Diagonal BT-UCB as the uncertainty-aware pairwise policy

Status: Accepted. In the full benchmark (`docs/results/benchmark-07d400400321/summary.json`),
BT-UCB has lower regret than LinUCB in the stable, evolving and narrow personas (Holm
p ≤ 0.036) and does not differ significantly from Greedy in any persona (Holm p ≥ 0.79).

## Context

LinUCB models per-item rewards with a diagonal design matrix. The learner works from ranked
pairs, so a pairwise (dueling-bandit) uncertainty model fits better. BT-UCB (Bengs et al.,
ICML 2022) uses the Bradley-Terry information matrix A = lambda I + sum p(1-p) d d^T over
compared pairs. In the three-policy benchmark run on `3a2a5fb` with uncommitted harness
fixes, LinUCB did not beat Greedy, which was the agreed condition for adding a pairwise policy.

## Decision

- Implement BT-UCB with a diagonal approximation of A (`recommendation/domain/policies/btucb.py`).
  The state is O(d) per user, like LinUCB, and persists through the same policy-state record.
- Score = p . e + alpha * sqrt(sum_i e_i^2 / A_ii), with alpha = 1.0 and the LinUCB regularization.
- The full-matrix version (256-d) is deferred. It needs a d x d state per user, about 65k floats
  for 256-d, which the JSON store cannot hold cheaply at scale.

## Consequences

- The diagonal approximation ignores cross-dimension information. The benchmark measures the
  approximation, not the full method. Report it as "diagonal BT-UCB".
- The pairwise update uses the decision-time preference stored with the slate, the snapshot
  every policy update uses (`docs/rl_recommender_design.md`, "Learning from a ranking"), so
  repeated replays give the same state.
- BT-UCB is the default serving policy (`CC_POLICY`, default `btucb`). It shows no significant
  advantage over Greedy in the full run, so keeping it over Greedy is a judgment call.
