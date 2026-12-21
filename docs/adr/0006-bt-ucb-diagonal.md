# ADR 0006: Diagonal BT-UCB as the uncertainty-aware pairwise policy

Status: accepted. Measured in the full benchmark (`docs/benchmark-results.md`): lowest regret in all 5 personas.

## Context

LinUCB models per-item rewards with a diagonal design matrix. The learner works from ranked
pairs, so a pairwise (dueling-bandit) uncertainty model fits better. BT-UCB (Bengs et al.,
ICML 2022) uses the Bradley-Terry information matrix A = lambda I + sum p(1-p) d d^T over
compared pairs. In the valid benchmark (3 policies, `3a2a5fb` plus amendment 1) LinUCB did not
beat Greedy, which is the trigger in plan row 13.

## Decision

- Implement BT-UCB with a diagonal approximation of A (`recommendation/domain/policies/btucb.py`).
  The state is O(d) per user, like LinUCB, and persists through the same policy-state record.
- Score = p . e + alpha * sqrt(sum_i e_i^2 / A_ii), with alpha = 1.0 and the LinUCB regularization.
- The full-matrix version (256-d) is deferred. It needs a d x d state per user, about 65k floats
  for 256-d, which the JSON store cannot hold cheaply at scale.

## Consequences

- The diagonal approximation ignores cross-dimension information. The benchmark measures the
  approximation, not the full method. Report it as "diagonal BT-UCB".
- The pairwise update uses the decision-time preference, the same snapshot as the policy
  update in ADR 0005's lifecycle, so repeated replays give the same state.
- BT-UCB is the default serving policy (`CC_POLICY`, default `btucb`), set from the full run.
  Against Greedy on the noisy persona the gap is not significant (Holm p = 0.09).
