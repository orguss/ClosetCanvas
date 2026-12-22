# ADR 0003: Bradley-Terry preference estimator with selectable update variants

Status: Accepted. Default variant: `gradient`, kept after the ablation (`docs/results/ablation/summary.txt`).

## Context

Rankings give pairwise preferences: each higher-ranked product beats each lower-ranked
product. A Bradley-Terry model with linear utility `preference · embedding` fits
these pairs with a logistic loss and L2 regularization.

## Decision

Pairs come from `ProcessedFeedback.pairwise_preferences`. The estimator does not rebuild
them. Three variants share that input (`PreferenceConfig.variant`):

- `gradient` (A): gradient descent on this round's pairs, starting from the stored state.
- `sgd_decay` (C): one pass of per-pair SGD with step `learning_rate / (1 + decay · n)`.
- `map_refit` (B): refit from zero on every stored pair. The Recommender supplies the
  user's stored history through the same feedback processor.

## Consequences

- In the ablation (one seed, 100 users per persona, no CIs), `map_refit` and `sgd_decay` are
  within 0.3 of `gradient` in mean regret for Greedy, LinUCB and BT-UCB, which is below the
  ablation's noise level. `gradient` stays the default.
- `map_refit` reads storage on every round and grows linearly with history.
