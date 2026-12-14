# ADR 0003: Bradley-Terry preference estimator with selectable update variants

Status: accepted. Default variant: `gradient` (chosen by the ablation in `docs/benchmark-results.md`).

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

- Variant choice came from the ablation: `gradient` has the lowest regret for Greedy, LinUCB and
  BT-UCB. `map_refit` and `sgd_decay` were both worse (single-run sensitivity points, no CIs).
- `map_refit` reads storage on every round and grows linearly with history.
