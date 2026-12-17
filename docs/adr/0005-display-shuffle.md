# ADR 0005: Shuffle the displayed order of each slate

Status: superseded by ADR 0008 for the pilot. The display follows the model's ranking, at the user's request. No shuffle option exists in the current code; the claim that it does was removed.

## Context

The slate builder returns items in policy order: the highest-scoring item first. If the UI
shows that order, users see the model's ranking and may rank toward it, so their feedback
measures agreement with the model rather than their own taste. The feedback is then biased
toward the policy and the learning curve overstates how well the model fits the user.

## Decision

- Each slate is shown in a seeded random permutation of its policy order. The seed comes from
  the recommender's display RNG (`Recommender.recommend(display_seed=...)`).
- The displayed order is stored on the interaction as the position list. The slate's own item
  order (policy rank) is kept separately, so the two are never conflated.
- Feedback is a ranking of the displayed products. Its validity is checked against the displayed
  set (`submit_ranking` rejects anything that is not a permutation of it).

## Consequences

- Stored records can be replayed: policy order, display order and the submitted ranking are all
  present, so off-policy analysis can use the logged propensities without guessing the UI.
- The simulator uses the same path: synthetic users rank the displayed order, so the benchmark
  measures the shuffled setting too.
- The shuffle does not remove position bias in users' own rankings. Users may still favour the
  first card. That needs a separate study with real users.
