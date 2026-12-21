# ADR 0005: Shuffle the displayed order of each slate

Status: Accepted as an option. ADR 0008 made the model's order the default display, at the
user's request. The shuffle is the `random` value of `CC_DISPLAY_ORDER` (`model`, `random` or
`ab`; default `model`). `ab` assigns each session one of the two orders, and `make pilot` sets it.

## Context

The slate builder returns items in policy order: the highest-scoring item first. If the UI
shows that order, users see the model's ranking and may rank toward it, so their feedback
measures agreement with the model rather than their own taste. The feedback is then biased
toward the policy and the learning curve overstates how well the model fits the user.

## Decision

- Each slate is shown in a seeded random permutation of its policy order. The permutation
  comes from a generator derived from `CC_SEED`, the session ID, the session's interaction
  count and the purpose `display`, so it depends only on those inputs and is separate from
  the pool and slate draws.
- The displayed order is stored on the interaction. The slate keeps the policy order, so
  the two are never conflated.
- Feedback is a ranking of the displayed products. Its validity is checked against the displayed
  set (`submit_ranking` rejects anything that is not a permutation of it).

## Consequences

- Within a session, the slate (policy order and propensities), the interaction (display
  order) and the ranking are all stored until Stop deletes them (ADR 0009). The evaluation log
  keeps the displayed order, the ranking and the session's `display_order`, but not the
  policy order.
- In a shuffled session, "no change" means the user kept the shuffled order (ADR 0007).
- The simulator calls `recommend` with the model order, and synthetic users rank by utility
  whatever order is shown, so the benchmark does not measure a display-order effect.
- The shuffle does not remove position bias in users' own rankings. Users may still favour the
  first card. That needs a separate study with real users.
