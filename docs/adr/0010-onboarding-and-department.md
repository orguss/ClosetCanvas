# ADR 0010: Department question and nine-product onboarding

Status: Accepted

## Context

A new session starts with a zero preference vector, so the first slate is effectively
arbitrary. A ranked slate of 5 items gives 10 pairwise comparisons per round, all among
the same 5 products, so the model needs several rounds before it reflects the user. The
catalog is split into Men and Women departments, and a slate that mixes them shows items the
user may not want.

## Decision

- The first screen asks "Which section should we show you?" with Men, Women, or Prefer not
  to say. The answer sets the session's `department` filter, which is fixed for the session.
  "Prefer not to say" applies no filter. A binary-only question is not offered.
- The second screen shows a fixed template of 9 products from the chosen section. The
  template is chosen by farthest-point sampling over the most typical half of the section's
  catalog (cosine to the section's mean direction). Typical items only, because outliers
  such as watches listed under apparel otherwise enter the template.
- The user picks 3. Each pick counts as preferred over each unpicked product (18 pairs).
  The order among picks is not asked, so no pairs are made between picks. The pairs go
  through the existing preference and policy update, as one learning step.
- Slates start only after the picks. Repeating the same picks is a no-op. Other picks after
  submission are a conflict.
- The department and the template are session data. They are deleted with the session.
  They are not written to the evaluation log (no `department` or onboarding field).
- In the app, onboarding runs on the Play page. The simulator runs it only when a benchmark
  config sets `onboard: true` (`configs/benchmark-onboard.yaml`, `configs/benchmark-drift.yaml`),
  with oracle picks: the user's three highest true utilities. Those runs are a separate series;
  the default benchmark does not onboard.

## Consequences

- The first slate is based on the user's picks, not on a zero preference.
- The department filter removes about half the catalog from every slate. The simulator's
  regret reference stays the whole catalog, so regret from a filtered run is not comparable
  with an unfiltered run.
- The department answer is personal data. It exists only in session storage and is not
  linked to the survey. The pilot data notice says so.
- Effect size: the simulator's onboarding series (`docs/results/onboarding-series/`) uses
  oracle picks, so it bounds onboarding quality from above. The pilot is the test with people.
