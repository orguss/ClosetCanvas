# ADR 0008: Deterministic serving, pilot arms and the evaluation log

Status: Accepted. It settled the serving question that ADR 0002 Revision 1 left open, and
made the model's order the default display in place of ADR 0005's shuffle. Its serving
decision is superseded by ADR 0002 Revision 2 (2026-12-17): every slate after the first in a
session is sampled at `CC_TEMPERATURE`. The evaluation log and the survey record are superseded by
ADR 0011. The arm and display-order decisions stand.

## Context

ADR 0002 left open whether serving should log randomized propensities. The pilot needs a
comparison of the learned recommender with a random baseline. It also needs a record of
rounds, and that record must not identify anyone.

## Decision

- Serving is deterministic: argmax at temperature 0, with BT-UCB's confidence bonus as the
  exploration. The learned arm has no off-policy evaluation. Only the randomized A/B
  comparison (`CC_ARM_MODE=ab`) is valid evidence. (The serving rule is superseded by ADR 0002
  Revision 2. The evaluation log still carries no propensities, so the A/B comparison remains
  the only evidence.)
- Arms are assigned per session by HMAC-SHA256 over the session ID, with a salt created
  at server start and held in memory only. `CC_ARM_MODE=learned` (the default) serves the
  learned policy to every session; `ab` assigns `learned` or `random` 50/50.
- Display order is a second split, added 2026-12-17: `CC_DISPLAY_ORDER` is `model` (the
  default), `random` (the shuffle of ADR 0005) or `ab` (50/50 per session). Its HMAC uses a
  separate key prefix, so it is independent of the arm. `make pilot` sets both splits to `ab`.
- Every ranked round, every stop and every survey is appended to `data/local/evaluation/`:
  `rounds.jsonl` for rounds and stops, `surveys.jsonl` for the survey.
- Rounds carry an HMAC of the session ID, not the ID. The salt is in memory, so the
  hashes cannot be recomputed from the logs or linked across server runs. Each round also
  records the session's display order and the slate's temperature (0 for an argmax slate,
  none for the random arm).
- The survey record has no session identifier. It records the score, the arm and the time,
  so surveys can be analysed by arm. It does not record the display order.
- Logs contain session hashes only. Request logs use the route template, never the raw path.

## Consequences

- Deterministic serving costs exploration in the learned arm. The benchmark measured this
  trade-off: the stochastic variants had higher regret. (Superseded by ADR 0002 Revision 2:
  the temperature sweep, BT-UCB on the learner-drift and two-mode personas with onboarding,
  found lower regret than at temperature 0 for every temperature from 0.25 to 2.0, Holm
  p = 0.0006, `docs/results/temperature-sweep/summary.json`.)
- Survey answers cannot be joined to a particular session's rounds or split by display order.
  Pilot analysis of the survey works at the arm level.
- Losing the salt (server restart) severs links between runs, by design.
