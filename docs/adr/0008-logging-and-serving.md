# ADR 0008: Deterministic serving, pilot arms and the evaluation log

Status: accepted. Supersedes the serving default in ADR 0002's first revision and the display
shuffle in ADR 0005. Its own serving decision below (deterministic serving, no off-policy
evaluation for the learned arm) is superseded by ADR 0002 Revision 2 (2026-12-17): every slate
after the first is sampled at `CC_TEMPERATURE`. The arm, logging and survey decisions stand.

## Context

ADR 0002 left open whether serving should log randomized propensities. The pilot needs a
comparison of the learned recommender with a random baseline. It also needs a record of
rounds, and that record must not identify anyone.

## Decision

- Serving is deterministic: argmax at temperature 0, with BT-UCB's confidence bonus as the
  exploration. The learned arm has no off-policy evaluation. Only the randomized A/B
  comparison (`CC_ARM_MODE=ab`) is valid evidence.
- Arms are assigned per session by HMAC-SHA256 over the session ID, with a salt created
  at server start and held in memory only. `learned` always serves the learned policy.
- Every ranked round, every stop and every survey is appended to `data/local/evaluation/`:
  `rounds.jsonl` for rounds and stops, `surveys.jsonl` for the survey.
- Rounds carry an HMAC of the session ID, not the ID. The salt is in memory, so the
  hashes cannot be recomputed from the logs or linked across server runs.
- The survey record has no session identifier. It records the arm, the score and the time.
  The arm is the one field added beyond the plan's A7, so surveys can be analysed by arm.
  That addition is for the user to confirm.
- Logs contain session hashes only. Request logs use the route template, never the raw path.

## Consequences

- Deterministic serving costs exploration in the learned arm. The benchmark measured
  this trade-off: the stochastic variants had higher regret.
- Survey answers cannot be joined to a particular session's rounds. Pilot analysis works
  at the arm level.
- Losing the salt (server restart) severs links between runs, by design.
