# ADR 0007: Stop rule and repeat control

Status: Accepted

## Context

A pilot session needs an end condition that the user controls. The engine had none, and
the random baseline was not uniform. Repeats were uncontrolled: the top-100 pool could
offer the same top items every round.

## Decision

- A slate is "no change" when the submitted ranking equals the displayed order. In a
  model-order session the displayed order is the model's ranking, best first (user decision).
  In a shuffled session (ADR 0005) it is the shuffle, so "no change" there means the user kept
  the shuffled order and says nothing about agreement with the model.
- The session settles after 2 consecutive "no change" slates. Settling shows a banner; the
  user can keep ranking or press Stop. A change resets the count.
- The session stops on Stop or after 30 rankings (round cap). Both thresholds are server
  side (`recommendation/domain/settling.py`). The client never sends the flag.
- Hard cap: a product is not offered again after 2 showings in a session. Eligibility is
  computed before retrieval, and it honours the department filter.
- Soft penalty: each earlier showing lowers a candidate's relevance by `repeat_penalty`
  before diversity selection. The default comes from the simulator sweep
  (`lab/src/closet_lab/scripts/sweep_repeat_penalty.py`), with the rule fixed before the sweep ran:
  lowest mean regret among penalties with repeat share at most 5%.
- The random arm draws its pool uniformly from the eligible catalog and ignores the
  penalty, so it stays a plain uniform baseline.

## Consequences

- A catalog that cannot satisfy the cap raises `EligibleCatalogExhaustedError`, which the
  API maps to 409. With 500 items per department and at most 150 showings per session
  (30 rounds of 5), this cannot happen with the default settings.
- Settling is anchored on the displayed order. The pilot survey (ADR 0008) and the
  display-order split (ADR 0005) are the checks on that; `docs/evaluation.md` describes the
  analysis.
