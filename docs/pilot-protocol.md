# Pilot protocol (pre-registered)

Status: pre-registered before any evaluation log is collected. Changes after the first
session is logged need a dated amendment below, and the analysis must report them.

## Question

Do invited testers rate a slate of five items from the learned recommender higher than a
slate from a uniform random baseline, on the survey question "How well do these 5 match
your taste?" (1 to 5)?

## Design

- Local app on one machine (`make up`, or `make api` plus `make ui`). Loopback only, no login.
- Arm assignment (`CC_ARM_MODE=ab`): each session is assigned `learned` or `random` by an
  HMAC over its session ID, with a salt held in memory. The split is about 50/50 and
  cannot be recomputed from the logs (ADR 0008).
- `learned` serves BT-UCB with the showing cap of 2 and repeat penalty 0.5. The first slate of
  a session is the argmax. Later slates sample from a softmax at the configured temperature,
  and each slate logs its propensities (amendment 2). `random` draws uniformly from the eligible catalog (ADR 0007).
- A session settles after two consecutive unchanged slates. It ends on Stop or at 30
  rankings. The tester answers the survey after Stop, or skips it.

## Outcomes

Primary (decides the pilot):
- `survey_score`: mean difference, learned minus random, over sessions with a survey.

Secondary (reported, with Holm across all four outcomes):
- `rounds_to_settle`: first round at which a session has two consecutive unchanged slates.
  Only settled sessions count. This outcome is partly defined by the displayed order.
- `repeat_share`: repeated product slots after round 1, divided by all slots after round 1.
- `no_change_rate`: unchanged slates divided by rounds. Anchored on the displayed order,
  so it is read with caution (ADR 0007).

Not analysed in this version: prequential Kendall tau. The log holds predicted scores and
rankings, so it can be computed later, but that needs its own pre-registration.

## Analysis

- `scripts/analyze_pilot.py` only. It reads `rounds.jsonl` and `surveys.jsonl`.
- Difference of means, percentile bootstrap 95% CI (10,000 resamples, fixed seed), and a
  two-sided bootstrap p-value. Holm across the four outcomes.
- Survey records carry the arm but no session ID, so survey scores are analysed by arm
  and cannot be joined to a session's rounds.

## Sample size

Power was estimated by simulation with the same analysis code. Effect d = 0.5 on the survey
scale (within-arm SD 1, two-sided alpha 0.05, 200 repetitions per size):

| Completed sessions (both arms) | Estimated power |
|---|---|
| 40 | 0.28 |
| 80 | 0.52 |
| 120 | 0.735 |

Minimum: 120 completed sessions with a survey score, about 60 per arm. At this size the
pilot can detect d of about 0.5 at roughly 75% power. It cannot detect smaller effects.
We did not measure power above 120, and no result is expected to be decisive below it.

## Stopping and exclusions

- One analysis, run once, when 120 sessions with a survey score have completed. No interim
  looks. If the count is not reached, report that and make no claim.
- Excluded from the survey comparison: sessions that skipped the survey. They are counted
  and reported.
- Excluded from rounds outcomes: sessions with no ranked round.
- Sessions with an unrecognised arm or missing fields are reported and excluded.

## Data handling

- Only `data/local/evaluation/` is kept. Session data is deleted on Stop and at server
  start and stop (ADR 0009).
- Back up with `scripts/backup_evaluation_log.py`. Restore into an empty directory with
  `scripts/restore_evaluation_log.py`.
- Records contain keyed session hashes, product IDs, scores and arm labels. No names, no
  contact details, no free text.
- Testers must be told what is logged (`docs/pilot-data-notice.md`).

## Before collection

- Dry run passes: `scripts/dry_run_pilot.py` recovers a known effect.
- Load test passes (`docs/pilot-load-test.md`).
- Record the git commit for the run in the runbook.

## Limits

- Simulator results are not evidence about people. Only this pilot is.
- Showing the model's order can inflate "no change" and rounds-to-settle. The survey is
  the check on that.
- Deterministic serving means the learned arm has no off-policy estimate. The random A/B
  comparison is the only valid evidence.
- Session-only data means every tester starts cold. Early rounds carry the cold-start cost.

## Amendments

### Amendment 1 (2026-12-17): department question and onboarding

Changes the Play flow, so it is dated and reported with the analysis.

- Before the first slate, each session asks Men, Women, or Prefer not to say. The answer
  filters that session's slates. It is session data only and is not in the evaluation log.
- Before the first slate, the user picks 3 of 9 products from a fixed template. The picks
  seed the learned preference (`docs/adr/0010-onboarding-and-department.md`). Both arms show
  the same screens. The random arm's slates ignore the preference, so for that arm the picks
  change only its logged preference state, not its slates.
- Sessions started before this amendment are excluded from the primary analysis unless the
  operator states otherwise. They are dev or smoke data. The pilot-start cutoff is set in
  amendment 3 (planned).
- The department is not logged, so the analysis cannot stratify or adjust by it.

### Amendment 2 (2026-12-17): stochastic serving for the learned arm (supersedes A6)

Changes the serving rule, so it is dated and reported with the analysis.

- A6 (deterministic serving) is superseded. The first slate of each session is the argmax.
  Every later slate samples from a softmax over the candidate scores at `temperature`, and
  logs each slot's probability and the slate propensity (ADR 0002, revised).
- `temperature` is `CC_TEMPERATURE`. Its default is provisional (1.0) until the pre-registered
  sweep in the benchmark protocol (gate S0) sets it. Recording the value per session is not
  yet implemented and must be added before collection starts.
- The random arm is unchanged.
- Before this amendment, the sampler ignored scores for learned policies (they report
  selection probability 1.0). No pilot data was collected under it. The dev rows in the
  evaluation log predate this fix and will be excluded by the pilot-start cutoff.
- Owner review is required before collection (plan C2).

### Amendment 3 (2026-12-17): display-order arm, arm configuration, pilot-start cutoff

Dated before any collection. Adds a second randomized split and a cutoff. Owner review is
required before collection (plan C19).

- **Display-order arm.** `CC_DISPLAY_ORDER=ab` assigns each session `model` (the policy's rank
  order, as before) or `random` (a seeded shuffle of the same five products). The assignment
  uses its own HMAC key, independent of the arm split, so the two form a 2×2 design. The
  logged slate keeps the model order; the interaction and the round record hold the displayed
  order. Rankings are still validated against the displayed set.
- **Purpose.** Tests whether showing the model's order inflates "no change" and rounds to
  settle (see Limits). Compared within the log as `random` minus `model` display order, with
  the same bootstrap and Holm adjustment as the arm comparisons. The survey has no session ID,
  so survey scores are not split by display order.
- **Limit.** Under `random` display, a user who ranks in the displayed order is counted as
  "no change". The no-change weight (simulator-only, default off) is therefore not used in
  the pilot.
- **Arm configuration.** `make pilot` sets `CC_ARM_MODE=ab CC_DISPLAY_ORDER=ab`. The app
  defaults stay `learned` and `model`, so `make dev` runs no split.
- **Logged per round.** `display_order` and `temperature` are added to each round record. No
  other fields are added. Department and onboarding picks remain out of the log (D3).
- **Cutoff.** Analysis runs with `scripts/analyze_pilot.py --since <pilot-start timestamp>`.
  Rows with an earlier timestamp are excluded. The pilot-start timestamp is recorded in the
  runbook before the first tester session. Dev rows (2026-12-14 to 12-17) are excluded by
  this cutoff, not deleted (D2).
- **New outcome.** `favourite_carryover`: the share of rounds whose displayed set holds the
  product the user ranked first in the previous round. Log-only retention proxy; it does not
  use embeddings.
