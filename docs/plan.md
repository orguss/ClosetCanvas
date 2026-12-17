# Closet Canvas: next task and commit sequence (2026-12-17)

## Next task: C0

Commit the uncommitted onboarding work, with two documentation fixes. Commit only when the owner asks.

Steps:

1. Fix `docs/adr/0005-display-shuffle.md`. Remove the claim that a display shuffle "still exists in the engine as an option". No such code exists in `app/`, `src/` or `frontend/src/`.
2. Fix `docs/adr/0010-onboarding-and-department.md` and `docs/pilot-protocol.md`. Remove the references to "plan section 10" and "plan section 2". This plan no longer holds those sections, so cite the ADR's own context instead.
3. Run and record the checks below. Do not claim a check passed unless it ran.

Verify before commit:

- `uv run --locked python -m pytest tests -m "not integration" -q` → expect 846 passed.
- `uv run --locked ruff check .` and `uv run --locked ruff format --check .` → clean.
- `frontend`: `npx tsc --noEmit`, `npx vitest run` (expect 22 passed), `npm run build` (no chunk warning).
- `frontend`: `npx playwright test` (expect 2 passed).
- Review `git diff` and `git status` for unrelated files and for any secret files (`.env`, `.claude/settings.local.json`). Do not stage them.

Files in C0 are listed in the table below.

Done when: all checks above have run with the recorded result, and the owner has reviewed the diff.

## Commit sequence

Convention: each commit passes the suite on its own; tests and fix are committed together; one file belongs to one commit. Flags default to current behaviour, except the D1 serving default (C4), which is tested against its spec.

Decisions applied in this sequence (owner decisions D1, D2, D4, D5, D10; assistant choices D3, D6–D9, D11 not yet objected to) are fixed in the commits they affect. Owner actions are marked in the Depends column.

| # | Commit | Files | Verify | Depends on |
|---|---|---|---|---|
| C0 | `feat(onboarding): department question and nine-product onboarding` | `src/closet_canvas/rl_recommender/onboarding.py`, `src/closet_canvas/rl_recommender/recommender.py`, `app/services/recommender_service.py`, `app/api/recommender_routes.py`, `app/recommender_schemas.py`, `frontend/src/pages/PlayPage.tsx`, `frontend/src/components/DepartmentQuestion.tsx`, `frontend/src/components/OnboardingGrid.tsx`, `frontend/src/lib/api.ts`, `frontend/src/styles.css`, `frontend/src/__tests__/PlayPage.test.tsx`, `frontend/e2e/live.spec.ts`, `tests/rl_recommender/test_onboarding.py`, `tests/recommender_api/test_onboarding_api.py`, `docs/adr/0010-onboarding-and-department.md`, `docs/adr/0005-display-shuffle.md`, `docs/pilot-protocol.md`, `docs/pilot-data-notice.md`, `CHANGELOG.md` | 846 pytest, ruff, tsc, vitest 22, build, Playwright 2. ADR 0005 stale claim corrected; plan-section references removed | none |
| C1 | `docs(plan): revise improvement plan (revision 3)` | `docs/plan.md` | Read-through; every cited file and line exists | C0 |
| C2 | `docs(adr,pilot,benchmark): ADR 0002 revision and pilot amendment 2 (stochastic serving, round 1 argmax); benchmark amendment 4 (retention metrics, learner-drift scenario, gates S0–S2), both pre-registered` | `docs/adr/0002-stochastic-logging-policy.md`, `docs/pilot-protocol.md`, `docs/benchmark-protocol.md` | Owner reviews both amendments; A6 superseded text cites D1; gate wording fixed before any run | C1; owner review |
| C3 | `feat(sim): add anchor_retention, drift, reinforcement_share, target_share` | `src/closet_canvas/sim/harness.py`, `src/closet_canvas/sim/benchmark.py`, `tests/rl_recommender/test_sim.py` | Known-value unit tests (N2); existing summary numbers unchanged | C2 |
| C4 | `feat(rl): stochastic serving default for rounds 2+; round 1 argmax; propensities logged` | `src/closet_canvas/rl_recommender/slate.py`, `src/closet_canvas/rl_recommender/recommender.py`, `src/closet_canvas/rl_recommender/config.py`, `app/recommender_settings.py`, `tests/rl_recommender/test_slate.py`, `tests/rl_recommender/test_recommender.py`, `tests/recommender_api/test_api.py` | Round 1 equals argmax; rounds 2+ propensity equals softmax probability; random arm unchanged; temperature 0 reproduces old output bit-for-bit | C3 |
| C5 | `feat(sim): learner-drift scenario and two-mode variant; baseline drift decline (S1 step 1)` | `src/closet_canvas/sim/personas.py`, `src/closet_canvas/sim/ground_truth.py`, `configs/benchmark-drift.yaml`, `tests/rl_recommender/test_ground_truth.py`, `docs/results/drift-baseline/*`, `docs/benchmark-results.md` | Reproducible under seed; existing personas bit-for-bit; decline reproduced or not, as pre-registered. Power estimate reported before this run | C4 |
| C6 | `feat(sim): run onboarding in the simulator (S2)` | `src/closet_canvas/sim/harness.py`, `configs/benchmark.yaml`, `tests/rl_recommender/test_sim.py` | Onboarding on/off reproduces the scratch-check direction; new baseline recorded | C5 |
| C7 | `docs(benchmark): serving temperature sweep under S0` | `scripts/run_temperature_sweep.py`, `docs/results/temperature-sweep/*`, `docs/benchmark-results.md` | Rule from C2 applied as written | C6 |
| C8 | `chore(app): serving temperature default set to S0 result` | `app/recommender_settings.py`, `tests/recommender_api/test_api.py` | Test asserts chosen default; round 1 still argmax | C7 |
| C9 | `feat(rl): prior-anchored update, prior_strength (default 0)` | `src/closet_canvas/rl_recommender/preference.py`, `src/closet_canvas/rl_recommender/config.py`, `tests/rl_recommender/test_preference.py` | Default 0 bit-for-bit (N1); anchored update tested | C6 |
| C10 | `feat(rl): per-round step cap, max_step (default off)` | same as C9 | Default bit-for-bit; cap enforced | C6 |
| C11 | `feat(rl): no-change down-weighting, no_change_weight (default 1)` | `src/closet_canvas/rl_recommender/feedback.py`, `src/closet_canvas/rl_recommender/preference.py`, `tests/rl_recommender/test_feedback.py` | Default bit-for-bit; weight 0 skips update | C6 |
| C12 | `docs(benchmark): S1 sweep for R1–R3 (pre-registered amendment 5 first), then results and decision` | `docs/benchmark-protocol.md`, `scripts/run_drift_sweep.py`, `docs/results/drift-sweep/*`, `docs/benchmark-results.md` | Pre-registered before results; Holm applied; both scenarios | C9–C11 |
| C13 | `feat(rl): stratified candidate pool, pool_strata (default 1)` | `src/closet_canvas/rl_recommender/recommender.py`, `src/closet_canvas/rl_recommender/catalog.py`, `tests/rl_recommender/test_recommender.py` | Default reproduces pool; strata cover clusters. O3 gets its own S1 sweep after this commit | C6 |
| C14 | `feat(rl): multi-prototype scoring, n_prototypes (default 1)` | `src/closet_canvas/rl_recommender/policies/btucb.py`, `src/closet_canvas/rl_recommender/preference.py`, `tests/rl_recommender/test_btucb.py` | Default bit-for-bit; two-mode retention gain | C12 passes for R4 |
| C15 | `feat(features): keyword colour and garment-type features; labelled-sample accuracy` | `scripts/build_attribute_features.py`, `src/closet_canvas/rl_recommender/attributes.py`, `tests/rl_recommender/test_attributes.py`, `docs/results/attributes/accuracy.json` | Accuracy with CI on owner-labelled 100 items | owner labels |
| C16 | `feat(features): local-model colour and texture features (default off)` | `scripts/build_attribute_features.py`, `docs/results/attributes/accuracy-local.json` | Accuracy with CI; model licence checked and recorded | C15; owner licence check |
| C17 | `feat(rl): attribute share constraint, attribute_weight (default 0)` | `src/closet_canvas/rl_recommender/slate.py`, `src/closet_canvas/rl_recommender/config.py`, `tests/rl_recommender/test_slate.py` | Default bit-for-bit | C15 or C16 |
| C18 | `feat(serve): display-order option, CC_DISPLAY_ORDER=model\|random (default model)` | `app/services/recommender_service.py`, `app/recommender_settings.py`, `tests/recommender_api/test_api.py` | Default reproduces; random order logged as displayed order | C4 |
| C19 | `docs(pilot): amendment 3 — display-order arm, arm configuration, pilot-start cutoff` | `docs/pilot-protocol.md`, `docs/pilot-data-notice.md` | Dated before collection; owner review | C18, C21 |
| C20 | `feat(api): optional per-item like/dislike (flag CC_FEEDBACK_LIKES), only if the H2 test supports it` | `app/recommender_schemas.py`, `app/api/recommender_routes.py`, `app/services/recommender_service.py`, `src/closet_canvas/rl_recommender/feedback.py`, `tests/recommender_api/test_likes.py` | Default off bit-for-bit; keyed log, no free text | C6 and H2 result |
| C21 | `chore(pilot): runbook and make target set CC_ARM_MODE=ab; app default unchanged` | `Makefile`, `docs/pilot-runbook.md`, `app/recommender_main.py` (startup log line only), `tests/recommender_api/test_settings.py` | Pilot target starts with arm split; default still `learned` | C2 |
| C22 | `feat(rl): heuristic overexposure penalty, exposure_penalty (default 0)` | `src/closet_canvas/rl_recommender/recommender.py`, `src/closet_canvas/rl_recommender/config.py`, `tests/rl_recommender/test_recommender.py` | Default bit-for-bit | C12 |
| C23 | `feat(rl): DPP slate option, slate_method (default mmr)` | `src/closet_canvas/rl_recommender/slate.py`, `tests/rl_recommender/test_slate.py` | Default bit-for-bit; DPP greedy matches brute force on a 6-item case | C12 |
| C24 | `feat(eval): pilot analysis with pilot-start cutoff (D2) and retention and reinforcement outcomes` | `scripts/analyze_pilot.py`, `tests/rl_recommender/test_pilot_analysis.py` | Synthetic log with known effect; dev rows excluded by cutoff | C19 |
| C25 | `docs(adr): ADR 0011 — preference update rule chosen by the gate` | `docs/adr/0011-preference-update.md` | ADR reviewed | C12 |

Dependencies not in the table: C5 needs C4; C6 needs C5; C7 needs C6; C8 needs C7; C9–C11 need C6; C14 needs C12; C18 needs C4; C20 needs C6 and the H2 result.

Owner actions: C2 (amendment review), C15 (100 labels), C16 (licence check), C19 (amendment review), C20 (H2 result decides whether it is built), and ethics sign-off before any tester session (D4).

Rollback: every feature ships with its default. A failed gate is recorded and the default stays. Code is not removed.
