# Closet Canvas: local recommender baseline with session-scoped data (1,000-item catalog)

## 1. Goal

A local, single-user recommender on the 1,000-item catalog (`data/embeddings/embeddinggemma2_1k_v1/`) that runs on one machine:

1. shows a slate of 5 apparel items, ranked by the model's prediction of the user's preference (best match first);
2. takes the user's ranking of that slate;
3. updates the preference model from that ranking, and builds the next slate from the updated model, so each slate reflects everything the user has said so far;
4. avoids repeating products, but allows a repeat when the model's prediction still favours that product strongly;
5. settles when the user makes no changes to two slates in a row, and ends when the user presses Stop;
6. keeps user data only for the session. Stop deletes it, and so does stopping the local server. Nothing carries over;
7. keeps an anonymized evaluation log so a pilot can compare the learned recommender with a random baseline.

Out of scope: login and accounts, hosting or public access, saved profiles, the 67k catalog, ANN retrieval, Postgres or SQLite (unless the speed gate in A9 fails), text+image fusion, multi-worker deployment.

## 2. Current state (verified by reading the code and running the tests)

- Tests: `uv run --locked python -m pytest tests -q -m "not integration"` gives 754 passed. This is the starting baseline.
- Done and usable: the recommender library (`src/closet_canvas/rl_recommender/`), the simulator and benchmark (`src/closet_canvas/sim/`), FastAPI routes (`app/api/recommender_routes.py`, `app/api/sim_routes.py`), the Play and Simulator pages, the Docker image, and the CI workflow. The 4-policy benchmark finished on the 1k catalog. The 1k image cache is complete (1,000 files in `data/images/`).
- Simulator result: Greedy and LinUCB beat Random (Holm p = 0.003). LinUCB vs Greedy is not significant (p = 0.09). BT-UCB has the lowest regret. These are simulator results only, and they may be affected by G2 and G3.

### Gaps that block the baseline

| ID | Gap | Evidence |
|---|---|---|
| G1 | No stop condition, no Stop button, no settled state. | `frontend/src/pages/PlayPage.tsx` has only Confirm and Reset. |
| G2 | Random arm is not a uniform baseline. The candidate pool comes from the learned preference for every policy. | `rl_recommender/recommender.py` `build_candidate_pool` uses `user_state.preference`. `sim/harness.py` uses the same path for all policies. |
| G3 | Regret is measured against a policy-dependent pool oracle. Cross-policy regret comparisons are confounded. | `sim/harness.py` ~lines 183–216: `best_pool = pool_utilities.max()`, where `pool_ids = slate.candidate_product_ids`. |
| G4 | Randomness is one sequential stream per process. Restarting replays it, and the seed is not derived from session and round. | `recommender.py` `__init__`: `self.rng = np.random.default_rng(seed)`. `app/services/recommender_service.py`: `_display_rng`. |
| G5 | Serving default is `temperature = 0`, so logged propensities are 1.0. The learned arm cannot be evaluated off-policy. Accepted (A6). | `docs/adr/0002-stochastic-logging-policy.md` (Revision). |
| G6 | No delete path. Data is kept forever. | `rl_recommender/storage.py` has no delete. |
| G7 | Repeats are not controlled. The top-100 pool can repeat the same top items every round. | `recommender.py` `build_candidate_pool`. |
| G8 | Storage has no per-session layout. `list_interactions` globs every interaction file, and the policy state is one JSON file for all users, rewritten on every feedback. | `rl_recommender/storage.py` `list_interactions`; `policies/btucb.py` `state_dict`. |
| G9 | Single process only. JSON storage with `flock` per user, plus an in-process lock in the service. | `app/services/recommender_service.py` `_lock`; ADR 0004. |
| G10 | No structured logs and no runbook. | Not present in `app/`. |
| G11 | Frontend: no Stop control, no session notice, dev diagnostics ship in the production bundle, and the bundle is over 500 kB and not code-split. | `npm run build` warning; `PlayPage.tsx` diagnostics panel. |
| G12 | Frontend tests use mocked routes only. No test runs the real API end to end in a browser. | `frontend/e2e/play.spec.ts` uses `page.route` mocks. |
| G13 | CI actions are pinned by tag, not SHA. CI has never run on GitHub. The benchmark smoke job was not added. | `.github/workflows/ci.yml`. |

## 3. Decisions (recorded from your answers)

| ID | Decision | Source |
|---|---|---|
| A1 | Session data is deleted when the user presses Stop, or when the local server stops. There is no idle timeout. The app also clears leftover session data at startup, in case the last shutdown was not clean. | Your answer 1 |
| A2 | Keep the anonymized evaluation log. | Your answer 2 |
| A3 | No login and no user token. Server binds to `127.0.0.1` by default. | Your answer 3 |
| A4 | Stop rule: the session settles after 2 consecutive "no change" slates, and it ends when the user presses Stop. A cap of 30 rounds also ends it. Settling shows the picks banner; the user can keep ranking or press Stop. | Your answer 4 |
| A5 | Repeats are allowed, but limited. Hard cap: a product is shown at most 2 times per session. Soft penalty: a previously shown product's score is reduced by `repeat_penalty`, so it is re-offered only when its prediction still leads. The penalty is chosen by a simulator sweep (step 1.5): 0.5, with repeat share 4.7% and the lowest mean regret among penalties at or under 5% (`docs/results/repeat-penalty-sweep/summary.json`). | Your answer 5 |
| A6 | Serving is deterministic. BT-UCB's UCB bonus is the exploration. No softmax. The learned arm therefore has no off-policy evaluation; only the randomized A/B comparison is valid. | Your answer 6 |
| A7 | Survey after Stop: "How well do these 5 match your taste?" (1–5). It goes to the evaluation log, with no link to a session. | Your answer 7 |
| A8 | Export is dropped. Storage stays JSON (ADR 0004), under the speed gate in A9. | Your answer 8. I read "store the JSON" as the answer to the export question. Tell me if you meant something else. |
| A9 | Storage stays JSON unless the load test misses its budget (`docs/pilot-load-test.md`). It meets the budget. | Measured |
| A10 | The survey record holds the score and the arm, with no session ID. The arm is the one field added beyond A7, so surveys can be analysed by arm. Stop takes the optional score in one call and then deletes the session. | Built decision, needs your confirmation |
| A11 | Display order is the model's ranking, best first. The display shuffle (ADR 0005) is superseded for the pilot. | Your answer 1 |

Resolved without approval: display order is the model's ranking, best first. The 30-round cap and the repeat limits are my additions for safety and are listed above.

## 4. Acceptance criteria (all measurable)

- A1. `pytest`, `ruff check`, `ruff format --check`, frontend `tsc`, `vitest`, `build`, and the live-API Playwright run all pass.
- A2. Same seed and same inputs give identical slates and display orders after a process restart, for every policy.
- A3. Random arm: pool and slate choices pass a chi-square uniformity test over the eligible catalog, excluding products already shown twice in the session.
- A4. Stop rule: unit tests cover 2 no-change slates, a change that resets the count, Stop, the 30-round cap, and continuing after settling.
- A5. Repeats: no product is shown more than 2 times in a session (test). On the simulator, repeats are at most 5% of shown slots at the chosen `repeat_penalty` (sweep in step 1.5; 5% is my proposed threshold).
- A6. Session lifetime: after Stop, the session directory is gone. After a server restart, no session directory exists. The evaluation log is unchanged by either event. Verified by tests that list the directories.
- A7. Storage cost per request does not grow with the number of other sessions. Verified by timing at 10 and 1,000 synthetic sessions, with a ratio of at most 1.5 (proposed threshold).
- A8. Server binds `127.0.0.1` by default. With `CC_SIM_ENABLED=false`, simulation routes return 404.
- A9. Load test: p95 latency for slate and ranking requests with 200 simulated sessions, recorded in `docs/pilot-load-test.md`. The budget is set after the first measurement. If JSON storage misses the budget, moving to SQLite becomes a separate decision (requires your approval).
- A10. `make dev` serves the UI at `127.0.0.1:8000`. The optional `docker compose --profile local up` passes the same live-API smoke test on the 1k catalog.
- A11. Evaluation log: each record has the fields in 1.10, and the session identifier is an HMAC with a per-server-run salt that is never written to disk. Test: two runs produce different hashes for the same session ID. The survey record has no session identifier.
- A12. The pilot protocol (row 12) is committed before the first evaluation log is collected.

## 5. Plan

Row numbers in this section refer to the first 17-row table. Section 6 is the authoritative sequence.

Work test-first in the working tree. Tests and the fix for a step are committed together, so no commit leaves the suite red. Every file belongs to exactly one commit row (section 6).

Storage layout (decided here, used by rows 3, 4, 6):

```
data/local/sessions/<sha256(session_id)>/   # deleted on Stop, and cleared at startup
    preference.json, slates/, interactions/, feedback/, policy_state.json
data/local/evaluation/rounds.jsonl          # append-only, kept
data/local/evaluation/surveys.jsonl         # append-only, kept
```

One session = one directory. Stop is then one `rmtree`, and per-session reads never touch other sessions (this is A7).

### Phase 1: Engine (`src/closet_canvas/rl_recommender/`, `src/closet_canvas/sim/`) → rows 2, 3, 4

1.1 **Uniform random arm (G2).** For `policy.name == "random"`, the pool is a uniform sample over the eligible catalog, excluding products already shown twice in the session. The preference is still learned, so logged metrics stay comparable. → verify: A3. (row 3)

1.2 **Common-pool regret (G3).** Regret is measured against a fixed per-user reference set: the best item over the eligible catalog. It does not depend on the policy's pool. Update `docs/benchmark-protocol.md` with a new amendment. → verify: two policies with different pools get the same reference set. (row 2)

1.3 **Seeded per-request randomness (G4).** New module `rl_recommender/seeding.py` derives an RNG from `(seed, session_id, interaction_count, purpose)`, where `purpose` is `"pool"` or `"slate"`. `Recommender` uses it for the pool and slate selection. The service does not use it for display order: display order is the model's ranking (A11). → verify: A2 and a test that two sessions get different pools. (row 3; service part in row 6)

1.4 **Stop state.** New pure module `rl_recommender/settling.py`. A slate is "no change" when the submitted ranking equals the displayed order. The session settles after 2 consecutive "no change" slates, and ends after Stop or the 30-round cap. The flag is derived on the server, never sent by the client. → verify: A4. (row 3)

1.5 **Next-slate rule and repeat control (G7, A5).** Score each candidate as `score − repeat_penalty × times_shown`, with the hard cap of 2 showings. Candidates come from the top-K (K = 100) by the updated preference. Sweep `repeat_penalty` on the simulator and report repeat share and regret, then fix the default. → verify: A5. (row 3; sweep results in row 9)

1.6 **Serving exploration.** BT-UCB's bonus is the exploration. No softmax (A6). → verify: the serving path is deterministic for a fixed seed. (row 3)

1.7 **Arm assignment.** `rl_recommender/arms.py` assigns `learned` or `random` with a stable hash of `(session_id, salt)`, for the pilot only. → verify: stable assignment, and its distribution over 10,000 IDs is within a binomial tolerance. (row 3)

1.8 **Per-session storage (G8).** Storage moves to the per-session layout above. `list_interactions(session_id)` reads only that directory. The policy state is one file per session. Method names stay the same, so `recommender.py` does not change in this row. → verify: A7 (storage part) and A6 (delete). (row 4)

1.9 **Session delete.** `delete_session(session_id)` removes the directory. Startup and shutdown clear `sessions/`. → verify: A6. (row 4)

1.10 **Decision log record.** Each round appends one JSON line to `evaluation/rounds.jsonl`: `session_hash`, `arm`, `policy_name`, `policy_version`, `round`, `displayed_product_ids`, `ranked_product_ids` (or null), `predicted_scores`, `no_change`, `pool_size`, `repeat_count`, `preference_hash`, `timestamp`, and `stop_reason` on the last round. The session hash is an HMAC with a per-run salt kept in memory only (A11). → verify: A11. (row 3 record type; writer in row 4)

### Phase 2: API (`app/`) → row 6

2.1 **Local binding and simulation gating (A8).** Bind `127.0.0.1`. `CC_SIM_ENABLED` defaults to `true` for local use, and can be set to `false`. → verify: A8.

2.2 **Session lifecycle (A1, A6).** `POST /api/v1/sessions` creates a session. `POST /api/v1/sessions/{id}/stop` deletes its directory and returns the final picks and the session hash. Startup and shutdown clear `sessions/`. → verify: A6.

2.3 **Slate and ranking responses.** The ranking response includes `state` (`active`, `settled`, or `stopped`) and `no_change` (server-computed). The client sends neither. → verify: contract tests.

2.4 **Survey (A7, A10).** Built as an optional `survey_score` in `POST /api/v1/sessions/{id}/stop`, not a separate endpoint. It appends to `surveys.jsonl` with the arm and no session ID, and no `session_hash` is returned. → verify: A11 (survey part).

2.5 **Structured logs.** JSON logs with a request ID. Logs contain session hashes only. Errors return no stack trace. → verify: a test that no raw session ID appears in logs.

2.6 **Single-worker guard (G9).** Refuse to start if `WEB_CONCURRENCY` or the worker count is greater than 1. → verify: a startup test.

2.7 **Evaluation-log backup.** Copies `evaluation/` only. → verify: a restore reproduces the same files. (row 7)

2.8 **Load test.** `SyntheticUser` drives the API with 200 sessions. Results go to `docs/pilot-load-test.md`. → verify: A9. (row 8)

### Phase 3: Frontend → rows 10, 11

3.1 **Clean Play page.** One column: the 5-card slate in model order, rank badges, Confirm, a round counter, and a Stop button that is always visible. A one-line notice under the header says that data is deleted on Stop or when the server stops. (row 10)

3.2 **Settled banner.** After 2 no-change slates, show the picks and "Keep ranking" or "Stop". (row 10)

3.3 **Stop flow.** Stop shows the picks, then the survey (A7), then clears the session ID from the browser. A stale session ID (404 after a server restart) starts a new session. (row 10)

3.4 **Build hygiene.** Remove dev diagnostics from the production build. Lazy-load the Simulator page so no chunk is over 500 kB. Keep the Simulator page behind `CC_SIM_ENABLED`. → verify: `npm run build` has no chunk warning. (row 10)

3.5 **Live-API end-to-end test (G12).** Playwright against the real API, not mocks: start, rank 2 slates with no change, see the settled banner, Stop, submit the survey, and confirm the session is gone (404). Mocked tests stay. (row 11)

### Phase 4: Pilot evaluation (`docs/`, `scripts/`) → rows 12, 13

4.1 **Pilot protocol (A12).** Pre-register: arms, primary outcome (rounds to settle or stop, and the survey score), secondary outcomes (no-change rate, repeat share, prequential Kendall tau with its anchoring caveat), analysis (bootstrap CIs, Holm across outcomes), sample size from a simulator power analysis, exclusion rules, and stopping rules. → verify: committed before the first evaluation log is collected. (row 12)

4.2 **Analysis script `scripts/analyze_pilot.py`.** Reads `evaluation/` and produces the pre-registered tables. → verify: unit tests on a synthetic log with a known effect. (row 13)

4.3 **Dry run.** `scripts/dry_run_pilot.py` runs the whole pipeline on simulated sessions with a known effect, and checks that the analysis recovers it. → verify: the recovered effect's CI covers the true value. (row 13)

### Phase 5: Local operations and CI → rows 14–17

5.1 **Local run.** `make dev` runs the API and UI locally. The optional Docker profile `local` binds to `127.0.0.1` and has a healthcheck. No secrets in the repo. → verify: A10. (row 14)

5.2 **CI (G13).** Pin every action by commit SHA. Add a container smoke job that uses a small fixture catalog through `CC_CATALOG_DIR`, and a benchmark smoke job. → verify: CI passes on the pull request. (row 15)

5.3 **Runbook and data notice.** `docs/pilot-runbook.md` covers starting and stopping the server, what is deleted and when, the evaluation-log backup, and reset. `docs/pilot-data-notice.md` covers the open-data attribution and what the evaluation log holds. Refresh `README.md`, `docs/model-card.md`, `docs/data-flow.md`, and `docs/rl_recommender_design.md`. (row 16)

5.4 **Changelog.** (row 17)

### Phase 6: Pilot run (you run it, after the gate)

Gate: A1–A12 pass, and the protocol from 4.1 is committed. Run the pilot locally with testers, then run `scripts/analyze_pilot.py`. No result is claimed before that analysis runs.

## 6. Commit sequence (as built)

Each file appears in exactly one commit. Commits are listed in the order they should be
made, and every commit passes the suite on its own. The first version of this plan had
17 rows. The engine rows were merged because `harness.py`, `recommender.py` and
`config.py` depend on each other.

| # | Commit | Files |
|---|---|---|
| 1 | `docs(plan): replace plan with local session-scoped baseline plan` | `docs/plan.md` |
| 2 | `feat(recommender): add session stop rule, uniform random arm, repeat control, seeded rng, arms and evaluation log` | `src/closet_canvas/rl_recommender/{config,slate,recommender,storage,seeding,settling,arms,decision_log}.py`, `src/closet_canvas/sim/harness.py`, `tests/rl_recommender/{test_recommender,test_sim,test_experiment,test_serving_rules,test_decision_log}.py`, `docs/benchmark-protocol.md` |
| 3 | `docs(adr): record stop rule, serving and logging, session-scoped data; supersede display shuffle` | `docs/adr/0002-stochastic-logging-policy.md`, `docs/adr/0004-json-storage.md`, `docs/adr/0005-display-shuffle.md`, `docs/adr/0007-stop-rule-and-repeat-control.md`, `docs/adr/0008-logging-and-serving.md`, `docs/adr/0009-session-scoped-local-data.md` |
| 4 | `feat(sim): add repeat-penalty sweep and record its result` | `scripts/sweep_repeat_penalty.py`, `docs/results/repeat-penalty-sweep/summary.json` |
| 5 | `feat(api): add local session API with stop, survey, session-scoped data, logging and loopback binding` | `app/recommender_main.py`, `app/api/recommender_routes.py`, `app/recommender_schemas.py`, `app/recommender_settings.py`, `app/services/recommender_service.py`, `app/logging_config.py`, `Makefile`, `tests/recommender_api/{conftest,test_api,test_e2e_simulator,test_session_lifetime,test_local_binding}.py` |
| 6 | `feat(ops): add evaluation-log backup and restore scripts` | `scripts/backup_evaluation_log.py`, `scripts/restore_evaluation_log.py`, `tests/recommender_api/test_backup.py` |
| 7 | `test(api): add http load test and record latency and storage scaling` | `scripts/load_test_api.py`, `docs/pilot-load-test.md`, `docs/results/pilot-load-test/{summary,scaling}.json` |
| 8 | `docs(benchmark): record re-run under the corrected regret, uniform random arm and repeat control` | `docs/benchmark-results.md`, `docs/results/benchmark-07d400400321/{manifest,summary}.json` (re-run), `docs/results/ablation/summary.txt` |
| 9 | `feat(frontend): add clean play page with stop flow, settled banner and survey` | `frontend/src/App.tsx`, `frontend/src/lib/api.ts`, `frontend/src/pages/PlayPage.tsx`, `frontend/src/components/SurveyForm.tsx`, `frontend/src/components/SeriesChart.tsx` (deleted), `frontend/vite.config.ts`, `frontend/src/__tests__/PlayPage.test.tsx`, `frontend/src/__tests__/SurveyForm.test.tsx` |
| 10 | `test(frontend): replace mocked playwright flow with live-api flow` | `frontend/e2e/live.spec.ts`, `frontend/e2e/play.spec.ts` (deleted), `frontend/playwright.config.ts` |
| 11 | `docs(pilot): pre-register pilot protocol` | `docs/pilot-protocol.md` |
| 12 | `feat(eval): add pilot analysis and dry-run scripts` | `scripts/analyze_pilot.py`, `scripts/dry_run_pilot.py`, `tests/rl_recommender/test_pilot_analysis.py` |
| 13 | `build(docker): add local compose profile bound to loopback` | `docker-compose.yml`, `Dockerfile.recommender` |
| 14 | `ci: pin setup-node by sha and add benchmark and container smoke jobs` | `.github/workflows/ci.yml`, `.gitignore`, `configs/benchmark-smoke.yaml`, `tests/fixtures/catalog_tiny/{product_catalog.parquet,product_embeddings.npy,product_ids.json}` |
| 15 | `docs(pilot): add runbook, data notice and refresh design docs` | `docs/pilot-runbook.md`, `docs/pilot-data-notice.md`, `README.md`, `docs/model-card.md`, `docs/data-flow.md`, `docs/rl_recommender_design.md` |
| 16 | `chore(changelog): record local baseline under Unreleased` | `CHANGELOG.md` |

Dependencies: 2 needs 1. 3 has no code dependency. 4 needs 2. 5 needs 2. 6 needs 5 (the
test imports only the scripts, so it passes alone). 7 needs 5. 8 needs 2. 9 needs 5. 10 needs
9. 11 must come before any evaluation log is collected. 12 needs 11. 13 needs 5 and 9. 14
needs 5 and 13. 15 needs 14. 16 needs 15.

## 7. Verification (every row)

- `uv run --locked python -m pytest tests -q -m "not integration"`, `uv run ruff check .`, `uv run ruff format --check .`.
- Frontend (rows 10, 11): `npx tsc --noEmit`, `npx vitest run`, `npm run build`, and `npx playwright test`.
- Benchmark rows (2, 9): `scripts/run_benchmark.py` with the same seed twice gives identical `summary.json`.
- API rows (6, 7, 8): `TestClient` tests, and `make dev` for a manual check on the 1k catalog.
- Docker row (14): `docker compose --profile local up --build`, then the container smoke test.

## 8. Risks and limits

- **Simulator is not human validation.** Only the pilot's evaluation log gives evidence about real users.
- **Anchoring.** Showing the model's order can inflate "no change" rates. The survey (A7) limits this.
- **Repeat control can reduce learning.** Penalising repeats removes the easiest signal. The sweep (1.5) measures this before the default is fixed.
- **Session-only data means no returning users.** Every visit starts cold, so the early rounds carry the cold-start cost each time.
- **Learned arm cannot be evaluated off-policy** (A6). Only the randomized A/B comparison is valid.
- **No login (A3).** Anyone who can reach the machine can use the app. Binding to `127.0.0.1` is the only protection. Do not change the bind address without adding authentication first.
- **Deletion is not secure erase.** `rmtree` removes files, not disk blocks.
- **JSON speed.** One file per record can slow down with many sessions. A9 and A7 decide whether it holds.
- **Open data.** Attribution is required by the data notice.
- **Cold start.** A new session gets a random first slate. The no-change rule needs at least 2 rounds to settle.

## 9. Sources

- Previous plan and its evidence: git history, commit `4615053` (`docs/plan.md`).
- Benchmark results: `docs/benchmark-results.md`, `docs/results/benchmark-07d400400321/`.
- ADRs: `docs/adr/`.
- Swaminathan et al., Off-policy evaluation for slate recommendation: https://arxiv.org/abs/1605.04812
- Bengs et al., Stochastic contextual dueling bandits (ICML 2022): https://arxiv.org/abs/2202.04593
