# Closet Canvas: plan to finish the RL recommender (simulator-validated, FastAPI + drag-to-rank UI)

## Context

Closet Canvas learns a user's fashion preferences from rankings of 5-product slates. A Bradley-Terry (pairwise logistic) model updates the user preference vector. A LinUCB policy balances exploration and exploitation. The next slate is built from both.

The repo already holds a tested library (`src/closet_canvas/rl_recommender/`: 587 tests pass, ruff clean) and a synthetic-user simulator (`src/closet_canvas/sim/`). It has no API, no UI, no valid policy comparison and no valid off-policy evaluation. The size-chart pipeline in `app/` is unrelated to this work.

Decisions from the user (fixed):
- Embeddings: EmbeddingGemma-2, image-only for now, keyed by `parent_asin`. Text+image fusion comes later.
- Ground truth: the simulator for now. A human pilot comes later, if required.
- End scope: FastAPI endpoints plus a UI where the user drags slate products into rank order.
- Catalog: the 1,000-item catalog at `data/embeddings/embeddinggemma2_1k_v1/` (500 Men, 500 Women, 768-d, unit norm). Scalability is deferred until everything works on it.
- Order: simulator first, then FastAPI, then UI.

Evidence from the assessment (all in `src/closet_canvas/`):
- Logged `selection_probability` is always 1.0 (`rl_recommender/slate.py:305`; LinUCB never sets a probability). Off-policy evaluation is therefore invalid.
- The candidate pool is the top-100 by preference only (`rl_recommender/recommender.py:112`, `rl_recommender/catalog.py:453`). Exploration cannot leave it.
- Cold-start sampling is unseeded (`rl_recommender/catalog.py:525`).
- Policy updates use the feedback-time user state, not the decision-time state (`rl_recommender/recommender.py:221-229`).
- `ProcessedFeedback.pairwise_preferences` is unused; `preference.py:213-221` rebuilds the pairs.
- The simulator seeds a random starter vector (`sim/harness.py:140`). Its utility is embedding cosine, so a policy learns to imitate Greedy.
- A 10-user, 20-round probe showed NDCG saturated at about 0.99. Greedy beat LinUCB on Kendall tau. The probe is single-seed and inconclusive.
- No product images are stored locally for the 1k catalog. The catalog has `main_image_url` (Amazon CDN) and an `image_path` column, but no files exist.

## Added requirements (second review)

1. **First implementation action:** write `docs/plan.md` in the repo. It contains this plan's phases and the commit sequence below, so the plan is versioned with the code. Plan mode forbids writing it now.
2. **Conventional Commits.** Every commit and every PR title uses the existing CI regex: `type(scope): subject`, types `feat|fix|docs|style|refactor|perf|test|build|ci|chore|revert`. PRs are squash-merged and the title becomes the commit subject. One PR per phase step, branched from `feature/recommendation-system`.
3. **Visual simulator.** A "Simulator" page in the UI where the user picks personas, policies and rounds, presses Run, and watches learning live.
4. **Individual-user mode.** A "Play" page where the user ranks slates and sees their own recommendations improving, with an honest metric (see Phase 4).
5. **One-command run.** `make dev`, or `docker compose up`, then open `http://localhost:8000`.

## Data contracts to preserve (add contract tests)

- `product_ids.json` order equals the rows of `product_embeddings.npy` (1000×768, plus `_256`), keyed by `parent_asin`.
- Catalog metadata columns: `parent_asin`, `embedding_id`, `title`, `features_text`, `clothing_type`, `image_path`, `categories`, `department`, `main_image_url`.
- Storage record schema (`SCHEMA_VERSION = 1`) and the types `Interaction`, `RankingFeedback`, `RecommendationSlate`, `PolicyDecision`, `UserPreferenceState`. Extend with optional fields only, and keep old records readable.
- Display order is distinct from rank order.

## Phase 1: Core correctness (test-first, `src/closet_canvas/rl_recommender/`)

Each item gets a failing regression test first.

1. **Seeded cold start.** Give `ProductCatalog.get_top_candidates` an explicit `rng`. `Recommender` derives it from a configured seed, `user_id` and `interaction_count`. Verify: the same seed gives the same slates.
2. **Stochastic logging policy with exact propensities** (`slate.py`, `policies/base.py`, `policies/linucb.py`).
   - Replace argmax with sequential softmax sampling over MMR-adjusted scores, using temperature τ. τ→0 recovers the deterministic mode used for Greedy.
   - Log the per-slot conditional probability and the product as the slate propensity in `PolicyDecision` and the slate record.
   - Verify: probabilities per slot sum to 1; the empirical frequency matches the logged propensity (chi-square test); propensity > 0 for every pool item.
   - Rationale: valid IPS/doubly-robust evaluation needs overlap and known propensities (Swaminathan et al. 2017, arXiv:1605.04812). The slate pseudoinverse (PI) estimator assumes additive rewards, so full-slate IPS is the baseline estimator and the simulator checks the estimators against ground truth.
3. **Exploration-aware pool** (`recommender.py`, `catalog.py`). Pool = (1−ρ)·top-by-preference plus ρ·seeded uniform random, deduplicated. Log pool IDs in the slate record. Verify: pool-coverage metric rises, and ρ=0 reproduces old behavior.
4. **Decision-time context.** Store a snapshot of the user preference and the pool in the slate record. `process_feedback` uses that snapshot for the policy update. Verify: a test with two outstanding slates, where feedback for the second uses the stored context.
5. **Preference estimator.** Consume `ProcessedFeedback.pairwise_preferences` and remove the duplicated pair generation in `preference._optimize`. Name it as Bradley-Terry in docs and class docstrings. Compare these variants in Phase 2 and keep the winner:
   - (A) current per-round gradient descent;
   - (B) MAP refit on all stored pairs, rebuilt from storage;
   - (C) online SGD with step decay.
   Verify: the pair set equals the old one, and the logistic loss decreases monotonically on fixed data.
6. **Optional policy: BT-UCB.** A contextual dueling-bandit-style policy: score = p·e + α·√(eᵀA⁻¹e), with A = λI + Σ p(1−p)·ΔΔᵀ over compared pairs. Use the 256-d Matryoshka embeddings for a full matrix and 768-d with a diagonal approximation. The reference is Bengs et al., ICML 2022 (arXiv:2202.04593). Keep the existing LinUCB as a baseline. Implement only if Phase 2 shows LinUCB does not beat Greedy.
7. **Pending-slate query** in `RecommenderStorage` (interactions without feedback), needed by the API. Per-user policy-state sharding is deferred with scalability.

## Phase 2: Simulator and benchmark harness (`src/closet_canvas/sim/`, `scripts/`)

1. **Un-circular ground truth.**
   - Utility = cosine to latent anchors + attribute terms from metadata (`clothing_type`, `department`) + per-item nuisance noise + choice noise. Embedding-only models are then misspecified.
   - Replace `starter_seed` with a documented cold-start protocol (seeded random pool, zero preference).
   - Keep the five persona profiles and the Amazon-rating calibration (`sim/calibration.py`, `scripts/fit_personas.py`).
2. **Benchmark runner** (`sim/benchmark.py`, `scripts/run_benchmark.py`).
   - Grid: policy × persona × seed, with common random numbers (same anchors, seeds and pools across policies).
   - Policies: Random, Greedy, LinUCB, plus BT-UCB if built.
   - Config in YAML, not JSON, because `.gitignore` ignores `*.json`. Results go to ignored `results/` with a manifest: git SHA, config hash, catalog manifest, seeds.
3. **Metrics** (replace saturated NDCG as the headline in `rl_recommender/evaluation.py`):
   - cumulative regret versus the oracle best item in the pool;
   - mean slate utility;
   - Kendall tau;
   - pairwise accuracy of the learned preference on held-out items;
   - recovery cosine;
   - coverage and intra-list diversity;
   - rounds to reach a utility threshold.
4. **Statistics.**
   - At least 200 simulated users per persona and 5 seeds, 30 rounds.
   - Primary metric: cumulative regret at round 30.
   - Paired bootstrap 95% CIs, Holm correction across comparisons.
   - State hypotheses before running.
   - Do not assume LinUCB beats Greedy; report either result.
5. **Sweeps and ablations.** Exploration coefficient α, diversity weight, ρ, τ, learning rate, steps, L2 regularization, pool size, 256-d vs 768-d, each preference-estimator variant.
6. **Off-policy evaluation check.** Log randomized-policy data and run IPS/SNIPS/doubly-robust. Compare estimates with the simulator's true value. This validates the evaluation method before any human data exists.
7. **Gate.** Do not start Phase 3 until the benchmark shows learning beats Random with Holm-adjusted p < 0.05 and the pipeline is deterministic under fixed seeds.

## Phase 3: FastAPI layer (`app/`, reusing `Recommender`, `RecommenderStorage`, `ProductCatalog`)

1. `app/services/recommender_service.py`: builds a `Recommender` from the 1k catalog and the chosen policy and config. Constructed in a FastAPI `lifespan` and exposed through a dependency, so tests can use `app.dependency_overrides`.
2. A new settings class with `CC_` prefix, so these routes do not need `HF_TOKEN`. Today `app/config.py` fails at import without it.
3. Routes in `app/api/recommender_routes.py`, Pydantic schemas in `app/schemas.py`:
   - `POST /api/v1/users` returns `{user_id}`.
   - `POST /api/v1/users/{id}/slates` takes an optional department and returns `{recommendation_id, items:[{product_id, position, title, clothing_type, department, image_url}]}`.
   - `POST /api/v1/slates/{recommendation_id}/ranking` takes `{user_id, ranked_product_ids}` and returns the updated round count. It optionally returns the next slate in the same response.
   - `GET /api/v1/users/{id}` returns round count and diagnostics, with no embeddings exposed.
   - `GET /api/v1/users/{id}/history`, `GET /api/v1/catalog/{product_id}`.
4. **Errors.** 404 for an unknown user or slate. 409 for duplicate feedback or feedback already in flight (maps the `ValueError` from `storage.feedback_claim`). 422 for an invalid ranking. Resubmission is idempotent.
5. **Display order shuffled** server-side with a seeded permutation, and the positions logged. Without this, the slate-builder order anchors users toward the policy's own ranking.
6. **Images.** A one-off `scripts/cache_images.py` downloads the 1,000 `main_image_url` files into `data/images/{parent_asin}.jpg`, with retries and failure records. `ProductCatalog.get_image_reference` already prefers local files. Serve them from a static mount and fall back to the URL.
7. Dev CORS, and static serving of the built UI.
8. **Tests.**
   - `TestClient` with the tiny catalog fixture from `tests/rl_recommender/conftest.py`.
   - Error-mapping tests.
   - A simulator-over-HTTP end-to-end test: `SyntheticUser` drives the API and learning must beat Random.
   - A concurrency test for 409 behavior.

### Phase 3b: Simulator and visualization endpoints (same FastAPI app)

- `POST /api/v1/sim/runs` starts a background run. Request: personas, policies, users, rounds, seed. Reuse `JobManager` in `app/jobs.py`, or a small in-process runner with a lock, since a sim run is CPU-bound and short.
- `GET /api/v1/sim/runs/{id}` returns status and progress. `GET /api/v1/sim/runs/{id}/events` streams per-round metrics via Server-Sent Events (SSE) for live charts.
- `GET /api/v1/sim/runs/{id}/results` returns the aggregated curves: mean and 95% CI per policy per round.
- `GET /api/v1/catalog/map` returns precomputed 2D coordinates for the 1,000 items (PCA of the 768-d embeddings, computed once at startup, department and `clothing_type` attached). It backs the taste map.
- `GET /api/v1/users/{id}/progress` returns the per-round learning curve for a real user (see Phase 4, Play page).
- Tests: SSE ordering, deterministic results under a fixed seed, and that a stopped or failed run reports a clear error.

## Phase 4: Frontend (`frontend/`, Vite + React + TypeScript)

Pages, three in total:

**Play (individual user).**
- Drag 5 slate items into rank order, then Confirm.
- The honest improvement metric is prequential: before each update, compare the model's predicted order for the new slate with the order the user then submits. Show Kendall tau and pairwise accuracy per round, with the random baseline (0 / 50%) drawn as a reference line and a moving average. This is held-out by construction, because the model never saw that slate's ranking.
- Rising lines are evidence the model has learned the user's taste. With 5 items per round, early rounds are noisy; the UI states that.
- A "taste map": the 2D catalog projection with the user's learned preference direction, the items shown in each round, and the user's top-ranked items highlighted, so shifts across rounds are visible.
- A "your top picks now" strip: the 5 items the model scores highest for this user at the current round versus round 1, so the user can judge the change by eye.
- Optional quick-start: load a saved demo user, or pick a persona to auto-play a few rounds.

**Simulator.**
- Controls: persona profiles (stable, evolving, narrow, diverse, noisy), policies (Random, Greedy, LinUCB, BT-UCB if built), users, rounds, seed, Run.
- Live charts, updated through SSE: cumulative regret per policy, mean slate utility per round, Kendall tau per round, recovery cosine, with CI bands. Per-persona small multiples.
- A "watch one user" view: for one simulated user the taste map animates the learned preference vector moving toward the latent anchor, with the slate items per round and the simulated ranking beside the model's prediction.
- Result summary table with Holm-adjusted significance versus Random and versus Greedy.
- Read the `dataviz` skill before writing chart code; choose a lightweight chart library (for example Recharts or uPlot) at implementation time.

**About.** A short page explaining the loop, with a link to the design doc and an explicit note that simulator results are not human validation.

Common to all pages:

1. **Drag-to-rank** with `@dnd-kit/react` (`DragDropProvider`, `useSortable`, `KeyboardSensor`; verified against its current docs, with a built-in accessibility plugin). Pin versions, because the new API differs from the older `@dnd-kit/core` packages. `@hello-pangea/dnd` is the fallback.
2. A slate of 5 cards (image, title, type) with rank badges 1–5 and "most preferred" to "least preferred" labels. Support touch and keyboard reorder, plus up/down buttons. A Confirm button submits the ranking.
3. Round counter, loading, error and retry states, a new-user/reset flow, a dev-only diagnostics panel, and image-load fallback.
4. **Tests.** Vitest + React Testing Library for components. Playwright end-to-end: drag, submit, next slate appears, duplicate submit handled.
5. Vite dev proxy to `:8000`. Production: a multi-stage Docker build serves the UI through FastAPI. `docker-compose.yml` mounts the catalog read-only and a persistent storage volume.

## Phase 5: Engineering and portfolio quality

- Docs: fix the SigLIP2 mentions in `docs/data-flow.md`, fix design §8.9, add `sim/` to the README structure, and write an API/UI quickstart.
- ADRs: embedding choice, stochastic logging policy, Bradley-Terry estimator, display shuffle, JSON storage and its limits.
- Model card and results report with CIs, limitations (simulator-only ground truth) and reproduction commands.
- CI: frontend lint, test and build jobs; a small benchmark smoke test with fixed seeds; the data-contract tests. Add `.gitignore` exceptions for committed YAML configs and the eval manifest.
- Deferred, as agreed: scalability (ANN retrieval, per-user policy state, SQLite or Postgres), full-catalog embeddings, and text+image embedding fusion. The catalog stays model-agnostic and gets an `embedding_version` field.

## Commit and PR sequence (Conventional Commits; one PR per row, squash-merged)

| # | Commit / PR title | Content |
|---|---|---|
| 0 | `docs(plan): add recommender completion plan` | `docs/plan.md` |
| 1 | `test(data): add catalog and embedding contract tests` | 1k catalog contracts |
| 2 | `fix(catalog): seed cold-start candidate sampling` | Phase 1.1 |
| 3 | `refactor(feedback): feed pairwise preferences to preference estimator` | Phase 1.5, estimator reads `ProcessedFeedback` |
| 4 | `feat(recommender): store decision-time context with each slate` | Phase 1.4 |
| 5 | `feat(slate): sample slates stochastically and log exact propensities` | Phase 1.2 |
| 6 | `feat(recommender): add exploration slice to candidate pool` | Phase 1.3 |
| 7 | `feat(storage): add pending-slate lookup` | Phase 1.7 |
| 8 | `feat(sim): add metadata-aware ground-truth utility and cold-start protocol` | Phase 2.1 |
| 9 | `feat(eval): add regret, pairwise accuracy and coverage metrics` | Phase 2.3 |
| 10 | `feat(sim): add paired benchmark runner with bootstrap confidence intervals` | Phase 2.2, 2.4 |
| 11 | `feat(eval): validate off-policy estimators against simulator truth` | Phase 2.6 |
| 12 | `perf(preference): select estimator variant from benchmark results` | Phase 1.5 outcome |
| 13 | `feat(policy): add BT-UCB policy` (only if the benchmark requires it) | Phase 1.6 |
| 14 | `docs(results): add benchmark report and design decisions` | ADRs, results |
| 15 | `feat(api): add recommender service with lifespan wiring` | Phase 3.1, 3.2 |
| 16 | `feat(api): add user, slate and ranking endpoints` | Phase 3.3, 3.4, 3.5 |
| 17 | `feat(data): add product image cache script` | Phase 3.6 |
| 18 | `feat(api): add simulator run, progress and SSE endpoints` | Phase 3b |
| 19 | `feat(api): add catalog map and user progress endpoints` | Phase 3b |
| 20 | `test(api): add simulator-over-http end-to-end test` | Phase 3.8 |
| 21 | `build(frontend): scaffold Vite React TypeScript app` | Phase 4 |
| 22 | `feat(frontend): add drag-to-rank slate component` | Play page |
| 23 | `feat(frontend): add play page with learning-curve and taste map` | Play page |
| 24 | `feat(frontend): add simulator page with live charts` | Simulator page |
| 25 | `test(frontend): add component and playwright tests` | Phase 4 tests |
| 26 | `build(docker): serve built frontend from fastapi image` | compose + volumes |
| 27 | `ci: add frontend, benchmark smoke and contract jobs` | Phase 5 CI |
| 28 | `docs: update readme, design doc and data-flow` | Phase 5 docs |
| 29 | `chore(release): bump version and changelog` | version, `CHANGELOG.md`, `uv lock` |

Rows 1–14 finish the engine and its evidence on the simulator. The Phase 2 gate must pass before row 15. Rows 15–20 add the API. Rows 21–26 add the UI. Rows 27–29 finish polish and release.

## Acceptance: what the user will see

- `docker compose up --build` (or `make dev`, which runs `uv run fastapi dev main.py` plus `npm run dev`), then open `http://localhost:8000`.
- **Simulator page:** choose personas and policies, press Run, and see live curves where LinUCB/BT-UCB and Greedy separate from Random with CI bands, and a "watch one user" animation where the learned preference approaches the latent taste.
- **Play page:** rank 5 slates and watch the prequential tau/accuracy line rise above the random baseline, the taste map concentrate near the items you like, and the "your top picks now" strip change between round 1 and the current round.
- Limit stated on screen: simulator curves validate the learning loop, not real-user taste. Human validation is a later pilot.

## Verification (end to end)

- `uv run --locked python -m pytest tests -q -m "not integration"` plus `ruff check` and `ruff format --check`, green after every phase.
- Benchmark: `scripts/run_benchmark.py` with a fixed seed reproduces identical numbers, and the results report shows CIs.
- API: start `uv run fastapi dev main.py`, run the simulator-over-HTTP test, and spot-check the OpenAPI docs at `/docs`.
- UI: Playwright end-to-end plus a manual session of 10 rounds. Check that stored records show display positions, rankings and propensities, and that logs can be replayed.
- Docker: `docker compose up --build`, then the same end-to-end flow against the container.

## Risks

- Simulator ground truth can favor embedding-based methods. Mitigated by the metadata and nuisance terms. It is still not human validity; a pilot is needed for claims about real users.
- Amazon CDN images can disappear, so cache them early.
- The `@dnd-kit/react` API is recent, so pin versions.
- Softmax exploration may cost utility. τ and ρ are swept in Phase 2.

## Sources
- Swaminathan et al., Off-policy evaluation for slate recommendation: https://arxiv.org/pdf/1605.04812
- Bengs et al., Stochastic contextual dueling bandits under linear stochastic transitivity models (ICML 2022): https://arxiv.org/abs/2202.04593
- Plackett-Luce sampling and propensities (Gumbel top-k): https://arxiv.org/abs/2205.06024v1
- EmbeddingGemma 2 model card: https://ai.google.dev/gemma/docs/embeddinggemma/model_card_2
- dnd-kit docs via Context7: `/clauderic/dnd-kit`; FastAPI testing and lifespan docs via Context7: `/websites/fastapi_tiangolo`
