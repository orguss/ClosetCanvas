# Closet Canvas recommender: design

This document describes how the recommender behaves: the session flow, the models, their
formulas and the settings. The reasons behind each choice are in the decision records
(`docs/adr/`, listed in §17). How the benchmark and the pilot are measured and analysed is in
`docs/evaluation.md`.

## 1. Session flow

A session is one visit to the Play page. It moves through four stages:

1. **Start.** The user answers a department question (Men, Women, or Prefer not to say). The
   server creates a session with a random 32-character hex ID, assigns it an arm (learned or
   random, §5) and a display order (model or shuffled, §9), and stores a zero preference vector.
2. **Onboarding.** The user picks 3 of a fixed 9-product template (§6). The picks run one
   preference and policy update.
3. **Rounds.** The server builds a slate of 5 (§7, §8) and shows it in the session's display
   order. The user ranks all 5; the server learns from the ranking (§10) and updates the stop
   rule (§11). One slate is pending at a time: asking again returns the pending slate.
4. **Stop.** On Stop or at the round cap, the server appends a stop record and the optional
   survey score to the evaluation log and deletes the session's data (§12).

The routes are under `/api/v1/sessions`: create, status, `onboarding` (get and submit),
`slates`, `slates/{id}/ranking`, `picks` (the latest ranking) and `stop`.

## 2. Catalog and embeddings

The catalog has 1,000 products, 500 Men and 500 Women, keyed by `parent_asin`. Each product
has one image embedding from EmbeddingGemma-2 (`embeddinggemma2_1k_v1`): 768-d and unit-norm,
with a 256-d Matryoshka truncation (ADR 0001). Metadata (title, department, clothing type)
drives the department filter and the product cards. Every similarity search is exact.

## 3. Preference model

Each session has a preference vector `p` with the embedding's dimension. The utility of
product `i` is `p · e_i`. A ranking yields pairs `(i, j)` with `i` preferred, and the estimator
fits the Bradley-Terry logistic loss with L2 regularization (ADR 0003):

```text
L(p) = (1/|P|) Σ_{(i,j) ∈ P} log(1 + exp(-p · (e_i - e_j)))  +  (λ_p / 2) ‖p‖²
```

The variant is `CC_PREFERENCE_VARIANT`:

- `gradient` (default): 100 gradient steps at learning rate 0.1 with `λ_p = 0.01`, starting
  from the stored vector and using this ranking's pairs only.
- `sgd_decay`: one pass of per-pair SGD with step `learning_rate / (1 + decay · n)`, where `n`
  is the session's interaction count.
- `map_refit`: a refit from zero on every stored pair of the session plus the new ones.

The vector after onboarding is stored as the session's prior. Three more estimator options
are set only by benchmark configs (with the prefix `preference_`); serving leaves each at the
default that switches it off:

- `prior_strength` (default 0, `gradient` only): the ridge term becomes
  `prior_strength · ‖p - prior‖² / 2`, pulling toward the prior instead of zero.
- `max_step` (default 0, no cap): the largest L2 change of `p` per ranking after onboarding.
- `no_change_weight` (default 1): scales the pairs of a ranking that equals the displayed
  order; 0 skips the update.

## 4. Feedback

The user ranks every displayed product, best first. A ranking that is not a permutation of the
displayed products is rejected. A ranking of `n` products yields two signals:

- **Pairs.** Every product beats every product ranked below it: `n(n-1)/2` pairs, 10 for a
  slate of 5. The preference estimator and BT-UCB learn from these.
- **Rewards.** Rank `r` (0 is best) gets `1 - r/(n-1)`: 1, 0.75, 0.5, 0.25 and 0 for a slate of
  5. LinUCB learns from these. They are ordinal positions, not calibrated satisfaction.

The interaction stores the displayed order and the feedback stores the ranked order, so a
display position is never read as a preference rank.

## 5. Policies and arms

`CC_POLICY` chooses the learned arm's policy (default `btucb`). A policy gives each candidate an
expected reward and an uncertainty:

| Policy | Expected reward | Uncertainty | Update |
|---|---|---|---|
| `btucb` | `p · e_i` | `α √(Σ_k e_ik² / A_k)` | per pair: `A_k += s(1 - s) d_k²`, `d = e_preferred - e_less`, `s = σ(p · d)` |
| `linucb` | `θ · e_i`, `θ_k = b_k / A_k` | `α √(Σ_k e_ik² / A_k)` | per product: `A_k += e_ik²`, `b += r · e_i` |
| `greedy` | `p · e_i` | 0 | none (the preference estimator still learns) |
| `random` | 0 | 0 | none |

`α` is `CC_EXPLORATION` (default 1.0). `A` starts at `λ_r = 1.0` in every coordinate. BT-UCB
and LinUCB keep only the diagonal of their matrices (ADR 0006). BT-UCB uses the estimator's
`p` at decision time; LinUCB keeps its own `θ`.

`CC_ARM_MODE` decides the arm: `learned` (default) gives every session the learned policy; `ab`
assigns `learned` or `random` 50/50 by HMAC-SHA256 over the session ID, keyed with a salt that
is created at server start and held in memory (ADR 0008). The preference estimator runs in both
arms.

## 6. Onboarding

The Play page starts every session with onboarding (ADR 0010). The template holds 9 products
with images from the session's department, or from the whole catalog when there is none.
Selection keeps the most typical half of those products (highest cosine to their mean
direction), starts from the most central one and adds products by farthest-point sampling:
each step takes the product whose highest cosine to the products already chosen is lowest.
The template is the same for every session in a department.

The user picks exactly 3. Each pick beats each of the other 6 products (18 pairs; reward 1 for
a pick, 0 otherwise). One policy update and one preference update run on these pairs, and the
result becomes the prior (§3). Slates are refused until the picks arrive.

## 7. Candidate pool

For each slate:

1. **Eligibility.** A product is eligible if it has been shown fewer than `CC_MAX_SHOWINGS`
   (default 2) times in the session and, when the session has a department, matches it (a
   whole-token match on the department, main category or categories field). With fewer
   eligible products than the slate size, the slate request fails with 409.
2. **Pool.** `CC_CANDIDATE_POOL_SIZE` (default 100) eligible products:
   - learned arm: those with the highest cosine to `p`. A zero `p` gives a uniform sample;
   - random arm: a uniform sample;
   - `CC_EXPLORATION_RATE` `ρ` (default 0): `round(ρ · pool size)` slots are drawn uniformly,
     and the rest are the top matches;
   - `pool_strata` (benchmark only, default 1): cosine k-means splits the catalog into that many
     clusters, each contributes its top `ceil(pool size / pool_strata)` matches, and the lists
     are interleaved by rank. It cannot be combined with `ρ > 0`.

## 8. Slate construction

**Relevance.** For each pool candidate, with penalty `pen_i`:

```text
v_i = expected_reward_i + uncertainty_i - pen_i
R_i = (v_i - min v) / (max v - min v)        (R_i = 1 for all when every v_i is equal)
```

`pen_i = CC_REPEAT_PENALTY · shows_i`, where `shows_i` counts earlier showings in the session
(default penalty 0.5, ADR 0007). The benchmark-only `exposure_penalty` adds
`exposure_penalty · (share of the session's showings in i's cluster)`, using the `pool_strata`
clusters, and needs `pool_strata ≥ 2`.

**Diversity.** Slots are filled one at a time. With `S` the products already chosen and
`λ_d = CC_DIVERSITY_WEIGHT` (default 0.15):

```text
MMR(i, S) = R_i                                                     if S is empty
MMR(i, S) = (1 - λ_d) R_i - λ_d · max(0, max_{j ∈ S} cos(e_i, e_j))   otherwise
```

MMR is recomputed for every remaining candidate after each pick.

**Selection.** Each slot is chosen and recorded as follows:

- Learned arm, first slate of a session (nothing shown yet), or `τ = 0`: the candidate with the
  highest MMR. Ties go to the smallest product ID. The slot records probability 1.
- Learned arm, later slates, with `τ = CC_TEMPERATURE > 0` (default 2.0): a draw from
  `P(i) = exp(MMR(i, S) / τ) / Σ_j exp(MMR(j, S) / τ)` over the remaining candidates. The slot
  records `P(i)` (ADR 0002, Revision 2).
- Random arm: a uniform draw without replacement from the pool, ignoring relevance, penalties
  and diversity. Slot `k` (from 0) records `1 / (pool size - k)`.
- `slate_method: dpp` (benchmark only, needs `τ = 0`): greedy MAP for a determinantal point
  process with kernel `diag(q) S diag(q)`, `q_i = exp(R_i)` and `S` the cosine Gram matrix of
  the pool (Chen, Zhang and Zhou, NeurIPS 2018).

Each slot probability is conditional on the products chosen before it; the slate propensity
is their product. The slate also records, for each chosen product, the policy's expected reward
and uncertainty before MMR, and the slate's temperature: 0 for an argmax slate, none for the
random arm.

`R_i` lies in [0, 1] and the diversity term in [0, `λ_d`], so the MMR scores in one slot span
at most 1. At `τ = 2.0` two candidates in the same slot therefore differ in probability by a
factor of at most `e^0.5 ≈ 1.65`, and slates after the first are close to a uniform draw from
the pool.

## 9. Display order

`CC_DISPLAY_ORDER` sets how a slate is shown (ADR 0005):

- `model` (default): the selection order, best first.
- `random`: a seeded permutation of the slate (§13).
- `ab`: each session gets `model` or `random` 50/50, by an HMAC over the session ID with its
  own key prefix, so the split is independent of the arm.

The slate keeps the selection order. The interaction stores the displayed order, and
validation, "no change" and the evaluation log all use the displayed order.

## 10. Learning from a ranking

The slate stores the preference state it was built from (the decision-time state) and its
candidate pool. A ranking is processed as follows:

1. A non-blocking file lock on the session, the slate and the policy state rejects a concurrent
   submission for the same slate.
2. The server rejects a ranking for a slate of another session or of a different policy or
   policy version. A second ranking for a slate is a conflict unless it repeats the first, and
   a repeat does not learn again.
3. The policy updates with the decision-time state and pool. Feedback on a slate is never
   scored against preferences learned after it, and replaying a ranking gives the same policy
   state.
4. The preference estimator updates from the stored vector. With one pending slate at a time,
   that vector is the decision-time state.
5. Feedback, preference state and policy state are written together. On a failure the files
   are restored and the policy reloads its previous state.

## 11. Settling and stopping

A ranking is "no change" when it equals the displayed order (ADR 0007). In a shuffled session
it therefore means the user kept the shuffle.

- **Settled.** After 2 consecutive "no change" rankings the session is settled, and the UI shows
  a banner. Any change resets the count. Slate building and learning carry on unchanged, and
  the user can keep ranking or press Stop.
- **Stopped.** Stop, or the 30th ranking (the round cap), stops the session. A stopped session
  accepts no slates or rankings.

The server keeps the counters; the client only displays them. `GET /api/v1/config` returns the
round cap and the settle threshold.

## 12. Storage and the evaluation log

**Session data** lives in `CC_SESSION_DIR` (default `data/local/sessions`), one directory per
session named by the SHA-256 of its ID (ADR 0009). It holds JSON records for the session meta
(arm, display order, department, onboarding template and picks, stop-rule counters), the
preference state (vector, interaction count, prior), slates (selection order, per-slot
decisions, propensity, temperature, decision-time state, pool), interactions (displayed order),
feedback and policy state. Each record is written to a temporary file, synced and renamed into
place, and carries `schema_version` 2; version 1 records still load (ADR 0004). Stop deletes the
session's directory, and server start and stop clear every session directory.

**The evaluation log** lives in `CC_EVALUATION_DIR` (default `data/local/evaluation`). It is
append-only JSON Lines, and the app never deletes it (ADR 0008). `rounds.jsonl` holds one
record per ranked slate and one per stopped session, keyed by a session hash (an HMAC with the
per-run salt); `surveys.jsonl` holds the survey score and arm, with no session hash. The fields
are listed in `docs/evaluation.md`.

The log holds no slot probabilities or propensities, no selection order for shuffled sessions,
no department, no onboarding template or picks, and no preference vector. Pilot data therefore
does not support off-policy evaluation. A round is logged after its feedback is saved; if the
log write fails, the session's next slate, ranking or stop logs it.

## 13. Reproducibility

Every random draw in a request comes from a generator seeded with the SHA-256 of
(`CC_SEED`, session ID, interaction count, purpose). The interaction count is the number of
learning steps so far, onboarding included, and the purpose is `pool`, `slate` or `display`.
A draw depends only on these inputs, and the three purposes never share a stream. The
`pool_strata` clusters use the recommender seed. The arm salt is new at every server start
(ADR 0008).

## 14. Settings

The app reads `CC_`-prefixed environment variables at startup. An unknown policy, arm mode,
display order or variant stops it there.

| Setting | Default | Effect |
|---|---|---|
| `CC_POLICY` | `btucb` | Learned-arm policy: `btucb`, `linucb`, `greedy` or `random` (§5). |
| `CC_ARM_MODE` | `learned` | `learned` for every session, or `ab` (§5). |
| `CC_DISPLAY_ORDER` | `model` | `model`, `random` or `ab` (§9). |
| `CC_SLATE_SIZE` | 5 | Products per slate. |
| `CC_CANDIDATE_POOL_SIZE` | 100 | Pool size (§7). |
| `CC_EXPLORATION` | 1.0 | `α`, the weight of the UCB bonus (§5). |
| `CC_TEMPERATURE` | 2.0 | `τ` for slates after the first (§8). |
| `CC_EXPLORATION_RATE` | 0.0 | Share of the pool drawn uniformly (§7). |
| `CC_DIVERSITY_WEIGHT` | 0.15 | `λ_d` in MMR (§8). |
| `CC_REPEAT_PENALTY` | 0.5 | Relevance penalty per earlier showing (§8). |
| `CC_MAX_SHOWINGS` | 2 | Showings after which a product is ineligible (§7). |
| `CC_PREFERENCE_VARIANT` | `gradient` | Estimator variant (§3). |
| `CC_SEED` | 0 | Seed of every per-request draw (§13). |
| `CC_SIM_ENABLED` | true | Simulator routes under `/api/v1/sim` (§15). |
| `CC_SIZING_ENABLED` | false | Size-extraction job routes. |

`CC_CATALOG_DIR`, `CC_IMAGE_DIR`, `CC_SESSION_DIR`, `CC_EVALUATION_DIR` and `CC_UI_DIST_DIR`
set paths, and `CC_CORS_ORIGINS` the allowed browser origins. `make pilot` sets
`CC_ARM_MODE=ab`, `CC_DISPLAY_ORDER=ab` and `CC_SIM_ENABLED=false`.

`HF_TOKEN` is needed only for size extraction. The app checks it at startup when
`CC_SIZING_ENABLED` is true, and the `size-extraction` command checks it when it starts.

Fixed in serving: settling after 2 unchanged rankings, the round cap of 30, a 9-product template
with 3 picks, `λ_r = 1.0`, and the estimator's learning rate 0.1, 100 steps and `λ_p = 0.01`.

Benchmark only: `slate_method`, `pool_strata`, `exposure_penalty`, `prior_strength`,
`max_step`, `no_change_weight`, `decay`, and the estimator's learning rate, steps and `λ_p`.

## 15. Simulator

Synthetic users drive the same `Recommender` that serves sessions, both in the benchmark and
behind the simulator routes. A user's true utility for a product is the largest cosine between
the product's embedding and the user's anchors, plus per-user effects of its department and
clothing type, plus a per-product nuisance shared by all users; the embedding cannot see the
last two parts (ADR 0001). The personas are stable, evolving, narrow, diverse, noisy,
learner_drift and two_mode. Their parameters, the ranking noise, the benchmark units and the
metrics are in `docs/evaluation.md`.

Each benchmark unit runs in a fresh storage directory, so every simulated user is one session
that starts cold. With `onboard: true` the user first onboards with oracle picks. Simulated
users have no department filter. The repeat penalty and the showing cap apply as in serving,
and `τ` is 0 unless the config sets it.

**Calibration.** `scripts/fit_personas.py` fits one anchor per real user from the products
they rated 4 or higher (users with at least 3). On the `catalog_1k_v1` embeddings, not the
current catalog, it gave 291 users, with median concentration 0.88 and half-history stability
0.82 in the raw space. After removing the catalog's mean direction, the figures were 0.61 and
0.14 across the 66 users with 4 or more items: a component common to all items inflates
raw-space coherence. Centring is the fit's default. Benchmark anchors are random catalog
products, not fitted ones.

## 16. Limitations

- All evidence is from the simulator. Its ground truth is a modelling choice, and no pilot
  result exists yet.
- One linear preference vector per session cannot hold two separate tastes; the `two_mode`
  persona measures that cost.
- The image-only embedding cannot see size, fabric, price or other text attributes.
- BT-UCB and LinUCB keep diagonal approximations of their matrices.
- Retrieval is an exact search over 1,000 products; a larger catalog needs approximate
  nearest-neighbour retrieval.
- Serving is one process: requests share one in-memory lock, and the app refuses to start when
  `WEB_CONCURRENCY` is above 1 (ADR 0009).
- Every session starts cold, and nothing but the evaluation log outlives Stop.
- The evaluation log has no propensities, so the learned arm has no off-policy estimate; the
  randomized arm comparison is the evidence.

## 17. Decision records

- ADR 0001: image-only EmbeddingGemma-2 embeddings for the 1,000-item catalog.
- ADR 0002: softmax slate sampling with recorded propensities; Revision 2 sets the first slate to
  argmax and later slates to sampling at `CC_TEMPERATURE`.
- ADR 0003: Bradley-Terry estimator and its three variants.
- ADR 0004: JSON record storage, one directory per session.
- ADR 0005: shuffled display order, now the `random` value of `CC_DISPLAY_ORDER`.
- ADR 0006: diagonal BT-UCB, the default policy.
- ADR 0007: stop rule, showing cap and repeat penalty.
- ADR 0008: pilot arms, display-order split and the anonymized evaluation log.
- ADR 0009: session-scoped data, no login, loopback only.
- ADR 0010: department question and nine-product onboarding.
