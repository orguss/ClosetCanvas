# Model card: Closet Canvas apparel recommender

## Intended use

Ranks slates of 5 apparel products for one session at a time. The user orders the slate from
most to least preferred. The model learns a linear taste vector over image embeddings from
those rankings. After two consecutive rankings that keep the displayed order, the session is
marked settled: the app shows a banner, and the user can keep ranking or stop. Settling does
not change how slates are built or how the model learns.
Intended for portfolio and research use on the 1,000-item catalog. Not a production shopping system.

## Components

- Embeddings: EmbeddingGemma-2, image only, 768-d (256-d Matryoshka truncation available).
  Catalog keyed by `parent_asin`. See ADR 0001.
- Preference: Bradley-Terry logistic model over ranked pairs, gradient variant (ADR 0003).
- Policy: diagonal BT-UCB (default), with LinUCB, Greedy and Random for comparison (ADR 0006).
- Onboarding: a department question (Men, Women, or Prefer not to say) and 3 picks from a
  9-product template, which seed the preference before the first slate (ADR 0010).
- Serving slate: MMR diversity (weight 0.15) over relevance, with a repeat penalty of 0.5 per
  earlier showing and a cap of 2 showings per product (ADR 0007). The first slate of a session
  is the argmax; later slates sample each slot from a softmax at temperature 2.0 (ADR 0002,
  Revision 2).
- Displayed order: the model's order by default (`CC_DISPLAY_ORDER=model`). `random` shows a
  seeded shuffle, and `ab` assigns one of the two per session (ADR 0005). The displayed order
  is logged.

## Evaluation

- Simulated users only. Ground truth is a fixed function of the embeddings, metadata terms and
  noise, so the model is evaluated on the same family of functions that the simulator uses.
- Full benchmark: `docs/benchmark-results.md`, data in
  `docs/results/benchmark-07d400400321/summary.json`. BT-UCB does not differ significantly
  from Greedy in any persona (Holm p ≥ 0.79) and has lower regret than LinUCB in the stable,
  evolving and narrow personas (Holm p ≤ 0.036). Greedy has lower regret than LinUCB in the
  stable and evolving personas (Holm p ≤ 0.018); the other Greedy and LinUCB differences are
  not significant.
- Off-policy estimators (IPS, SNIPS, doubly robust) are validated against simulator truth
  (`evaluation/application/ope_validation.py`). They are not validated on real logs, and the
  evaluation log carries no propensities (ADR 0008).
- How the benchmark and the pilot are measured and analysed: `docs/evaluation.md`. No pilot
  result exists yet.

## Limitations

- No real-user data. Simulator results do not transfer to human preference without a pilot.
- The attribute and nuisance terms in the ground truth are chosen by us.
- The image-only embedding cannot see text attributes (size, fabric, price).
- BT-UCB is a diagonal approximation of the full covariance.
- Serving is single-process: requests share one in-memory lock, and the app refuses to start
  when `WEB_CONCURRENCY` is above 1 (ADR 0009).
- Storage is JSON files in one directory per session. A request reads only its own session's
  files, at most 30 slates, so its cost does not grow with the number of sessions (ADR 0004).
  Retrieval is an exact search over the 1,000-item catalog; a larger catalog needs approximate
  nearest-neighbour retrieval (ADR 0001).
- Every session starts cold, and nothing about a user is kept after Stop except the anonymized
  evaluation log (ADR 0009).

## Ethics and privacy

- Session IDs are random 32-character hex tokens. The API has no authentication: anyone with a
  session ID can read the session's state, its pending slate and its latest ranking, submit
  rankings and stop it. The app binds loopback only (ADR 0009). Do not expose the API beyond a
  trusted network without adding auth.
- Product images are fetched from the public Amazon CDN and cached locally by
  `scripts/cache_images.py` with a generic user agent.

## Pilot configuration (current)

- `make pilot`: BT-UCB (diagonal) in the learned arm; first slate argmax, later slates sampled at
  temperature 2.0; showing cap 2 and repeat penalty 0.5 (`docs/adr/0007-stop-rule-and-repeat-control.md`,
  `docs/results/repeat-penalty-sweep/`). It sets `CC_ARM_MODE=ab` (learned or random arm per
  session), `CC_DISPLAY_ORDER=ab` (model or shuffled order per session) and `CC_SIM_ENABLED=false`.
- Session-only data; the anonymized evaluation log is kept (`docs/adr/0008-logging-and-serving.md`).
- Simulator results are not evidence about people.
