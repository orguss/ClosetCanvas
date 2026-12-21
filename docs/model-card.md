# Model card: Closet Canvas apparel recommender

## Intended use

Ranks slates of 5 apparel products for one user at a time. The user orders the slate from most
to least preferred. The model learns a linear taste vector over image embeddings from those
rankings, and stops changing the slate once the user's ordering matches their preference.
Intended for portfolio and research use on the 1,000-item catalog. Not a production shopping system.

## Components

- Embeddings: EmbeddingGemma-2, image only, 768-d (256-d Matryoshka truncation available).
  Catalog keyed by `parent_asin`. See ADR 0001.
- Preference: Bradley-Terry logistic model over ranked pairs, gradient variant (ADR 0003).
- Policy: diagonal BT-UCB (default), with LinUCB, Greedy and Random for comparison (ADR 0006).
- Serving slate: argmax with MMR diversity (weight 0.15), no stochastic sampling (ADR 0002).
- Displayed order: seeded shuffle, positions logged (ADR 0005).

## Evaluation

- Simulated users only (`src/closet_canvas/evaluation/`). Ground truth is a fixed function of the
  embeddings, metadata terms and noise, so the model is evaluated on the same family of functions
  that the simulator uses.
- Full benchmark: `docs/benchmark-results.md`. BT-UCB has the lowest cumulative regret in every
  persona. Greedy beats LinUCB (not significant).
- Off-policy estimators (IPS, SNIPS, doubly robust) are validated against simulator truth
  (`evaluation/application/ope_validation.py`). They are not validated on real logs.

## Limitations

- No real-user data. Simulator results do not transfer to human preference without a pilot.
- The attribute and nuisance terms in the ground truth are chosen by us.
- The image-only embedding cannot see text attributes (size, fabric, price).
- BT-UCB is a diagonal approximation of the full covariance.
- Serving is single-process: LinUCB and BT-UCB state persists in storage, but the API must run as
  one worker (concurrent workers can lose updates; see the design doc, limitations).
- Scalability is not addressed: per-user state is JSON, and history reads scan all interactions.

## Ethics and privacy

- User IDs are random hex tokens. The API has no authentication, so anyone with a user ID can
  read its history. Do not expose the API beyond a trusted network without adding auth.
- Product images are fetched from the public Amazon CDN and cached locally by
  `scripts/cache_images.py` with a generic user agent.

## Pilot configuration (current)

- Policy: BT-UCB (diagonal), deterministic serving (temperature 0), showing cap 2, repeat
  penalty 0.5 (`docs/adr/0007-stop-rule-and-repeat-control.md`, `docs/results/repeat-penalty-sweep/`).
- Session-only data; the anonymized evaluation log is kept (`docs/adr/0008-logging-and-serving.md`).
- Pilot protocol and sample size: `docs/pilot-protocol.md`. No pilot result exists yet.
- Simulator results are not evidence about people. The benchmark is in
  `docs/benchmark-results.md`; its rerun uses Amendment 3 of `docs/benchmark-protocol.md`.
