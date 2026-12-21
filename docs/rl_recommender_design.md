# Closet Canvas RL Recommender: Algorithm Design

## 1. Overview

Closet Canvas uses product embeddings, learned user preferences, and contextual bandit policies to generate personalized fashion recommendation slates.

The recommender operates as an iterative feedback system:

1. Retrieve eligible products from the catalog.
2. Construct a recommendation context using the user's current preference state and candidate product embeddings.
3. Score candidates using a recommendation policy.
4. Construct a slate that balances relevance and diversity.
5. Present the slate to the user and record the displayed products and their positions.
6. Collect the user's ranking feedback.
7. Process the feedback into pairwise preferences and reward signals.
8. Update the user's preference representation and, when supported, the recommendation policy.

The primary objective is to learn user preferences from interactions while balancing recommendation relevance, exploration, and product diversity.

## 2. System Architecture

The recommender separates product data, preference estimation, policy decisions, slate construction, feedback processing, and persistence.

| Component | Responsibility |
|---|---|
| ProductCatalog | Loads product metadata and embeddings, validates product identity and embedding consistency, and provides candidate products. |
| PreferenceEstimator | Learns a user preference vector from ordinal product rankings. |
| FeedbackProcessor | Validates submitted rankings and converts them into pairwise comparisons and reward signals. |
| BasePolicy | Defines the common interface for recommendation policies. |
| RandomPolicy | Provides a non-personalized random baseline. |
| GreedyPolicy | Ranks candidates using the user's current preference vector. |
| LinUCBPolicy | Scores candidates with per-user diagonal linear UCB exploration. |
| SlateBuilder | Selects a slate using relevance and embedding-based diversity. |
| RecommenderStorage | Persists user preference states, slates, interactions, feedback, and policy states as JSON. |
| Recommender | Coordinates slate generation, feedback validation, learning updates, and storage. |
| evaluation | Computes offline ranking metrics, catalog coverage, and intra-list diversity. |

The architecture separates policy scoring from slate construction. A policy evaluates individual candidates, while the slate builder determines which candidates appear together and in what order.

## 3. Product Representation

Each product has a unique `product_id` and an `embedding_index`.

The embedding index identifies the corresponding row in the product embedding matrix. This mapping must remain consistent across catalog metadata, product identifiers, and embedding files.

For a product \(i\), let:

\[
e_i \in \mathbb{R}^{d}
\]

represent its embedding, where \(d\) is the embedding dimension.

Closet Canvas represents product images using fixed pretrained visual or multimodal embeddings (currently EmbeddingGemma-2, image-only; see `docs/adr/0001-embedding-choice.md`); `ProductCatalog` is model-agnostic and accepts any finite float32 embedding matrix. These embeddings provide a shared feature space for comparing products and estimating user preferences.

The catalog also maintains product metadata, which supports filtering and candidate retrieval.

Product embeddings serve two purposes:

- Preference estimation uses them to learn which product characteristics a user prefers.
- Slate construction uses them to measure similarity between selected and remaining candidates.

The current catalog implementation performs exact similarity calculations. Large-scale candidate retrieval for the full catalog may require an approximate nearest-neighbor index or another retrieval strategy.

## 4. User Preference Estimation

### 4.1 Preference representation

Represent a user's preferences with a vector:

\[
p_u \in \mathbb{R}^{d}
\]

The preference vector has the same dimension as the product embeddings.

The estimated relevance of product \(i\) for user \(u\) is:

\[
s(u,i)=p_u^\top e_i
\]

A higher score indicates that the product aligns more closely with the user's learned preference representation.

The preference estimator stores the following state:

- `user_id`
- `preference`
- `interaction_count`
- `updated_at`

### 4.2 Learning from ordinal rankings

Users rank displayed products from best to worst.

These rankings provide ordinal information. They establish relative preferences but do not establish equal numerical differences between consecutive products.

For example, a ranking:

\[
A \succ B \succ C
\]

establishes:

\[
s(u,A)>s(u,B)>s(u,C)
\]

It does not establish that the preference difference between A and B equals the difference between B and C.

The preference estimator therefore uses pairwise logistic ranking.

For a preferred product \(i\) and a less-preferred product \(j\), define:

\[
\Delta_{ij}=p_u^\top e_i-p_u^\top e_j
\]

The pairwise loss is:

\[
L_{ij}=
\log\left(1+\exp(-\Delta_{ij})\right)
\]

For a set of pairwise comparisons \(\mathcal{P}\), the regularized objective is:

\[
L(p_u)=
\frac{1}{|\mathcal{P}|}
\sum_{(i,j)\in\mathcal{P}}
\log\left(1+\exp\left(
-p_u^\top(e_i-e_j)
\right)\right)
+
\frac{\lambda_p}{2}\|p_u\|_2^2
\]

where:

- \(\mathcal{P}\) contains preferred and less-preferred product pairs.
- \(\lambda_p\) controls L2 regularization.
- \(p_u\) is the user preference vector.

The estimator optimizes this objective using gradient-based updates.

### 4.3 Initialization and updates

The preference estimator supports two initialization strategies:

- `zero`: initialize the preference vector with zeros.
- `weighted_average`: initialize it using a weighted combination of product embeddings from the observed ranking.

After receiving new feedback, the estimator updates the existing preference state rather than treating each interaction as an independent user profile.

The interaction count increases after a successful update.

The weighted-average initialization is a baseline representation. Pairwise optimization remains the primary learning method.

## 5. Recommendation Policy Interface

Recommendation policies implement a shared interface through `BasePolicy`.

A policy receives a `PolicyContext` containing:

- The current user preference state.
- The candidate product embeddings.

It returns a `PolicyScore` for every candidate.

Each score contains:

| Field | Meaning |
|---|---|
| `product_id` | Candidate product identifier. |
| `expected_reward` | Policy estimate of the candidate's expected reward. |
| `uncertainty` | Policy estimate of uncertainty. |
| `selection_probability` | Optional probability associated with the policy's selection mechanism. |

The policy interface separates candidate scoring, action selection, learning updates, and policy-state serialization.

### 5.1 Random baseline

`RandomPolicy` assigns equal selection probabilities to candidates and selects uniformly at random.

It provides a non-personalized baseline against which personalized policies can be compared.

The policy supports seeded random-number generation for reproducible experiments. Its random state can also be serialized and restored.

### 5.2 Greedy baseline

`GreedyPolicy` scores each candidate using the dot product between the user preference vector and product embedding:

\[
Q(u,i)=p_u^\top e_i
\]

It selects the candidate with the highest score.

When multiple candidates have equal scores, it uses the lexicographically smallest product identifier as a deterministic tie-breaker.

Greedy selection provides a preference-based baseline without explicit exploration.

### 5.3 Diagonal LinUCB contextual bandit policy

`LinUCBPolicy` implements a per-user diagonal linear contextual bandit over product embeddings \(e_i \in \mathbb{R}^d\). For each user \(u\), it maintains a diagonal precision vector \(A_u\) initialized to the positive regularization parameter \(\lambda_r > 0\) (`PolicyConfig.regularization`) and a reward-weighted feature sum \(b_u\), estimating parameters as \(\theta_u = b_u / A_u\) and standard deviation as \(\sqrt{\sum_k e_{i,k}^2 / A_{u,k}}\). Candidate scores combine expected reward \(e_i^\top \theta_u\) with an uncertainty bonus scaled by `exploration_coefficient`, and `update()` increments \(A_u\) by \(e_i^2\) and \(b_u\) by \(r e_i\) from normalized ranking rewards.

## 6. Diversity-Aware Slate Construction

### 6.1 Motivation

Selecting the highest-scoring products independently can produce a slate containing several visually similar items.

Closet Canvas therefore applies a diversity-aware selection procedure after policy scoring.

The slate builder uses a greedy Maximum Marginal Relevance (MMR)-style objective.

Let:

- \(C\) be the candidate set.
- \(S\) be the set of products already selected.
- \(R(i)\) be the normalized relevance of candidate \(i\).
- \(D(i,S)\) be its maximum positive cosine similarity to an already selected product.
- \(\lambda_d\) be the configured diversity weight.

Normalize relevance across the complete candidate set:

\[
R(i)\in[0,1]
\]

If every candidate has the same expected reward, assign all candidates a relevance value of 1.

### 6.2 Diversity penalty

For a candidate \(i\) and selected set \(S\), define:

\[
D(i,S)=
\begin{cases}
0 & \text{if }S=\emptyset\\
\max\left(0,\max_{j\in S}\cos(e_i,e_j)\right)
& \text{otherwise}
\end{cases}
\]

Cosine similarity is calculated from the candidate embeddings.

Negative similarities do not provide an additional diversity reward. They simply produce no similarity penalty.

### 6.3 MMR selection score

The selection score is:

\[
MMR(i,S)=
(1-\lambda_d)R(i)-\lambda_dD(i,S)
\]

The slate builder repeatedly:

1. Calculates the MMR score for every remaining candidate.
2. Selects the candidate with the highest MMR score.
3. Adds the selected product to the slate.
4. Recalculates diversity relative to the updated selected set.
5. Continues until the configured slate size is reached or no candidates remain.

The diversity weight controls the relevance-diversity trade-off:

- \(\lambda_d=0\): selection depends entirely on normalized relevance.
- Larger values increase the diversity penalty.
- \(\lambda_d=1\): selection depends entirely on the diversity penalty after the first selection.

The configured value must be validated by experiments rather than assumed to be optimal.

### 6.4 Slate constraints

The current implementation enforces the following rules:

- A product cannot appear more than once in a slate.
- The candidate count cannot exceed the configured candidate pool size.
- The slate contains at most the configured number of products.
- If fewer candidates are available than the requested slate size, all available candidates are returned.
- Product positions begin at zero and remain contiguous.

The current `RecommendationSlate` data structure requires unique product identifiers. Consequently, enabling duplicate products through the slate configuration is rejected.

### 6.5 Decision metadata

Each selected product receives a `PolicyDecision` containing:

- Product identifier.
- Slate position.
- Original policy expected reward.
- Original policy uncertainty.
- Selection probability.

The expected reward and uncertainty remain the original policy outputs. They are not replaced with the MMR score.

The recorded selection probability represents the conditional probability of selecting that product at its particular position, given the candidates remaining at that step.

It is not the joint probability of generating the complete slate.

For deterministic selection, the selected candidate has probability 1.0. When the builder resolves a tie using available policy probabilities, it normalizes those probabilities across the tied candidates.

This distinction matters when evaluating recommendation policies using logged interaction data.

## 7. Feedback Processing

### 7.1 Interaction and ranking records

The recommender distinguishes between the order in which products were displayed and the order in which the user ranked them.

`Interaction` records:

- Recommendation identifier.
- User identifier.
- Displayed product identifiers in display order.
- Policy name and version.
- Display timestamp.

`RankingFeedback` records:

- Recommendation identifier.
- User identifier.
- Product identifiers ranked from best to worst.
- Submission timestamp.

Display position must not be confused with preference rank.

For example, a product displayed at position 0 may receive the user's third-place ranking.

### 7.2 Feedback validation

`FeedbackProcessor` validates submitted feedback against the corresponding interaction.

Validation includes:

- Matching recommendation and user identifiers.
- Unique product identifiers.
- Valid product identifiers.
- Minimum ranking length.
- Partial-ranking configuration.
- Compatibility between submitted products and displayed products.

Empty rankings and invalid or unknown products must not enter the preference update process.

### 7.3 Pairwise preference comparisons

A ranking of:

\[
A \succ B \succ C
\]

produces the pairwise comparisons:

\[
A\succ B,\quad A\succ C,\quad B\succ C
\]

These comparisons become the primary input to the preference estimator.

The estimator therefore learns relative product preferences directly from the submitted ordering.

### 7.4 Scalar reward signals

The feedback processor also generates normalized ordinal reward proxies for bandit learning.

For a ranking of \(n\) products, the reward for rank \(r\), where \(r=0\) is the best rank, is:

\[
reward(r)=1-\frac{r}{n-1}
\]

For example, a three-product ranking produces:

| Preference rank | Reward |
|---|---:|
| Best | 1.0 |
| Second | 0.5 |
| Third | 0.0 |

These rewards represent relative ranking positions within the submitted ranking.

They are not calibrated probabilities of satisfaction or absolute measures of user utility.

Pairwise comparisons remain the primary preference-learning signal.

## 8. Recommendation Lifecycle

The intended end-to-end lifecycle is:

### Step 1: Candidate retrieval

Retrieve eligible products from `ProductCatalog`.

The catalog supplies product metadata and the corresponding embeddings.

### Step 2: Context construction

Construct a `PolicyContext` containing the current user preference state and candidate embeddings.

### Step 3: Policy scoring

Call `score_candidates()` on the selected policy.

The policy returns one `PolicyScore` for each candidate.

The slate builder validates that the returned product identifiers match the candidate set exactly.

### Step 4: Slate construction

Pass the policy scores and context to `SlateBuilder`.

The builder applies the configured relevance-diversity objective and returns a `RecommendationSlate`.

### Step 5: Interaction logging

Record the recommendation and the exact order in which products were displayed.

Preserve the policy name, policy version, decision metadata, and timestamps.

### Step 6: Feedback collection

Collect the user's ranking of the displayed products.

### Step 7: Feedback processing

Use `FeedbackProcessor` to validate the ranking and generate pairwise comparisons and reward proxies.

### Step 8: Preference update

Update the user's preference vector using the pairwise ranking comparisons.

### Step 9: Policy update

Pass the appropriate feedback and decision-time context to policies that support learning updates.

The policy update must use the context associated with the recommendation decision. It must not silently substitute a preference state that was updated after the feedback arrived.

## 9. Reproducibility and Experimentation

Recommendation experiments must preserve enough information to reconstruct the decisions made during an interaction.

The intended records include:

- User identifier.
- Recommendation identifier.
- Displayed product identifiers and positions.
- Policy name and version.
- Policy decision scores.
- Selection probabilities.
- User ranking feedback.
- Feedback-derived rewards.
- Interaction timestamps.
- Relevant configuration and experiment metadata.

Randomized components should support explicit seeds.

Policy state should support serialization and restoration so experiments can resume from saved states.

The evaluation framework should compare learned policies against the Random and Greedy baselines under consistent candidate sets, interaction conditions, and evaluation procedures.

Selection probabilities should be retained for future off-policy evaluation. Their interpretation must account for the conditional nature of the recorded probabilities and the complete slate-generation procedure.

## 10. Current Implementation Status

The recommender is being implemented incrementally.

| Capability | Status |
|---|---|
| Shared recommendation data structures | Implemented |
| Configuration and validation | Implemented |
| Product catalog and embedding access | Implemented |
| Pairwise preference estimation | Implemented |
| Feedback processing | Implemented |
| Base policy interface | Implemented |
| Random baseline | Implemented |
| Greedy baseline | Implemented |
| Diversity-aware slate construction | Implemented |
| Algorithm design documentation | Implemented |
| LinUCB policy | Implemented |
| State and interaction persistence | Implemented |
| Recommender integration | Implemented |
| Evaluation framework | Implemented |
| Synthetic-user simulator and persona calibration | Implemented |

## 11. Design Limitations and Future Considerations

The current design has several limitations that require evaluation.

### Candidate retrieval scalability

Exact similarity calculations are appropriate for initial development and testing. They may become expensive when operating over millions of products.

An approximate nearest-neighbor retrieval system or another scalable candidate-generation strategy may be required.

### Preference representation

A single preference vector may not capture changing interests, contextual preferences, or different preferences across clothing categories.

Future experiments can investigate richer user representations.

### Ordinal reward interpretation

Normalized ranking rewards provide convenient scalar feedback, but they do not represent absolute satisfaction.

Experiments should distinguish pairwise preference learning from scalar-reward policy learning.

### Exploration versus exploitation

Greedy selection exploits the current preference estimate. LinUCB introduces uncertainty-aware exploration.

The benefit of exploration must be established empirically. A more complex policy should not be assumed to outperform Greedy.

### Slate-level objectives

The current MMR procedure uses individual candidate relevance and pairwise embedding similarity.

It does not directly optimize long-term user satisfaction, outfit compatibility, category coverage, or other slate-level objectives.

These objectives can be investigated as separate extensions.

### Evaluation validity

Offline evaluation must account for how products were selected and displayed, what feedback was observed, and whether the logged selection probabilities support the chosen estimator.

Online evaluation should measure both recommendation quality and the effect of exploration on subsequent user feedback.

## 12. Core Design Principles

The recommender follows these principles:

1. Learn preferences from ordinal feedback rather than assuming ranking positions are equally spaced measurements of utility.
2. Keep preference estimation separate from recommendation policy selection.
3. Compare contextual bandit methods against simple baselines.
4. Balance relevance and diversity during slate construction.
5. Preserve the distinction between display order and preference rank.
6. Record decision metadata needed for reproducibility and evaluation.
7. Keep implemented behavior separate from proposed extensions.
8. Validate algorithmic improvements through controlled experiments.

## 13. Simulated Users

`src/closet_canvas/evaluation/` drives the recommender with a simulated user for development and integration testing.

A `SyntheticUser` holds one or more latent anchors in the catalog's embedding space and ranks a displayed slate by cosine utility, with temperature and adjacent-swap noise. Drift moves an anchor between rounds. Profiles are parameter presets over anchors, drift, temperature and noise:

| Profile | Anchors | Drift | Noise |
|---|---|---|---|
| Stable | 1 | 0 | low |
| Evolving | 1 | 0.1 | low |
| Narrow | 1 | 0 | very low |
| Diverse | 3 | 0 | medium |
| Noisy | 1 | 0 | high, with swaps |

`run_rounds` calls `recommend`, turns the persona's order into `RankingFeedback`, calls `process_feedback`, and records per-round within-slate NDCG, Kendall tau and the maximum cosine between the learned state and the user's latent anchors. Episodes share one user state, so a preference persists across sessions as in §4.3.

Two properties of the metrics matter. Within-slate NDCG (scoring the displayed order against the utilities of the displayed items) saturates on five-item slates; Kendall tau is the order-sensitive policy metric. Preference recovery is slow in 768 dimensions at five items per round; compare the 256-dimensional matrix before drawing conclusions about learning speed.

The simulator validates the loop, the feedback budget and the metrics. Its utility is embedding similarity, so a policy trained on it learns to imitate Greedy; evaluating visual-preference accuracy still requires real user choices (§11, Evaluation validity).

### Calibration on real data

`scripts/fit_personas.py` fits one anchor per user from positively rated items in `working_set/v1`. On `catalog_1k_v1` with at least three items rated 4 or higher it yields 291 users. In the raw embedding space, median concentration is 0.88 and half-history stability is 0.82. Centering by removing the catalog's mean normalized embedding drops concentration to 0.61 and stability to 0.14 across 66 users with four or more items, showing that raw-space coherence is inflated by a common component across items.

## Current design (pilot baseline)

- Session flow and stop rule: `docs/adr/0007-stop-rule-and-repeat-control.md`.
- Serving, arms and the evaluation log: `docs/adr/0008-logging-and-serving.md`.
- Session data lifetime, loopback binding, no login: `docs/adr/0009-session-scoped-local-data.md`.
- Seeded per-request randomness (`recommendation/domain/seeding.py`): the pool and slate draws for
  a request depend only on the seed, session, interaction count and purpose, so they replay
  after a restart.
- Regret in the simulator is measured against the best item in the whole catalog, so it is
  comparable across policies (benchmark protocol, Amendment 3).
