"""Diversity-aware recommendation slate construction."""

from __future__ import annotations

from collections.abc import Mapping
from uuid import uuid4

import numpy as np

from closet_canvas.kernel import validate_finite_number
from closet_canvas.recommendation.domain.config import SlateConfig
from closet_canvas.recommendation.domain.policies.base import (
    BasePolicy,
    PolicyContext,
    PolicyScore,
)
from closet_canvas.recommendation.domain.types import (
    PolicyDecision,
    RecommendationItem,
    RecommendationSlate,
)


class SlateBuilder:
    """Construct recommendation slates using relevance and diversity."""

    def __init__(
        self,
        config: SlateConfig | None = None,
        seed: int | None = None,
    ) -> None:
        if seed is not None and (
            isinstance(seed, bool)
            or not isinstance(seed, (int, np.integer))
            or seed < 0
        ):
            raise ValueError("seed must be a non-negative integer or None")

        self.config = config or SlateConfig()
        self.rng = np.random.default_rng(seed)

        if self.config.allow_duplicates:
            raise ValueError(
                "allow_duplicates=True is incompatible with "
                "the RecommendationSlate data structure"
            )

    def build(
        self,
        policy: BasePolicy,
        context: PolicyContext,
        rng: np.random.Generator | None = None,
        penalties: Mapping[str, float] | None = None,
        deterministic: bool = False,
    ) -> RecommendationSlate:
        """Build a slate from policy scores and candidate embeddings.

        ``rng`` drives every random choice in this slate; pass a derived generator
        for reproducible slates. ``penalties`` lowers each candidate's relevance
        before diversity selection (the soft repeat penalty). The random arm
        ignores penalties: its slate is a uniform draw from the candidate set.
        ``deterministic=True`` takes the argmax at every slot, whatever the
        configured temperature (used for the first slate of a session).
        """
        if not isinstance(policy, BasePolicy):
            raise TypeError("policy must implement BasePolicy")

        if not isinstance(context, PolicyContext):
            raise TypeError("context must be a PolicyContext")

        candidate_ids = set(context.candidate_embeddings)

        if len(candidate_ids) > self.config.candidate_pool_size:
            raise ValueError("candidate count exceeds configured candidate_pool_size")

        scores = policy.score_candidates(context)
        score_by_id = self.validate_scores(scores, candidate_ids)

        relevance = self.normalize_relevance(score_by_id, penalties=penalties)

        active_rng = self.rng if rng is None else rng
        selected_ids: list[str] = []
        decisions: list[PolicyDecision] = []

        slate_size = min(self.config.size, len(candidate_ids))

        dpp_order: list[str] | None = None
        if self.config.slate_method == "dpp" and policy.name != "random":
            dpp_order = self.dpp_order(
                relevance=relevance,
                embeddings=context.candidate_embeddings,
                size=slate_size,
            )

        while len(selected_ids) < slate_size:
            remaining_ids = candidate_ids.difference(selected_ids)

            if dpp_order is not None:
                # Deterministic greedy MAP: each slot's choice is certain.
                selected_id = dpp_order[len(selected_ids)]
                selection_probability = 1.0
            elif policy.name == "random":
                # Uniform baseline: no relevance or diversity ordering. Sequential
                # uniform sampling without replacement has propensity 1/(N-k) per slot.
                ordered = sorted(remaining_ids)
                selected_id = ordered[int(active_rng.integers(len(ordered)))]
                selection_probability = 1.0 / len(ordered)
            else:
                adjusted_scores = {
                    product_id: self.calculate_mmr_score(
                        product_id=product_id,
                        selected_ids=selected_ids,
                        relevance=relevance,
                        embeddings=context.candidate_embeddings,
                    )
                    for product_id in remaining_ids
                }

                selected_id, selection_probability = self.select_candidate(
                    adjusted_scores=adjusted_scores,
                    score_by_id=score_by_id,
                    rng=active_rng,
                    deterministic=deterministic,
                )

            selected_score = score_by_id[selected_id]

            selected_ids.append(selected_id)

            decisions.append(
                PolicyDecision(
                    product_id=selected_id,
                    position=len(selected_ids) - 1,
                    expected_reward=selected_score.expected_reward,
                    uncertainty=selected_score.uncertainty,
                    selection_probability=selection_probability,
                )
            )

        items = tuple(
            RecommendationItem(
                product_id=product_id,
                position=position,
            )
            for position, product_id in enumerate(selected_ids)
        )

        propensities = [decision.selection_probability for decision in decisions]
        slate_propensity = (
            float(np.prod(propensities))
            if all(value is not None for value in propensities)
            else None
        )

        if policy.name == "random":
            temperature = None
        elif dpp_order is not None or deterministic:
            temperature = 0.0
        else:
            temperature = self.config.temperature

        return RecommendationSlate(
            recommendation_id=uuid4().hex,
            user_id=context.user_state.user_id,
            items=items,
            policy_name=policy.name,
            policy_version=policy.version,
            decisions=tuple(decisions),
            propensity=slate_propensity,
            temperature=temperature,
        )

    @staticmethod
    def dpp_order(
        relevance: Mapping[str, float],
        embeddings: Mapping[str, np.ndarray],
        size: int,
    ) -> list[str]:
        """Return up to ``size`` product IDs by greedy MAP for a DPP.

        Kernel: L = diag(q) S diag(q), with quality q = exp(relevance) and S the
        cosine Gram matrix of the candidate embeddings (positive semidefinite).
        Uses the incremental Cholesky update of Chen, Zhang and Zhou (NeurIPS 2018).
        Ties on the gain go to the smaller product ID.
        """
        ids = sorted(embeddings)
        matrix = np.asarray(
            [embeddings[product_id] for product_id in ids], dtype=np.float64
        )
        matrix /= np.linalg.norm(matrix, axis=1, keepdims=True)
        quality = np.exp(np.asarray([relevance[product_id] for product_id in ids]))
        kernel = quality[:, None] * (matrix @ matrix.T) * quality[None, :]

        count = len(ids)
        gains = np.diag(kernel).copy()
        columns = np.zeros((min(size, count), count))
        chosen: list[int] = []
        for step in range(min(size, count)):
            available = [index for index in range(count) if index not in chosen]
            best = max(available, key=lambda index: (gains[index], -index))
            chosen.append(best)
            projection = columns[:step, best] @ columns[:step, :]
            if gains[best] <= 1e-12:
                # No remaining volume: further picks add nothing to the determinant.
                column = np.zeros(count)
            else:
                column = (kernel[best] - projection) / np.sqrt(gains[best])
            columns[step] = column
            gains = gains - column**2

        return [ids[index] for index in chosen]

    @staticmethod
    def validate_scores(
        scores: tuple[PolicyScore, ...],
        candidate_ids: set[str],
    ) -> dict[str, PolicyScore]:
        """Validate policy scores against the supplied candidate set."""
        if not isinstance(scores, tuple):
            raise TypeError("policy scores must be returned as a tuple")

        if not scores:
            raise ValueError("policy must return at least one candidate score")

        score_by_id: dict[str, PolicyScore] = {}

        for score in scores:
            if not isinstance(score, PolicyScore):
                raise TypeError("every policy score must be a PolicyScore")

            if score.product_id in score_by_id:
                raise ValueError(
                    f"policy returned duplicate score for {score.product_id}"
                )

            score_by_id[score.product_id] = score

        scored_ids = set(score_by_id)

        if scored_ids != candidate_ids:
            missing_ids = sorted(candidate_ids - scored_ids)
            unexpected_ids = sorted(scored_ids - candidate_ids)

            raise ValueError(
                "policy scores must match the candidate set exactly. "
                f"Missing: {missing_ids}. Unexpected: {unexpected_ids}."
            )

        return score_by_id

    @staticmethod
    def normalize_relevance(
        score_by_id: Mapping[str, PolicyScore],
        penalties: Mapping[str, float] | None = None,
    ) -> dict[str, float]:
        """Normalize optimistic policy scores into the range [0, 1].

        Each penalty is subtracted before normalization, so a penalised product
        can drop below its unpenalised rank.
        """
        product_ids = list(score_by_id)
        penalty_by_id = penalties or {}

        values = np.array(
            [
                score_by_id[product_id].expected_reward
                + score_by_id[product_id].uncertainty
                - float(penalty_by_id.get(product_id, 0.0))
                for product_id in product_ids
            ],
            dtype=np.float64,
        )

        minimum = float(values.min())
        maximum = float(values.max())

        if minimum == maximum:
            return dict.fromkeys(product_ids, 1.0)

        scale = max(abs(minimum), abs(maximum))

        scaled_values = values / scale
        scaled_minimum = float(scaled_values.min())
        scaled_maximum = float(scaled_values.max())

        normalized_values = (scaled_values - scaled_minimum) / (
            scaled_maximum - scaled_minimum
        )

        return {
            product_id: float(normalized_values[index])
            for index, product_id in enumerate(product_ids)
        }

    def calculate_mmr_score(
        self,
        product_id: str,
        selected_ids: list[str],
        relevance: Mapping[str, float],
        embeddings: Mapping[str, np.ndarray],
    ) -> float:
        """Calculate the relevance-diversity score for one candidate."""
        relevance_score = relevance[product_id]

        if not selected_ids:
            return relevance_score

        similarities = [
            self.cosine_similarity(
                embeddings[product_id],
                embeddings[selected_id],
            )
            for selected_id in selected_ids
        ]

        maximum_similarity = max(0.0, *similarities)

        diversity_weight = self.config.diversity_weight

        return (
            1.0 - diversity_weight
        ) * relevance_score - diversity_weight * maximum_similarity

    @staticmethod
    def cosine_similarity(
        first: np.ndarray,
        second: np.ndarray,
    ) -> float:
        """Calculate cosine similarity with protection against zero vectors."""
        first_vector = np.asarray(first, dtype=np.float64)
        second_vector = np.asarray(second, dtype=np.float64)

        first_scale = float(np.max(np.abs(first_vector)))
        second_scale = float(np.max(np.abs(second_vector)))

        if first_scale == 0.0 or second_scale == 0.0:
            return 0.0

        first_vector = first_vector / first_scale
        second_vector = second_vector / second_scale

        first_norm = float(np.linalg.norm(first_vector))
        second_norm = float(np.linalg.norm(second_vector))

        if first_norm == 0.0 or second_norm == 0.0:
            return 0.0

        similarity = float(
            np.dot(
                first_vector / first_norm,
                second_vector / second_norm,
            )
        )

        return float(np.clip(similarity, -1.0, 1.0))

    @staticmethod
    def slot_probabilities(
        adjusted_scores: Mapping[str, float],
        temperature: float,
    ) -> dict[str, float]:
        """Return softmax selection probabilities for one slate slot.

        Every candidate receives a strictly positive probability, which the
        propensity logging needs for off-policy evaluation.
        """
        if not adjusted_scores:
            raise ValueError("no candidates remain for selection")

        validated_temperature = validate_finite_number(
            temperature,
            "temperature",
            minimum=0.0,
        )

        if validated_temperature == 0.0:
            raise ValueError("temperature must be positive for softmax probabilities")

        product_ids = list(adjusted_scores)
        values = np.array(
            [adjusted_scores[product_id] for product_id in product_ids],
            dtype=np.float64,
        )

        logits = values / validated_temperature
        logits -= logits.max()
        weights = np.exp(logits)
        probabilities = weights / weights.sum()

        return {
            product_id: float(probabilities[index])
            for index, product_id in enumerate(product_ids)
        }

    def sample_candidate(
        self,
        adjusted_scores: Mapping[str, float],
        rng: np.random.Generator | None = None,
    ) -> tuple[str, float]:
        """Sample one candidate and return it with its conditional probability.

        The distribution is the softmax over adjusted scores at
        ``config.temperature``. Learned policies report ``selection_probability``
        1.0 as a deterministic marker, not as a distribution, so it is ignored
        here.
        """
        product_ids = sorted(adjusted_scores)
        softmax = self.slot_probabilities(
            adjusted_scores,
            self.config.temperature,
        )
        probabilities = np.array(
            [softmax[product_id] for product_id in product_ids],
            dtype=np.float64,
        )

        active_rng = self.rng if rng is None else rng
        selected_index = int(active_rng.choice(len(product_ids), p=probabilities))

        return (
            product_ids[selected_index],
            float(probabilities[selected_index]),
        )

    def select_candidate(
        self,
        adjusted_scores: Mapping[str, float],
        score_by_id: Mapping[str, PolicyScore],
        rng: np.random.Generator | None = None,
        deterministic: bool = False,
    ) -> tuple[str, float]:
        """Select a candidate and its conditional probability.

        Temperature 0, or ``deterministic=True``, keeps the argmax (ties broken by
        policy probabilities, then by ID). Otherwise a temperature above 0 samples.
        """
        if not adjusted_scores:
            raise ValueError("no candidates remain for selection")

        if self.config.temperature > 0.0 and not deterministic:
            return self.sample_candidate(adjusted_scores, rng=rng)

        maximum_score = max(adjusted_scores.values())

        tied_ids = sorted(
            product_id
            for product_id, score in adjusted_scores.items()
            if np.isclose(
                score,
                maximum_score,
                rtol=1e-12,
                atol=1e-12,
            )
        )

        probabilities = [
            score_by_id[product_id].selection_probability for product_id in tied_ids
        ]

        if all(probability is not None for probability in probabilities):
            weights = np.asarray(probabilities, dtype=np.float64)
            total_weight = float(weights.sum())

            if total_weight > 0.0:
                normalized_weights = weights / total_weight

                active_rng = self.rng if rng is None else rng
                selected_index = int(
                    active_rng.choice(
                        len(tied_ids),
                        p=normalized_weights,
                    )
                )

                return (
                    tied_ids[selected_index],
                    float(normalized_weights[selected_index]),
                )

        return tied_ids[0], 1.0
