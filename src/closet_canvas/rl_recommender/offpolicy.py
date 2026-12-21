"""Off-policy estimators of a target policy's value from logged slates.

Each logged slate contributes a reward, the logging propensity (probability the
logging policy produced that exact slate) and the target propensity (probability
the target policy produces it). Full-slate estimators weight by their ratio.

Assumptions: positivity (logging propensity > 0 wherever the target has mass),
known propensities, and rewards bounded in [0, 1]. Violations show up as a low
effective sample size.

References: Swaminathan et al. 2017, arXiv:1605.04812 (slate IPS and SNIPS).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray


@dataclass(frozen=True, slots=True)
class OffPolicyLog:
    """Logged slates with rewards and propensities, as parallel arrays."""

    rewards: NDArray[np.float64]
    logging_propensities: NDArray[np.float64]
    target_propensities: NDArray[np.float64]

    def __post_init__(self) -> None:
        rewards = _vector(self.rewards, "rewards")
        logging = _vector(self.logging_propensities, "logging_propensities")
        target = _vector(self.target_propensities, "target_propensities")

        if not (rewards.shape == logging.shape == target.shape):
            raise ValueError("rewards and propensities must have the same length.")

        if rewards.size == 0:
            raise ValueError("at least one logged slate is required.")

        if ((logging <= 0.0) | (logging > 1.0)).any():
            raise ValueError("logging propensities must be in (0, 1].")

        if ((target < 0.0) | (target > 1.0)).any():
            raise ValueError("target propensities must be in [0, 1].")

        if ((rewards < 0.0) | (rewards > 1.0)).any():
            raise ValueError("rewards must be in [0, 1].")

        object.__setattr__(self, "rewards", rewards)
        object.__setattr__(self, "logging_propensities", logging)
        object.__setattr__(self, "target_propensities", target)

    @property
    def weights(self) -> NDArray[np.float64]:
        return self.target_propensities / self.logging_propensities


def _vector(values: ArrayLike, name: str) -> NDArray[np.float64]:
    array = np.asarray(values, dtype=np.float64)

    if array.ndim != 1:
        raise ValueError(f"{name} must be a 1-D array.")

    if not np.isfinite(array).all():
        raise ValueError(f"{name} must be finite.")

    return array


def inverse_propensity_value(log: OffPolicyLog) -> float:
    """Return the unbiased IPS estimate: mean of weight times reward."""
    return float(np.mean(log.weights * log.rewards))


def self_normalized_value(log: OffPolicyLog) -> float:
    """Return SNIPS: weighted reward mean with weights normalized to sum to one.

    Biased in finite samples, with lower variance than IPS.
    """
    total_weight = float(log.weights.sum())

    if total_weight == 0.0:
        raise ValueError("target policy has no mass on the logged slates.")

    return float(np.sum(log.weights * log.rewards) / total_weight)


def doubly_robust_value(
    log: OffPolicyLog,
    *,
    model_logged: ArrayLike,
    model_target_expectation: ArrayLike,
) -> float:
    """Return the doubly robust estimate given a reward model.

    ``model_logged[i]`` is the model's prediction for logged slate i.
    ``model_target_expectation[i]`` is the model's expected reward for context i
    under the target policy (computed from the same context).
    The estimate is unbiased if either the model or the propensities are right.
    """
    predicted = _vector(model_logged, "model_logged")
    target_expectation = _vector(model_target_expectation, "model_target_expectation")

    if (
        predicted.shape != log.rewards.shape
        or target_expectation.shape != log.rewards.shape
    ):
        raise ValueError("model predictions must match the number of logged slates.")

    residual = log.rewards - predicted
    return float(np.mean(target_expectation + log.weights * residual))


def effective_sample_size(log: OffPolicyLog) -> float:
    """Return (sum w)^2 / sum w^2. Small values mean the weights are unstable."""
    weights = log.weights
    denominator = float(np.sum(weights**2))

    if denominator == 0.0:
        return 0.0

    return float(weights.sum() ** 2 / denominator)


def sequential_softmax_log_probability(
    scores: Sequence[float] | NDArray,
    slate_indices: Sequence[int] | NDArray,
    temperature: float,
) -> float:
    """Return log P(slate) under sequential softmax sampling without replacement.

    Plackett-Luce: each slot draws from the softmax over the remaining candidates,
    so the slate probability is the product of the slot conditionals. This matches
    ``SlateBuilder.sample_candidate`` only while the slot scores stay fixed, which needs
    ``diversity_weight`` 0: MMR rescores the remaining candidates after each pick.
    """
    if temperature <= 0.0 or not np.isfinite(temperature):
        raise ValueError("temperature must be finite and positive.")

    values = np.asarray(scores, dtype=np.float64) / temperature
    remaining = list(range(values.size))
    log_probability = 0.0

    for index in slate_indices:
        if index not in remaining:
            raise ValueError("slate indices must be distinct and within the pool.")

        pool_logits = values[remaining]
        shifted = pool_logits - pool_logits.max()
        log_normalizer = np.log(np.exp(shifted).sum())
        position = remaining.index(index)
        log_probability += float(shifted[position] - log_normalizer)
        remaining.pop(position)

    return log_probability
