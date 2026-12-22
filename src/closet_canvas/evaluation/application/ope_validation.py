"""Check off-policy estimators against simulator ground truth.

Setting (a one-step contextual slate bandit, so the truth is computable):

- Context: a user preference direction and a candidate pool of catalog items.
- Rewards: the user's true utility of a slate, mapped to [0, 1].
- Logging policy: softmax slate sampling at temperature ``logging_temperature``,
  recording the exact slate propensity.
- Target policy: softmax at ``target_temperature``. Its value is estimated by
  Monte Carlo on the same contexts (Gumbel top-k equals sequential softmax).

Each replication draws fresh contexts, logs one slate per context, and computes
IPS, SNIPS and doubly-robust (DR) estimates. Estimates are compared with the
replication's own Monte Carlo truth.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from closet_canvas.evaluation.domain.offpolicy import (
    OffPolicyLog,
    doubly_robust_value,
    effective_sample_size,
    inverse_propensity_value,
    self_normalized_value,
    sequential_softmax_log_probability,
)


@dataclass(frozen=True, slots=True)
class EstimatorCheck:
    name: str
    mean_estimate: float
    bias: float
    rmse: float
    mean_effective_sample_size: float


@dataclass(frozen=True, slots=True)
class ValidationReport:
    truth_mean: float
    replications: int
    contexts_per_replication: int
    checks: tuple[EstimatorCheck, ...]


def _gumbel_topk(
    scores: NDArray[np.float64],
    temperature: float,
    slate_size: int,
    rng: np.random.Generator,
    samples: int,
) -> NDArray[np.int64]:
    """Return ``samples`` slates (rows) drawn by sequential softmax sampling."""
    noise = rng.gumbel(size=(samples, scores.size))
    keys = scores[None, :] / temperature + noise
    return np.argsort(-keys, axis=1)[:, :slate_size]


def _slate_rewards(
    utilities: NDArray[np.float64],
    slates: NDArray[np.int64],
) -> NDArray[np.float64]:
    """Map each slate's mean true utility from [-1, 1] to [0, 1]."""
    return (utilities[slates].mean(axis=-1) + 1.0) / 2.0


def run_validation(
    embeddings: NDArray[np.float64],
    *,
    contexts_per_replication: int = 200,
    replications: int = 50,
    pool_size: int = 100,
    slate_size: int = 5,
    logging_temperature: float = 0.5,
    target_temperature: float = 0.1,
    truth_samples: int = 500,
    seed: int = 0,
) -> ValidationReport:
    """Estimate the target value from logs and compare with simulator truth."""
    matrix = np.asarray(embeddings, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[0] < pool_size:
        raise ValueError("embeddings must be 2-D with at least pool_size rows.")
    if slate_size < 1 or slate_size > pool_size:
        raise ValueError("slate_size must be between 1 and pool_size.")
    if replications < 2 or contexts_per_replication < 2:
        raise ValueError("replications and contexts must be at least 2.")

    rng = np.random.default_rng(seed)
    dimension = matrix.shape[1]
    names = ("ips", "snips", "dr")
    estimates: dict[str, list[float]] = {name: [] for name in names}
    ess_values: list[float] = []
    truths: list[float] = []

    for _ in range(replications):
        contexts = []
        for _context in range(contexts_per_replication):
            preference = rng.normal(size=dimension)
            preference /= np.linalg.norm(preference)
            pool = rng.choice(matrix.shape[0], size=pool_size, replace=False)
            items = matrix[pool]
            # The logger scores with a noisy estimate of the true preference.
            scores = items @ (preference + rng.normal(scale=0.2, size=dimension))
            # Each context is logged exactly once; both uses below share the slate.
            logged = _gumbel_topk(scores, logging_temperature, slate_size, rng, 1)[0]
            contexts.append((items, items @ preference, scores, logged))

        logged_rewards = np.array(
            [
                _slate_rewards(utilities, logged[None, :])[0]
                for _, utilities, _, logged in contexts
            ]
        )
        logging_p = np.array(
            [
                np.exp(
                    sequential_softmax_log_probability(
                        scores, logged, logging_temperature
                    )
                )
                for _, _, scores, logged in contexts
            ]
        )
        target_p = np.array(
            [
                np.exp(
                    sequential_softmax_log_probability(
                        scores, logged, target_temperature
                    )
                )
                for _, _, scores, logged in contexts
            ]
        )

        # Reward model: linear in the slate's mean embedding, ridge-fit on the log.
        features = np.array(
            [
                np.append(items[logged].mean(axis=0), 1.0)
                for items, _, _, logged in contexts
            ]
        )
        ridge = 1e-3 * np.eye(features.shape[1])
        coefficients = np.linalg.solve(
            features.T @ features + ridge, features.T @ logged_rewards
        )
        model_logged = features @ coefficients

        target_truth = np.empty(contexts_per_replication)
        model_target = np.empty(contexts_per_replication)
        for index, (items, utilities, scores, _) in enumerate(contexts):
            target_slates = _gumbel_topk(
                scores, target_temperature, slate_size, rng, truth_samples
            )
            target_truth[index] = _slate_rewards(utilities, target_slates).mean()
            target_features = np.column_stack(
                [items[target_slates].mean(axis=1), np.ones(truth_samples)]
            )
            model_target[index] = (target_features @ coefficients).mean()

        log = OffPolicyLog(
            rewards=logged_rewards,
            logging_propensities=logging_p,
            target_propensities=target_p,
        )
        truths.append(float(target_truth.mean()))
        estimates["ips"].append(inverse_propensity_value(log))
        estimates["snips"].append(self_normalized_value(log))
        estimates["dr"].append(
            doubly_robust_value(
                log,
                model_logged=model_logged,
                model_target_expectation=model_target,
            )
        )
        ess_values.append(effective_sample_size(log))

    truth = np.asarray(truths)
    checks = []
    for name in names:
        values = np.asarray(estimates[name])
        errors = values - truth
        checks.append(
            EstimatorCheck(
                name=name,
                mean_estimate=float(values.mean()),
                bias=float(errors.mean()),
                rmse=float(np.sqrt(np.mean(errors**2))),
                mean_effective_sample_size=float(np.mean(ess_values)),
            )
        )

    return ValidationReport(
        truth_mean=float(truth.mean()),
        replications=replications,
        contexts_per_replication=contexts_per_replication,
        checks=tuple(checks),
    )
