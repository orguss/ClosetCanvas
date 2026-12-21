"""Paired benchmark of recommender policies over simulated personas.

Common random numbers: each unit (seed, user index) within a persona fixes the
anchors, user noise seed, recommender seed and item bias. Every policy runs the
same units, so policy differences are paired per unit.

Primary metric: cumulative regret at ``primary_round`` (sum over rounds of the
best pool utility minus the best shown utility). Lower is better.
"""

from __future__ import annotations

import hashlib
import json
import multiprocessing
import tempfile
from collections.abc import Callable, Iterable, Mapping
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from closet_canvas.catalog import ProductCatalog
from closet_canvas.evaluation.application.harness import (
    DEFAULT_EXPLORATION,
    RoundResult,
    build_recommender,
    run_rounds,
)
from closet_canvas.evaluation.domain.ground_truth import (
    GroundTruthConfig,
    build_item_bias,
    item_nuisance,
)
from closet_canvas.evaluation.domain.metrics import (
    calculate_coverage,
    calculate_intra_list_diversity,
    rounds_to_threshold,
)
from closet_canvas.evaluation.domain.personas import PROFILES, SyntheticUser
from closet_canvas.evaluation.domain.statistics import (
    holm_adjust,
    paired_bootstrap_ci,
    paired_bootstrap_pvalue,
)
from closet_canvas.recommendation import PreferenceConfig, SlateConfig

SUPPORTED_POLICIES = ("random", "greedy", "linucb", "btucb")
BASELINE_POLICY = "random"
METRIC_NAMES = (
    "regret",
    "mean_utility",
    "tau",
    "pairwise_accuracy",
    "recovery_cosine",
    # NaN where undefined: retention without an anchor, drift in round 1.
    "anchor_retention",
    "drift",
    "unchanged",
)


@dataclass(frozen=True, slots=True)
class BenchmarkConfig:
    """Grid and statistics settings for one benchmark run."""

    personas: tuple[str, ...]
    policies: tuple[str, ...]
    users_per_persona: int
    seeds: tuple[int, ...]
    rounds: int
    primary_round: int | None = None
    slate_size: int = 5
    candidate_pool: int = 100
    exploration: float = DEFAULT_EXPLORATION  # LinUCB / BT-UCB coefficient alpha
    exploration_rate: float = 0.0  # rho: share of the candidate pool drawn at random
    temperature: float = 0.0  # tau: softmax slate sampling; 0 means argmax
    diversity_weight: float = 0.15  # MMR weight on similarity to chosen items
    pool_strata: int = 1  # candidate pool from this many catalog clusters
    exposure_penalty: float = 0.0  # penalty per unit of a cluster's shown share
    slate_method: str = "mmr"  # "mmr" or "dpp" (greedy MAP; needs temperature 0)
    preference_variant: str = "gradient"
    preference_decay: float = 0.0
    preference_learning_rate: float = 0.1
    preference_steps: int = 100
    preference_regularization: float = 0.01
    preference_prior_strength: float = 0.0  # R1: pull toward the onboarding prior
    preference_max_step: float = 0.0  # R2: per-ranking step cap after onboarding
    preference_no_change_weight: float = 1.0  # R3: weight of unchanged rankings
    embedding_dimension: int = 768  # 768 or the 256-d Matryoshka truncation
    utility_threshold: float = 0.5
    ground_truth: GroundTruthConfig = GroundTruthConfig()
    nuisance_seed: int = 0
    # Run onboarding before the first slate (S2). A separate series from onboard=false.
    onboard: bool = False
    bootstrap_resamples: int = 10_000
    bootstrap_seed: int = 0
    confidence_level: float = 0.95

    def __post_init__(self) -> None:
        if not self.personas or any(name not in PROFILES for name in self.personas):
            raise ValueError(
                f"personas must be a non-empty subset of {sorted(PROFILES)}."
            )
        if not self.policies or any(
            name not in SUPPORTED_POLICIES for name in self.policies
        ):
            raise ValueError(
                f"policies must be a non-empty subset of {SUPPORTED_POLICIES}."
            )
        if len(self.policies) > 1 and BASELINE_POLICY not in self.policies:
            raise ValueError("policies must include the 'random' baseline.")
        if self.users_per_persona < 1 or self.rounds < 1:
            raise ValueError("users_per_persona and rounds must be positive.")
        if not self.seeds or len(set(self.seeds)) != len(self.seeds):
            raise ValueError("seeds must be a non-empty collection of unique integers.")
        if not 0.0 <= self.exploration_rate <= 1.0:
            raise ValueError("exploration_rate must be between 0 and 1.")
        if self.temperature < 0.0:
            raise ValueError("temperature must be non-negative.")
        # Checked together here, so a bad combination fails before any unit runs.
        SlateConfig(
            size=self.slate_size,
            candidate_pool_size=self.candidate_pool,
            temperature=self.temperature,
            exploration_rate=self.exploration_rate,
            diversity_weight=self.diversity_weight,
            pool_strata=self.pool_strata,
            exposure_penalty=self.exposure_penalty,
            slate_method=self.slate_method,
        )
        if self.embedding_dimension not in (256, 768):
            raise ValueError("embedding_dimension must be 256 or 768.")
        if self.primary_round is None:
            object.__setattr__(self, "primary_round", self.rounds)
        if not 1 <= self.primary_round <= self.rounds:
            raise ValueError("primary_round must be between 1 and rounds.")

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> BenchmarkConfig:
        """Build a config from a parsed YAML/JSON mapping."""
        values = dict(data)
        values["personas"] = tuple(values["personas"])
        values["policies"] = tuple(values["policies"])
        values["seeds"] = tuple(int(seed) for seed in values["seeds"])
        values["ground_truth"] = GroundTruthConfig(**values.get("ground_truth", {}))
        return cls(**values)

    def digest(self) -> str:
        """Return a stable SHA-256 of the config for the run manifest."""
        payload = json.dumps(asdict(self), sort_keys=True, default=list)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


@dataclass(frozen=True, slots=True)
class UnitSetup:
    anchors: NDArray[np.float64]
    user_seed: int
    recommender_seed: int
    item_bias: NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class BenchmarkResult:
    config: BenchmarkConfig
    # (policy, persona) -> metric -> array of shape (units, rounds)
    rounds_metrics: dict[tuple[str, str], dict[str, NDArray[np.float64]]]
    # (policy, persona) -> per-unit values
    coverage: dict[tuple[str, str], NDArray[np.float64]]
    diversity: dict[tuple[str, str], NDArray[np.float64]]
    rounds_to_threshold: dict[tuple[str, str], NDArray[np.float64]]


def comparisons_for(policies: tuple[str, ...]) -> tuple[tuple[str, str], ...]:
    """Return (policy, baseline) pairs; each policy is compared with Random.

    Greedy and LinUCB are also compared with each other when both are present.
    """
    if BASELINE_POLICY not in policies:
        return ()

    pairs = [
        (policy, BASELINE_POLICY) for policy in policies if policy != BASELINE_POLICY
    ]
    if "linucb" in policies and "greedy" in policies:
        pairs.append(("linucb", "greedy"))
    if "btucb" in policies and "greedy" in policies:
        pairs.append(("btucb", "greedy"))
    if "btucb" in policies and "linucb" in policies:
        pairs.append(("btucb", "linucb"))
    return tuple(pairs)


def unit_setup(
    catalog: ProductCatalog,
    persona: str,
    *,
    seed: int,
    persona_index: int,
    user_index: int,
    config: BenchmarkConfig,
    nuisance: NDArray[np.float64],
) -> UnitSetup:
    """Derive every random input of one unit. Independent of the policy."""
    rng = np.random.default_rng([seed, persona_index, user_index])
    profile = PROFILES[persona]
    anchor_indices = rng.choice(
        len(catalog.product_ids),
        size=profile.anchors,
        replace=False,
    )
    anchors = catalog.get_embeddings(
        [catalog.product_ids[int(index)] for index in anchor_indices]
    ).astype(np.float64)
    user_seed = int(rng.integers(0, 2**31))
    recommender_seed = int(rng.integers(0, 2**31))
    attribute_seed = int(rng.integers(0, 2**31))
    item_bias = build_item_bias(
        catalog,
        attribute_rng=np.random.default_rng(attribute_seed),
        nuisance=nuisance,
        config=config.ground_truth,
    )
    return UnitSetup(
        anchors=anchors,
        user_seed=user_seed,
        recommender_seed=recommender_seed,
        item_bias=item_bias,
    )


def run_unit(
    catalog: ProductCatalog,
    persona: str,
    policy: str,
    setup: UnitSetup,
    config: BenchmarkConfig,
    *,
    user_id: str,
    on_round: Callable[[RoundResult], None] | None = None,
) -> tuple[RoundResult, ...]:
    """Run one policy on one unit in a temporary storage directory."""
    with tempfile.TemporaryDirectory() as directory:
        user = SyntheticUser(
            user_id=user_id,
            anchors=setup.anchors,
            profile=PROFILES[persona],
            seed=setup.user_seed,
            item_bias=setup.item_bias,
        )
        recommender = build_recommender(
            catalog,
            Path(directory),
            policy=policy,
            slate_size=config.slate_size,
            candidate_pool=config.candidate_pool,
            seed=setup.recommender_seed,
            exploration=config.exploration,
            exploration_rate=config.exploration_rate,
            temperature=config.temperature,
            diversity_weight=config.diversity_weight,
            pool_strata=config.pool_strata,
            exposure_penalty=config.exposure_penalty,
            slate_method=config.slate_method,
            preference_config=PreferenceConfig(
                variant=config.preference_variant,
                decay=config.preference_decay,
                learning_rate=config.preference_learning_rate,
                optimization_steps=config.preference_steps,
                regularization=config.preference_regularization,
                prior_strength=config.preference_prior_strength,
                max_step=config.preference_max_step,
                no_change_weight=config.preference_no_change_weight,
            ),
        )
        return run_rounds(
            recommender,
            user,
            rounds=config.rounds,
            on_round=on_round,
            onboard=config.onboard,
        )


_WORKER_STATE: dict[str, Any] = {}


def _init_worker(
    catalog: ProductCatalog,
    config: BenchmarkConfig,
    setups: dict[str, list[UnitSetup]],
) -> None:
    _WORKER_STATE.update(catalog=catalog, config=config, setups=setups)


def _run_task(task: tuple[str, str, int]) -> tuple[RoundResult, ...]:
    persona, policy, unit_index = task
    return run_unit(
        _WORKER_STATE["catalog"],
        persona,
        policy,
        _WORKER_STATE["setups"][persona][unit_index],
        _WORKER_STATE["config"],
        user_id=f"{persona}-{unit_index:04d}",
    )


def run_benchmark(
    catalog: ProductCatalog,
    config: BenchmarkConfig,
    *,
    workers: int = 1,
    progress: Callable[[int, int], None] | None = None,
) -> BenchmarkResult:
    """Run the persona x policy x unit grid.

    ``progress(done, total)`` is called as each task finishes, if given.


    Each task is independent and keyed by (persona, policy, unit), so the result
    is identical for any ``workers`` value.
    """
    if workers < 1:
        raise ValueError("workers must be at least 1.")

    nuisance = item_nuisance(
        len(catalog.product_ids),
        nuisance_scale=config.ground_truth.nuisance_scale,
        seed=config.nuisance_seed,
    )
    unit_keys = [
        (seed, user_index)
        for seed in config.seeds
        for user_index in range(config.users_per_persona)
    ]
    setups = {
        persona: [
            unit_setup(
                catalog,
                persona,
                seed=seed,
                persona_index=persona_index,
                user_index=user_index,
                config=config,
                nuisance=nuisance,
            )
            for seed, user_index in unit_keys
        ]
        for persona_index, persona in enumerate(config.personas)
    }
    tasks = [
        (persona, policy, unit_index)
        for persona in config.personas
        for policy in config.policies
        for unit_index in range(len(unit_keys))
    ]

    outcomes: list[tuple[RoundResult, ...]] = []

    def collect(outcome_iter: Iterable[tuple[RoundResult, ...]]) -> None:
        for outcome in outcome_iter:
            outcomes.append(outcome)
            if progress is not None:
                progress(len(outcomes), len(tasks))

    if workers == 1:
        _init_worker(catalog, config, setups)
        collect(_run_task(task) for task in tasks)
    else:
        # "spawn": fork from a multithreaded BLAS process can deadlock.
        with ProcessPoolExecutor(
            max_workers=workers,
            mp_context=multiprocessing.get_context("spawn"),
            initializer=_init_worker,
            initargs=(catalog, config, setups),
        ) as executor:
            collect(executor.map(_run_task, tasks, chunksize=8))

    return _aggregate(catalog, config, dict(zip(tasks, outcomes, strict=True)))


def _aggregate(
    catalog: ProductCatalog,
    config: BenchmarkConfig,
    outcomes: dict[tuple[str, str, int], tuple[RoundResult, ...]],
) -> BenchmarkResult:
    units = len(config.seeds) * config.users_per_persona
    rounds_metrics: dict[tuple[str, str], dict[str, NDArray[np.float64]]] = {}
    coverage: dict[tuple[str, str], NDArray[np.float64]] = {}
    diversity: dict[tuple[str, str], NDArray[np.float64]] = {}
    thresholds: dict[tuple[str, str], NDArray[np.float64]] = {}

    for persona in config.personas:
        for policy in config.policies:
            key = (policy, persona)
            metrics = {name: np.empty((units, config.rounds)) for name in METRIC_NAMES}
            unit_coverage = np.empty(units)
            unit_diversity = np.empty(units)
            unit_thresholds = np.empty(units)

            for unit_index in range(units):
                results = outcomes[(persona, policy, unit_index)]
                for round_index, result in enumerate(results):
                    metrics["regret"][unit_index, round_index] = result.regret
                    metrics["mean_utility"][unit_index, round_index] = (
                        result.mean_utility
                    )
                    metrics["tau"][unit_index, round_index] = result.tau
                    metrics["pairwise_accuracy"][unit_index, round_index] = (
                        result.pairwise_accuracy
                    )
                    metrics["recovery_cosine"][unit_index, round_index] = (
                        result.recovery_cosine
                    )
                    metrics["anchor_retention"][unit_index, round_index] = (
                        np.nan
                        if result.anchor_retention is None
                        else result.anchor_retention
                    )
                    metrics["drift"][unit_index, round_index] = (
                        np.nan if result.drift is None else result.drift
                    )
                    metrics["unchanged"][unit_index, round_index] = float(
                        result.unchanged
                    )

                shown = [result.shown_product_ids for result in results]
                unit_coverage[unit_index] = calculate_coverage(
                    shown, catalog_size=len(catalog.product_ids)
                )
                unit_diversity[unit_index] = float(
                    np.mean(
                        [
                            calculate_intra_list_diversity(
                                ids,
                                {pid: catalog.get_embedding(pid) for pid in ids},
                            )
                            for ids in shown
                        ]
                    )
                )
                reached = rounds_to_threshold(
                    metrics["mean_utility"][unit_index].tolist(),
                    config.utility_threshold,
                )
                unit_thresholds[unit_index] = np.nan if reached is None else reached

            rounds_metrics[key] = metrics
            coverage[key] = unit_coverage
            diversity[key] = unit_diversity
            thresholds[key] = unit_thresholds

    return BenchmarkResult(
        config=config,
        rounds_metrics=rounds_metrics,
        coverage=coverage,
        diversity=diversity,
        rounds_to_threshold=thresholds,
    )


def summarize(result: BenchmarkResult) -> dict[str, Any]:
    """Compare policies on cumulative regret with paired bootstrap and Holm."""
    config = result.config
    rng = np.random.default_rng(config.bootstrap_seed)
    primary = config.primary_round
    rows: list[dict[str, Any]] = []
    raw_p: list[float] = []

    for persona in config.personas:
        for policy, baseline in comparisons_for(config.policies):
            cumulative_policy = result.rounds_metrics[(policy, persona)]["regret"][
                :, :primary
            ].sum(axis=1)
            cumulative_baseline = result.rounds_metrics[(baseline, persona)]["regret"][
                :, :primary
            ].sum(axis=1)
            differences = cumulative_policy - cumulative_baseline
            mean, low, high = paired_bootstrap_ci(
                differences,
                rng=rng,
                n_resamples=config.bootstrap_resamples,
                level=config.confidence_level,
            )
            p_value = paired_bootstrap_pvalue(
                differences,
                rng=rng,
                n_resamples=config.bootstrap_resamples,
            )
            raw_p.append(p_value)
            rows.append(
                {
                    "persona": persona,
                    "comparison": f"{policy} - {baseline}",
                    "mean_difference": mean,
                    "ci_low": low,
                    "ci_high": high,
                    "p_raw": p_value,
                }
            )

    if raw_p:
        for row, adjusted in zip(rows, holm_adjust(raw_p), strict=True):
            row["p_holm"] = float(adjusted)

    policy_table = []
    for persona in config.personas:
        for policy in config.policies:
            key = (policy, persona)
            cumulative = result.rounds_metrics[key]["regret"][:, :primary].sum(axis=1)
            reached = result.rounds_to_threshold[key]
            retention = result.rounds_metrics[key]["anchor_retention"][:, primary - 1]
            drift = result.rounds_metrics[key]["drift"][:, :primary]
            unchanged = result.rounds_metrics[key]["unchanged"][:, :primary]
            policy_table.append(
                {
                    "persona": persona,
                    "policy": policy,
                    "cumulative_regret_mean": float(cumulative.mean()),
                    "coverage_mean": float(result.coverage[key].mean()),
                    "diversity_mean": float(result.diversity[key].mean()),
                    "reached_fraction": float(np.mean(~np.isnan(reached))),
                    "median_rounds_to_threshold": (
                        float(np.nanmedian(reached))
                        if np.any(~np.isnan(reached))
                        else None
                    ),
                    # Retention is None without an anchor (onboarding off).
                    "anchor_retention_primary_mean": (
                        float(np.nanmean(retention))
                        if np.any(~np.isnan(retention))
                        else None
                    ),
                    "drift_mean": (
                        float(np.nanmean(drift)) if np.any(~np.isnan(drift)) else None
                    ),
                    "reinforcement_share": float(unchanged.mean()),
                }
            )

    return {
        "primary_metric": "cumulative_regret",
        "primary_round": primary,
        "comparisons": rows,
        "policies": policy_table,
    }


def manifest(
    config: BenchmarkConfig,
    *,
    git_sha: str,
    catalog_manifest: Path | None,
) -> dict[str, Any]:
    """Return the reproducibility record stored with every run."""
    catalog_digest = None
    if catalog_manifest is not None and catalog_manifest.exists():
        catalog_digest = hashlib.sha256(catalog_manifest.read_bytes()).hexdigest()

    return {
        "git_sha": git_sha,
        "config_sha256": config.digest(),
        "catalog_manifest_sha256": catalog_digest,
        "seeds": list(config.seeds),
        "nuisance_seed": config.nuisance_seed,
        "bootstrap_seed": config.bootstrap_seed,
    }
