"""Compare persona profiles against a frozen catalog."""

from __future__ import annotations

import contextlib
import tempfile
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from closet_canvas.rl_recommender.catalog import ProductCatalog
from closet_canvas.rl_recommender.config import (
    CatalogConfig,
    PolicyConfig,
    SlateConfig,
    validate_path,
    validate_positive_integer,
)
from closet_canvas.rl_recommender.types import validate_id, validate_nonnegative_integer
from closet_canvas.sim.ground_truth import (
    GroundTruthConfig,
    build_item_bias,
    item_nuisance,
)
from closet_canvas.sim.harness import (
    DEFAULT_CANDIDATE_POOL,
    DEFAULT_EXPLORATION,
    DEFAULT_POLICY,
    DEFAULT_SEED,
    DEFAULT_SLATE_SIZE,
    MIN_SLATE_SIZE,
    build_recommender_from_configs,
    execute_rounds,
    validate_recommender_configs,
)
from closet_canvas.sim.personas import PROFILES, PersonaProfile, SyntheticUser

DEFAULT_USERS = 10
DEFAULT_ROUNDS = 20
DEFAULT_EMBEDDINGS_FILE = "product_embeddings.npy"


@dataclass(frozen=True, slots=True)
class ProfileResult:
    profile: str
    users: int
    rounds: int
    mean_ndcg: float
    mean_tau: float
    mean_recovery: float
    final_recovery: float
    interaction_count: int


def load_catalog(
    directory: str | Path,
    *,
    embeddings_file: str = DEFAULT_EMBEDDINGS_FILE,
) -> ProductCatalog:
    path = validate_path(directory, "directory")
    validate_id(embeddings_file, "embeddings_file")
    if Path(embeddings_file).name != embeddings_file or embeddings_file in {".", ".."}:
        raise ValueError("embeddings_file must be a plain filename within directory.")
    config = CatalogConfig(
        metadata_path=path / "product_catalog.parquet",
        embeddings_path=path / embeddings_file,
        product_ids_path=path / "product_ids.json",
    )
    return ProductCatalog.from_config(config)


def run_profile(
    catalog: ProductCatalog,
    profile: PersonaProfile,
    *,
    users: int,
    rounds: int,
    policy: str = DEFAULT_POLICY,
    slate_size: int = DEFAULT_SLATE_SIZE,
    candidate_pool: int = DEFAULT_CANDIDATE_POOL,
    exploration: float = DEFAULT_EXPLORATION,
    seed: int = DEFAULT_SEED,
    storage_root: str | Path | None = None,
    department: str | None = None,
) -> ProfileResult:
    (
        validated_users,
        validated_rounds,
        validated_seed,
        policy_config,
        slate_config,
        explicit_root,
        eligible_ids,
    ) = _validate_run_inputs(
        catalog,
        users=users,
        rounds=rounds,
        policy=policy,
        slate_size=slate_size,
        candidate_pool=candidate_pool,
        exploration=exploration,
        seed=seed,
        storage_root=storage_root,
        department=department,
    )
    _validate_profiles(
        (profile,),
        eligible_count=len(eligible_ids),
        department=department,
        require_unique_names=False,
    )

    return _run_profile(
        catalog,
        profile,
        users=validated_users,
        rounds=validated_rounds,
        policy_config=policy_config,
        slate_config=slate_config,
        seed=validated_seed,
        explicit_root=explicit_root,
        eligible_ids=eligible_ids,
        department=department,
    )


def run_experiment(
    catalog: ProductCatalog,
    *,
    users: int = DEFAULT_USERS,
    rounds: int = DEFAULT_ROUNDS,
    policy: str = DEFAULT_POLICY,
    slate_size: int = DEFAULT_SLATE_SIZE,
    candidate_pool: int = DEFAULT_CANDIDATE_POOL,
    exploration: float = DEFAULT_EXPLORATION,
    seed: int = DEFAULT_SEED,
    profiles: Mapping[str, PersonaProfile] | None = None,
    storage_root: str | Path | None = None,
    department: str | None = None,
) -> tuple[ProfileResult, ...]:
    selected = profiles if profiles is not None else PROFILES
    if not isinstance(selected, Mapping):
        raise TypeError("profiles must be a mapping from name to PersonaProfile.")

    (
        validated_users,
        validated_rounds,
        validated_seed,
        policy_config,
        slate_config,
        explicit_root,
        eligible_ids,
    ) = _validate_run_inputs(
        catalog,
        users=users,
        rounds=rounds,
        policy=policy,
        slate_size=slate_size,
        candidate_pool=candidate_pool,
        exploration=exploration,
        seed=seed,
        storage_root=storage_root,
        department=department,
    )
    _validate_profiles(
        selected.values(),
        eligible_count=len(eligible_ids),
        department=department,
        require_unique_names=explicit_root is not None,
    )

    return tuple(
        _run_profile(
            catalog,
            profile,
            users=validated_users,
            rounds=validated_rounds,
            policy_config=policy_config,
            slate_config=slate_config,
            seed=validated_seed,
            explicit_root=explicit_root,
            eligible_ids=eligible_ids,
            department=department,
        )
        for profile in selected.values()
    )


def _validate_run_inputs(
    catalog: ProductCatalog,
    *,
    users: int,
    rounds: int,
    policy: str,
    slate_size: int,
    candidate_pool: int,
    exploration: float,
    seed: int,
    storage_root: str | Path | None,
    department: str | None,
) -> tuple[int, int, int, PolicyConfig, SlateConfig, Path | None, tuple[str, ...]]:
    validated_users = validate_positive_integer(users, "users")
    validated_rounds = validate_positive_integer(rounds, "rounds")
    validated_seed = validate_nonnegative_integer(seed, "seed")
    policy_config, slate_config = validate_recommender_configs(
        policy=policy,
        slate_size=slate_size,
        candidate_pool=candidate_pool,
        exploration=exploration,
    )
    explicit_root = (
        validate_path(storage_root, "storage_root")
        if storage_root is not None
        else None
    )
    eligible_ids = catalog.get_candidates(department=department)
    return (
        validated_users,
        validated_rounds,
        validated_seed,
        policy_config,
        slate_config,
        explicit_root,
        eligible_ids,
    )


def _validate_profiles(
    selected: Iterable[PersonaProfile],
    *,
    eligible_count: int,
    department: str | None,
    require_unique_names: bool,
) -> None:
    seen_names: set[str] = set()
    scope = f"department {department!r}" if department is not None else "catalog"
    for profile in selected:
        if Path(profile.name).name != profile.name or profile.name in {".", ".."}:
            raise ValueError("profile.name must be a plain path segment.")
        if require_unique_names and profile.name in seen_names:
            raise ValueError(
                "profile names must be unique when storage_root is specified."
            )
        seen_names.add(profile.name)
        minimum_items = max(profile.anchors, MIN_SLATE_SIZE)
        if eligible_count < minimum_items:
            raise ValueError(
                f"{scope} has {eligible_count} eligible items; "
                f"profile {profile.name!r} requires at least {minimum_items}."
            )


def _run_profile(
    catalog: ProductCatalog,
    profile: PersonaProfile,
    *,
    users: int,
    rounds: int,
    policy_config: PolicyConfig,
    slate_config: SlateConfig,
    seed: int,
    explicit_root: Path | None,
    eligible_ids: tuple[str, ...],
    department: str | None,
) -> ProfileResult:
    with contextlib.ExitStack() as stack:
        root = (
            explicit_root
            if explicit_root is not None
            else Path(stack.enter_context(tempfile.TemporaryDirectory()))
        )
        rng = np.random.default_rng(seed)
        ground_truth = GroundTruthConfig()
        # Item nuisance is a catalog property: every simulated user shares it.
        nuisance = item_nuisance(
            len(catalog.product_ids),
            nuisance_scale=ground_truth.nuisance_scale,
            seed=int(rng.integers(0, 2**31)),
        )
        ndcg: list[float] = []
        tau: list[float] = []
        recovery: list[float] = []
        final_recovery: list[float] = []

        for index in range(users):
            anchor_indices = rng.choice(
                len(eligible_ids),
                size=profile.anchors,
                replace=False,
            )
            user_seed = int(rng.integers(0, 2**31))
            recommender_seed = int(rng.integers(0, 2**31))
            attribute_seed = int(rng.integers(0, 2**31))
            anchors = catalog.get_embeddings(
                [eligible_ids[int(anchor)] for anchor in anchor_indices]
            )
            user = SyntheticUser(
                user_id=f"sim-{profile.name}-{index:03d}",
                anchors=anchors,
                profile=profile,
                seed=user_seed,
                department=department,
                item_bias=build_item_bias(
                    catalog,
                    attribute_rng=np.random.default_rng(attribute_seed),
                    nuisance=nuisance,
                    config=ground_truth,
                ),
            )
            recommender = build_recommender_from_configs(
                catalog,
                root / profile.name / f"user-{index:03d}",
                policy_config=policy_config,
                slate_config=slate_config,
                seed=recommender_seed,
            )
            results = execute_rounds(
                recommender,
                user,
                rounds=rounds,
            )
            ndcg.extend(result.ndcg for result in results)
            tau.extend(result.tau for result in results)
            recovery.extend(result.recovery_cosine for result in results)
            # Round metrics are decision-time; the final model is the stored state after the last update.
            final_state = recommender.get_user_state(
                user.user_id, embedding_dimension=catalog.embeddings.shape[1]
            )
            final_recovery.append(user.recovery_cosine(final_state.preference))

    return ProfileResult(
        profile=profile.name,
        users=users,
        rounds=rounds,
        mean_ndcg=float(np.mean(ndcg)),
        mean_tau=float(np.mean(tau)),
        mean_recovery=float(np.mean(recovery)),
        final_recovery=float(np.mean(final_recovery)),
        interaction_count=rounds,
    )
