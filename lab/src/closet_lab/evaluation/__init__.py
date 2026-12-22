"""Judging the recommender: simulated users, benchmark, metrics and off-policy checks."""

from closet_lab.evaluation.adapters.http import register_sim_error_handlers, router
from closet_lab.evaluation.application.benchmark import (
    BenchmarkConfig,
    manifest,
    run_benchmark,
)
from closet_lab.evaluation.application.benchmark import summarize as summarize_benchmark
from closet_lab.evaluation.application.calibration import (
    Calibration,
    UserFit,
    fit_calibration,
    summarize,
)
from closet_lab.evaluation.application.experiment import (
    ProfileResult,
    run_experiment,
    run_profile,
)
from closet_lab.evaluation.application.harness import (
    RoundResult,
    build_recommender,
    run_rounds,
)
from closet_lab.evaluation.application.sim_runs import SimRunManager
from closet_lab.evaluation.domain.personas import (
    PROFILES,
    PersonaProfile,
    SyntheticUser,
)
from closet_lab.evaluation.domain.statistics import (
    holm_adjust,
    paired_bootstrap_ci,
    paired_bootstrap_pvalue,
)

__all__ = [
    "PROFILES",
    "BenchmarkConfig",
    "Calibration",
    "PersonaProfile",
    "ProfileResult",
    "RoundResult",
    "SimRunManager",
    "SyntheticUser",
    "UserFit",
    "build_recommender",
    "fit_calibration",
    "holm_adjust",
    "manifest",
    "paired_bootstrap_ci",
    "paired_bootstrap_pvalue",
    "register_sim_error_handlers",
    "router",
    "run_benchmark",
    "run_experiment",
    "run_profile",
    "run_rounds",
    "summarize",
    "summarize_benchmark",
]
