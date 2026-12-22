"""Judging the recommender: simulated users, benchmark, metrics and off-policy checks."""

from closet_canvas.evaluation.adapters.http import register_sim_error_handlers, router
from closet_canvas.evaluation.application.calibration import (
    Calibration,
    UserFit,
    fit_calibration,
    summarize,
)
from closet_canvas.evaluation.application.experiment import (
    ProfileResult,
    run_experiment,
    run_profile,
)
from closet_canvas.evaluation.application.harness import (
    RoundResult,
    build_recommender,
    run_rounds,
)
from closet_canvas.evaluation.application.sim_runs import SimRunManager
from closet_canvas.evaluation.domain.personas import (
    PROFILES,
    PersonaProfile,
    SyntheticUser,
)
from closet_canvas.evaluation.domain.statistics import (
    holm_adjust,
    paired_bootstrap_ci,
    paired_bootstrap_pvalue,
)

__all__ = [
    "PROFILES",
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
    "paired_bootstrap_ci",
    "paired_bootstrap_pvalue",
    "register_sim_error_handlers",
    "router",
    "run_experiment",
    "run_profile",
    "run_rounds",
    "summarize",
]
