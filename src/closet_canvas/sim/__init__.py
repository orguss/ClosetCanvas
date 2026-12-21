"""Simulated users for training and evaluating the RL recommender."""

from closet_canvas.catalog import load_catalog
from closet_canvas.sim.calibration import (
    Calibration,
    UserFit,
    fit_calibration,
    summarize,
)
from closet_canvas.sim.experiment import ProfileResult, run_experiment, run_profile
from closet_canvas.sim.harness import RoundResult, build_recommender, run_rounds
from closet_canvas.sim.personas import PROFILES, PersonaProfile, SyntheticUser

__all__ = [
    "PROFILES",
    "Calibration",
    "PersonaProfile",
    "ProfileResult",
    "RoundResult",
    "SyntheticUser",
    "UserFit",
    "build_recommender",
    "fit_calibration",
    "load_catalog",
    "run_experiment",
    "run_profile",
    "run_rounds",
    "summarize",
]
