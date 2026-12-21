"""In-process runner for simulator runs with per-round events and aggregated curves.

One worker thread runs jobs in submission order, so events are deterministic under
a fixed seed. Results depend only on the seeds, never on thread timing.
"""

from __future__ import annotations

import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from closet_canvas.catalog import ProductCatalog
from closet_canvas.evaluation.application.benchmark import (
    BenchmarkConfig,
    run_unit,
    unit_setup,
)
from closet_canvas.evaluation.application.harness import RoundResult
from closet_canvas.evaluation.domain.ground_truth import item_nuisance
from closet_canvas.evaluation.domain.statistics import (
    holm_adjust,
    paired_bootstrap_ci,
    paired_bootstrap_pvalue,
)

Z_95 = 1.959963984540054
# Same comparisons as the benchmark protocol; Holm correction runs across them.
COMPARISONS = (
    ("greedy", "random"),
    ("linucb", "random"),
    ("linucb", "greedy"),
    ("btucb", "random"),
    ("btucb", "greedy"),
    ("btucb", "linucb"),
)
# metric -> (RoundResult attribute, cumulative over rounds?)
CURVE_SOURCES = {
    "mean_utility": ("mean_utility", False),
    "cumulative_regret": ("regret", True),
    "kendall_tau": ("tau", False),
    "recovery_cosine": ("recovery_cosine", False),
}
COMPARISON_RESAMPLES = 2000
COMPARISON_SEED = 0
# Finished runs kept when a run is submitted; older finished runs are dropped.
FINISHED_RUNS_KEPT = 5
FINISHED_STATUSES = frozenset({"done", "failed"})


@dataclass(slots=True)
class SimRun:
    run_id: str
    config: BenchmarkConfig
    total_units: int
    status: str = "queued"
    completed_units: int = 0
    error: str | None = None
    events: list[dict[str, Any]] = field(default_factory=list)
    results: dict[str, Any] | None = None
    lock: threading.Lock = field(default_factory=threading.Lock)


class SimRunError(Exception):
    """Base class for simulator run errors."""


class UnknownRunError(SimRunError):
    """No run has this ID."""


class RunNotReadyError(SimRunError):
    """Results were requested before the run finished successfully."""


class SimRunManager:
    def __init__(self, catalog: ProductCatalog) -> None:
        self.catalog = catalog
        self._runs: dict[str, SimRun] = {}
        self._runs_lock = threading.Lock()
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="sim")

    def submit(self, config: BenchmarkConfig) -> SimRun:
        units = len(config.seeds) * config.users_per_persona * len(config.personas)
        run = SimRun(
            run_id=uuid.uuid4().hex,
            config=config,
            total_units=units * len(config.policies),
        )
        with self._runs_lock:
            finished = [
                run_id
                for run_id, kept in self._runs.items()
                if kept.status in FINISHED_STATUSES
            ]
            # Dicts keep insertion order, so the oldest finished runs come first.
            for run_id in finished[: max(0, len(finished) - FINISHED_RUNS_KEPT)]:
                del self._runs[run_id]
            self._runs[run.run_id] = run
        self._executor.submit(self._execute, run)
        return run

    def get(self, run_id: str) -> SimRun:
        with self._runs_lock:
            run = self._runs.get(run_id)
        if run is None:
            raise UnknownRunError("unknown run")
        return run

    def results(self, run_id: str) -> dict[str, Any]:
        run = self.get(run_id)
        if run.status != "done" or run.results is None:
            raise RunNotReadyError(
                f"run is {run.status}; results are available when done"
            )
        return run.results

    def _emit(self, run: SimRun, event: dict[str, Any]) -> None:
        with run.lock:
            run.events.append(event)

    def _execute(self, run: SimRun) -> None:
        config = run.config
        run.status = "running"
        try:
            nuisance = item_nuisance(
                len(self.catalog.product_ids),
                nuisance_scale=config.ground_truth.nuisance_scale,
                seed=config.nuisance_seed,
            )
            units = [
                (seed, index)
                for seed in config.seeds
                for index in range(config.users_per_persona)
            ]
            collected: dict[tuple[str, str], list[list[RoundResult]]] = {}

            for persona_index, persona in enumerate(config.personas):
                setups = [
                    unit_setup(
                        self.catalog,
                        persona,
                        seed=seed,
                        persona_index=persona_index,
                        user_index=index,
                        config=config,
                        nuisance=nuisance,
                    )
                    for seed, index in units
                ]
                for policy in config.policies:
                    rows: list[list[RoundResult]] = []
                    for unit_index, setup in enumerate(setups):
                        user_id = f"{persona}-{unit_index:04d}"

                        def on_round(
                            result: RoundResult,
                            *,
                            _policy=policy,
                            _persona=persona,
                            _user=user_id,
                        ) -> None:
                            self._emit(
                                run,
                                {
                                    "type": "round",
                                    "policy": _policy,
                                    "persona": _persona,
                                    "user": _user,
                                    "round": result.round,
                                    "mean_utility": result.mean_utility,
                                    "regret": result.regret,
                                    "tau": result.tau,
                                    "pairwise_accuracy": result.pairwise_accuracy,
                                    "recovery_cosine": result.recovery_cosine,
                                },
                            )

                        # Rounds are streamed for each persona's first user only: the
                        # Simulator page shows that user, and every event is held in
                        # memory for the life of the run.
                        rows.append(
                            list(
                                run_unit(
                                    self.catalog,
                                    persona,
                                    policy,
                                    setup,
                                    config,
                                    user_id=user_id,
                                    on_round=on_round if unit_index == 0 else None,
                                )
                            )
                        )
                        with run.lock:
                            run.completed_units += 1
                        self._emit(
                            run,
                            {
                                "type": "progress",
                                "completed": run.completed_units,
                                "total": run.total_units,
                            },
                        )
                    collected[(policy, persona)] = rows

            run.results = {
                "curves": _curves(collected, config),
                "comparisons": _paired_comparisons(collected, config),
            }
            run.status = "done"
            self._emit(run, {"type": "done"})
        except Exception as exc:
            run.error = f"{type(exc).__name__}: {exc}"
            run.status = "failed"
            self._emit(run, {"type": "error", "message": run.error})


def _mean_ci(values: np.ndarray) -> tuple[list[float], list[float], list[float]]:
    """Per-round mean and normal-approximation 95% CI across units (axis 0)."""
    mean = values.mean(axis=0)
    if values.shape[0] < 2:
        return mean.tolist(), mean.tolist(), mean.tolist()
    half = Z_95 * values.std(axis=0, ddof=1) / np.sqrt(values.shape[0])
    return mean.tolist(), (mean - half).tolist(), (mean + half).tolist()


def _curves(
    collected: dict[tuple[str, str], list[list[RoundResult]]],
    config: BenchmarkConfig,
) -> dict[str, Any]:
    """Per policy and persona (and "all"): mean and 95% CI per round for each metric."""
    output: dict[str, Any] = {}

    for policy in config.policies:
        output[policy] = {}
        for persona in (*config.personas, "all"):
            personas = config.personas if persona == "all" else (persona,)
            rows: dict[str, list[list[float]]] = {name: [] for name in CURVE_SOURCES}
            for name in personas:
                for unit in collected[(policy, name)]:
                    for metric, (attribute, _) in CURVE_SOURCES.items():
                        rows[metric].append([getattr(r, attribute) for r in unit])
            block: dict[str, Any] = {}
            for metric, (_, cumulative) in CURVE_SOURCES.items():
                values = np.asarray(rows[metric], dtype=np.float64)
                if cumulative:
                    values = np.cumsum(values, axis=1)
                mean, low, high = _mean_ci(values)
                block[metric] = {"mean": mean, "ci_low": low, "ci_high": high}
            output[policy][persona] = block

    return output


def _final_regret(units: list[list[RoundResult]]) -> np.ndarray:
    """Cumulative regret over all rounds, one value per unit (rows aligned by unit)."""
    return np.asarray(
        [sum(result.regret for result in unit) for unit in units],
        dtype=np.float64,
    )


def _paired_comparisons(
    collected: dict[tuple[str, str], list[list[RoundResult]]],
    config: BenchmarkConfig,
) -> list[dict[str, Any]]:
    """Paired final-regret differences per persona, with Holm across all of them."""
    rows: list[dict[str, Any]] = []
    for persona in config.personas:
        for policy, baseline in COMPARISONS:
            if policy not in config.policies or baseline not in config.policies:
                continue
            difference = _final_regret(collected[(policy, persona)]) - _final_regret(
                collected[(baseline, persona)]
            )
            mean, low, high = paired_bootstrap_ci(
                difference,
                rng=np.random.default_rng(COMPARISON_SEED),
                n_resamples=COMPARISON_RESAMPLES,
            )
            p_value = paired_bootstrap_pvalue(
                difference,
                rng=np.random.default_rng(COMPARISON_SEED),
                n_resamples=COMPARISON_RESAMPLES,
            )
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

    adjusted = holm_adjust([row["p_raw"] for row in rows]) if rows else []
    for row, p_holm in zip(rows, adjusted, strict=True):
        row["p_holm"] = float(p_holm)
    return rows
