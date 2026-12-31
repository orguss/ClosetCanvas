"""Simulator run endpoints: lifecycle, SSE ordering, determinism and failures."""

import json
import time

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select, update

from closet_lab.evaluation.application import sim_runs
from closet_lab.evaluation.application.benchmark import BenchmarkConfig
from closet_lab.evaluation.application.sim_runs import (
    RunNotReadyError,
    SimRun,
    SimRunManager,
)
from closet_shared.db import products


@pytest.fixture
def manager(client) -> SimRunManager:
    return client.app.state.sim_runs


def _body(**overrides):
    body = {
        "personas": ["stable"],
        "policies": ["random", "greedy"],
        "users": 2,
        "rounds": 3,
        "seed": 1,
    }
    body.update(overrides)
    return body


def _wait_done(client, run_id: str, timeout: float = 120.0) -> dict:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        status = client.get(f"/api/v1/sim/runs/{run_id}").json()
        if status["status"] in ("done", "failed"):
            return status
        time.sleep(0.05)
    raise AssertionError("run did not finish in time")


def _sse_events(client, run_id: str) -> list[tuple[str, dict]]:
    with client.stream("GET", f"/api/v1/sim/runs/{run_id}/events") as response:
        assert response.status_code == 200
        text = "".join(response.iter_text())

    events = []
    for block in text.strip().split("\n\n"):
        fields = dict(
            line.split(": ", 1) for line in block.splitlines() if ": " in line
        )
        events.append((fields["event"], json.loads(fields["data"])))
    return events


def test_run_completes_and_reports_curves(client, manager) -> None:
    created = client.post("/api/v1/sim/runs", json=_body())
    assert created.status_code == 202

    status = _wait_done(client, created.json()["run_id"])
    results = client.get(f"/api/v1/sim/runs/{created.json()['run_id']}/results").json()

    assert status["status"] == "done"
    assert status["completed_units"] == status["total_units"] == 4
    curves = results["curves"]["greedy"]["all"]["mean_utility"]
    assert len(curves["mean"]) == 3
    assert all(
        low <= mean <= high
        for low, mean, high in zip(
            curves["ci_low"], curves["mean"], curves["ci_high"], strict=True
        )
    )


def test_events_are_ordered_and_end_with_done(client, manager) -> None:
    run_id = client.post("/api/v1/sim/runs", json=_body()).json()["run_id"]

    events = _sse_events(client, run_id)

    kinds = [kind for kind, _ in events]
    assert kinds[-1] == "done"
    rounds = [data for kind, data in events if kind == "round"]
    # 2 policies x the persona's first user x 3 rounds.
    assert [(data["user"], data["round"]) for data in rounds] == [
        ("stable-0000", 1),
        ("stable-0000", 2),
        ("stable-0000", 3),
    ] * 2


def test_same_seed_gives_identical_results(client, manager) -> None:
    first = client.post("/api/v1/sim/runs", json=_body()).json()["run_id"]
    second = client.post("/api/v1/sim/runs", json=_body()).json()["run_id"]
    _wait_done(client, first)
    _wait_done(client, second)

    assert (
        client.get(f"/api/v1/sim/runs/{first}/results").json()
        == client.get(f"/api/v1/sim/runs/{second}/results").json()
    )


@pytest.mark.parametrize(
    "overrides",
    [
        {"personas": ["unknown"]},
        {"policies": ["bogus"]},
        {"policies": ["greedy", "linucb"]},
        {"rounds": 0},
        {"users": 1},
        {"personas": ["stable", "stable"]},
        {"policies": ["random", "random"]},
    ],
)
def test_invalid_request_is_unprocessable(client, manager, overrides) -> None:
    response = client.post("/api/v1/sim/runs", json=_body(**overrides))

    assert response.status_code == 422


def test_failed_run_reports_a_clear_error(client, manager, monkeypatch) -> None:
    def broken(*args, **kwargs):
        raise RuntimeError("simulated failure")

    monkeypatch.setattr(sim_runs, "run_unit", broken)
    run_id = client.post("/api/v1/sim/runs", json=_body()).json()["run_id"]

    status = _wait_done(client, run_id)
    events = _sse_events(client, run_id)

    assert status["status"] == "failed"
    assert "RuntimeError: simulated failure" in status["error"]
    assert events[-1][0] == "error"
    assert client.get(f"/api/v1/sim/runs/{run_id}/results").status_code == 409


def test_unknown_run_is_not_found(client, manager) -> None:
    assert client.get("/api/v1/sim/runs/missing").status_code == 404
    assert client.get("/api/v1/sim/runs/missing/results").status_code == 404
    assert client.get("/api/v1/sim/runs/missing/events").status_code == 404


def test_results_before_completion_are_a_conflict(manager) -> None:
    config = BenchmarkConfig(
        personas=("stable",),
        policies=("greedy",),
        users_per_persona=1,
        seeds=(1,),
        rounds=1,
    )
    run = SimRun(run_id="pending", config=config, total_units=1, status="running")
    manager._runs[run.run_id] = run

    with pytest.raises(RunNotReadyError):
        manager.results(run.run_id)


def test_results_include_paired_holm_comparisons(client, manager) -> None:
    run_id = client.post(
        "/api/v1/sim/runs",
        json=_body(
            personas=["stable"], policies=["random", "greedy", "linucb"], users=3
        ),
    ).json()["run_id"]
    _wait_done(client, run_id)

    comparisons = client.get(f"/api/v1/sim/runs/{run_id}/results").json()["comparisons"]

    assert {row["comparison"] for row in comparisons} == {
        "greedy - random",
        "linucb - random",
        "linucb - greedy",
    }
    for row in comparisons:
        assert row["ci_low"] <= row["mean_difference"] <= row["ci_high"]
        assert 0.0 <= row["p_holm"] <= 1.0


def test_results_expose_all_curve_metrics(client, manager) -> None:
    run_id = client.post(
        "/api/v1/sim/runs", json=_body(personas=["stable"], rounds=3)
    ).json()["run_id"]
    _wait_done(client, run_id)

    curves = client.get(f"/api/v1/sim/runs/{run_id}/results").json()["curves"]

    block = curves["greedy"]["stable"]
    assert set(block) == {
        "mean_utility",
        "cumulative_regret",
        "kendall_tau",
        "recovery_cosine",
    }
    assert len(block["kendall_tau"]["mean"]) == 3
    assert block["cumulative_regret"]["mean"] == sorted(
        block["cumulative_regret"]["mean"]
    )


def test_submitting_a_run_drops_the_oldest_finished_runs(client, manager) -> None:
    small = _body(policies=["greedy"], rounds=1)
    finished = [
        client.post("/api/v1/sim/runs", json=small).json()["run_id"] for _ in range(6)
    ]
    for run_id in finished:
        _wait_done(client, run_id)

    client.post("/api/v1/sim/runs", json=small)

    assert client.get(f"/api/v1/sim/runs/{finished[0]}").status_code == 404
    assert client.get(f"/api/v1/sim/runs/{finished[1]}").status_code == 200


def test_several_workers_are_refused(lab_app, monkeypatch) -> None:
    monkeypatch.setenv("WEB_CONCURRENCY", "2")

    with (
        pytest.raises(RuntimeError, match="one worker"),
        TestClient(lab_app),
    ):
        pass


def test_simulator_catalog_has_no_retired_products(lab_app, database) -> None:
    with database.begin() as connection:
        ids = list(connection.scalars(select(products.c.product_id)))
        connection.execute(
            update(products)
            .where(products.c.product_id.in_(ids[:20]))
            .values(active=False)
        )

    with TestClient(lab_app) as client:
        simulated = client.app.state.sim_runs.catalog.product_ids

    assert set(simulated) == set(ids[20:])
