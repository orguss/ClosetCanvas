import threading
import time

import pytest
from fastapi.testclient import TestClient

from closet_canvas.recommendation import RecommenderSettings
from closet_canvas.sizing.application.jobs import JobManager, job_manager
from closet_canvas.sizing.application.settings import settings
from closet_canvas.web import create_app


def _client(monkeypatch):
    # Isolate each test's jobs from the process-wide singleton and other tests.
    fresh_manager = JobManager(max_finished_jobs=10)
    monkeypatch.setattr("closet_canvas.sizing.adapters.http.job_manager", fresh_manager)

    def _run_size_extraction(job):
        job.progress = {"batch": 1, "total": 1}
        return [{"parent_asin": "A1", "sizes": [{"size": "M"}]}]

    fresh_manager.register("size-extraction", _run_size_extraction)

    app = create_app(RecommenderSettings(sizing_enabled=True))

    return TestClient(app)


def test_size_extraction_needs_hf_token_at_startup(monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "hf_token", "")

    with pytest.raises(RuntimeError, match="HF_TOKEN"):
        create_app(
            RecommenderSettings(sizing_enabled=True, ui_dist_dir=tmp_path / "no-ui")
        )


def test_size_extraction_routes_are_absent_unless_enabled(tmp_path):
    app = create_app(RecommenderSettings(ui_dist_dir=tmp_path / "no-ui"))

    response = TestClient(app).post("/jobs/size-extraction", json={})

    assert response.status_code == 404


def _wait_until_done(client, job_id, timeout=5):
    deadline = time.time() + timeout
    while time.time() < deadline:
        job = client.get(f"/jobs/{job_id}").json()
        if job["status"] in ("done", "failed"):
            return job
        time.sleep(0.05)
    raise TimeoutError("job did not finish in time")


def test_create_job_returns_queued_immediately(monkeypatch):
    client = _client(monkeypatch)

    response = client.post("/jobs/size-extraction", json={"total": 5, "batch_size": 5})

    assert response.status_code == 200
    body = response.json()
    assert body["type"] == "size-extraction"
    assert body["status"] in ("queued", "running", "done")
    assert "job_id" in body


def test_job_reaches_done_and_results_are_fetchable(monkeypatch):
    client = _client(monkeypatch)

    job_id = client.post("/jobs/size-extraction", json={}).json()["job_id"]
    job = _wait_until_done(client, job_id)

    assert job["status"] == "done"
    results = client.get(f"/jobs/{job_id}/results").json()
    assert results == [{"parent_asin": "A1", "sizes": [{"size": "M"}]}]


def test_results_before_done_returns_409(monkeypatch):
    fresh_manager = JobManager(max_finished_jobs=10)
    monkeypatch.setattr("closet_canvas.sizing.adapters.http.job_manager", fresh_manager)

    started = False

    def _slow_runner(job):
        nonlocal started
        started = True
        time.sleep(2)
        return []

    fresh_manager.register("size-extraction", _slow_runner)

    app = create_app(RecommenderSettings(sizing_enabled=True))

    client = TestClient(app)
    job_id = client.post("/jobs/size-extraction", json={}).json()["job_id"]
    while not started:
        time.sleep(0.01)

    response = client.get(f"/jobs/{job_id}/results")
    assert response.status_code == 409


def test_unknown_job_id_returns_404(monkeypatch):
    client = _client(monkeypatch)

    assert client.get("/jobs/does-not-exist").status_code == 404
    assert client.get("/jobs/does-not-exist/results").status_code == 404


def test_list_jobs_filters_by_type(monkeypatch):
    client = _client(monkeypatch)

    client.post("/jobs/size-extraction", json={})
    client.post("/jobs/size-extraction", json={})

    jobs = client.get("/jobs", params={"type": "size-extraction"}).json()
    assert len(jobs) == 2

    assert client.get("/jobs", params={"type": "other"}).json() == []


def test_invalid_params_rejected_with_422(monkeypatch):
    client = _client(monkeypatch)

    response = client.post("/jobs/size-extraction", json={"batch_size": 0})

    assert response.status_code == 422


def test_api_job_never_writes_to_disk(monkeypatch):
    fresh_manager = JobManager(max_finished_jobs=10)
    monkeypatch.setattr("closet_canvas.sizing.adapters.http.job_manager", fresh_manager)

    from closet_canvas.sizing.adapters.http import (
        SIZE_EXTRACTION_JOB_TYPE,
        _run_size_extraction,
    )

    fresh_manager.register(SIZE_EXTRACTION_JOB_TYPE, _run_size_extraction)

    captured = {}

    def _fake_run_pipeline(**kwargs):
        captured.update(kwargs)
        return []

    monkeypatch.setattr(
        "closet_canvas.sizing.adapters.http.run_pipeline", _fake_run_pipeline
    )

    app = create_app(RecommenderSettings(sizing_enabled=True))

    client = TestClient(app)
    job_id = client.post("/jobs/size-extraction", json={}).json()["job_id"]
    _wait_until_done(client, job_id)

    assert captured["output"] is None


def test_job_manager_marks_job_failed_when_runner_raises():
    manager = JobManager(max_finished_jobs=10)
    manager.register(
        "boom-job", lambda job: (_ for _ in ()).throw(RuntimeError("boom"))
    )

    job = manager.submit("boom-job", {})

    deadline = time.time() + 5
    while time.time() < deadline and job.status in ("queued", "running"):
        time.sleep(0.05)

    assert job.status == "failed"
    assert job.error == "boom"


def test_app_job_manager_runs_one_job_at_a_time():
    started = {"a": threading.Event(), "b": threading.Event()}
    release_a = threading.Event()

    def _runner(job):
        name = job.params["name"]
        started[name].set()
        if name == "a":
            release_a.wait(timeout=5)
        return []

    job_manager.register("one-at-a-time", _runner)

    job_manager.submit("one-at-a-time", {"name": "a"})
    assert started["a"].wait(timeout=5)
    job_b = job_manager.submit("one-at-a-time", {"name": "b"})
    try:
        assert not started["b"].wait(timeout=0.5)
        assert job_b.status == "queued"
    finally:
        release_a.set()
    assert started["b"].wait(timeout=5)


def test_oldest_finished_job_is_dropped_and_returns_404(monkeypatch):
    fresh_manager = JobManager(max_finished_jobs=2)
    monkeypatch.setattr("closet_canvas.sizing.adapters.http.job_manager", fresh_manager)
    fresh_manager.register("size-extraction", lambda job: [])

    app = create_app(RecommenderSettings(sizing_enabled=True))

    client = TestClient(app)
    first = client.post("/jobs/size-extraction", json={}).json()["job_id"]
    _wait_until_done(client, first)
    second = client.post("/jobs/size-extraction", json={}).json()["job_id"]
    _wait_until_done(client, second)
    third = client.post("/jobs/size-extraction", json={}).json()["job_id"]
    _wait_until_done(client, third)

    client.post("/jobs/size-extraction", json={})

    assert client.get(f"/jobs/{first}").status_code == 404
    assert client.get(f"/jobs/{second}").status_code == 200


def test_unfinished_jobs_are_never_dropped():
    release = threading.Event()
    manager = JobManager(max_finished_jobs=1)
    manager.register("blocking", lambda job: release.wait(timeout=5) and [])

    running = manager.submit("blocking", {})
    queued = manager.submit("blocking", {})
    manager.submit("blocking", {})
    try:
        assert manager.get(running.id) is running
        assert manager.get(queued.id) is queued
    finally:
        release.set()


@pytest.mark.parametrize("field", ["repo_id", "filename", "model"])
def test_request_naming_the_dataset_or_model_is_rejected_before_queueing(
    monkeypatch, field
):
    client = _client(monkeypatch)

    response = client.post("/jobs/size-extraction", json={field: "other/value"})

    assert response.status_code == 422
    assert client.get("/jobs").json() == []


def test_job_runs_on_the_dataset_and_model_from_settings(monkeypatch):
    fresh_manager = JobManager(max_finished_jobs=10)
    monkeypatch.setattr("closet_canvas.sizing.adapters.http.job_manager", fresh_manager)
    monkeypatch.setattr(settings, "dataset_repo_id", "org/configured-data")
    monkeypatch.setattr(settings, "dataset_filename", "configured.json")
    monkeypatch.setattr(settings, "size_parser_model", "provider/configured-model")

    from closet_canvas.sizing.adapters.http import (
        SIZE_EXTRACTION_JOB_TYPE,
        _run_size_extraction,
    )

    fresh_manager.register(SIZE_EXTRACTION_JOB_TYPE, _run_size_extraction)
    captured = {}

    def _fake_run_pipeline(**kwargs):
        captured.update(kwargs)
        return []

    monkeypatch.setattr(
        "closet_canvas.sizing.adapters.http.run_pipeline", _fake_run_pipeline
    )

    app = create_app(RecommenderSettings(sizing_enabled=True))

    client = TestClient(app)
    job_id = client.post("/jobs/size-extraction", json={}).json()["job_id"]
    _wait_until_done(client, job_id)

    assert (captured["repo_id"], captured["filename"], captured["parser_model"]) == (
        "org/configured-data",
        "configured.json",
        "provider/configured-model",
    )
