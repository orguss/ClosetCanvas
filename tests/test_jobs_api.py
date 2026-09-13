import time

from fastapi.testclient import TestClient

from app.jobs import JobManager


def _client(monkeypatch):
    # Isolate each test's jobs from the process-wide singleton and other tests.
    fresh_manager = JobManager()
    monkeypatch.setattr("app.api.routes.job_manager", fresh_manager)

    def _run_size_extraction(job):
        job.progress = {"batch": 1, "total": 1}
        return [{"parent_asin": "A1", "sizes": [{"size": "M"}]}]

    fresh_manager.register("size-extraction", _run_size_extraction)

    from app.main import app

    return TestClient(app)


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
    fresh_manager = JobManager()
    monkeypatch.setattr("app.api.routes.job_manager", fresh_manager)

    started = False

    def _slow_runner(job):
        nonlocal started
        started = True
        time.sleep(2)
        return []

    fresh_manager.register("size-extraction", _slow_runner)

    from app.main import app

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
