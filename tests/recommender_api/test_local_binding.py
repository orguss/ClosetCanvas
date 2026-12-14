"""Local-only operation (A3, A8): loopback bind, simulator switch, no auth surface."""

from pathlib import Path

from fastapi.testclient import TestClient

from app.recommender_main import create_app

ROOT = Path(__file__).resolve().parents[2]


def test_makefile_dev_target_binds_loopback_only() -> None:
    makefile = (ROOT / "Makefile").read_text()

    dev_lines = [
        line for line in makefile.splitlines() if "fastapi" in line and "dev" in line
    ]
    assert dev_lines, "Makefile has no dev target"
    assert all("--host 127.0.0.1" in line for line in dev_lines)
    assert not any("0.0.0.0" in line for line in dev_lines)


def test_simulation_routes_are_absent_when_disabled(settings) -> None:
    settings.sim_enabled = False
    client = TestClient(create_app(settings))

    assert client.post("/api/v1/sim/runs", json={}).status_code == 404
    assert client.get("/api/v1/config").json()["sim_enabled"] is False


def test_simulation_routes_exist_when_enabled(settings) -> None:
    client = TestClient(create_app(settings))

    paths = client.get("/openapi.json").json()["paths"]
    assert "/api/v1/sim/runs" in paths
    assert client.get("/api/v1/config").json()["sim_enabled"] is True
