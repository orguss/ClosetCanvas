"""Local-only operation (A3, A8): loopback bind, simulator switch, no auth surface."""

from pathlib import Path

from fastapi.testclient import TestClient

from closet_canvas.web import create_app

ROOT = Path(__file__).resolve().parents[2]


def test_makefile_api_binds_loopback_only() -> None:
    makefile = (ROOT / "Makefile").read_text()

    commands = [
        line
        for line in makefile.splitlines()
        if line.startswith("\t") and "fastapi" in line
    ]
    assert commands, "Makefile runs no fastapi command"
    assert all("--host 127.0.0.1" in line for line in commands)
    assert not any("0.0.0.0" in line for line in commands)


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
