"""The Makefile binds loopback only, since the app has no login."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]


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
