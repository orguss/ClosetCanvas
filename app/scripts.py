"""Dev-task shortcuts wired up as console scripts (see [project.scripts] in
pyproject.toml) so `uv run test`/`uv run lint`/`uv run format` work without
remembering the full pytest/ruff invocations.
"""

import subprocess
import sys


def _run(*command: str) -> None:
    """Run `command`, forwarding any extra args this script was invoked with, and
    exit with its return code so `uv run test` fails CI the same way the underlying
    tool would.
    """
    sys.exit(subprocess.run([*command, *sys.argv[1:]]).returncode)


def test() -> None:
    _run(sys.executable, "-m", "pytest", "-q", "-m", "not integration")


def test_all() -> None:
    """Includes @pytest.mark.integration tests - real OCR/LLM calls, slower and
    requires network access, so this is separate from the default `test` shortcut.
    """
    _run(sys.executable, "-m", "pytest", "-q")


def lint() -> None:
    _run("ruff", "check", ".")


def format_code() -> None:
    _run("ruff", "format", ".")
