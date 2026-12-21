"""Copy the anonymized evaluation log to a timestamped backup directory.

Only ``evaluation/`` is copied. Session data is deliberately excluded (A1).
Run: uv run --locked python scripts/backup_evaluation_log.py data/local/evaluation data/local/backups
"""

from __future__ import annotations

import shutil
from datetime import UTC, datetime
from pathlib import Path

import typer

app = typer.Typer(add_completion=False)
LOG_FILES = ("rounds.jsonl", "surveys.jsonl")


def backup(evaluation_dir: Path, backup_root: Path) -> Path:
    """Copy the log files into a new timestamped directory and return it."""
    if not evaluation_dir.is_dir():
        raise FileNotFoundError(f"evaluation directory not found: {evaluation_dir}")
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    target = backup_root / f"evaluation-{stamp}"
    target.mkdir(parents=True, exist_ok=False)
    for name in LOG_FILES:
        source = evaluation_dir / name
        if source.exists():
            shutil.copy2(source, target / name)
    return target


@app.command()
def main(evaluation_dir: Path, backup_root: Path) -> None:
    target = backup(evaluation_dir, backup_root)
    print(target)


if __name__ == "__main__":
    app()
