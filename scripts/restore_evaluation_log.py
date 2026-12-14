"""Restore an evaluation-log backup into an empty evaluation directory.

Refuses to overwrite existing log files. Move them aside first, deliberately.
Run: uv run --locked python scripts/restore_evaluation_log.py <backup-dir> data/local/evaluation
"""

from __future__ import annotations

import shutil
from pathlib import Path

import typer

app = typer.Typer(add_completion=False)
LOG_FILES = ("rounds.jsonl", "surveys.jsonl")


def restore(backup_dir: Path, evaluation_dir: Path) -> list[str]:
    """Copy log files from a backup. Returns the names restored."""
    if not backup_dir.is_dir():
        raise FileNotFoundError(f"backup directory not found: {backup_dir}")
    evaluation_dir.mkdir(parents=True, exist_ok=True)
    restored = []
    for name in LOG_FILES:
        source = backup_dir / name
        if not source.exists():
            continue
        destination = evaluation_dir / name
        if destination.exists():
            raise FileExistsError(f"refusing to overwrite {destination}")
        shutil.copy2(source, destination)
        restored.append(name)
    return restored


@app.command()
def main(backup_dir: Path, evaluation_dir: Path) -> None:
    for name in restore(backup_dir, evaluation_dir):
        print(f"restored {name}")


if __name__ == "__main__":
    app()
