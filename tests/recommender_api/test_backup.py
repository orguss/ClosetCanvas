"""Evaluation-log backup and restore (plan 2.7): restore reproduces the same files."""

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


backup_mod = _load("backup_evaluation_log")
restore_mod = _load("restore_evaluation_log")


def test_restore_reproduces_the_same_files(tmp_path: Path) -> None:
    source = tmp_path / "evaluation"
    source.mkdir()
    (source / "rounds.jsonl").write_text('{"record_type": "round"}\n')
    (source / "surveys.jsonl").write_text('{"score": 4}\n')

    backup = backup_mod.backup(source, tmp_path / "backups")
    restored = tmp_path / "restored"
    names = restore_mod.restore(backup, restored)

    assert sorted(names) == ["rounds.jsonl", "surveys.jsonl"]
    for name in names:
        assert (restored / name).read_bytes() == (source / name).read_bytes()


def test_backup_excludes_session_data(tmp_path: Path) -> None:
    source = tmp_path / "evaluation"
    source.mkdir()
    (source / "rounds.jsonl").write_text("{}\n")
    sessions = tmp_path / "sessions"
    sessions.mkdir()
    (sessions / "secret.json").write_text("{}")

    backup = backup_mod.backup(source, tmp_path / "backups")

    assert sorted(path.name for path in backup.iterdir()) == ["rounds.jsonl"]


def test_restore_refuses_to_overwrite(tmp_path: Path) -> None:
    source = tmp_path / "evaluation"
    source.mkdir()
    (source / "rounds.jsonl").write_text("{}\n")
    backup = backup_mod.backup(source, tmp_path / "backups")

    with pytest.raises(FileExistsError):
        restore_mod.restore(backup, source)


def test_backup_fails_without_a_log(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        backup_mod.backup(tmp_path / "missing", tmp_path / "backups")
