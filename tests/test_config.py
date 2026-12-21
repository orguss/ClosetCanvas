import pytest
from pydantic import ValidationError

from closet_canvas.sizing.application.settings import Settings


def test_settings_rejects_missing_hf_token(monkeypatch):
    monkeypatch.delenv("HF_TOKEN", raising=False)

    with pytest.raises(ValidationError):
        Settings()


def test_settings_rejects_blank_hf_token(monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "")

    with pytest.raises(ValidationError):
        Settings()


def test_settings_accepts_a_non_blank_hf_token(monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "hf_abc123")

    settings = Settings()

    assert settings.hf_token == "hf_abc123"


def test_settings_rejects_a_zero_finished_job_limit(monkeypatch):
    monkeypatch.setenv("MAX_FINISHED_JOBS", "0")

    with pytest.raises(ValidationError):
        Settings()
