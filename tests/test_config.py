import pytest
from pydantic import ValidationError

from app.config import Settings


def test_settings_rejects_missing_hf_token(monkeypatch):
    monkeypatch.delenv("HF_TOKEN", raising=False)

    with pytest.raises(ValidationError):
        Settings()


def test_settings_rejects_blank_hf_token(monkeypatch):
    """HF_TOKEN must be required and non-empty (min_length=1) - if it goes back to
    `str | None = None`, a blank/unset token silently becomes None and the app starts
    successfully, only to fail deep inside the Hugging Face client on first use instead
    of failing loudly at startup.
    """
    monkeypatch.setenv("HF_TOKEN", "")

    with pytest.raises(ValidationError):
        Settings()


def test_settings_accepts_a_non_blank_hf_token(monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "hf_abc123")

    settings = Settings()

    assert settings.hf_token == "hf_abc123"
