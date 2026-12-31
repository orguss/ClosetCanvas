import pytest

from closet_pipeline.sizing.application import settings as sizing_settings
from closet_pipeline.sizing.application.settings import Settings, require_hf_token


def test_settings_load_without_hf_token(monkeypatch):
    monkeypatch.delenv("HF_TOKEN", raising=False)

    assert Settings().hf_token == ""


def test_require_hf_token_rejects_a_blank_token(monkeypatch):
    monkeypatch.setattr(sizing_settings.settings, "hf_token", "")

    with pytest.raises(RuntimeError, match="HF_TOKEN"):
        require_hf_token()


def test_require_hf_token_returns_the_token(monkeypatch):
    monkeypatch.setattr(sizing_settings.settings, "hf_token", "hf_abc123")

    assert require_hf_token() == "hf_abc123"


def test_settings_accepts_a_non_blank_hf_token(monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "hf_abc123")

    settings = Settings()

    assert settings.hf_token == "hf_abc123"
