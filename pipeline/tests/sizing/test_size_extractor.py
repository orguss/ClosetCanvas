import json

import pytest

import closet_pipeline.sizing.adapters.ocr as ocr_module
from closet_pipeline.sizing.adapters.dataset import (
    get_last_image_url,
    load_dataset_items,
    process_items,
)
from closet_pipeline.sizing.adapters.ocr import extract_text_from_image


def test_get_last_image_url_prefers_hi_res_then_large_then_thumb():
    item = {
        "images": [
            {"thumb": "https://example.com/thumb1.jpg"},
            {
                "thumb": "https://example.com/thumb2.jpg",
                "large": "https://example.com/large2.jpg",
                "hi_res": "https://example.com/hires2.jpg",
            },
        ],
    }

    assert get_last_image_url(item) == "https://example.com/hires2.jpg"


def test_get_last_image_url_returns_none_without_images():
    assert get_last_image_url({}) is None


def test_process_items_uses_dataset_fields_and_ocr(monkeypatch):
    ocr_calls = []

    def fake_ocr(image_url):
        ocr_calls.append(image_url)
        return "SIZE M"

    monkeypatch.setattr(
        "closet_pipeline.sizing.adapters.dataset.extract_text_from_image", fake_ocr
    )
    items = [
        {
            "parent_asin": "B000TEST",
            "title": "Striped Tee",
            "images": [{"hi_res": "https://example.com/image.jpg"}],
        }
    ]

    results = process_items(items)

    assert ocr_calls == ["https://example.com/image.jpg"]
    assert len(results) == 1
    assert results[0]["parent_asin"] == "B000TEST"
    assert results[0]["name"] == "Striped Tee"
    assert results[0]["image_url"] == "https://example.com/image.jpg"
    assert results[0]["image_text"] == "SIZE M"


def test_load_dataset_items_accepts_dict_with_items(tmp_path):
    dataset_path = tmp_path / "items.json"
    dataset_path.write_text(
        json.dumps({"items": [{"title": "A"}, {"title": "B"}]}),
        encoding="utf-8",
    )

    titles = [item["title"] for item in load_dataset_items(str(dataset_path))]

    assert titles == ["A", "B"]


@pytest.fixture
def fresh_ocr_engine():
    """Clear the cached PaddleOCR engine before and after the test."""
    ocr_module._get_ocr.cache_clear()
    yield
    ocr_module._get_ocr.cache_clear()


def test_engine_construction_failure_propagates(monkeypatch, fresh_ocr_engine):
    def failing_engine(*args, **kwargs):
        raise ImportError("libgomp.so.1")

    monkeypatch.setattr("closet_pipeline.sizing.adapters.ocr.PaddleOCR", failing_engine)

    with pytest.raises(ImportError):
        extract_text_from_image("https://example.com/image.jpg")


class _FailingPredictEngine:
    def predict(self, _image):
        raise RuntimeError("onednn_instruction.cc")


def test_prediction_failure_returns_none_not_raises(monkeypatch, fresh_ocr_engine):
    monkeypatch.setattr(
        "closet_pipeline.sizing.adapters.ocr.PaddleOCR",
        lambda *args, **kwargs: _FailingPredictEngine(),
    )

    assert extract_text_from_image("https://example.com/image.jpg") is None


@pytest.mark.integration
def test_extract_text_from_image_reads_a_size_chart():
    image_url = "https://m.media-amazon.com/images/I/514DJc9xWhL._AC_UL1024_.jpg"

    text = extract_text_from_image(image_url)

    assert isinstance(text, str)
    assert text.strip()
    assert "Size" in text
