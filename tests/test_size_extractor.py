import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pytest

from app.services.dataset import (
    get_embedding_image_url,
    get_first_image_url,
    get_last_image_url,
    load_dataset_items,
    process_items,
)
from app.services.ocr import extract_text_from_image


class DatasetTests(unittest.TestCase):
    def test_get_last_image_url_prefers_hi_res_then_large_then_thumb(self):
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

        self.assertEqual(get_last_image_url(item), "https://example.com/hires2.jpg")

    def test_get_last_image_url_returns_none_without_images(self):
        self.assertIsNone(get_last_image_url({}))

    def test_get_first_image_url_uses_first_image(self):
        item = {
            "images": [
                {"hi_res": "https://example.com/hires1.jpg"},
                {"hi_res": "https://example.com/hires2.jpg"},
            ]
        }
        self.assertEqual(get_first_image_url(item), "https://example.com/hires1.jpg")

    def test_get_embedding_image_url_prefers_second_image(self):
        item = {
            "images": [
                {"hi_res": "https://example.com/hires1.jpg"},
                {"large": "https://example.com/large2.jpg"},
            ]
        }
        self.assertEqual(
            get_embedding_image_url(item), "https://example.com/large2.jpg"
        )

    def test_process_items_uses_dataset_fields_and_ocr(self):
        items = [
            {
                "parent_asin": "B000TEST",
                "title": "Striped Tee",
                "images": [
                    {"hi_res": "https://example.com/first.jpg"},
                    {"hi_res": "https://example.com/last.jpg"},
                ],
            }
        ]

        with patch(
            "app.services.dataset.extract_text_from_image", return_value="SIZE M"
        ) as mock_ocr:
            results = process_items(items)

        mock_ocr.assert_called_once_with("https://example.com/last.jpg")
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["parent_asin"], "B000TEST")
        self.assertEqual(results[0]["name"], "Striped Tee")
        self.assertEqual(results[0]["image_url"], "https://example.com/last.jpg")
        self.assertEqual(
            results[0]["embedding_image_url"], "https://example.com/last.jpg"
        )
        self.assertEqual(results[0]["image_text"], "SIZE M")

    def test_load_dataset_items_accepts_dict_with_items(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            dataset_path = Path(tmpdir) / "items.json"
            dataset_path.write_text(
                json.dumps({"items": [{"title": "A"}, {"title": "B"}]}),
                encoding="utf-8",
            )

            self.assertEqual(
                [item["title"] for item in load_dataset_items(str(dataset_path))],
                ["A", "B"],
            )

    def test_load_dataset_items_accepts_parquet_and_limits_rows(self):
        import pyarrow as pa
        from pyarrow import parquet

        with tempfile.TemporaryDirectory() as tmpdir:
            dataset_path = Path(tmpdir) / "items.parquet"
            parquet.write_table(
                pa.table(
                    {
                        "title": ["A", "B", "C"],
                        "parent_asin": ["1", "2", "3"],
                    }
                ),
                dataset_path,
            )

            self.assertEqual(
                [
                    item["title"]
                    for item in load_dataset_items(str(dataset_path), start=1, limit=1)
                ],
                ["B"],
            )


class OcrInitFailureTests(unittest.TestCase):
    def test_engine_construction_failure_propagates(self):
        import app.services.ocr as ocr_module

        ocr_module._get_ocr.cache_clear()
        with (
            patch(
                "app.services.ocr.PaddleOCR", side_effect=ImportError("libgomp.so.1")
            ),
            self.assertRaises(ImportError),
        ):
            extract_text_from_image("https://example.com/image.jpg")
        ocr_module._get_ocr.cache_clear()

    def test_prediction_failure_returns_none_not_raises(self):
        import app.services.ocr as ocr_module

        ocr_module._get_ocr.cache_clear()
        fake_engine = type(
            "FakeEngine",
            (),
            {
                "predict": lambda self, image: (_ for _ in ()).throw(
                    RuntimeError("onednn_instruction.cc")
                )
            },
        )()
        with patch("app.services.ocr.PaddleOCR", return_value=fake_engine):
            result = extract_text_from_image("https://example.com/image.jpg")
        self.assertIsNone(result)
        ocr_module._get_ocr.cache_clear()


@pytest.mark.integration
class OcrIntegrationTests(unittest.TestCase):
    def test_extract_text_from_image_reads_a_size_chart(self):
        image_url = "https://m.media-amazon.com/images/I/514DJc9xWhL._AC_UL1024_.jpg"

        text = extract_text_from_image(image_url)

        self.assertIsInstance(text, str)
        self.assertTrue(text.strip())
        self.assertIn("Size", text)


if __name__ == "__main__":
    unittest.main()
