import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pytest

from app.services.dataset import get_last_image_url, load_dataset_items, process_items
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

    def test_process_items_uses_dataset_fields_and_ocr(self):
        items = [
            {
                "parent_asin": "B000TEST",
                "title": "Striped Tee",
                "images": [{"hi_res": "https://example.com/image.jpg"}],
            }
        ]

        with patch(
            "app.services.dataset.extract_text_from_image", return_value="SIZE M"
        ) as mock_ocr:
            results = process_items(items)

        mock_ocr.assert_called_once_with("https://example.com/image.jpg")
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["parent_asin"], "B000TEST")
        self.assertEqual(results[0]["name"], "Striped Tee")
        self.assertEqual(results[0]["image_url"], "https://example.com/image.jpg")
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
