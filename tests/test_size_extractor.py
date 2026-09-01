import json
import tempfile
import unittest
from pathlib import Path

from data.size_extractor import get_last_image_url, load_dataset_items, process_batch


class SizeExtractorTests(unittest.TestCase):
    def test_get_last_image_url_uses_last_image_and_url_key(self):
        item = {
            "name": "Blue Denim Jacket",
            "images": [
                {"thumb": "https://example.com/thumb.jpg"},
                {"url": "https://example.com/final.jpg"},
            ],
        }

        self.assertEqual(get_last_image_url(item), "https://example.com/final.jpg")

    def test_process_batch_uses_dataset_name_and_text(self):
        items = [{
            "name": "Striped Tee",
            "images": [{"thumb": "https://example.com/thumb.jpg"}, {"url": "https://example.com/image.jpg"}],
        }]

        def fake_extract(image_url):
            self.assertEqual(image_url, "https://example.com/image.jpg")
            return "SIZE M"

        results = process_batch(items, extractor=fake_extract)

        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["item_name"], "Striped Tee")
        self.assertEqual(results[0]["text_extracted"], "SIZE M")
        self.assertEqual(results[0]["image_url"], "https://example.com/image.jpg")

    def test_load_dataset_items_accepts_dict_with_items(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            dataset_path = Path(tmpdir) / "items.json"
            dataset_path.write_text(json.dumps({"items": [{"name": "A"}, {"name": "B"}]}), encoding="utf-8")

            self.assertEqual([item["name"] for item in load_dataset_items(str(dataset_path))], ["A", "B"])


if __name__ == "__main__":
    unittest.main()
