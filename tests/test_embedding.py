import base64
import json
from io import BytesIO

import pytest

from app.services.embedding import _metadata_text, create_embedding


def test_metadata_text_contains_product_and_all_size_fields():
    text = _metadata_text(
        {
            "parent_asin": "A1",
            "title": "Blue jacket",
            "features": ["waterproof"],
            "categories": ["Jackets"],
            "details": {"brand": "Example"},
            "image_url": "https://example.com/jacket.jpg",
            "sizes": [{"size": "M", "bust": "92cm", "waist": "80cm"}],
        }
    )

    assert "title: Blue jacket" in text
    assert 'features: ["waterproof"]' in text
    assert 'details: {"brand": "Example"}' in text
    assert "- size=M, bust=92cm, waist=80cm" in text
    assert "image_url" not in text


def test_create_embedding_sends_image_and_metadata(monkeypatch):
    requests = []

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

        def read(self):
            return json.dumps({"embedding": [0.1] * 128}).encode()

    def fake_urlopen(request, timeout):
        requests.append((request, timeout))
        return Response()

    monkeypatch.setattr(
        "app.services.embedding.urlopen",
        lambda request, timeout: (
            BytesIO(b"image-bytes")
            if request.full_url.endswith(".jpg")
            else fake_urlopen(request, timeout)
        ),
    )

    result = create_embedding(
        {
            "parent_asin": "A1",
            "title": "Blue jacket",
            "image_url": "https://example.com/jacket.jpg",
            "sizes": [{"size": "M", "bust": "92cm"}],
        },
        api_url="https://embedding.example/embed",
        dimensions=128,
    )

    assert result == [0.1] * 128
    payload = json.loads(requests[0][0].data)
    assert payload["text"].find("bust=92cm") >= 0
    assert payload["image_b64"] == base64.b64encode(b"image-bytes").decode()


def test_create_embedding_rejects_missing_image():
    with pytest.raises(ValueError, match="no image_url"):
        create_embedding({"parent_asin": "A1"}, dimensions=256)
