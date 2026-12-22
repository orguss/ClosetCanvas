"""Tests for the product image cache, with fake fetchers (no network)."""

import pytest

from closet_canvas.catalog.adapters.image_cache import cache_images, items_from_metadata


def _no_sleep(_seconds: float) -> None:
    return None


def test_downloads_each_image_and_reports_success(tmp_path) -> None:
    items = [("B000000001", "https://cdn.example/1.jpg")]

    report = cache_images(
        items,
        tmp_path,
        fetch=lambda url: b"jpeg-bytes",
        sleep=_no_sleep,
    )

    assert report.downloaded == ["B000000001"]
    assert (tmp_path / "B000000001.jpg").read_bytes() == b"jpeg-bytes"
    assert not (tmp_path / "failures.jsonl").exists()


def test_reuses_existing_files_without_fetching(tmp_path) -> None:
    (tmp_path / "B000000001.jpg").write_bytes(b"cached")
    calls = []

    report = cache_images(
        [("B000000001", "https://cdn.example/1.jpg")],
        tmp_path,
        fetch=lambda url: calls.append(url) or b"new",
        sleep=_no_sleep,
    )

    assert report.reused == ["B000000001"]
    assert calls == []


def test_retries_then_succeeds(tmp_path) -> None:
    attempts = {"count": 0}

    def flaky(url: str) -> bytes:
        attempts["count"] += 1
        if attempts["count"] < 3:
            raise TimeoutError("slow")
        return b"ok"

    report = cache_images(
        [("B000000002", "https://cdn.example/2.jpg")],
        tmp_path,
        fetch=flaky,
        retries=3,
        sleep=_no_sleep,
    )

    assert report.downloaded == ["B000000002"]
    assert attempts["count"] == 3


def test_records_failures_and_continues(tmp_path) -> None:
    def fetch(url: str) -> bytes:
        if "bad" in url:
            raise ConnectionError("gone")
        return b"ok"

    report = cache_images(
        [
            ("B000000003", "https://cdn.example/bad.jpg"),
            ("B000000004", "https://cdn.example/good.jpg"),
            ("B000000005", None),
        ],
        tmp_path,
        fetch=fetch,
        retries=2,
        sleep=_no_sleep,
    )

    assert report.downloaded == ["B000000004"]
    assert {record["product_id"] for record in report.failed} == {
        "B000000003",
        "B000000005",
    }
    failures = (tmp_path / "failures.jsonl").read_text(encoding="utf-8")
    assert "ConnectionError" in failures
    assert "no image url" in failures


def test_empty_payload_counts_as_failure(tmp_path) -> None:
    report = cache_images(
        [("B000000006", "https://cdn.example/6.jpg")],
        tmp_path,
        fetch=lambda url: b"",
        retries=1,
        sleep=_no_sleep,
    )

    assert report.failed[0]["error"] == "empty response"
    assert not (tmp_path / "B000000006.jpg").exists()


def test_rejects_zero_retries(tmp_path) -> None:
    with pytest.raises(ValueError, match="retries"):
        cache_images([], tmp_path, retries=0)


def test_items_from_metadata_maps_missing_urls_to_none() -> None:
    pairs = items_from_metadata(
        [
            {"parent_asin": "B000000007", "main_image_url": "https://cdn/7.jpg"},
            {"parent_asin": "B000000008", "main_image_url": None},
        ]
    )

    assert pairs == [("B000000007", "https://cdn/7.jpg"), ("B000000008", None)]


def test_interrupted_write_leaves_no_partial_file(tmp_path) -> None:
    """A failing write must not leave a truncated file that later runs would reuse."""
    from unittest import mock

    from closet_canvas.catalog.adapters import image_cache

    destination = tmp_path / "P1.jpg"
    with mock.patch.object(
        image_cache.Path, "write_bytes", side_effect=OSError("disk full")
    ):
        report = image_cache.cache_images(
            [("P1", "https://example.com/P1.jpg")],
            tmp_path,
            fetch=lambda url: b"\xff\xd8 complete",
            retries=1,
            backoff_seconds=0.0,
            sleep=lambda seconds: None,
        )

    assert not destination.exists()
    assert report.failed
