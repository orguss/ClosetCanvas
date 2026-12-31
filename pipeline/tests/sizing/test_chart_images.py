import csv
import json
import subprocess
import sys
from pathlib import Path

import pytest
from PIL import Image

from closet_pipeline.sizing import chart_images as extractor

REPO_ROOT = Path(__file__).resolve().parents[3]
CHART_TEXT = "Size S M L XL Bust 82 86 90 94 Waist 64 68 72 76 Hip 88 92 96 100 cm"
CRASH_EXIT = 70
# Dies the way a native Paddle crash does: no exception, no file flush on the way out.
CRASH_RUN = f"""
import os, sys
from closet_pipeline.sizing import chart_images as extractor
dataset, out = sys.argv[1:]
extractor.download_dataset_file = lambda *_args: dataset
extractor.extract_text_from_image = lambda _image: os._exit({CRASH_EXIT})
sys.argv = ["extract", "--out", out, "--limit", "2"]
extractor.main()
"""


@pytest.fixture
def dataset(monkeypatch, tmp_path):
    image = tmp_path / "image.jpg"
    Image.new("RGB", (40, 40), "white").save(image)
    url = image.as_uri()
    items = [
        {"parent_asin": "A0", "images": [{"large": url}, {"large": url}]},
        {"parent_asin": "A1", "images": [{"large": url}, {"large": url}]},
    ]
    path = tmp_path / "dataset.json"
    path.write_text(json.dumps(items), encoding="utf-8")
    monkeypatch.setattr(extractor, "download_dataset_file", lambda *_args: str(path))
    return path


def run(monkeypatch, out, ocr, *flags):
    monkeypatch.setattr(extractor, "extract_text_from_image", ocr)
    monkeypatch.setattr(
        sys, "argv", ["extract", "--out", str(out), "--limit", "2", *flags]
    )
    extractor.main()


def saved_charts(out):
    return sorted(p.name for p in (out / "size_charts").iterdir())


def test_image_whose_ocr_raised_is_retried_on_the_next_run(
    monkeypatch, tmp_path, dataset
):
    out = tmp_path / "out"

    run(monkeypatch, out, lambda _image: None)
    run(monkeypatch, out, lambda _image: CHART_TEXT)

    assert saved_charts(out) == ["A0_0.jpg", "A0_1.jpg", "A1_0.jpg", "A1_1.jpg"]


def test_python_error_during_ocr_does_not_blacklist_the_image(
    monkeypatch, tmp_path, dataset
):
    out = tmp_path / "out"

    def broken_engine(_image):
        raise RuntimeError("engine failed to build")

    with pytest.raises(RuntimeError):
        run(monkeypatch, out, broken_engine)
    run(monkeypatch, out, lambda _image: CHART_TEXT)

    assert saved_charts(out) == ["A0_0.jpg", "A0_1.jpg", "A1_0.jpg", "A1_1.jpg"]


def test_native_crash_on_the_first_ocr_leaves_a_resumable_output(
    monkeypatch, tmp_path, dataset
):
    out = tmp_path / "out"

    crash = subprocess.run(
        [sys.executable, "-c", CRASH_RUN, str(dataset), str(out)],
        cwd=REPO_ROOT,
        capture_output=True,
        check=False,
    )
    assert crash.returncode == CRASH_EXIT, crash.stderr.decode()
    run(monkeypatch, out, lambda _image: CHART_TEXT)

    assert saved_charts(out) == ["A0_1.jpg", "A1_0.jpg", "A1_1.jpg"]


def test_default_preset_rejects_marketing_text_without_a_table(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["extract"])
    blurb = (
        "Made in USA. 100% cotton, 180 gsm. Contact us within 30 days if the size is "
        "wrong. Wash at 30 C. 4.8 stars from 2,500 reviews, 12 colors, 3 for 2, "
        "ships in 1-2 days."
    )

    assert not extractor.is_chart(blurb, extractor.parse_args())


def test_size_system_and_inch_unit_count_as_measurement_words(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["extract"])
    chart = "US 4 6 8 10 12 14 Bust 33 35 37 39 41 43 in"

    assert extractor.is_chart(chart, extractor.parse_args())


def test_reclassify_rewrites_counts_with_the_current_scoring(monkeypatch, tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    stale = {
        "parent_asin": "A0",
        "position": "1",
        "url": "unused",
        "is_chart": "False",
        "sizes": "0",
        "measures": "9",
        "numbers": "0",
        "ocr_text": "Contact us in 30 days",
    }
    with (out / "results.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(stale))
        writer.writeheader()
        writer.writerow(stale)

    run(monkeypatch, out, lambda _image: CHART_TEXT, "--reclassify")

    with (out / "results.csv").open(encoding="utf-8", newline="") as handle:
        (row,) = csv.DictReader(handle)
    assert (row["sizes"], row["measures"], row["numbers"]) == ("0", "0", "1")


def test_ocr_array_is_in_opencv_channel_order():
    red = Image.new("RGB", (4, 4), (255, 0, 0))

    assert extractor.ocr_array(red)[0, 0].tolist() == [0, 0, 255]
