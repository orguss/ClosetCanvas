"""
============================================================
view_rejected_images_v2.py
------------------------------------------------------------
Purpose:
Read rejected_metadata_V2.parquet and display product images
in a local Gradio interface. Each parent_asin contributes
at most two distinct images. The viewer prefers hi_res image
URLs and falls back to large URLs when hi_res is
unavailable. Playback progress is checkpointed so viewing
can resume after stopping or restarting the script.
------------------------------------------------------------
Usage:
> uv run python scripts/raw_data/view_rejected_images_v2.py
------------------------------------------------------------
Functionality:
- Read parent_asin and images metadata from Parquet in
  bounded batches.
- Extract hi_res image URLs, falling back to large URLs
  when hi_res is missing, empty, or invalid.
- Display at most two distinct images per parent_asin.
- Display one image and its parent_asin at a time.
- Automatically advance through images every two seconds.
- Provide Stop and Resume controls for playback.
- Persist the last displayed image index in a JSON
  checkpoint.
- Resume from the last saved image when the script
  restarts.
- Skip malformed image metadata and records without usable
  image URLs.
------------------------------------------------------------
Note:
- The source file is expected at
  data/raw/metadata_v2/rejected_metadata_V2.parquet.
- The Parquet file must contain parent_asin and images
  columns.
- Images are loaded from their remote URLs.
- Each product contributes at most two distinct URLs across
  the dataset, including duplicate rows for the same ASIN.
- The checkpoint is stored at
  work/batches/hi_res_image_viewer_checkpoint.json.
- If the source file changes or the checkpoint is
  unavailable, playback starts from the beginning.
- Restarting displays the last saved image again before
  advancing to the next image.
- Parquet reading is batched, but extracted image entries
  are retained in memory for playback.
- The two-second interval controls the timer, not guaranteed
  image-load completion time.
------------------------------------------------------------
"""

from __future__ import annotations

import ast
import html
import json
import logging
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import gradio as gr
import pyarrow.parquet as pq

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

PROJECT_ROOT = Path("/work/PROJECTS/Closet_Canvas")
PARQUET_PATH = PROJECT_ROOT / "data/raw/metadata_v2/rejected_metadata_V2.parquet"
CHECKPOINT_PATH = (
    PROJECT_ROOT / "scripts/raw_data/work/batches/hi_res_image_viewer_checkpoint.json"
)

IMAGE_INTERVAL_SECONDS = 2.0
PARQUET_BATCH_SIZE = 4096
MAX_IMAGES_PER_PRODUCT = 2

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Image metadata extraction
# ---------------------------------------------------------------------------


def parse_image_metadata(images: Any) -> Any:
    """Decode image metadata when stored as a serialized string."""
    if not isinstance(images, str):
        return images

    try:
        return json.loads(images)
    except json.JSONDecodeError:
        try:
            return ast.literal_eval(images)
        except (ValueError, SyntaxError):
            logger.warning("Skipping malformed image metadata.")
            return None


def is_valid_image_url(value: Any) -> bool:
    """Return whether a value is an HTTP or HTTPS URL."""
    if not isinstance(value, str) or not value.strip():
        return False

    try:
        parsed = urlsplit(value.strip())
        return parsed.scheme.lower() in {"http", "https"} and bool(parsed.netloc)
    except ValueError:
        return False


def first_valid_url(value: Any) -> str | None:
    """Return the first valid URL from a string or sequence."""
    candidates = value if isinstance(value, (list, tuple)) else [value]

    for candidate in candidates:
        if is_valid_image_url(candidate):
            return candidate.strip()

    return None


def extract_image_urls(images: Any) -> list[str]:
    """Extract image URLs, preferring hi_res and falling back to large.

    Each image record contributes at most one URL. A usable hi_res URL
    takes precedence. The large URL is used when hi_res is missing,
    empty, or invalid.
    """
    images = parse_image_metadata(images)

    if isinstance(images, dict):
        image_records = [images]
    elif isinstance(images, (list, tuple)):
        image_records = images
    else:
        return []

    urls: list[str] = []
    seen_urls: set[str] = set()

    for record in image_records:
        if not isinstance(record, dict):
            continue

        url = first_valid_url(record.get("hi_res"))

        if url is None:
            url = first_valid_url(record.get("large"))

        if url is not None and url not in seen_urls:
            urls.append(url)
            seen_urls.add(url)

    return urls


# ---------------------------------------------------------------------------
# Parquet loading
# ---------------------------------------------------------------------------


def load_image_entries(
    parquet_path: Path,
) -> list[dict[str, str]]:
    """Load at most two unique image URLs per parent_asin."""
    if not parquet_path.is_file():
        raise FileNotFoundError(f"Metadata Parquet file not found: {parquet_path}")

    parquet_file = pq.ParquetFile(parquet_path)
    available_columns = set(parquet_file.schema_arrow.names)

    required_columns = {"parent_asin", "images"}
    missing_columns = required_columns - available_columns

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {sorted(missing_columns)}. "
            f"Available columns: {sorted(available_columns)}"
        )

    entries: list[dict[str, str]] = []
    image_count_by_asin: dict[str, int] = {}
    seen_urls_by_asin: dict[str, set[str]] = {}

    for batch in parquet_file.iter_batches(
        batch_size=PARQUET_BATCH_SIZE,
        columns=["parent_asin", "images"],
    ):
        for record in batch.to_pylist():
            parent_asin = record.get("parent_asin")

            if parent_asin is None:
                continue

            asin = str(parent_asin).strip()
            if not asin:
                continue

            current_count = image_count_by_asin.get(asin, 0)
            if current_count >= MAX_IMAGES_PER_PRODUCT:
                continue

            seen_urls = seen_urls_by_asin.setdefault(asin, set())

            for url in extract_image_urls(record.get("images")):
                if url in seen_urls:
                    continue

                entries.append(
                    {
                        "parent_asin": asin,
                        "url": url,
                    }
                )
                seen_urls.add(url)
                current_count += 1
                image_count_by_asin[asin] = current_count

                if current_count >= MAX_IMAGES_PER_PRODUCT:
                    break

    if not entries:
        raise ValueError(
            f"No usable hi_res or large image URLs found in {parquet_path}"
        )

    logger.info(
        "Loaded %s images across %s products.",
        len(entries),
        len(image_count_by_asin),
    )
    return entries


# ---------------------------------------------------------------------------
# Persistent progress
# ---------------------------------------------------------------------------


def load_checkpoint(
    checkpoint_path: Path,
    source_path: Path,
) -> int:
    """Restore the last displayed image if the source is unchanged."""
    if not checkpoint_path.is_file():
        return 0

    try:
        checkpoint = json.loads(checkpoint_path.read_text(encoding="utf-8"))
        source_stat = source_path.stat()

        source_matches = (
            checkpoint.get("source_path") == str(source_path)
            and checkpoint.get("source_size") == source_stat.st_size
            and checkpoint.get("source_mtime_ns") == source_stat.st_mtime_ns
        )

        if source_matches:
            last_index = int(checkpoint.get("last_index", 0))
            return max(0, last_index)

        logger.warning(
            "Source file changed or checkpoint does not match. "
            "Starting from the first image."
        )

    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        logger.warning("Checkpoint is unreadable. Starting from the first image.")

    return 0


def save_checkpoint(index: int, source_path: Path) -> None:
    """Atomically persist the last displayed image index."""
    source_stat = source_path.stat()

    checkpoint = {
        "source_path": str(source_path),
        "source_size": source_stat.st_size,
        "source_mtime_ns": source_stat.st_mtime_ns,
        "last_index": index,
    }

    CHECKPOINT_PATH.parent.mkdir(parents=True, exist_ok=True)

    temporary_path = CHECKPOINT_PATH.with_suffix(".tmp")
    temporary_path.write_text(
        json.dumps(checkpoint, indent=2),
        encoding="utf-8",
    )
    temporary_path.replace(CHECKPOINT_PATH)


# ---------------------------------------------------------------------------
# Viewer
# ---------------------------------------------------------------------------


def launch_image_viewer() -> None:
    """Launch the two-second image viewer with Stop and Resume controls."""
    entries = load_image_entries(PARQUET_PATH)
    total_images = len(entries)

    def render_image(index: int) -> tuple[str, str, int]:
        """Render one image and return the next image index."""
        if not 0 <= index < total_images:
            raise IndexError(f"Image index out of range: {index}")

        entry = entries[index]
        save_checkpoint(index, PARQUET_PATH)

        image_url = html.escape(entry["url"], quote=True)
        image_markup = (
            '<div style="display:flex;justify-content:center;'
            'align-items:center;width:100%;height:75vh;">'
            f'<img src="{image_url}" '
            'style="max-width:100%;max-height:75vh;'
            'object-fit:contain;" />'
            "</div>"
        )

        return image_markup, entry["parent_asin"], index + 1

    def initialize() -> tuple[str, str, int, Any]:
        """Restore the last displayed image and start playback."""
        last_index = load_checkpoint(CHECKPOINT_PATH, PARQUET_PATH)
        last_index = min(last_index, total_images - 1)

        image_markup, asin, next_index = render_image(last_index)

        return (
            image_markup,
            asin,
            next_index,
            gr.update(active=True),
        )

    def advance(next_index: int) -> tuple[Any, Any, int, Any]:
        """Advance to the next image or stop at the end."""
        if next_index >= total_images:
            return (
                gr.skip(),
                gr.skip(),
                next_index,
                gr.update(active=False),
            )

        image_markup, asin, updated_index = render_image(next_index)

        return (
            image_markup,
            asin,
            updated_index,
            gr.update(active=True),
        )

    def stop_playback() -> Any:
        """Pause playback without changing the displayed image."""
        return gr.update(active=False)

    def resume_playback() -> Any:
        """Resume playback from the next image."""
        return gr.update(active=True)

    with gr.Blocks() as app:
        image = gr.HTML()
        parent_asin = gr.Textbox(
            show_label=False,
            interactive=False,
        )

        with gr.Row():
            stop_button = gr.Button("Stop")
            resume_button = gr.Button("Resume")

        next_index = gr.State(0)
        timer = gr.Timer(
            value=IMAGE_INTERVAL_SECONDS,
            active=False,
        )

        app.load(
            fn=initialize,
            inputs=None,
            outputs=[image, parent_asin, next_index, timer],
        )

        timer.tick(
            fn=advance,
            inputs=[next_index],
            outputs=[image, parent_asin, next_index, timer],
            queue=False,
        )

        stop_button.click(
            fn=stop_playback,
            inputs=None,
            outputs=[timer],
            queue=False,
        )

        resume_button.click(
            fn=resume_playback,
            inputs=None,
            outputs=[timer],
            queue=False,
        )

    app.launch()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main() -> None:
    """Configure logging and launch the image viewer."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )
    launch_image_viewer()


if __name__ == "__main__":
    main()
