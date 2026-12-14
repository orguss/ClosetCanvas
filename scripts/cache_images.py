"""One-off: download the catalog's main product images to data/images/.

Run: uv run --locked python scripts/cache_images.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

import polars as pl

from closet_canvas.rl_recommender.image_cache import cache_images, items_from_metadata

DEFAULT_CATALOG = Path("data/embeddings/embeddinggemma2_1k_v1/product_catalog.parquet")
DEFAULT_OUT = Path("data/images")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=Path, default=DEFAULT_CATALOG)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--retries", type=int, default=3)
    args = parser.parse_args(argv)

    rows = pl.read_parquet(
        args.catalog, columns=["parent_asin", "main_image_url"]
    ).to_dicts()
    report = cache_images(
        items_from_metadata(rows),
        args.out,
        retries=args.retries,
    )
    print(
        f"downloaded={len(report.downloaded)} reused={len(report.reused)} "
        f"failed={len(report.failed)} (see {args.out / 'failures.jsonl'} if any)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
