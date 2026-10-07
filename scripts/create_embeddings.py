"""Generate multimodal embeddings for processed size records."""

import argparse
import json
from pathlib import Path
from typing import Any

from app.services.embedding import (
    DEFAULT_EMBEDDING_API_URL,
    create_embeddings,
)


def _load_records(path: Path) -> list[dict[str, Any]]:
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return []
    if path.suffix.lower() == ".jsonl":
        return [json.loads(line) for line in text.splitlines() if line.strip()]

    data = json.loads(text)
    if not isinstance(data, list) or not all(isinstance(item, dict) for item in data):
        raise ValueError("Input must be a JSON array or JSONL records of JSON objects")
    return data


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Create image + metadata + size embeddings with EmbeddingGemma 2."
    )
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--api-url", default=DEFAULT_EMBEDDING_API_URL)
    parser.add_argument(
        "--dimensions",
        type=int,
        default=256,
        choices=(128, 256, 512, 768),
    )
    parser.add_argument("--timeout", type=float, default=60)
    args = parser.parse_args()

    records = _load_records(args.input)
    embedded = create_embeddings(
        records,
        api_url=args.api_url,
        dimensions=args.dimensions,
        timeout=args.timeout,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(embedded, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"Wrote {len(embedded)} embeddings to {args.output}")


if __name__ == "__main__":
    main()
