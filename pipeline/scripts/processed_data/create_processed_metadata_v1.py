"""
============================================================
create_processed_metadata_v1.py
------------------------------------------------------------
Purpose:
Create Closet Canvas Processed Metadata v1 from the
classified clothing metadata Parquet file.
------------------------------------------------------------
Usage:
> uv run --package closet-pipeline --extra data python pipeline/scripts/processed_data/create_processed_metadata_v1.py
------------------------------------------------------------
Functionality:
- Retain one record per `parent_asin`.
- Retain the product fields required by the Closet Canvas
  processed metadata schema.
- Convert the source `features` values into `features_text`.
- Preserve the original `images` and `categories` values.
- Retain the assigned `clothing_type`.
- Validate required values and enforce unique `parent_asin`
  values without silently dropping duplicate products.
- Process the source Parquet file in batches.
- Print a detailed transformation report directly to the
  terminal.
------------------------------------------------------------
Note:
- The source file is read-only and is never modified.
- The input must contain clothing records that have already
  passed the raw-data classification and image-quality stages.
- `clothing_type` must already be present in the input file.
  This script does not classify products.
- `features_text` joins non-empty feature values with newline
  separators. It does not rewrite or summarize feature text.
- The output contains one product row per `parent_asin`.
- Duplicate `parent_asin` values cause the run to fail. The
  script does not choose an arbitrary record or deduplicate.
- Original `features` is replaced by `features_text`.
- The output contains only the configured processed fields.
- No Markdown or other report file is created.
============================================================
"""

import argparse
import json
import sqlite3
import sys
import tempfile
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

# ============================================================
# CONFIGURATION
# ============================================================

OUTPUT_COLUMNS = [
    "parent_asin",
    "title",
    "features_text",
    "images",
    "categories",
    "clothing_type",
]

REQUIRED_INPUT_COLUMNS = {
    "parent_asin",
    "title",
    "features",
    "images",
    "categories",
    "clothing_type",
}

DEFAULT_OUTPUT = Path("data/processed/processed_metadata_v1.parquet")
DEFAULT_BATCH_SIZE = 50_000
DEFAULT_VALUE_PREVIEW_LENGTH = 240


# ============================================================
# VALUE TRANSFORMATION
# ============================================================


def is_nonempty_string(value: Any) -> bool:
    """Return True when a value is a nonblank string."""
    return isinstance(value, str) and bool(value.strip())


def feature_value_to_text(value: Any) -> str:
    """
    Convert a source features value into readable text.

    Feature elements are preserved in their original wording.
    Empty or null elements are ignored. Nested values are
    serialized as JSON rather than silently discarded.
    """
    if value is None:
        return ""

    if isinstance(value, str):
        return value.strip()

    if isinstance(value, (list, tuple)):
        parts = []
        for item in value:
            text = feature_value_to_text(item)
            if text:
                parts.append(text)
        return "\n".join(parts)

    if isinstance(value, dict):
        return json.dumps(value, ensure_ascii=False, default=str)

    return str(value).strip()


def value_preview(
    value: Any,
    max_length: int = DEFAULT_VALUE_PREVIEW_LENGTH,
) -> str:
    """Render a compact, readable preview for terminal output."""
    try:
        rendered = json.dumps(value, ensure_ascii=False, default=str)
    except (TypeError, ValueError):
        rendered = repr(value)

    rendered = rendered.replace("\r", " ").replace("\n", " ")
    if len(rendered) > max_length:
        return rendered[: max_length - 3] + "..."
    return rendered


# ============================================================
# TERMINAL REPORT
# ============================================================


def print_terminal_report(
    input_path: Path,
    output_path: Path,
    input_rows: int,
    output_rows: int,
    empty_features: int,
    dropped_columns: list[str],
    output_columns: list[str],
    batch_size: int,
) -> None:
    """Print the detailed transformation report to stdout."""
    removal_pct = (input_rows - output_rows) / input_rows * 100 if input_rows else 0.0

    print("\n" + "=" * 80)
    print("PROCESSED METADATA V1: DETAILED TRANSFORMATION REPORT")
    print("=" * 80)
    print(f"Input file:                  {input_path}")
    print(f"Output file:                 {output_path}")
    print(f"Batch size:                  {batch_size:,}")
    print("Report destination:          Terminal only (no report file created)")

    print("\n1. RECORD COUNTS")
    print("-" * 80)
    print(f"Input records:               {input_rows:,}")
    print(f"Output records:              {output_rows:,}")
    print(f"Records removed:             {input_rows - output_rows:,}")
    print(f"Record removal rate:         {removal_pct:.4f}%")

    print("\n2. TRANSFORMATION RESULTS")
    print("-" * 80)
    print(f"Records with empty features: {empty_features:,}")
    print("Empty features are retained as empty strings.")
    print("No product records are removed by this transformation.")

    print("\n3. SOURCE COLUMNS EXCLUDED")
    print("-" * 80)
    if dropped_columns:
        for column in dropped_columns:
            print(f"- {column}")
    else:
        print("No additional source columns were present.")

    print("\n4. OUTPUT COLUMNS")
    print("-" * 80)
    print(f"Output column count: {len(output_columns)}")
    for index, column in enumerate(output_columns, start=1):
        print(f"{index:>3}. {column}")

    print("\n5. VALIDATION NOTES")
    print("-" * 80)
    print("- The source Parquet file was not modified.")
    print("- Every output `parent_asin` is non-null and nonblank.")
    print("- `parent_asin` uniqueness was checked across the full input.")
    print("- Every output title and clothing_type is non-null and nonblank.")
    print("- Original images and categories values were preserved.")
    print("- Source features were converted to newline-separated features_text.")
    print("- Empty features values were retained as empty strings.")
    print("- No product records were silently deduplicated or discarded.")
    print("- Output row count, column names, and schema were checked after writing.")
    print("- No Markdown or other report file was created.")

    print("\n6. FINAL RESULT")
    print("-" * 80)
    print(
        f"SUCCESS: Processed Metadata v1 contains {output_rows:,} products "
        f"and {len(output_columns)} columns."
    )
    print("=" * 80)


# ============================================================
# TRANSFORMATION
# ============================================================


def create_processed_metadata_v1(
    input_path: Path,
    output_path: Path,
    batch_size: int,
) -> dict:
    """Create the processed metadata Parquet file in batches."""

    input_path = input_path.expanduser().resolve()
    output_path = output_path.expanduser().resolve()

    if not input_path.is_file():
        raise FileNotFoundError(f"Input Parquet file not found: {input_path}")

    if input_path == output_path:
        raise ValueError(
            "Input and output paths must differ. The source must remain unchanged."
        )

    if batch_size < 1:
        raise ValueError("Batch size must be at least 1.")

    parquet_file = pq.ParquetFile(str(input_path))
    input_schema = parquet_file.schema_arrow
    input_columns = list(input_schema.names)

    missing_columns = REQUIRED_INPUT_COLUMNS - set(input_columns)
    if missing_columns:
        raise ValueError(
            "The input file is missing required column(s): "
            + ", ".join(sorted(missing_columns))
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)

    output_schema = pa.schema(
        [
            pa.field("parent_asin", pa.string()),
            pa.field("title", input_schema.field("title").type),
            pa.field("features_text", pa.string()),
            pa.field("images", input_schema.field("images").type),
            pa.field("categories", input_schema.field("categories").type),
            pa.field("clothing_type", input_schema.field("clothing_type").type),
        ],
        metadata=input_schema.metadata,
    )

    dropped_columns = [
        column
        for column in input_columns
        if column
        not in {
            "parent_asin",
            "title",
            "features",
            "images",
            "categories",
            "clothing_type",
        }
    ]

    temporary_output = output_path.with_suffix(output_path.suffix + ".tmp")
    if temporary_output.exists():
        temporary_output.unlink()

    input_rows = 0
    output_rows = 0
    empty_features = 0

    # SQLite provides a disk-backed uniqueness check. This avoids
    # holding millions of product identifiers in Python memory.
    with tempfile.NamedTemporaryFile(
        prefix="cc_processed_metadata_",
        suffix=".sqlite",
        delete=False,
    ) as temp_db:
        database_path = Path(temp_db.name)

    connection = sqlite3.connect(database_path)
    connection.execute("CREATE TABLE product_ids (parent_asin TEXT PRIMARY KEY)")

    print("=" * 80)
    print("CLOSET CANVAS: CREATE PROCESSED METADATA V1")
    print("=" * 80)
    print(f"Input:      {input_path}")
    print(f"Output:     {output_path}")
    print(f"Batch size: {batch_size:,}")
    print("Report:     terminal output only")
    print("\nStarting batch processing...")

    try:
        with pq.ParquetWriter(
            str(temporary_output),
            output_schema,
            compression="zstd",
        ) as writer:
            for batch_number, batch in enumerate(
                parquet_file.iter_batches(
                    batch_size=batch_size,
                    columns=[
                        "parent_asin",
                        "title",
                        "features",
                        "images",
                        "categories",
                        "clothing_type",
                    ],
                ),
                start=1,
            ):
                row_count = batch.num_rows
                input_rows += row_count

                values = {
                    name: batch.column(batch.schema.get_field_index(name)).to_pylist()
                    for name in (
                        "parent_asin",
                        "title",
                        "features",
                        "images",
                        "categories",
                        "clothing_type",
                    )
                }

                output_data = {
                    "parent_asin": [],
                    "title": [],
                    "features_text": [],
                    "images": [],
                    "categories": [],
                    "clothing_type": [],
                }

                identifiers_to_insert = []

                for offset in range(row_count):
                    parent_asin = values["parent_asin"][offset]
                    title = values["title"][offset]
                    clothing_type = values["clothing_type"][offset]

                    if not is_nonempty_string(parent_asin):
                        raise ValueError(
                            f"Invalid parent_asin at source row "
                            f"{input_rows - row_count + offset + 1:,}: "
                            f"{value_preview(parent_asin)}"
                        )

                    if not is_nonempty_string(title):
                        title = ""

                    if not is_nonempty_string(clothing_type):
                        raise ValueError(
                            f"Missing or blank clothing_type for parent_asin "
                            f"{parent_asin!r} at source row "
                            f"{input_rows - row_count + offset + 1:,}."
                        )

                    features_text = feature_value_to_text(values["features"][offset])
                    if not features_text:
                        empty_features += 1

                    identifiers_to_insert.append((parent_asin,))
                    output_data["parent_asin"].append(parent_asin)
                    output_data["title"].append(title)
                    output_data["features_text"].append(features_text)
                    output_data["images"].append(values["images"][offset])
                    output_data["categories"].append(values["categories"][offset])
                    output_data["clothing_type"].append(clothing_type)

                try:
                    connection.executemany(
                        "INSERT INTO product_ids (parent_asin) VALUES (?)",
                        identifiers_to_insert,
                    )
                    connection.commit()
                except sqlite3.IntegrityError as exc:
                    connection.rollback()
                    raise ValueError(
                        "Duplicate parent_asin detected. Processed metadata "
                        "requires exactly one record per parent_asin. No "
                        "deduplication was performed."
                    ) from exc

                output_batch = pa.RecordBatch.from_pydict(
                    output_data,
                    schema=output_schema,
                )
                writer.write_batch(output_batch)
                output_rows += output_batch.num_rows

                print(
                    f"Batch {batch_number:,}: "
                    f"input={row_count:,}, written={output_batch.num_rows:,}"
                )

        temporary_output.replace(output_path)

    except Exception:
        if temporary_output.exists():
            temporary_output.unlink()
        raise

    finally:
        connection.close()
        if database_path.exists():
            database_path.unlink()

    # Reopen the output and validate its structural properties.
    output_file = pq.ParquetFile(str(output_path))
    actual_output_rows = output_file.metadata.num_rows
    actual_output_columns = output_file.schema_arrow.names

    if actual_output_rows != output_rows:
        raise RuntimeError(
            f"Output row-count validation failed: expected {output_rows:,}, "
            f"found {actual_output_rows:,}."
        )

    if actual_output_columns != OUTPUT_COLUMNS:
        raise RuntimeError(
            "Output column validation failed. "
            f"Expected {OUTPUT_COLUMNS}, found {actual_output_columns}."
        )

    if actual_output_rows != input_rows:
        raise RuntimeError(
            "Output row count differs from input. This transformation "
            "must preserve every accepted input product."
        )

    result = {
        "input_path": str(input_path),
        "output_path": str(output_path),
        "input_rows": input_rows,
        "output_rows": output_rows,
        "empty_features": empty_features,
        "dropped_columns": dropped_columns,
        "output_columns": OUTPUT_COLUMNS,
    }

    print_terminal_report(
        input_path=input_path,
        output_path=output_path,
        input_rows=input_rows,
        output_rows=output_rows,
        empty_features=empty_features,
        dropped_columns=dropped_columns,
        output_columns=OUTPUT_COLUMNS,
        batch_size=batch_size,
    )

    return result


# ============================================================
# MAIN
# ============================================================


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Create Closet Canvas Processed Metadata v1 with one "
            "record per parent_asin and the configured processed fields."
        )
    )
    parser.add_argument(
        "input",
        nargs="?",
        help="Path to the classified clothing metadata Parquet file.",
    )
    parser.add_argument(
        "--output",
        default=str(DEFAULT_OUTPUT),
        help=f"Output Parquet path (default: {DEFAULT_OUTPUT}).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
        help=f"Rows per processing batch (default: {DEFAULT_BATCH_SIZE:,}).",
    )

    args = parser.parse_args()

    input_value = args.input
    if not input_value:
        input_value = input(
            "Enter the classified clothing metadata Parquet file path: "
        ).strip()

    if not input_value:
        print("ERROR: No input path was provided.", file=sys.stderr)
        sys.exit(1)

    try:
        create_processed_metadata_v1(
            input_path=Path(input_value),
            output_path=Path(args.output),
            batch_size=args.batch_size,
        )
    except Exception as exc:
        print(
            f"\nERROR: Processed Metadata v1 transformation failed: {exc}",
            file=sys.stderr,
        )
        sys.exit(1)


if __name__ == "__main__":
    main()
