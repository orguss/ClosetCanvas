"""
============================================================
create_processed_review_v1.py
------------------------------------------------------------
Purpose:
Create Closet Canvas Processed Review v1 from the raw review
Parquet file, validating product references against Processed
Metadata v1.
------------------------------------------------------------
Usage:
> uv run --package closet-pipeline --extra data python pipeline/scripts/processed_data/create_processed_review_v1.py
------------------------------------------------------------
Functionality:
- Retain `user_id`, `parent_asin`, `rating`, and `timestamp`.
- Validate every review product against Processed Metadata v1.
- Preserve repeated user-product interactions and all users.
- Preserve fractional ratings without rounding or normalization.
- Preserve original timestamp values without unit conversion.
- Process the source Parquet file in batches.
- Print a detailed transformation report directly to the terminal.
------------------------------------------------------------
Note:
- Both input files are read-only.
- The metadata input must be created by
  `create_processed_metadata_v1.py`.
- `parent_asin` is the product key. `asin` is excluded.
- Review title and review text are excluded from this processed
  interaction dataset. They remain in raw data.
- Repeated `(user_id, parent_asin)` records are preserved.
  This script does not aggregate or deduplicate interactions.
- All users are retained, including users with one interaction.
- Ratings must be numeric, finite, and within [1, 5].
- Timestamps must be non-null integers. Their units are not changed.
- Invalid required values or unknown product IDs cause the run
  to fail. The script does not silently discard rows.
- No Markdown or other report file is created.
============================================================
"""

import argparse
import math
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
    "user_id",
    "parent_asin",
    "rating",
    "timestamp",
]

REQUIRED_REVIEW_COLUMNS = set(OUTPUT_COLUMNS)

DEFAULT_METADATA_INPUT = Path("data/processed/processed_metadata_v1.parquet")

DEFAULT_OUTPUT = Path("data/processed/processed_reviews_v1.parquet")

DEFAULT_BATCH_SIZE = 50_000
DEFAULT_VALUE_PREVIEW_LENGTH = 240


# ============================================================
# VALUE VALIDATION
# ============================================================


def is_nonempty_string(value: Any) -> bool:
    """Return True when a value is a nonblank string."""
    return isinstance(value, str) and bool(value.strip())


def parse_rating(value: Any, row_number: int) -> float:
    """Validate and convert a rating to float without rounding."""

    if value is None or isinstance(value, bool):
        raise ValueError(f"Missing or invalid rating at source row {row_number:,}.")

    try:
        rating = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(
            f"Non-numeric rating at source row {row_number:,}: {value!r}."
        ) from exc

    if not math.isfinite(rating) or not 1.0 <= rating <= 5.0:
        raise ValueError(
            f"Rating outside the valid inclusive range [1, 5] "
            f"at source row {row_number:,}: {value!r}."
        )

    return rating


def parse_timestamp(value: Any, row_number: int) -> int:
    """Validate an integer timestamp and preserve its original value."""

    if value is None or isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(
            f"Timestamp must be a non-null integer at source row "
            f"{row_number:,}. Found {value!r}."
        )

    if not -(2**63) <= value < 2**63:
        raise ValueError(f"Timestamp is outside the int64 range at row {row_number:,}.")

    return value


def value_preview(
    value: Any,
    max_length: int = DEFAULT_VALUE_PREVIEW_LENGTH,
) -> str:
    """Render a compact, readable preview for terminal output."""

    import json

    try:
        rendered = json.dumps(
            value,
            ensure_ascii=False,
            default=str,
        )
    except (TypeError, ValueError):
        rendered = repr(value)

    rendered = rendered.replace("\r", " ").replace("\n", " ")

    if len(rendered) > max_length:
        return rendered[: max_length - 3] + "..."

    return rendered


# ============================================================
# PRODUCT REFERENCE INDEX
# ============================================================


def build_product_index(
    metadata_path: Path,
    connection: sqlite3.Connection,
    batch_size: int,
) -> int:
    """
    Load metadata parent_asin values into a disk-backed SQLite index.

    This avoids holding millions of product identifiers in Python
    memory while validating the review dataset.
    """

    if not metadata_path.is_file():
        raise FileNotFoundError(f"Processed metadata file not found: {metadata_path}")

    metadata_file = pq.ParquetFile(str(metadata_path))

    if "parent_asin" not in metadata_file.schema_arrow.names:
        raise ValueError(
            "Processed metadata is missing the required parent_asin column."
        )

    metadata_rows = 0

    for batch_number, batch in enumerate(
        metadata_file.iter_batches(
            batch_size=batch_size,
            columns=["parent_asin"],
        ),
        start=1,
    ):
        identifiers = batch.column(0).to_pylist()
        rows = []

        for parent_asin in identifiers:
            metadata_rows += 1

            if not is_nonempty_string(parent_asin):
                raise ValueError(
                    f"Null or blank parent_asin in processed metadata "
                    f"at row {metadata_rows:,}."
                )

            rows.append((parent_asin,))

        try:
            connection.executemany(
                "INSERT INTO product_ids (parent_asin) VALUES (?)",
                rows,
            )
            connection.commit()

        except sqlite3.IntegrityError as exc:
            connection.rollback()

            raise ValueError(
                "Processed metadata contains duplicate parent_asin values. "
                "Resolve metadata uniqueness before processing reviews."
            ) from exc

        print(f"Metadata index batch {batch_number:,}: indexed={len(rows):,}")

    return metadata_rows


def find_unknown_products(
    connection: sqlite3.Connection,
    parent_asin_values: list[str],
) -> list[str]:
    """Return review product IDs absent from processed metadata."""

    distinct_ids = set(parent_asin_values)

    connection.executemany(
        "INSERT OR IGNORE INTO batch_product_ids (parent_asin) VALUES (?)",
        ((value,) for value in distinct_ids),
    )

    unknown = [
        row[0]
        for row in connection.execute(
            """
            SELECT b.parent_asin
            FROM batch_product_ids AS b
            LEFT JOIN product_ids AS p
                ON p.parent_asin = b.parent_asin
            WHERE p.parent_asin IS NULL
            LIMIT 20
            """
        )
    ]

    connection.execute("DELETE FROM batch_product_ids")
    connection.commit()

    return unknown


# ============================================================
# TERMINAL REPORT
# ============================================================


def print_terminal_report(
    review_input_path: Path,
    metadata_input_path: Path,
    output_path: Path,
    input_rows: int,
    output_rows: int,
    metadata_products: int,
    dropped_columns: list[str],
    batch_size: int,
) -> None:
    """Print the detailed transformation report to stdout."""

    print("\n" + "=" * 80)
    print("PROCESSED REVIEW V1: DETAILED TRANSFORMATION REPORT")
    print("=" * 80)

    print(f"Review input:                {review_input_path}")
    print(f"Metadata reference:          {metadata_input_path}")
    print(f"Output file:                 {output_path}")
    print(f"Batch size:                  {batch_size:,}")
    print("Report destination:          Terminal only")

    print("\n1. RECORD COUNTS")
    print("-" * 80)

    print(f"Input review records:        {input_rows:,}")
    print(f"Output interaction records:  {output_rows:,}")
    print(f"Records removed:             {input_rows - output_rows:,}")
    print(f"Metadata products indexed:   {metadata_products:,}")

    print("\n2. TRANSFORMATION RESULTS")
    print("-" * 80)

    print("All input review records were retained.")
    print("Repeated user-product interactions were preserved.")
    print("Fractional ratings were preserved without rounding.")
    print("Original timestamp values were preserved without unit conversion.")
    print("Every review parent_asin was validated against processed metadata.")

    print("\n3. SOURCE COLUMNS EXCLUDED")
    print("-" * 80)

    if dropped_columns:
        for column in dropped_columns:
            print(f"- {column}")
    else:
        print("No additional source columns were present.")

    print("\n4. OUTPUT COLUMNS")
    print("-" * 80)

    for index, column in enumerate(OUTPUT_COLUMNS, start=1):
        print(f"{index:>3}. {column}")

    print("\n5. VALIDATION NOTES")
    print("-" * 80)

    print("- Both source files were read-only.")
    print("- user_id and parent_asin are non-null, nonblank strings.")
    print("- Every parent_asin exists in Processed Metadata v1.")
    print("- Ratings are finite numeric values within [1, 5].")
    print("- Ratings are stored as float64 without rounding.")
    print("- Timestamps are stored as int64 without unit conversion.")
    print("- Repeated interactions and one-interaction users are retained.")
    print("- asin, review title, and review text are excluded.")
    print("- Output row count, column names, and data types were validated.")
    print("- No Markdown or other report file was created.")

    print("\n6. FINAL RESULT")
    print("-" * 80)

    print(
        f"SUCCESS: Processed Review v1 contains {output_rows:,} "
        f"interaction records and {len(OUTPUT_COLUMNS)} columns."
    )

    print("=" * 80)


# ============================================================
# TRANSFORMATION
# ============================================================


def create_processed_review_v1(
    review_input_path: Path,
    metadata_input_path: Path,
    output_path: Path,
    batch_size: int,
) -> dict:
    """Create the processed interaction Parquet file in batches."""

    review_input_path = review_input_path.expanduser().resolve()
    metadata_input_path = metadata_input_path.expanduser().resolve()
    output_path = output_path.expanduser().resolve()

    if not review_input_path.is_file():
        raise FileNotFoundError(f"Raw review file not found: {review_input_path}")

    if not metadata_input_path.is_file():
        raise FileNotFoundError(
            f"Processed metadata file not found: {metadata_input_path}"
        )

    if output_path in {review_input_path, metadata_input_path}:
        raise ValueError("Output path must differ from both input paths.")

    if batch_size < 1:
        raise ValueError("Batch size must be at least 1.")

    review_file = pq.ParquetFile(str(review_input_path))
    review_columns = review_file.schema_arrow.names

    missing_columns = REQUIRED_REVIEW_COLUMNS - set(review_columns)

    if missing_columns:
        raise ValueError(
            "Raw review file is missing required column(s): "
            + ", ".join(sorted(missing_columns))
        )

    output_schema = pa.schema(
        [
            pa.field("user_id", pa.string()),
            pa.field("parent_asin", pa.string()),
            pa.field("rating", pa.float64()),
            pa.field("timestamp", pa.int64()),
        ],
        metadata=review_file.schema_arrow.metadata,
    )

    dropped_columns = [
        column for column in review_columns if column not in OUTPUT_COLUMNS
    ]

    output_path.parent.mkdir(parents=True, exist_ok=True)

    temporary_output = output_path.with_suffix(output_path.suffix + ".tmp")

    if temporary_output.exists():
        temporary_output.unlink()

    # Create a temporary disk-backed database for product validation.
    with tempfile.NamedTemporaryFile(
        prefix="cc_processed_review_",
        suffix=".sqlite",
        delete=False,
    ) as temp_db:
        database_path = Path(temp_db.name)

    connection = sqlite3.connect(database_path)

    connection.execute("CREATE TABLE product_ids (parent_asin TEXT PRIMARY KEY)")

    connection.execute("CREATE TABLE batch_product_ids (parent_asin TEXT PRIMARY KEY)")

    input_rows = 0
    output_rows = 0
    metadata_products = 0

    print("=" * 80)
    print("CLOSET CANVAS: CREATE PROCESSED REVIEW V1")
    print("=" * 80)

    print(f"Review input: {review_input_path}")
    print(f"Metadata:     {metadata_input_path}")
    print(f"Output:       {output_path}")
    print(f"Batch size:   {batch_size:,}")
    print("Report:       terminal output only")

    print("\nBuilding processed metadata product index...")

    try:
        metadata_products = build_product_index(
            metadata_path=metadata_input_path,
            connection=connection,
            batch_size=batch_size,
        )

        print(f"\nIndexed {metadata_products:,} products.")
        print("\nStarting review batch processing...")

        with pq.ParquetWriter(
            str(temporary_output),
            output_schema,
            compression="zstd",
        ) as writer:
            for batch_number, batch in enumerate(
                review_file.iter_batches(
                    batch_size=batch_size,
                    columns=OUTPUT_COLUMNS,
                ),
                start=1,
            ):
                row_count = batch.num_rows
                first_row = input_rows + 1

                input_rows += row_count

                values = {
                    name: batch.column(batch.schema.get_field_index(name)).to_pylist()
                    for name in OUTPUT_COLUMNS
                }

                data = {name: [] for name in OUTPUT_COLUMNS}

                for offset in range(row_count):
                    row_number = first_row + offset

                    user_id = values["user_id"][offset]
                    parent_asin = values["parent_asin"][offset]

                    if not is_nonempty_string(user_id):
                        raise ValueError(
                            f"Missing or blank user_id at source row {row_number:,}."
                        )

                    if not is_nonempty_string(parent_asin):
                        raise ValueError(
                            f"Missing or blank parent_asin at source row "
                            f"{row_number:,}."
                        )

                    rating = parse_rating(
                        values["rating"][offset],
                        row_number,
                    )

                    timestamp = parse_timestamp(
                        values["timestamp"][offset],
                        row_number,
                    )

                    data["user_id"].append(user_id)
                    data["parent_asin"].append(parent_asin)
                    data["rating"].append(rating)
                    data["timestamp"].append(timestamp)

                # Validate every distinct product in this review batch.
                unknown_products = find_unknown_products(
                    connection=connection,
                    parent_asin_values=data["parent_asin"],
                )

                if unknown_products:
                    preview = ", ".join(repr(value) for value in unknown_products)

                    raise ValueError(
                        "Review records reference parent_asin values absent "
                        "from Processed Metadata v1. First missing values: "
                        f"{preview}. Confirm both inputs use the same "
                        "accepted clothing catalogue."
                    )

                output_batch = pa.RecordBatch.from_pydict(
                    data,
                    schema=output_schema,
                )

                writer.write_batch(output_batch)

                output_rows += output_batch.num_rows

                print(
                    f"Batch {batch_number:,}: "
                    f"input={row_count:,}, "
                    f"written={output_batch.num_rows:,}"
                )

        # Replace the final output only after successful writing.
        temporary_output.replace(output_path)

    except Exception:
        if temporary_output.exists():
            temporary_output.unlink()
        raise

    finally:
        connection.close()

        if database_path.exists():
            database_path.unlink()

    # --------------------------------------------------------
    # OUTPUT VALIDATION
    # --------------------------------------------------------

    output_file = pq.ParquetFile(str(output_path))

    actual_rows = output_file.metadata.num_rows
    actual_columns = output_file.schema_arrow.names

    if actual_rows != output_rows or actual_rows != input_rows:
        raise RuntimeError(
            f"Output row-count validation failed. "
            f"Input={input_rows:,}, "
            f"written={output_rows:,}, "
            f"output={actual_rows:,}."
        )

    if actual_columns != OUTPUT_COLUMNS:
        raise RuntimeError(
            f"Output column validation failed. "
            f"Expected {OUTPUT_COLUMNS}, found {actual_columns}."
        )

    expected_types = {
        "user_id": pa.string(),
        "parent_asin": pa.string(),
        "rating": pa.float64(),
        "timestamp": pa.int64(),
    }

    for column, expected_type in expected_types.items():
        actual_type = output_file.schema_arrow.field(column).type

        if actual_type != expected_type:
            raise RuntimeError(
                f"Output type validation failed for {column}: "
                f"expected {expected_type}, found {actual_type}."
            )

    result = {
        "review_input_path": str(review_input_path),
        "metadata_input_path": str(metadata_input_path),
        "output_path": str(output_path),
        "input_rows": input_rows,
        "output_rows": output_rows,
        "metadata_products": metadata_products,
        "dropped_columns": dropped_columns,
        "output_columns": OUTPUT_COLUMNS,
    }

    print_terminal_report(
        review_input_path=review_input_path,
        metadata_input_path=metadata_input_path,
        output_path=output_path,
        input_rows=input_rows,
        output_rows=output_rows,
        metadata_products=metadata_products,
        dropped_columns=dropped_columns,
        batch_size=batch_size,
    )

    return result


# ============================================================
# MAIN
# ============================================================


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Create Closet Canvas Processed Review v1, retaining "
            "validated user-product ratings and timestamps."
        )
    )

    parser.add_argument(
        "input",
        nargs="?",
        default=None,
        help="Path to the raw review Parquet file.",
    )

    parser.add_argument(
        "--metadata",
        default=str(DEFAULT_METADATA_INPUT),
        help=(f"Processed Metadata v1 path (default: {DEFAULT_METADATA_INPUT})."),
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
        help=f"Rows per batch (default: {DEFAULT_BATCH_SIZE:,}).",
    )

    args = parser.parse_args()

    review_input_value = args.input

    if not review_input_value:
        review_input_value = input("Enter the raw review Parquet file path: ").strip()

    if not review_input_value:
        print(
            "ERROR: No review input path was provided.",
            file=sys.stderr,
        )
        sys.exit(1)

    metadata_input_value = args.metadata

    if not metadata_input_value:
        metadata_input_value = input(
            "Enter the Processed Metadata v1 Parquet file path: "
        ).strip()

    if not metadata_input_value:
        print(
            "ERROR: No metadata input path was provided.",
            file=sys.stderr,
        )
        sys.exit(1)

    try:
        create_processed_review_v1(
            review_input_path=Path(review_input_value),
            metadata_input_path=Path(metadata_input_value),
            output_path=Path(args.output),
            batch_size=args.batch_size,
        )

    except Exception as exc:
        print(
            f"\nERROR: Processed Review v1 transformation failed: {exc}",
            file=sys.stderr,
        )
        sys.exit(1)


if __name__ == "__main__":
    main()
