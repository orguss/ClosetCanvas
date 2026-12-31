"""
============================================================
create_raw_metadata_v1.py
------------------------------------------------------------
Purpose:
Create Closet Canvas Raw Metadata v1 from the source product
metadata Parquet file.
------------------------------------------------------------
Usage:
> uv run --package closet-pipeline --extra data python pipeline/scripts/raw_data/create_raw_metadata_v1.py
------------------------------------------------------------
Functionality:
- Inspect every record's `images` and `parent_asin` values.
- Remove a record if `images` has no usable HTTP(S) image
  URL.
- Remove a record if `parent_asin` is null, empty, or
  whitespace.
- Remove the `price`, `videos`, `bought_together`,
  `subtitle`, and `author` columns from the output.
- Preserve all other columns and their source values.
- Print a detailed transformation report directly to the
  terminal.
- Display removed-record details, with a configurable output
  limit.
------------------------------------------------------------
Note:
- The source file is read-only and is never modified.
- A record with both invalid `images` and invalid
  `parent_asin` is counted once in the total removed count.
- Image validation checks for at least one non-empty HTTP(S)
  URL anywhere inside the nested `images` value.
- A failed/missing image URL does not prove that a product
  is not clothing. This script only performs the requested
  structural data-quality filter, not clothing
  classification.
============================================================
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import pyarrow as pa
import pyarrow.parquet as pq

# ============================================================
# CONFIGURATION
# ============================================================

COLUMNS_TO_REMOVE = {
    "price",
    "videos",
    "bought_together",
    "subtitle",
    "author",
}

REQUIRED_COLUMNS = {"images", "parent_asin"}
DEFAULT_OUTPUT = Path("data/raw/raw_metadata_v1.parquet")
DEFAULT_MAX_REMOVED_DETAILS = 100
DEFAULT_VALUE_PREVIEW_LENGTH = 240
DEFAULT_BATCH_SIZE = 50_000


# ============================================================
# VALUE VALIDATION
# ============================================================


def is_nonempty_parent_asin(value: Any) -> bool:
    """Return True when parent_asin contains a nonblank value."""
    if value is None:
        return False

    if isinstance(value, str):
        return bool(value.strip())

    # Parent ASIN is expected to be a string. Treat other non-null
    # values as present, but report schema anomalies separately
    # only if they are encountered during a future validation pass.
    return bool(str(value).strip())


def is_http_url(value: Any) -> bool:
    """Return True only for a nonempty HTTP(S) URL with a host."""
    if not isinstance(value, str):
        return False

    candidate = value.strip()
    if not candidate:
        return False

    try:
        parsed = urlparse(candidate)
    except ValueError:
        return False

    return parsed.scheme.lower() in {"http", "https"} and bool(parsed.netloc)


def contains_usable_image_url(value: Any) -> bool:
    """
    Recursively inspect the nested images value.

    Amazon metadata image fields commonly contain nested lists
    and dictionaries. A record is considered to have images when
    at least one nested value is a usable HTTP(S) URL.
    """
    if value is None:
        return False

    if isinstance(value, str):
        return is_http_url(value)

    if isinstance(value, dict):
        return any(contains_usable_image_url(item) for item in value.values())

    if isinstance(value, (list, tuple, set)):
        return any(contains_usable_image_url(item) for item in value)

    # Other scalar types cannot represent a usable image URL.
    return False


# ============================================================
# TERMINAL REPORT HELPERS
# ============================================================


def format_count(value: int) -> str:
    return f"{value:,}"


def value_preview(value: Any, max_length: int = DEFAULT_VALUE_PREVIEW_LENGTH) -> str:
    """Render a compact, readable preview of a value for terminal output."""
    try:
        rendered = json.dumps(value, ensure_ascii=False, default=str)
    except (TypeError, ValueError):
        rendered = repr(value)

    rendered = rendered.replace("\r", " ").replace("\n", " ")
    if len(rendered) > max_length:
        return rendered[: max_length - 3] + "..."
    return rendered


def print_removed_record(
    row_number: int,
    title: Any,
    parent_asin: Any,
    images: Any,
    reasons: list[str],
    detail_limit: int,
    details_printed: int,
) -> int:
    """Print a removed record when it is within the configured display limit."""
    if detail_limit != 0 and details_printed >= detail_limit:
        return details_printed

    print(f"\n  Removed source row: {row_number:,}")
    print(f"    Reason:      {', '.join(reasons)}")
    print(f"    title:       {value_preview(title)}")
    print(f"    parent_asin: {value_preview(parent_asin)}")
    print(f"    images:      {value_preview(images)}")
    return details_printed + 1


def print_terminal_report(
    input_path: Path,
    output_path: Path,
    input_rows: int,
    output_rows: int,
    invalid_images: int,
    invalid_parent_asin: int,
    both_invalid: int,
    removed_rows: int,
    dropped_columns: list[str],
    retained_columns: list[str],
    batch_size: int,
    max_removed_details: int,
    removed_details_printed: int,
) -> None:
    """Print the detailed transformation report directly to stdout."""
    image_only = invalid_images - both_invalid
    parent_only = invalid_parent_asin - both_invalid
    removal_pct = (removed_rows / input_rows * 100) if input_rows else 0.0
    retention_pct = (output_rows / input_rows * 100) if input_rows else 0.0

    print("\n" + "=" * 80)
    print("RAW METADATA V1: DETAILED TRANSFORMATION REPORT")
    print("=" * 80)
    print(f"Input file:                  {input_path}")
    print(f"Output file:                 {output_path}")
    print(f"Batch size:                  {batch_size:,}")
    print("Report destination:          Terminal only (no report file created)")

    print("\n1. RECORD COUNTS")
    print("-" * 80)
    print(f"Input records:               {input_rows:,}")
    print(f"Output records:              {output_rows:,}")
    print(f"Records removed:             {removed_rows:,}")
    print(f"Record removal rate:         {removal_pct:.4f}%")
    print(f"Record retention rate:       {retention_pct:.4f}%")

    print("\n2. FILTER RESULTS")
    print("-" * 80)
    print(f"Images has no usable HTTP(S) URL: {invalid_images:,}")
    print(f"parent_asin is null or blank:     {invalid_parent_asin:,}")
    print(f"Failing both checks:              {both_invalid:,}")
    print(f"Invalid images only:              {image_only:,}")
    print(f"Invalid parent_asin only:         {parent_only:,}")
    print("Note: condition counts overlap; rows failing both checks are removed once.")

    print("\n3. COLUMNS REMOVED")
    print("-" * 80)
    if dropped_columns:
        for column in dropped_columns:
            print(f"- {column}")
    else:
        print("No configured removal columns were present in the input schema.")

    print("\n4. COLUMNS RETAINED")
    print("-" * 80)
    print(f"Retained column count: {len(retained_columns)}")
    for index, column in enumerate(retained_columns, start=1):
        print(f"{index:>3}. {column}")

    print("\n5. REMOVED-RECORD DISPLAY")
    print("-" * 80)
    if max_removed_details == 0:
        print(
            f"Displayed {removed_details_printed:,} removed records (unlimited display requested)."
        )
    else:
        print(
            f"Displayed {removed_details_printed:,} removed-record details out of "
            f"{removed_rows:,} removed records. Display limit: {max_removed_details:,}."
        )
        if removed_rows > removed_details_printed:
            print(
                "Some removed records were not printed to keep terminal output manageable. "
                "Use --max-removed-details 0 to display all removed records, or increase "
                "the limit."
            )

    print("\n6. VALIDATION NOTES")
    print("-" * 80)
    print("- The source Parquet file was not modified.")
    print("- Output row count and output column names are checked after writing.")
    print("- At least one nested HTTP(S) image URL is required to keep a record.")
    print(
        "- A URL passing this check is not proof that it is reachable or depicts the product."
    )
    print("- This is structural data-quality filtering, not clothing classification.")
    print("- No Markdown or other report file is created.")

    print("\n7. FINAL RESULT")
    print("-" * 80)
    print(
        f"SUCCESS: Raw Metadata v1 contains {output_rows:,} records and "
        f"{len(retained_columns)} columns. {removed_rows:,} records were excluded "
        "by the images and parent_asin checks."
    )
    print("=" * 80)


# ============================================================
# TRANSFORMATION
# ============================================================


def create_raw_metadata_v1(
    input_path: Path,
    output_path: Path,
    batch_size: int,
    max_removed_details: int,
) -> dict:
    """Filter records and columns, printing the report to the terminal."""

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

    if max_removed_details < 0:
        raise ValueError("max_removed_details cannot be negative.")

    parquet_file = pq.ParquetFile(str(input_path))
    input_schema = parquet_file.schema_arrow
    input_columns = list(input_schema.names)

    missing_required = REQUIRED_COLUMNS - set(input_columns)
    if missing_required:
        raise ValueError(
            "The input file is missing required column(s): "
            + ", ".join(sorted(missing_required))
        )

    present_dropped_columns = [
        column for column in input_columns if column in COLUMNS_TO_REMOVE
    ]
    retained_columns = [
        column for column in input_columns if column not in COLUMNS_TO_REMOVE
    ]

    if not retained_columns:
        raise ValueError(
            "No columns would remain after applying the column-removal rules."
        )

    output_schema = pa.schema(
        [input_schema.field(column) for column in retained_columns],
        metadata=input_schema.metadata,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)

    input_rows = 0
    output_rows = 0
    invalid_images = 0
    invalid_parent_asin = 0
    both_invalid = 0
    removed_details_printed = 0
    source_row_number = 0

    # Write to a temporary path so a failed run does not leave a
    # partially written file at the requested output path.
    temporary_output = output_path.with_suffix(output_path.suffix + ".tmp")
    if temporary_output.exists():
        temporary_output.unlink()

    print("=" * 80)
    print("CLOSET CANVAS: CREATE RAW METADATA V1")
    print("=" * 80)
    print(f"Input:  {input_path}")
    print(f"Output: {output_path}")
    print("Report: terminal output only")
    print(f"Batch size: {batch_size:,}")
    if max_removed_details == 0:
        print("Removed-record display limit: unlimited")
    else:
        print(f"Removed-record display limit: {max_removed_details:,}")
    print("\nStarting batch processing...")

    try:
        with pq.ParquetWriter(
            str(temporary_output),
            output_schema,
            compression="zstd",
        ) as writer:
            for batch_number, batch in enumerate(
                parquet_file.iter_batches(batch_size=batch_size),
                start=1,
            ):
                row_count = batch.num_rows
                input_rows += row_count
                batch_first_row_number = source_row_number + 1
                source_row_number += row_count

                image_index = batch.schema.get_field_index("images")
                parent_index = batch.schema.get_field_index("parent_asin")

                image_values = batch.column(image_index).to_pylist()
                parent_values = batch.column(parent_index).to_pylist()
                title_index = batch.schema.get_field_index("title")
                title_values = (
                    batch.column(title_index).to_pylist()
                    if title_index >= 0
                    else [None] * row_count
                )

                keep_mask = []
                batch_invalid_images = 0
                batch_invalid_parent = 0
                batch_both_invalid = 0

                for offset, (image_value, parent_value, title_value) in enumerate(
                    zip(image_values, parent_values, title_values, strict=True)
                ):
                    image_valid = contains_usable_image_url(image_value)
                    parent_valid = is_nonempty_parent_asin(parent_value)

                    if not image_valid:
                        batch_invalid_images += 1

                    if not parent_valid:
                        batch_invalid_parent += 1

                    if not image_valid and not parent_valid:
                        batch_both_invalid += 1

                    keep_record = image_valid and parent_valid
                    keep_mask.append(keep_record)

                    if not keep_record:
                        reasons = []
                        if not image_valid:
                            reasons.append(
                                "images missing/empty or no usable HTTP(S) URL"
                            )
                        if not parent_valid:
                            reasons.append("parent_asin null/empty/whitespace")
                        removed_details_printed = print_removed_record(
                            row_number=batch_first_row_number + offset,
                            title=title_value,
                            parent_asin=parent_value,
                            images=image_value,
                            reasons=reasons,
                            detail_limit=max_removed_details,
                            details_printed=removed_details_printed,
                        )

                invalid_images += batch_invalid_images
                invalid_parent_asin += batch_invalid_parent
                both_invalid += batch_both_invalid

                filtered_batch = batch.filter(pa.array(keep_mask, type=pa.bool_()))
                filtered_batch = filtered_batch.select(retained_columns)

                if filtered_batch.num_rows:
                    writer.write_batch(filtered_batch)

                output_rows += filtered_batch.num_rows

                print(
                    f"Batch {batch_number:,}: input={row_count:,}, "
                    f"retained={filtered_batch.num_rows:,}, "
                    f"removed={row_count - filtered_batch.num_rows:,}"
                )

        # Replace the final output only after the writer closes cleanly.
        temporary_output.replace(output_path)

    except Exception:
        if temporary_output.exists():
            temporary_output.unlink()
        raise

    removed_rows = input_rows - output_rows

    # Output validation is performed before the final terminal report.
    # Reopen the output and validate its basic structural properties.
    output_file = pq.ParquetFile(str(output_path))
    actual_output_rows = output_file.metadata.num_rows
    actual_output_columns = output_file.schema_arrow.names

    if actual_output_rows != output_rows:
        raise RuntimeError(
            f"Output row-count validation failed: expected {output_rows:,}, "
            f"found {actual_output_rows:,}."
        )

    if actual_output_columns != retained_columns:
        raise RuntimeError(
            "Output column validation failed. "
            f"Expected {retained_columns}, found {actual_output_columns}."
        )

    result = {
        "input_path": str(input_path),
        "output_path": str(output_path),
        "input_rows": input_rows,
        "output_rows": output_rows,
        "removed_rows": removed_rows,
        "invalid_images": invalid_images,
        "invalid_parent_asin": invalid_parent_asin,
        "both_invalid": both_invalid,
        "dropped_columns": present_dropped_columns,
        "retained_columns": retained_columns,
    }

    print_terminal_report(
        input_path=input_path,
        output_path=output_path,
        input_rows=input_rows,
        output_rows=output_rows,
        invalid_images=invalid_images,
        invalid_parent_asin=invalid_parent_asin,
        both_invalid=both_invalid,
        removed_rows=removed_rows,
        dropped_columns=present_dropped_columns,
        retained_columns=retained_columns,
        batch_size=batch_size,
        max_removed_details=max_removed_details,
        removed_details_printed=removed_details_printed,
    )

    return result


# ============================================================
# MAIN
# ============================================================


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Create Closet Canvas Raw Metadata v1 by removing "
            "records with missing/empty images or parent_asin and "
            "dropping configured columns."
        )
    )
    parser.add_argument(
        "input",
        nargs="?",
        help="Path to the source metadata Parquet file.",
    )
    parser.add_argument(
        "--output",
        default=str(DEFAULT_OUTPUT),
        help=f"Output Parquet path (default: {DEFAULT_OUTPUT}).",
    )
    parser.add_argument(
        "--max-removed-details",
        type=int,
        default=DEFAULT_MAX_REMOVED_DETAILS,
        help=(
            "Maximum number of removed-record details to print. "
            "Use 0 to print every removed record (default: 100)."
        ),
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
        input_value = input("Enter the source metadata Parquet file path: ").strip()

    if not input_value:
        print("ERROR: No input path was provided.", file=sys.stderr)
        sys.exit(1)

    try:
        create_raw_metadata_v1(
            input_path=Path(input_value),
            output_path=Path(args.output),
            batch_size=args.batch_size,
            max_removed_details=args.max_removed_details,
        )
    except Exception as exc:
        print(f"\nERROR: Raw Metadata v1 transformation failed: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
