"""
============================================================
create_raw_review_v1.py
------------------------------------------------------------
Purpose:
Create Closet Canvas Raw Review v1 by retaining only source
reviews whose parent_asin exists in the accepted clothing-only
Raw Metadata V2 dataset.
------------------------------------------------------------
Usage:
> uv run --package closet-pipeline --extra data python pipeline/scripts/raw_data/create_raw_review_v1.py
------------------------------------------------------------
Functionality:
- Read the source review Parquet file.
- Read the accepted Raw Metadata V2 Parquet file.
- Validate the required parent_asin columns.
- Extract distinct, non-empty accepted metadata parent_asin IDs.
- Retain reviews whose parent_asin matches an accepted ID.
- Preserve every original review column and its values.
- Preserve duplicate review records.
- Exclude reviews with missing, blank, or unmatched parent_asin.
- Print a detailed transformation report to the terminal.
- Validate the output before publishing it.
------------------------------------------------------------
Note:
- Both input files are read-only.
- The metadata is used only as the accepted product ID reference.
- Duplicate metadata parent_asin values cannot multiply reviews.
- All original review columns are preserved.
- A temporary Parquet file is published only after validation.
- No intermediate report files are created.
============================================================
"""

import argparse
import sys
import time
from pathlib import Path

import duckdb

# ============================================================
# CONFIGURATION
# ============================================================

DEFAULT_REVIEWS = Path("data/source/review_Clothing_Shoes_and_Jewelry.parquet")

DEFAULT_METADATA = Path("data/raw/metadata_v2/raw_metadata_V2.parquet")

DEFAULT_OUTPUT = Path("data/raw/raw_review_v1.parquet")

REQUIRED_COLUMN = "parent_asin"

COMPRESSION = "ZSTD"

SCRIPT_VERSION = "1.0.0"


# ============================================================
# SQL HELPERS
# ============================================================


def sql_path(path: Path) -> str:
    """Convert a filesystem path into a safely escaped SQL string."""

    return "'" + str(path).replace("'", "''") + "'"


def get_parquet_schema(
    con: duckdb.DuckDBPyConnection,
    path: Path,
) -> list[tuple[str, str]]:
    """Return column names and data types from a Parquet file."""

    result = con.execute(
        f"DESCRIBE SELECT * FROM read_parquet({sql_path(path)})"
    ).fetchall()

    return [(row[0], row[1]) for row in result]


def get_row_count(
    con: duckdb.DuckDBPyConnection,
    path: Path,
) -> int:
    """Return the total number of records in a Parquet file."""

    result = con.execute(
        f"SELECT COUNT(*) FROM read_parquet({sql_path(path)})"
    ).fetchone()

    return result[0]


# ============================================================
# VALIDATION HELPERS
# ============================================================


def validate_input_files(
    reviews_path: Path,
    metadata_path: Path,
    output_path: Path,
) -> None:
    """Validate input paths and required columns."""

    if not reviews_path.is_file():
        raise FileNotFoundError(f"Source review Parquet file not found: {reviews_path}")

    if not metadata_path.is_file():
        raise FileNotFoundError(
            f"Accepted metadata Parquet file not found: {metadata_path}"
        )

    if output_path in {reviews_path, metadata_path}:
        raise ValueError("Output path must differ from both input paths.")


def validate_required_column(
    schema: list[tuple[str, str]],
    dataset_name: str,
) -> None:
    """Ensure that the required join column exists."""

    columns = [column[0] for column in schema]

    if REQUIRED_COLUMN not in columns:
        raise ValueError(
            f"{dataset_name} is missing the required column: {REQUIRED_COLUMN}"
        )


# ============================================================
# TERMINAL REPORT
# ============================================================


def print_terminal_report(
    reviews_path: Path,
    metadata_path: Path,
    output_path: Path,
    review_rows: int,
    metadata_rows: int,
    valid_metadata_keys: int,
    output_rows: int,
    null_review_keys: int,
    blank_review_keys: int,
    unmatched_review_rows: int,
    output_unique_keys: int,
    elapsed_time: float,
    review_columns: list[str],
) -> None:
    """Print the complete transformation report."""

    removed_rows = review_rows - output_rows

    removal_pct = removed_rows / review_rows * 100 if review_rows else 0.0

    retention_pct = output_rows / review_rows * 100 if review_rows else 0.0

    print("\n" + "=" * 80)
    print("CLOSET CANVAS: RAW REVIEW V1 TRANSFORMATION REPORT")
    print("=" * 80)

    print("\n1. INPUT AND OUTPUT FILES")
    print("-" * 80)

    print(f"Source reviews:       {reviews_path}")
    print(f"Accepted metadata:    {metadata_path}")
    print(f"Output reviews:       {output_path}")

    print("\n2. RECORD COUNTS")
    print("-" * 80)

    print(f"Source review records:          {review_rows:,}")
    print(f"Metadata records:               {metadata_rows:,}")
    print(f"Distinct valid metadata IDs:    {valid_metadata_keys:,}")
    print(f"Output review records:          {output_rows:,}")
    print(f"Removed review records:          {removed_rows:,}")

    print(f"\nReview retention rate:           {retention_pct:.4f}%")
    print(f"Review removal rate:             {removal_pct:.4f}%")

    print("\n3. REVIEW FILTERING RESULTS")
    print("-" * 80)

    print(f"Reviews with null parent_asin:   {null_review_keys:,}")
    print(f"Reviews with blank parent_asin:  {blank_review_keys:,}")
    print(f"Unmatched nonblank review IDs:   {unmatched_review_rows:,}")

    print("\nFiltering condition:")
    print(
        "Retain review when review.parent_asin exists in accepted metadata parent_asin."
    )

    print("\n4. OUTPUT VALIDATION")
    print("-" * 80)

    print(f"Output unique parent_asin IDs:   {output_unique_keys:,}")
    print(f"Original review columns:         {len(review_columns)}")
    print(f"Preserved review columns:        {len(review_columns)}")

    print("Duplicate review records:       Preserved")
    print("Source review file:              Unmodified")
    print("Accepted metadata file:          Unmodified")
    print("Output schema:                   Preserved")
    print("Join integrity:                  Passed")

    print("\n5. PROCESSING INFORMATION")
    print("-" * 80)

    print(f"Script version:                  {SCRIPT_VERSION}")
    print(f"Compression:                     {COMPRESSION}")
    print(f"Execution time:                  {elapsed_time:.2f} seconds")

    print("\n6. ORIGINAL REVIEW COLUMNS")
    print("-" * 80)

    for index, column in enumerate(review_columns, start=1):
        print(f"{index:>3}. {column}")

    print("\n7. FINAL RESULT")
    print("-" * 80)

    print(
        f"SUCCESS: Raw Review V1 contains {output_rows:,} review "
        f"records associated with accepted clothing products."
    )

    print(f"Excluded records: {removed_rows:,}")
    print(f"Output: {output_path}")

    print("=" * 80)


# ============================================================
# TRANSFORMATION
# ============================================================


def create_raw_review_v1(
    reviews_path: Path,
    metadata_path: Path,
    output_path: Path,
) -> dict:
    """
    Create Raw Review V1 using a DuckDB semi-join.

    The original review records and columns are preserved.
    Only reviews without an accepted metadata parent_asin
    are excluded.
    """

    reviews_path = reviews_path.expanduser().resolve()
    metadata_path = metadata_path.expanduser().resolve()
    output_path = output_path.expanduser().resolve()

    temporary_output = output_path.with_suffix(output_path.suffix + ".tmp")

    validate_input_files(
        reviews_path,
        metadata_path,
        output_path,
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    con = duckdb.connect()

    start_time = time.perf_counter()

    try:
        # ----------------------------------------------------
        # 1. INSPECT INPUT SCHEMAS
        # ----------------------------------------------------

        print("=" * 80)
        print("CLOSET CANVAS: CREATE RAW REVIEW V1")
        print("=" * 80)

        print("\nInspecting input Parquet schemas...")

        review_schema = get_parquet_schema(
            con,
            reviews_path,
        )

        metadata_schema = get_parquet_schema(
            con,
            metadata_path,
        )

        validate_required_column(
            review_schema,
            "Source reviews",
        )

        validate_required_column(
            metadata_schema,
            "Accepted metadata",
        )

        review_columns = [column[0] for column in review_schema]

        metadata_columns = [column[0] for column in metadata_schema]

        print(f"Review columns:   {len(review_columns)}")
        print(f"Metadata columns: {len(metadata_columns)}")

        print("\nRequired parent_asin columns verified.")

        # ----------------------------------------------------
        # 2. PROFILE SOURCE DATASETS
        # ----------------------------------------------------

        print("\nProfiling source datasets...")

        review_profile = con.execute(
            f"""
            SELECT
                COUNT(*) AS total_rows,

                COUNT(*) FILTER (
                    WHERE parent_asin IS NULL
                ) AS null_parent_asin,

                COUNT(*) FILTER (
                    WHERE parent_asin IS NOT NULL
                    AND TRIM(CAST(parent_asin AS VARCHAR)) = ''
                ) AS blank_parent_asin

            FROM read_parquet({sql_path(reviews_path)})
            """
        ).fetchone()

        review_rows = review_profile[0]
        null_review_keys = review_profile[1]
        blank_review_keys = review_profile[2]

        metadata_profile = con.execute(
            f"""
            SELECT
                COUNT(*) AS total_rows,

                COUNT(DISTINCT CAST(parent_asin AS VARCHAR))
                FILTER (
                    WHERE parent_asin IS NOT NULL
                    AND TRIM(CAST(parent_asin AS VARCHAR)) <> ''
                ) AS valid_distinct_keys

            FROM read_parquet({sql_path(metadata_path)})
            """
        ).fetchone()

        metadata_rows = metadata_profile[0]
        valid_metadata_keys = metadata_profile[1]

        print(f"Source reviews: {review_rows:,}")
        print(f"Metadata records: {metadata_rows:,}")
        print(f"Valid distinct metadata IDs: {valid_metadata_keys:,}")

        # ----------------------------------------------------
        # 3. PREPARE ACCEPTED PRODUCT IDENTIFIERS
        # ----------------------------------------------------

        print("\nPreparing accepted clothing product identifiers...")

        con.execute(
            f"""
            CREATE TEMP TABLE accepted_parent_asins AS

            SELECT DISTINCT
                CAST(parent_asin AS VARCHAR) AS parent_asin_key

            FROM read_parquet({sql_path(metadata_path)})

            WHERE parent_asin IS NOT NULL

            AND TRIM(CAST(parent_asin AS VARCHAR)) <> ''
            """
        )

        prepared_keys = con.execute(
            """
            SELECT COUNT(*)
            FROM accepted_parent_asins
            """
        ).fetchone()[0]

        if prepared_keys != valid_metadata_keys:
            raise RuntimeError("Accepted metadata identifier count validation failed.")

        print(f"Accepted product IDs prepared: {prepared_keys:,}")

        # ----------------------------------------------------
        # 4. FILTER SOURCE REVIEWS
        # ----------------------------------------------------

        print("\nStarting review filtering...")

        if temporary_output.exists():
            temporary_output.unlink()

        con.execute(
            f"""
            COPY (

                SELECT r.*

                FROM read_parquet({sql_path(reviews_path)}) AS r

                SEMI JOIN accepted_parent_asins AS m

                ON CAST(r.parent_asin AS VARCHAR) = m.parent_asin_key

                WHERE r.parent_asin IS NOT NULL

                AND TRIM(CAST(r.parent_asin AS VARCHAR)) <> ''

            )

            TO {sql_path(temporary_output)}

            (
                FORMAT PARQUET,
                COMPRESSION '{COMPRESSION}'
            )
            """
        )

        print("\nReview filtering completed.")

        # ----------------------------------------------------
        # 5. VALIDATE TEMPORARY OUTPUT
        # ----------------------------------------------------

        print("\nValidating generated Parquet file...")

        output_rows = get_row_count(
            con,
            temporary_output,
        )

        output_schema = get_parquet_schema(
            con,
            temporary_output,
        )

        output_columns = [column[0] for column in output_schema]

        output_types = [column[1] for column in output_schema]

        original_types = [column[1] for column in review_schema]

        if output_columns != review_columns:
            raise RuntimeError(
                "Output column validation failed. "
                "The original review columns were not preserved."
            )

        if output_types != original_types:
            raise RuntimeError("Output data type validation failed.")

        if output_rows > review_rows:
            raise RuntimeError("Output contains more records than the source.")

        # ----------------------------------------------------
        # 6. VALIDATE JOIN INTEGRITY
        # ----------------------------------------------------

        print("\nChecking output parent_asin integrity...")

        invalid_output_keys = con.execute(
            f"""
            SELECT COUNT(*)

            FROM read_parquet({sql_path(temporary_output)}) AS r

            ANTI JOIN accepted_parent_asins AS m

            ON CAST(r.parent_asin AS VARCHAR) = m.parent_asin_key
            """
        ).fetchone()[0]

        if invalid_output_keys != 0:
            raise RuntimeError(
                f"Join integrity failed. Found "
                f"{invalid_output_keys:,} unmatched output records."
            )

        output_unique_keys = con.execute(
            f"""
            SELECT COUNT(DISTINCT CAST(parent_asin AS VARCHAR))

            FROM read_parquet({sql_path(temporary_output)})
            """
        ).fetchone()[0]

        unmatched_review_rows = (
            review_rows - output_rows - null_review_keys - blank_review_keys
        )

        if unmatched_review_rows < 0:
            raise RuntimeError("Review filtering count reconciliation failed.")

        print("Output schema validation: PASSED")
        print("Output row-count validation: PASSED")
        print("Join integrity validation: PASSED")

        # ----------------------------------------------------
        # 7. PUBLISH FINAL OUTPUT
        # ----------------------------------------------------

        print("\nPublishing validated output...")

        temporary_output.replace(output_path)

        if not output_path.is_file():
            raise RuntimeError("Final output file was not created successfully.")

        elapsed_time = time.perf_counter() - start_time

        # ----------------------------------------------------
        # 8. GENERATE TERMINAL REPORT
        # ----------------------------------------------------

        print_terminal_report(
            reviews_path=reviews_path,
            metadata_path=metadata_path,
            output_path=output_path,
            review_rows=review_rows,
            metadata_rows=metadata_rows,
            valid_metadata_keys=valid_metadata_keys,
            output_rows=output_rows,
            null_review_keys=null_review_keys,
            blank_review_keys=blank_review_keys,
            unmatched_review_rows=unmatched_review_rows,
            output_unique_keys=output_unique_keys,
            elapsed_time=elapsed_time,
            review_columns=review_columns,
        )

        return {
            "input_rows": review_rows,
            "metadata_rows": metadata_rows,
            "valid_metadata_keys": valid_metadata_keys,
            "output_rows": output_rows,
            "removed_rows": review_rows - output_rows,
            "output_path": str(output_path),
        }

    except Exception:
        if temporary_output.exists():
            temporary_output.unlink()

        raise

    finally:
        con.close()


# ============================================================
# MAIN
# ============================================================


def main() -> None:

    parser = argparse.ArgumentParser(
        description=(
            "Create Closet Canvas Raw Review V1 by retaining "
            "reviews associated with accepted clothing metadata."
        )
    )

    parser.add_argument(
        "--reviews",
        default=str(DEFAULT_REVIEWS),
        help=f"Source reviews Parquet file. Default: {DEFAULT_REVIEWS}",
    )

    parser.add_argument(
        "--metadata",
        default=str(DEFAULT_METADATA),
        help=f"Accepted metadata Parquet file. Default: {DEFAULT_METADATA}",
    )

    parser.add_argument(
        "--output",
        default=str(DEFAULT_OUTPUT),
        help=f"Output Parquet file. Default: {DEFAULT_OUTPUT}",
    )

    args = parser.parse_args()

    try:
        create_raw_review_v1(
            reviews_path=Path(args.reviews),
            metadata_path=Path(args.metadata),
            output_path=Path(args.output),
        )

    except Exception as exc:
        print(
            f"\nERROR: Raw Review V1 transformation failed: {exc}",
            file=sys.stderr,
        )

        sys.exit(1)


if __name__ == "__main__":
    main()
