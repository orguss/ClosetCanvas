"""
============================================================
validate_source_values.py
------------------------------------------------------------
Purpose:
This program validates that the values in the source JSONL 
files match the values in the corresponding Parquet files. 
If any discrepancies are found, the program reports the 
specific row and column where the mismatch occurs.
------------------------------------------------------------
Usage:
> python scripts/validate_source_values.py
------------------------------------------------------------
Functionality:
- Batches the reading of source and Parquet files for 
  efficiency and effective memory usage.
- Extract the number of rows and columns from the Parquet 
  metadata for initial validation.
- Normalizes values to handle equivalent representations
  (e.g., NaN, Decimal, dicts) for accurate comparison.
- Compares the values in each row and column for equality.
- Reports any mismatches with detailed information.
------------------------------------------------------------
Note:
- The program assumes that the source and Parquet files are 
  aligned by row and column.
- Ensure the source files follow the expected schema and 
  data types for accurate validation.
============================================================
"""

import math
import sys
from decimal import Decimal
from pathlib import Path

import duckdb
import pyarrow.parquet as pq

# ============================================================
# CONFIGURATION
# ============================================================

SOURCE_DIR = Path(
    "/work/PROJECTS/Closet_Canvas/data/source"
)

FILES = [
    "meta_Clothing_Shoes_and_Jewelry.jsonl",
    "review_Clothing_Shoes_and_Jewelry.jsonl",
]

BATCH_SIZE = 5_000

# The review conversion explicitly casts this field to
# DECIMAL(38, 0) to avoid HUGEINT -> DOUBLE conversion.
EXACT_INTEGER_COLUMNS = {
    "review_Clothing_Shoes_and_Jewelry.jsonl": {
        "helpful_vote",
    },
}


# ============================================================
# SQL HELPERS
# ============================================================

def sql_string(value: str) -> str:
    """Safely quote a SQL string literal."""
    return "'" + value.replace("'", "''") + "'"


def sql_identifier(value: str) -> str:
    """Safely quote a SQL identifier."""
    return '"' + value.replace('"', '""') + '"'


def source_query(path: Path) -> str:
    """Read the complete JSONL dataset using DuckDB."""
    return f"""
        SELECT *
        FROM read_json_auto(
            {sql_string(str(path))},
            format = 'newline_delimited',
            sample_size = -1,
            maximum_depth = -1,
            union_by_name = true,
            ignore_errors = false
        )
    """


def parquet_query(path: Path) -> str:
    """Read a Parquet file."""
    return f"""
        SELECT *
        FROM read_parquet({sql_string(str(path))})
    """


# ============================================================
# VALUE NORMALIZATION
# ============================================================

def normalize(value):
    """
    Normalize equivalent Python representations for comparison.

    - Integral Decimal values compare as exact integers.
    - Dictionaries are compared independently of key order.
    - Lists preserve their original order.
    - NaN values compare consistently.
    """
    if isinstance(value, Decimal):
        if value == value.to_integral_value():
            return int(value)

        return value

    if isinstance(value, float):
        if math.isnan(value):
            return ("__NAN__",)

        return value

    if isinstance(value, dict):
        return tuple(
            sorted(
                (
                    key,
                    normalize(item),
                )
                for key, item in value.items()
            )
        )

    if isinstance(value, (list, tuple)):
        return tuple(normalize(item) for item in value)

    return value


# ============================================================
# VALIDATION
# ============================================================

def validate_file(filename: str) -> bool:
    source_path = SOURCE_DIR / filename
    parquet_path = source_path.with_suffix(".parquet")

    print("\n" + "=" * 80)
    print(f"VALIDATING: {filename}")
    print("=" * 80)

    if not source_path.is_file():
        raise FileNotFoundError(
            f"Source file not found: {source_path}"
        )

    if not parquet_path.is_file():
        raise FileNotFoundError(
            f"Parquet file not found: {parquet_path}"
        )

    source_connection = duckdb.connect()
    parquet_connection = duckdb.connect()

    rows_checked = 0
    values_checked = 0

    try:
        # ----------------------------------------------------
        # 1. Inspect Parquet metadata.
        # ----------------------------------------------------

        print("\n[1/4] Inspecting Parquet schema...")

        parquet_file = pq.ParquetFile(str(parquet_path))

        parquet_columns = parquet_file.schema_arrow.names
        parquet_row_count = parquet_file.metadata.num_rows

        print(f"Parquet rows: {parquet_row_count:,}")
        print(f"Parquet columns: {len(parquet_columns)}")

        # ----------------------------------------------------
        # 2. Build the source query.
        # ----------------------------------------------------

        print("\n[2/4] Preparing source and output readers...")

        source_sql = source_query(source_path)
        parquet_sql = parquet_query(parquet_path)

        source_description = source_connection.execute(
            f"DESCRIBE SELECT * FROM ({source_sql}) AS source_data"
        ).fetchall()

        source_column_types = {
            row[0]: row[1]
            for row in source_description
        }

        source_columns = set(source_column_types)
        output_columns = set(parquet_columns)

        if source_columns != output_columns:
            raise RuntimeError(
                "Column names differ between source and Parquet.\n"
                f"Missing from Parquet: "
                f"{sorted(source_columns - output_columns)}\n"
                f"Unexpected in Parquet: "
                f"{sorted(output_columns - source_columns)}"
            )

        # Select columns in the exact order used by Parquet.
        # Cast helpful_vote to an exact decimal for comparison.
        select_expressions = []

        for column in parquet_columns:
            quoted = sql_identifier(column)

            if column in EXACT_INTEGER_COLUMNS.get(filename, set()):
                select_expressions.append(
                    f"CAST({quoted} AS DECIMAL(38, 0)) "
                    f"AS {quoted}"
                )
            else:
                select_expressions.append(quoted)

        source_ordered_query = f"""
            SELECT {", ".join(select_expressions)}
            FROM ({source_sql}) AS source_data
        """

        parquet_ordered_query = f"""
            SELECT {", ".join(sql_identifier(c) for c in parquet_columns)}
            FROM ({parquet_sql}) AS parquet_data
        """

        # ----------------------------------------------------
        # 3. Open streaming readers.
        # ----------------------------------------------------

        print("\n[3/4] Comparing every row and column...")
        print(f"Batch size: {BATCH_SIZE:,}")

        source_cursor = source_connection.execute(
            source_ordered_query
        )

        parquet_cursor = parquet_connection.execute(
            parquet_ordered_query
        )

        source_count = 0
        parquet_count = 0

        # ----------------------------------------------------
        # 4. Compare corresponding rows.
        # ----------------------------------------------------

        while True:
            source_batch = source_cursor.fetchmany(BATCH_SIZE)
            parquet_batch = parquet_cursor.fetchmany(BATCH_SIZE)

            if not source_batch and not parquet_batch:
                break

            if len(source_batch) != len(parquet_batch):
                raise RuntimeError(
                    "Batch row-count mismatch at row "
                    f"{rows_checked + 1:,}: "
                    f"source batch={len(source_batch):,}, "
                    f"Parquet batch={len(parquet_batch):,}"
                )

            for source_row, parquet_row in zip(source_batch,
                parquet_batch,
                strict=True,
            ):
                rows_checked += 1

                for index, column in enumerate(parquet_columns):
                    source_value = normalize(source_row[index])
                    parquet_value = normalize(parquet_row[index])

                    values_checked += 1

                    if source_value != parquet_value:
                        print("\nVALUE MISMATCH DETECTED")
                        print(f"File: {filename}")
                        print(f"Row: {rows_checked:,}")
                        print(f"Column: {column}")
                        print(f"Source value: {source_row[index]!r}")
                        print(f"Parquet value: {parquet_row[index]!r}")

                        return False

            source_count += len(source_batch)
            parquet_count += len(parquet_batch)

            if rows_checked % 100_000 < BATCH_SIZE:
                print(
                    f"\rRows checked: {rows_checked:,} / "
                    f"{parquet_row_count:,}",
                    end="",
                    flush=True,
                )

        print()

        # ----------------------------------------------------
        # Final checks.
        # ----------------------------------------------------

        if source_count != parquet_count:
            raise RuntimeError(
                f"Row-count mismatch: source={source_count:,}, "
                f"Parquet={parquet_count:,}"
            )

        if rows_checked != parquet_row_count:
            raise RuntimeError(
                f"Expected {parquet_row_count:,} rows, "
                f"but checked {rows_checked:,}"
            )

        print("\nVALUE VALIDATION PASSED")
        print("-" * 80)
        print(f"Source: {source_path}")
        print(f"Parquet: {parquet_path}")
        print(f"Rows compared: {rows_checked:,}")
        print(f"Values compared: {values_checked:,}")
        print(f"Columns checked: {len(parquet_columns)}")
        print("Value comparison: MATCH")
        print("-" * 80)

        return True

    finally:
        source_connection.close()
        parquet_connection.close()


# ============================================================
# MAIN
# ============================================================

def main() -> None:
    all_passed = True

    for filename in FILES:
        try:
            passed = validate_file(filename)
            all_passed = all_passed and passed

        except Exception as exc:
            all_passed = False
            print(f"\nVALIDATION ERROR: {filename}")
            print(str(exc))

    print("\n" + "=" * 80)

    if all_passed:
        print("ALL VALUE COMPARISONS PASSED")
    else:
        print("VALIDATION FAILED — DO NOT TREAT ALL OUTPUTS AS VERIFIED")
        sys.exit(1)


if __name__ == "__main__":
    main()