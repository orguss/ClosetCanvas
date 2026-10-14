"""
============================================================
convert_source_to_parquet.py
------------------------------------------------------------
Purpose:
This program converts large JSONL files to Parquet format 
using DuckDB. It ensures that the output Parquet file has 
the same schema and record count as the source JSONL file.
The conversion process is designed to be efficient and
robust, handling large datasets without loading them 
entirely into memory.
------------------------------------------------------------
Usage:
> python scripts/convert_source_to_parquet.py
------------------------------------------------------------
Functionality:
- Checks for the existence of source files.
- Validates that the temporary/output Parquet file does not 
  already exist.
- Inspects the source JSONL schema and counts records.
- Converts the JSONL file to Parquet format with specified
  compression and row group size.
- Validates the Parquet output by comparing record counts
  and schema with the source JSONL file.
- Reports the detailed results of the conversion and 
  validation process.
------------------------------------------------------------
Note:
- The conversion process may not preserve every original 
  JSON value exactly; further validation may be required for
  data integrity.
- The output Parquet files are optimized for performance and
  storage efficiency.
============================================================
"""

import os
from pathlib import Path

import duckdb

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

COMPRESSION = "ZSTD"
SAMPLE_SIZE = -1
MAXIMUM_DEPTH = -1
ROW_GROUP_SIZE = 100_000


# ============================================================
# SQL HELPERS
# ============================================================

def sql_string(value: str) -> str:
    """Safely quote a string as a DuckDB SQL string literal."""
    return "'" + value.replace("'", "''") + "'"


def get_json_query(source_path: Path) -> str:
    """Build a query that reads a complete JSONL file."""

    base_query = f"""
        SELECT *
        FROM read_json_auto(
            {sql_string(str(source_path))},
            format = 'newline_delimited',
            sample_size = {SAMPLE_SIZE},
            maximum_depth = {MAXIMUM_DEPTH},
            union_by_name = true,
            ignore_errors = false
        )
    """

    # HUGEINT is written as DOUBLE by DuckDB's Parquet writer.
    # Use an exact decimal representation for helpful_vote.
    if source_path.name == "review_Clothing_Shoes_and_Jewelry.jsonl":
        return f"""
            SELECT
                * EXCLUDE (helpful_vote),
                CAST(helpful_vote AS DECIMAL(38, 0)) AS helpful_vote
            FROM ({base_query}) AS source_data
        """

    return base_query


def get_schema(connection, query: str) -> list[tuple]:
    """Return column names and types without loading the table."""
    return connection.execute(
        f"DESCRIBE SELECT * FROM ({query}) AS source_data"
    ).fetchall()


def get_row_count(connection, query: str) -> int:
    """Count records without loading the dataset into Python."""
    return connection.execute(
        f"SELECT COUNT(*) FROM ({query}) AS source_data"
    ).fetchone()[0]


# ============================================================
# CONVERSION
# ============================================================

def convert_file(filename: str) -> None:
    source_path = SOURCE_DIR / filename
    output_path = source_path.with_suffix(".parquet")

    temporary_path = output_path.with_name(
        output_path.name + ".tmp.parquet"
    )

    # --------------------------------------------------------
    # Check input and output paths.
    # --------------------------------------------------------

    if not source_path.is_file():
        raise FileNotFoundError(
            f"Source file does not exist:\n{source_path}"
        )

    if output_path.exists():
        raise FileExistsError(
            f"Output already exists:\n{output_path}\n"
            "Move the existing file or choose another output "
            "before running the conversion again."
        )

    if temporary_path.exists():
        raise FileExistsError(
            f"Temporary output already exists:\n{temporary_path}\n"
            "Inspect it before restarting the conversion."
        )

    SOURCE_DIR.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 72)
    print(f"INPUT:  {source_path}")
    print(f"OUTPUT: {output_path}")
    print(
        f"INPUT SIZE: "
        f"{source_path.stat().st_size:,} bytes"
    )
    print("=" * 72)

    connection = duckdb.connect()

    try:
        # ----------------------------------------------------
        # Configure DuckDB.
        # ----------------------------------------------------

        connection.execute(
            "SET preserve_insertion_order = true"
        )

        temporary_directory = SOURCE_DIR / ".duckdb_tmp"
        temporary_directory.mkdir(
            parents=True,
            exist_ok=True,
        )

        connection.execute(
            "SET temp_directory = "
            + sql_string(str(temporary_directory))
        )

        # ----------------------------------------------------
        # Step 1: Inspect the complete source schema.
        # ----------------------------------------------------

        print("\n[1/4] Inspecting source schema...")

        source_query = get_json_query(source_path)

        source_schema = get_schema(
            connection,
            source_query,
        )

        if not source_schema:
            raise RuntimeError(
                "No columns were detected. Check the input "
                "file and its JSONL structure."
            )

        print("\nDetected columns:")

        for column in source_schema:
            print(f"  {column[0]}: {column[1]}")

        print(f"\nTotal columns: {len(source_schema)}")

        # ----------------------------------------------------
        # Step 2: Count source records.
        # ----------------------------------------------------

        print("\n[2/4] Counting source records...")

        source_count = get_row_count(
            connection,
            source_query,
        )

        print(f"Source records: {source_count:,}")

        # ----------------------------------------------------
        # Step 3: Write the Parquet file.
        # ----------------------------------------------------

        print("\n[3/4] Converting JSONL to Parquet...")

        copy_query = f"""
            COPY (
                {source_query}
            )
            TO {sql_string(str(temporary_path))}
            (
                FORMAT PARQUET,
                COMPRESSION {COMPRESSION},
                ROW_GROUP_SIZE {ROW_GROUP_SIZE}
            )
        """

        connection.execute(copy_query)

        if not temporary_path.is_file():
            raise RuntimeError(
                "Parquet conversion did not create the "
                "expected temporary file."
            )

        if temporary_path.stat().st_size == 0:
            raise RuntimeError(
                "The generated Parquet file is empty."
            )

        print(
            f"Temporary Parquet size: "
            f"{temporary_path.stat().st_size:,} bytes"
        )

        # ----------------------------------------------------
        # Step 4: Validate the generated Parquet file.
        # ----------------------------------------------------

        print("\n[4/4] Validating Parquet output...")

        parquet_query = f"""
            SELECT *
            FROM read_parquet(
                {sql_string(str(temporary_path))}
            )
        """

        parquet_count = get_row_count(
            connection,
            parquet_query,
        )

        parquet_schema = get_schema(
            connection,
            parquet_query,
        )

        # Check record counts.
        if parquet_count != source_count:
            raise RuntimeError(
                "Record-count mismatch!\n"
                f"JSONL records: {source_count:,}\n"
                f"Parquet rows:  {parquet_count:,}"
            )

        # Check column names and data types.
        source_columns = [
            (column[0], column[1])
            for column in source_schema
        ]

        parquet_columns = [
            (column[0], column[1])
            for column in parquet_schema
        ]

        if source_columns != parquet_columns:
            raise RuntimeError(
                "Schema mismatch!\n"
                f"Source schema:  {source_columns}\n"
                f"Parquet schema: {parquet_columns}"
            )

        # Ensure the final destination has not appeared
        # unexpectedly during conversion.
        if output_path.exists():
            raise FileExistsError(
                f"Output appeared during conversion:\n{output_path}"
            )

        # Publish the completed file only after validation.
        # The temporary file is in the same directory.
        os.replace(
            temporary_path,
            output_path,
        )

        # ----------------------------------------------------
        # Report success.
        # ----------------------------------------------------

        print("\n" + "=" * 72)
        print("CONVERSION AND BASIC VALIDATION SUCCEEDED")
        print("=" * 72)
        print(f"Source:        {source_path}")
        print(f"Parquet:       {output_path}")
        print(f"Source rows:   {source_count:,}")
        print(f"Parquet rows:  {parquet_count:,}")
        print(f"Columns:       {len(source_columns):,}")
        print(
            f"Parquet size:  "
            f"{output_path.stat().st_size:,} bytes"
        )
        print("Row counts:    MATCH")
        print("Schema:        MATCH")
        print("=" * 72)

        print(
            "\nIMPORTANT: These checks do not prove that every "
            "original JSON value was preserved exactly. "
            "Perform value-level validation before treating "
            "the conversion as lossless."
        )

    finally:
        connection.close()


# ============================================================
# MAIN
# ============================================================

def main() -> None:
    for filename in FILES:
        convert_file(filename)

    print("\nAll requested conversions finished.")


if __name__ == "__main__":
    main()