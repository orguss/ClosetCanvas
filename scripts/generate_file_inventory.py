"""
============================================================
generate_file_inventory.py
------------------------------------------------------------
Purpose:
This program generates a Markdown table containing the row
counts, column names, and descriptions of the product 
metadata and customer review datasets stored in JSONL and 
Parquet formats.
------------------------------------------------------------
Usage:
> python scripts/generate_file_inventory.py
------------------------------------------------------------
Functionality:
- Accepts a directory or dataset file path from the user.
- Identifies the directory containing the dataset files.
- Counts JSONL records using DuckDB.
- Retrieves Parquet row counts from file metadata.
- Identifies all top-level columns in each dataset.
- Uses complete JSONL schema inference to identify fields.
- Reports the number of columns and their actual names.
- Generates a Markdown table suitable for documentation.
- Reports missing files and inspection errors.
- Returns a nonzero exit status if any file cannot be
  inspected successfully.
------------------------------------------------------------
Note:
- JSONL files must contain newline-delimited JSON records.
- The script reports top-level columns, not nested fields
  inside individual columns.
- JSONL schema inference uses the complete input to reduce
  the risk of missing columns that appear in later records.
- Parquet row counts are obtained from file metadata.
- The script does not modify the source or Parquet files.
============================================================
"""

import argparse
import sys
from pathlib import Path

import duckdb
import pyarrow.parquet as pq

# ============================================================
# CONFIGURATION
# ============================================================

FILES = {
    "meta_Clothing_Shoes_and_Jewelry.jsonl": (
        "Downloaded product metadata",
        "jsonl",
    ),
    "meta_Clothing_Shoes_and_Jewelry.parquet": (
        "Product metadata in Parquet format",
        "parquet",
    ),
    "review_Clothing_Shoes_and_Jewelry.jsonl": (
        "Downloaded customer reviews",
        "jsonl",
    ),
    "review_Clothing_Shoes_and_Jewelry.parquet": (
        "Customer reviews in Parquet format",
        "parquet",
    ),
}


# ============================================================
# SQL HELPERS
# ============================================================

def sql_string(value: str) -> str:
    """Safely quote a SQL string literal."""
    return "'" + value.replace("'", "''") + "'"


def source_query(path: Path) -> str:
    """
    Construct a DuckDB query for reading a JSONL file.

    The complete file is used for schema inference so that
    columns appearing later in the file are less likely to
    be omitted from the inferred schema.
    """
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


# ============================================================
# PATH RESOLUTION
# ============================================================

def resolve_source_directory(user_path: str) -> Path:
    """
    Resolve the directory containing the four dataset files.

    Accepted inputs:
    1. A project directory containing a 'source' directory.
    2. The 'source' directory itself.
    3. A directory directly containing the dataset files.
    4. The path to any one of the four dataset files.
    """
    path = Path(user_path).expanduser().resolve()

    if not path.exists():
        raise FileNotFoundError(
            f"The specified path does not exist: {path}"
        )

    if path.is_file():
        if path.name not in FILES:
            raise ValueError(
                "The supplied file is not one of the four "
                "supported dataset files.\n"
                f"Received: {path.name}\n"
                f"Supported files: {', '.join(FILES)}"
            )

        return path.parent

    if not path.is_dir():
        raise ValueError(
            f"The specified path is not a file or directory: "
            f"{path}"
        )

    # The user supplied the source directory itself.
    if path.name == "source":
        return path

    # The user supplied the project directory.
    source_directory = path / "source"

    if source_directory.is_dir():
        return source_directory

    # The supplied directory may directly contain the files.
    if any((path / filename).exists() for filename in FILES):
        return path

    # Treat the supplied directory as the project directory.
    # Missing files will be reported during inspection.
    return source_directory


# ============================================================
# JSONL INSPECTION
# ============================================================

def inspect_jsonl(path: Path) -> tuple[int, list[str]]:
    """
    Count JSONL records and identify all top-level columns.

    DuckDB performs the record counting and schema inference.

    Returns:
        A tuple containing:
        - The number of records.
        - The column names in the inferred schema.

    Raises:
        ValueError: If a nonempty JSONL file cannot be
                    inspected successfully.
        duckdb.Error: If DuckDB encounters a read or query error.
    """

    # An empty file contains zero records and provides no
    # schema from which column names can be inferred.
    if path.stat().st_size == 0:
        return 0, []

    query = source_query(path)

    connection = duckdb.connect()

    try:
        # ----------------------------------------------------
        # 1. Infer the complete source schema.
        # ----------------------------------------------------

        description = connection.execute(
            f"""
                DESCRIBE
                SELECT *
                FROM ({query}) AS source_data
            """
        ).fetchall()

        columns = [row[0] for row in description]

        # ----------------------------------------------------
        # 2. Count the actual JSONL records.
        # ----------------------------------------------------

        result = connection.execute(
            f"""
                SELECT COUNT(*)
                FROM ({query}) AS source_data
            """
        ).fetchone()

        if result is None:
            raise RuntimeError(
                f"Could not retrieve the row count for {path}"
            )

        row_count = result[0]

        if row_count is None:
            raise RuntimeError(
                f"DuckDB returned an invalid row count for {path}"
            )

        return int(row_count), columns

    finally:
        connection.close()


# ============================================================
# PARQUET INSPECTION
# ============================================================

def inspect_parquet(path: Path) -> tuple[int, list[str]]:
    """
    Retrieve the row count and top-level column names from
    Parquet metadata.

    This avoids scanning all Parquet records just to obtain
    the inventory information.

    Returns:
        A tuple containing:
        - The row count recorded in Parquet metadata.
        - The top-level column names.
    """

    parquet_file = pq.ParquetFile(str(path))

    metadata = parquet_file.metadata

    if metadata is None:
        raise RuntimeError(
            f"Parquet metadata is unavailable: {path}"
        )

    row_count = metadata.num_rows
    columns = parquet_file.schema_arrow.names

    return int(row_count), list(columns)


# ============================================================
# FILE INSPECTION
# ============================================================

def inspect_file(
    source_directory: Path,
    filename: str,
) -> dict:
    """
    Inspect one dataset file and return its inventory details.
    """

    description, file_format = FILES[filename]
    file_path = source_directory / filename

    print("\n" + "=" * 80)
    print(f"INSPECTING: {filename}")
    print("=" * 80)

    if not file_path.is_file():
        raise FileNotFoundError(
            f"Dataset file not found: {file_path}"
        )

    # --------------------------------------------------------
    # Inspect the file according to its format.
    # --------------------------------------------------------

    if file_format == "jsonl":
        row_count, columns = inspect_jsonl(file_path)

    elif file_format == "parquet":
        row_count, columns = inspect_parquet(file_path)

    else:
        raise ValueError(
            f"Unsupported file format: {file_format}"
        )

    # --------------------------------------------------------
    # Report the inspection results.
    # --------------------------------------------------------

    print(f"File: {file_path}")
    print(f"Format: {file_format.upper()}")
    print(f"Rows: {row_count:,}")
    print(f"Columns: {len(columns):,}")

    if columns:
        print("\nColumn names:")

        for index, column in enumerate(columns, start=1):
            print(f"  {index:>3}. {column}")

    else:
        print("Column names: None")

    print("\nFILE INSPECTION PASSED")

    return {
        "filename": filename,
        "rows": row_count,
        "columns": columns,
        "description": description,
        "status": "passed",
        "error": None,
    }


# ============================================================
# MARKDOWN REPORT
# ============================================================

def markdown_escape(value: str) -> str:
    """Escape characters that could break a Markdown table."""
    return str(value).replace("|", r"\|").replace("\n", " ")


def format_columns(columns: list[str]) -> str:
    """
    Format the complete column list for the Markdown table.

    Include both the column count and every top-level column
    name so the output can be used directly in documentation.
    """

    if not columns:
        return "0 fields"

    formatted_names = ", ".join(
        f"`{markdown_escape(column)}`"
        for column in columns
    )

    return f"{len(columns):,} fields: {formatted_names}"


def generate_markdown_report(results: list[dict]) -> str:
    """
    Generate the Files table in Markdown format.
    """

    lines = [
        "## Files",
        "",
        "| File | Rows | Columns | Description |",
        "|---|---:|---|---|",
    ]

    for result in results:
        filename = markdown_escape(
            f"source/{result['filename']}"
        )

        if result["status"] == "passed":
            rows = f"{result['rows']:,}"
            columns = format_columns(result["columns"])
        else:
            rows = "N/A"
            columns = "N/A"

        description = markdown_escape(
            result["description"]
        )

        lines.append(
            f"| `{filename}` | {rows} | {columns} | "
            f"{description} |"
        )

    return "\n".join(lines)


# ============================================================
# MAIN
# ============================================================

def main() -> None:
    """Inspect all configured files and generate the report."""

    parser = argparse.ArgumentParser(
        description=(
            "Generate a Markdown inventory of the product "
            "metadata and customer review datasets."
        )
    )

    parser.add_argument(
        "path",
        nargs="?",
        help=(
            "Project directory, source directory, or path "
            "to one of the four supported dataset files."
        ),
    )

    args = parser.parse_args()

    # --------------------------------------------------------
    # 1. Obtain the user-supplied path.
    # --------------------------------------------------------

    user_path = args.path

    if not user_path:
        user_path = input(
            "Enter the project directory, source directory, "
            "or dataset file path: "
        ).strip()

    if not user_path:
        print("\nERROR: No path was provided.")
        sys.exit(1)

    # --------------------------------------------------------
    # 2. Resolve the source directory.
    # --------------------------------------------------------

    try:
        source_directory = resolve_source_directory(user_path)

    except (FileNotFoundError, ValueError) as exc:
        print(f"\nERROR: {exc}")
        sys.exit(1)

    print("\n" + "=" * 80)
    print("DATASET FILE INVENTORY")
    print("=" * 80)
    print(f"Source directory: {source_directory}")

    # --------------------------------------------------------
    # 3. Inspect all four dataset files.
    # --------------------------------------------------------

    results = []
    all_passed = True

    for filename in FILES:
        try:
            result = inspect_file(
                source_directory,
                filename,
            )

        except Exception as exc:
            all_passed = False

            description, _ = FILES[filename]

            print(f"\nFILE INSPECTION FAILED: {filename}")
            print(f"Error: {exc}")

            result = {
                "filename": filename,
                "rows": None,
                "columns": [],
                "description": description,
                "status": "failed",
                "error": str(exc),
            }

        results.append(result)

        if result["status"] != "passed":
            all_passed = False

    # --------------------------------------------------------
    # 4. Generate and print the Markdown table.
    # --------------------------------------------------------

    report = generate_markdown_report(results)

    print("\n" + "=" * 80)
    print("GENERATED MARKDOWN TABLE")
    print("=" * 80)
    print()
    print(report)

    # --------------------------------------------------------
    # 5. Report the overall result.
    # --------------------------------------------------------

    print("\n" + "=" * 80)

    if all_passed:
        print("ALL FOUR FILES INSPECTED SUCCESSFULLY")
        print("The Markdown table contains the detected row counts")
        print("and column names for all four files.")
    else:
        print("INVENTORY INCOMPLETE")
        print("One or more files could not be inspected.")
        print("Review the errors before using the table.")
        sys.exit(1)


if __name__ == "__main__":
    main()