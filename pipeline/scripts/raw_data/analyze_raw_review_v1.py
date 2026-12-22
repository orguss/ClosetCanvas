"""
============================================================
analyze_raw_review_v1.py
------------------------------------------------------------
Purpose:
Analyze the distribution of reviews submitted by individual
customers in the Closet Canvas Raw Review V1 dataset.
------------------------------------------------------------
Usage:
> uv run --package closet-pipeline --extra data python pipeline/scripts/raw_data/analyze_raw_review_v1.py
------------------------------------------------------------
Functionality:
- Read the Raw Review V1 Parquet file.
- Validate the required user_id column.
- Identify customers with valid, non-empty user_id values.
- Count the total number of reviews submitted by each
  customer.
- Calculate the distribution of customers by review count.
- Calculate the mean, median, standard deviation, minimum,
  and maximum number of reviews per customer.
- Calculate the 25th, 50th, 75th, 90th, 95th, and 99th
  percentiles of customer review counts.
- Calculate customer percentages and cumulative percentages
  for each review count.
- Validate the required verified_purchase column.
- Count reviews with verified_purchase set to TRUE.
- Count reviews with verified_purchase set to FALSE.
- Count reviews with missing verified_purchase values.
- Calculate verified and unverified purchase percentages,
  excluding missing values.
- Print a detailed analysis report to the terminal.
- Validate generated outputs before publishing them.
------------------------------------------------------------
Note:
- The input Raw Review V1 file is read-only.
- Each review record contributes one count to its customer.
- Customers with missing/blank user_id values are excluded.
- Each customer appears exactly once in the customer-level
  output.
- The distribution groups customers by total review count.
- Duplicate review records are retained and counted
  separately.
- Verified purchase statistics include all source review
  records, regardless of user_id validity.
- NULL verified_purchase values are reported separately.
- Verified purchase percentages exclude NULL values.
- A temporary output file is published only after validation.
- Analysis outputs are saved as Parquet and JSON files.
============================================================
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import duckdb

# =============================================================================
# CONFIGURATION
# =============================================================================

DEFAULT_INPUT = Path("data/raw/raw_review_v1.parquet")

DEFAULT_OUTPUT_DIR = Path(
    "pipeline/scripts/raw_data/work/analysis/review_distribution_v1"
)

USER_ID_COLUMN = "user_id"
VERIFIED_PURCHASE_COLUMN = "verified_purchase"

# =============================================================================
# HELPER FUNCTIONS
# =============================================================================


def sql_path(path: Path) -> str:
    """Convert a filesystem path into a safely quoted SQL string."""
    return "'" + str(path.resolve()).replace("'", "''") + "'"


def validate_input(input_path: Path) -> None:
    """Validate that the input Parquet file exists and contains user_id."""

    if not input_path.exists():
        raise FileNotFoundError(f"Input Parquet file does not exist: {input_path}")

    if not input_path.is_file():
        raise ValueError(f"Input path is not a file: {input_path}")

    con = duckdb.connect()

    try:
        schema = con.execute(
            f"DESCRIBE SELECT * FROM read_parquet({sql_path(input_path)})"
        ).fetchall()

        columns = {row[0] for row in schema}

        if USER_ID_COLUMN not in columns:
            raise ValueError(
                f"Required column '{USER_ID_COLUMN}' not found in input dataset."
            )

        if VERIFIED_PURCHASE_COLUMN not in columns:
            raise ValueError(
                f"Required column '{VERIFIED_PURCHASE_COLUMN}' not found in input dataset."
            )

    finally:
        con.close()


def get_row_count(con: duckdb.DuckDBPyConnection, table: str) -> int:
    """Return the number of rows in a DuckDB table."""
    return con.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]


def get_file_row_count(con: duckdb.DuckDBPyConnection, file_path: Path) -> int:
    """Return the number of rows in a Parquet file."""
    return con.execute(
        f"SELECT COUNT(*) FROM read_parquet({sql_path(file_path)})"
    ).fetchone()[0]


def calculate_summary(con: duckdb.DuckDBPyConnection) -> dict:
    """Calculate descriptive statistics for customer review counts."""

    result = con.execute(
        """
        SELECT
            COUNT(*) AS total_customers,
            SUM(review_count) AS total_reviews,
            AVG(review_count) AS mean_reviews,
            MEDIAN(review_count) AS median_reviews,
            STDDEV_POP(review_count) AS stddev_reviews,
            MIN(review_count) AS minimum_reviews,
            MAX(review_count) AS maximum_reviews,
            QUANTILE_CONT(review_count, 0.25) AS percentile_25,
            QUANTILE_CONT(review_count, 0.50) AS percentile_50,
            QUANTILE_CONT(review_count, 0.75) AS percentile_75,
            QUANTILE_CONT(review_count, 0.90) AS percentile_90,
            QUANTILE_CONT(review_count, 0.95) AS percentile_95,
            QUANTILE_CONT(review_count, 0.99) AS percentile_99
        FROM customer_counts
        """
    ).fetchone()

    columns = [
        "total_customers",
        "total_reviews",
        "mean_reviews",
        "median_reviews",
        "stddev_reviews",
        "minimum_reviews",
        "maximum_reviews",
        "percentile_25",
        "percentile_50",
        "percentile_75",
        "percentile_90",
        "percentile_95",
        "percentile_99",
    ]

    summary = dict(zip(columns, result, strict=True))

    # Convert DuckDB numeric types into JSON-compatible Python types.
    for key, value in summary.items():
        if value is not None:
            summary[key] = (
                int(value)
                if key
                in {
                    "total_customers",
                    "total_reviews",
                    "minimum_reviews",
                    "maximum_reviews",
                }
                else round(float(value), 4)
            )

    return summary


# =============================================================================
# MAIN PIPELINE
# =============================================================================


def create_review_distribution(input_path: Path, output_dir: Path) -> None:
    """
    Generate customer-level review counts and their distribution.

    Args:
        input_path: Input raw review Parquet file.
        output_dir: Directory for generated analysis outputs.
    """

    start_time = time.time()

    customer_output = output_dir / "customer_review_counts.parquet"
    distribution_output = output_dir / "review_count_distribution.parquet"
    summary_output = output_dir / "review_count_summary.json"

    # Temporary output paths.
    customer_temp = output_dir / "customer_review_counts.tmp.parquet"
    distribution_temp = output_dir / "review_count_distribution.tmp.parquet"
    summary_temp = output_dir / "review_count_summary.tmp.json"

    output_dir.mkdir(parents=True, exist_ok=True)

    con = duckdb.connect()

    try:
        # ---------------------------------------------------------------------
        # 1. VALIDATE INPUT
        # ---------------------------------------------------------------------

        validate_input(input_path)

        print("\n" + "=" * 72)
        print("CUSTOMER REVIEW DISTRIBUTION ANALYSIS")
        print("=" * 72)

        print(f"\nInput:      {input_path}")
        print(f"Output:     {output_dir}")

        # ---------------------------------------------------------------------
        # 2. PROFILE SOURCE DATA
        # ---------------------------------------------------------------------

        print("\n[1/6] Profiling source review dataset...")

        source_stats = con.execute(
            f"""
            SELECT
                COUNT(*) AS total_rows,

                COUNT(*) FILTER (
                    WHERE user_id IS NULL
                ) AS null_user_ids,

                COUNT(*) FILTER (
                    WHERE user_id IS NOT NULL
                    AND TRIM(CAST(user_id AS VARCHAR)) = ''
                ) AS blank_user_ids

            FROM read_parquet({sql_path(input_path)})
            """
        ).fetchone()

        # PROFILE VERIFIED PURCHASE DISTRIBUTION

        verified_stats = con.execute(
            f"""
            SELECT
                COUNT(*) FILTER (
                    WHERE verified_purchase IS TRUE
                ) AS verified_true,

                COUNT(*) FILTER (
                    WHERE verified_purchase IS FALSE
                ) AS verified_false,

                COUNT(*) FILTER (
                    WHERE verified_purchase IS NULL
                ) AS verified_null

            FROM read_parquet({sql_path(input_path)})
            """
        ).fetchone()

        verified_true, verified_false, verified_null = verified_stats

        verified_total = verified_true + verified_false

        verified_true_percentage = (
            verified_true * 100.0 / verified_total if verified_total else 0.0
        )

        verified_false_percentage = (
            verified_false * 100.0 / verified_total if verified_total else 0.0
        )

        total_rows, null_user_ids, blank_user_ids = source_stats

        excluded_rows = null_user_ids + blank_user_ids

        print(f"Total review records:       {total_rows:,}")
        print(f"Records with null user_id:  {null_user_ids:,}")
        print(f"Records with blank user_id: {blank_user_ids:,}")
        print(f"Excluded records:           {excluded_rows:,}")

        # ---------------------------------------------------------------------
        # 3. CREATE CUSTOMER-LEVEL REVIEW COUNTS
        # ---------------------------------------------------------------------

        print("\n[2/6] Calculating reviews per customer...")

        con.execute(
            f"""
            CREATE TEMP TABLE customer_counts AS

            SELECT
                CAST(user_id AS VARCHAR) AS user_id,
                COUNT(*) AS review_count

            FROM read_parquet({sql_path(input_path)})

            WHERE user_id IS NOT NULL
              AND TRIM(CAST(user_id AS VARCHAR)) <> ''

            GROUP BY user_id
            """
        )

        total_customers = get_row_count(con, "customer_counts")

        total_valid_reviews = con.execute(
            """
            SELECT SUM(review_count)
            FROM customer_counts
            """
        ).fetchone()[0]

        print(f"Customers identified:       {total_customers:,}")
        print(f"Reviews included:            {total_valid_reviews:,}")

        # ---------------------------------------------------------------------
        # 4. CREATE REVIEW COUNT DISTRIBUTION
        # ---------------------------------------------------------------------

        print("\n[3/6] Generating review count distribution...")

        con.execute(
            """
            CREATE TEMP TABLE review_distribution AS

            SELECT
                review_count,

                COUNT(*) AS customer_count,

                ROUND(
                    COUNT(*) * 100.0
                    / SUM(COUNT(*)) OVER (),
                    4
                ) AS customer_percentage,

                SUM(COUNT(*)) OVER (
                    ORDER BY review_count
                    ROWS BETWEEN UNBOUNDED PRECEDING
                    AND CURRENT ROW
                ) AS cumulative_customer_count,

                ROUND(
                    SUM(COUNT(*)) OVER (
                        ORDER BY review_count
                        ROWS BETWEEN UNBOUNDED PRECEDING
                        AND CURRENT ROW
                    ) * 100.0
                    / SUM(COUNT(*)) OVER (),
                    4
                ) AS cumulative_customer_percentage

            FROM customer_counts

            GROUP BY review_count

            ORDER BY review_count
            """
        )

        # ---------------------------------------------------------------------
        # 5. CALCULATE SUMMARY STATISTICS
        # ---------------------------------------------------------------------

        print("\n[4/6] Calculating summary statistics...")

        summary = calculate_summary(con)

        summary.update(
            {
                "source_file": str(input_path),
                "total_source_review_records": total_rows,
                "excluded_null_user_id_records": null_user_ids,
                "excluded_blank_user_id_records": blank_user_ids,
                "excluded_total_records": excluded_rows,
                "valid_review_records": total_valid_reviews,
                "analysis_method": "COUNT(*) GROUP BY user_id",
                "verified_purchase_true_count": verified_true,
                "verified_purchase_false_count": verified_false,
                "verified_purchase_null_count": verified_null,
                "verified_purchase_true_percentage": round(verified_true_percentage, 4),
                "verified_purchase_false_percentage": round(
                    verified_false_percentage, 4
                ),
            }
        )

        # ---------------------------------------------------------------------
        # 6. WRITE TEMPORARY OUTPUTS
        # ---------------------------------------------------------------------

        print("\n[5/6] Writing analysis outputs...")

        con.execute(
            f"""
            COPY (
                SELECT *
                FROM customer_counts
                ORDER BY review_count DESC, user_id
            )
            TO {sql_path(customer_temp)}
            (FORMAT PARQUET, COMPRESSION 'ZSTD')
            """
        )

        con.execute(
            f"""
            COPY (
                SELECT *
                FROM review_distribution
                ORDER BY review_count
            )
            TO {sql_path(distribution_temp)}
            (FORMAT PARQUET, COMPRESSION 'ZSTD')
            """
        )

        with summary_temp.open("w", encoding="utf-8") as file:
            json.dump(summary, file, indent=4)

        # ---------------------------------------------------------------------
        # 7. VALIDATE OUTPUTS
        # ---------------------------------------------------------------------

        print("\n[6/6] Validating generated outputs...")

        customer_output_rows = get_file_row_count(con, customer_temp)

        # distribution_output_rows = get_file_row_count(con, distribution_temp)

        distribution_customer_total = con.execute(
            f"""
            SELECT SUM(customer_count)
            FROM read_parquet({sql_path(distribution_temp)})
            """
        ).fetchone()[0]

        distribution_review_total = con.execute(
            f"""
            SELECT SUM(review_count * customer_count)
            FROM read_parquet({sql_path(distribution_temp)})
            """
        ).fetchone()[0]

        if customer_output_rows != total_customers:
            raise RuntimeError("Customer-level output row count validation failed.")

        if distribution_customer_total != total_customers:
            raise RuntimeError("Distribution customer count validation failed.")

        if distribution_review_total != total_valid_reviews:
            raise RuntimeError("Distribution review count validation failed.")

        if customer_output_rows == 0:
            raise RuntimeError(
                "No valid customers were found. Outputs will not be published."
            )

        # Validate expected output columns.
        customer_columns = {
            row[0]
            for row in con.execute(
                f"""
                DESCRIBE SELECT *
                FROM read_parquet({sql_path(customer_temp)})
                """
            ).fetchall()
        }

        distribution_columns = {
            row[0]
            for row in con.execute(
                f"""
                DESCRIBE SELECT *
                FROM read_parquet({sql_path(distribution_temp)})
                """
            ).fetchall()
        }

        expected_customer_columns = {
            "user_id",
            "review_count",
        }

        expected_distribution_columns = {
            "review_count",
            "customer_count",
            "customer_percentage",
            "cumulative_customer_count",
            "cumulative_customer_percentage",
        }

        if customer_columns != expected_customer_columns:
            raise RuntimeError("Customer-level output schema validation failed.")

        if distribution_columns != expected_distribution_columns:
            raise RuntimeError("Distribution output schema validation failed.")

        # ---------------------------------------------------------------------
        # 8. PUBLISH OUTPUTS
        # ---------------------------------------------------------------------

        customer_temp.replace(customer_output)
        distribution_temp.replace(distribution_output)
        summary_temp.replace(summary_output)

        # ---------------------------------------------------------------------
        # 9. TERMINAL REPORT
        # ---------------------------------------------------------------------

        elapsed_time = time.time() - start_time

        print("\n" + "=" * 72)
        print("ANALYSIS COMPLETED SUCCESSFULLY")
        print("=" * 72)

        print("\nCUSTOMER REVIEW STATISTICS")
        print("-" * 72)

        print(f"Total customers:       {summary['total_customers']:,}")
        print(f"Total reviews:         {summary['total_reviews']:,}")
        print(f"Average reviews:       {summary['mean_reviews']:.2f}")
        print(f"Median reviews:        {summary['median_reviews']:.2f}")
        print(f"Standard deviation:    {summary['stddev_reviews']:.2f}")
        print(f"Minimum reviews:       {summary['minimum_reviews']:,}")
        print(f"Maximum reviews:       {summary['maximum_reviews']:,}")

        print("\nVERIFIED PURCHASE DISTRIBUTION")
        print("-" * 72)

        print(f"Verified purchases (True):  {verified_true:,}")
        print(f"Unverified purchases (False): {verified_false:,}")
        print(f"Missing values (NULL):      {verified_null:,}")
        print(f"Total records:              {total_rows:,}")

        print(f"\nVerified percentage:        {verified_true_percentage:.2f}%")
        print(f"Unverified percentage:      {verified_false_percentage:.2f}%")

        print("\nREVIEW COUNT PERCENTILES")
        print("-" * 72)

        for percentile in [25, 50, 75, 90, 95, 99]:
            key = f"percentile_{percentile}"
            print(f"{percentile}th percentile: {summary[key]:,.2f}")

        print("\nOUTPUT FILES")
        print("-" * 72)

        print(f"Customer counts: {customer_output}")
        print(f"Distribution:    {distribution_output}")
        print(f"Summary:         {summary_output}")

        print("\nVALIDATION")
        print("-" * 72)

        print("Customer row count:       PASSED")
        print("Distribution totals:      PASSED")
        print("Review count totals:      PASSED")
        print("Output schema:            PASSED")

        print(f"\nExecution time: {elapsed_time:.2f} seconds")

        print("=" * 72)

    finally:
        con.close()

        # Remove temporary files if they remain after an error.
        for temp_file in [
            customer_temp,
            distribution_temp,
            summary_temp,
        ]:
            if temp_file.exists():
                temp_file.unlink()


# =============================================================================
# COMMAND LINE INTERFACE
# =============================================================================


def parse_arguments() -> argparse.Namespace:
    """Parse command-line arguments."""

    parser = argparse.ArgumentParser(
        description=(
            "Analyze the distribution of reviews submitted by individual customers."
        )
    )

    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT,
        help="Input raw review Parquet file.",
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory for generated analysis outputs.",
    )

    return parser.parse_args()


def main() -> int:
    """Run the analysis pipeline."""

    args = parse_arguments()

    try:
        create_review_distribution(
            input_path=args.input,
            output_dir=args.output_dir,
        )

        return 0

    except Exception as error:
        print(
            f"\nERROR: {error}",
            file=sys.stderr,
        )

        return 1


if __name__ == "__main__":
    raise SystemExit(main())
