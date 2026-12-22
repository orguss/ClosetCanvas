"""
============================================================
plot_raw_review_v1.py
------------------------------------------------------------
Purpose:
Visualize the distribution of reviews submitted by individual
customers in the Closet Canvas Raw Review V1 dataset.
------------------------------------------------------------
Usage:
> uv run --package closet-pipeline --extra data python pipeline/scripts/raw_data/plot_raw_review_v1.py
------------------------------------------------------------
Functionality:
- Read customer-level review counts from the analysis output.
- Generate a full review count distribution histogram.
- Generate a zoomed histogram covering customers up to the
  99th percentile of review counts.
- Display mean and median review counts on both plots.
- Save both plots as high-resolution PNG files.
------------------------------------------------------------
Note:
- The customer-level Parquet file is read-only.
- Each observation represents one individual customer.
- The full distribution uses logarithmic bins and axes.
- The zoomed distribution uses a linear scale.
- Customers above the 99th percentile remain included in
  the full distribution.
- Plot files are saved in the analysis output directory.
============================================================
"""

from pathlib import Path

import duckdb
import matplotlib.pyplot as plt
import numpy as np

# ============================================================
# CONFIGURATION
# ============================================================

INPUT_FILE = Path(
    "pipeline/scripts/raw_data/work/analysis/review_distribution_v1/customer_review_counts.parquet"
)

OUTPUT_DIR = Path("pipeline/scripts/raw_data/work/analysis/plots")


# ============================================================
# MAIN PIPELINE
# ============================================================


def main():

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Input file not found: {INPUT_FILE}\n"
            "Run analyze_review_distribution.py first."
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    con = duckdb.connect()

    try:
        # ----------------------------------------------------
        # 1. LOAD CUSTOMER REVIEW COUNTS
        # ----------------------------------------------------

        print("\nLoading customer review counts...")

        result = con.execute(
            """
            SELECT review_count
            FROM read_parquet(?)
            WHERE review_count > 0
            """,
            [str(INPUT_FILE)],
        )

        review_counts = np.array([row[0] for row in result.fetchall()], dtype=np.int64)

    finally:
        con.close()

    if len(review_counts) == 0:
        raise ValueError("No valid customer review counts found.")

    # --------------------------------------------------------
    # 2. CALCULATE STATISTICS
    # --------------------------------------------------------

    mean_reviews = np.mean(review_counts)
    median_reviews = np.median(review_counts)
    percentile_99 = np.percentile(review_counts, 99)
    maximum_reviews = np.max(review_counts)

    print("\nCUSTOMER REVIEW STATISTICS")
    print("-" * 50)
    print(f"Customers:       {len(review_counts):,}")
    print(f"Mean:            {mean_reviews:.2f}")
    print(f"Median:          {median_reviews:.2f}")
    print(f"99th percentile: {percentile_99:.2f}")
    print(f"Maximum:         {maximum_reviews:,}")

    # --------------------------------------------------------
    # 2.1 EXACT CUSTOMER COUNTS FOR 1 TO 10 REVIEWS
    # --------------------------------------------------------

    print("\nEXACT CUSTOMER COUNTS: 1 TO 10 REVIEWS")
    print("-" * 50)

    customer_frequency = np.bincount(review_counts)

    print(f"{'Review Count':<20}{'Number of Customers':>20}")
    print("-" * 40)

    for count in range(1, 11):
        customer_count = (
            customer_frequency[count] if count < len(customer_frequency) else 0
        )

        print(f"{count:<20}{customer_count:>20,}")

    # --------------------------------------------------------
    # 3. FULL DISTRIBUTION
    # --------------------------------------------------------

    print("\nGenerating full distribution plot...")

    positive_counts = review_counts[review_counts > 0]

    # Logarithmic bins handle a highly skewed distribution.
    bins = np.geomspace(1, maximum_reviews + 1, 60)

    plt.figure(figsize=(12, 7))

    plt.hist(positive_counts, bins=bins, edgecolor="black", alpha=0.8)

    plt.xscale("log")
    plt.yscale("log")

    plt.axvline(
        mean_reviews, linestyle="--", linewidth=2, label=f"Mean: {mean_reviews:.2f}"
    )

    plt.axvline(
        median_reviews,
        linestyle=":",
        linewidth=2,
        label=f"Median: {median_reviews:.2f}",
    )

    plt.title("Full Distribution of Customer Review Counts", fontsize=15)

    plt.xlabel("Number of Reviews per Customer (log scale)")
    plt.ylabel("Number of Customers (log scale)")

    plt.legend()
    plt.grid(alpha=0.25)
    plt.tight_layout()

    full_plot = OUTPUT_DIR / "review_distribution_full.png"

    plt.savefig(full_plot, dpi=300, bbox_inches="tight")

    plt.close()

    # --------------------------------------------------------
    # 4. ZOOMED DISTRIBUTION UP TO 99TH PERCENTILE
    # --------------------------------------------------------

    print("Generating zoomed distribution plot...")

    zoomed_counts = review_counts[review_counts <= percentile_99]

    upper_limit = max(1, int(np.ceil(percentile_99)))

    plt.figure(figsize=(12, 7))

    plt.hist(
        zoomed_counts, bins=50, range=(1, upper_limit + 1), edgecolor="black", alpha=0.8
    )

    plt.axvline(
        mean_reviews, linestyle="--", linewidth=2, label=f"Mean: {mean_reviews:.2f}"
    )

    plt.axvline(
        median_reviews,
        linestyle=":",
        linewidth=2,
        label=f"Median: {median_reviews:.2f}",
    )

    plt.title("Customer Review Distribution (Up to 99th Percentile)", fontsize=15)

    plt.xlabel("Number of Reviews per Customer")
    plt.ylabel("Number of Customers")

    plt.legend()
    plt.grid(alpha=0.25)
    plt.tight_layout()

    zoomed_plot = OUTPUT_DIR / "review_distribution_p99.png"

    plt.savefig(zoomed_plot, dpi=300, bbox_inches="tight")

    plt.close()

    # --------------------------------------------------------
    # 5. REPORT
    # --------------------------------------------------------

    print("\n" + "=" * 60)
    print("PLOTTING COMPLETED")
    print("=" * 60)

    print(f"\nFull distribution:  {full_plot}")
    print(f"Zoomed distribution: {zoomed_plot}")

    print("\nBoth plots saved successfully.")


if __name__ == "__main__":
    main()
