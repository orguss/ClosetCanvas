"""
Automatic 10-round evaluation of the current Closet Canvas interactive recommender.

This simulates the current UI without a human:
1. Recommend a slate.
2. Simulate the user's best-to-worst ranking from TARGET_PREFERENCE.
3. Update PreferenceModel.
4. Recommend the next slate.
5. Repeat for 10 rounds.

Run from the Closet_Canvas project root:
    uv run python -m closet_canvas.evaluate_test_run
"""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path
from typing import Any

import numpy as np

from .preference_model import PreferenceModel
from .recommendation_engine import RecommendationEngine


# ============================================================
# CUSTOMIZE THIS SECTION FOR YOUR TEST USER
# ============================================================

TARGET_PREFERENCE = {
    "gender_terms": ["men", "mens", "men's", "male"],
    "color_terms": ["black"],
    "item_terms": ["shirt", "shirts", "pants", "trousers"],

    # Number of products shown by the interactive UI.
    "slate_size": 5,

    # Number of simulated UI rounds.
    "rounds": 10,

    # Match the current PreferenceModel setting.
    "learning_rate": 0.20,

    # Match the current RecommendationEngine setting.
    "diversity": 0.15,

    # Set to None if you do not want a department filter.
    "department": "Men",
}


PROJECT_ROOT = Path(__file__).resolve().parents[2]
PRODUCTS_PATH = PROJECT_ROOT / "data" / "processed" / "products.json"

OUTPUT_DIR = PROJECT_ROOT / "outputs" / "experiments" / "automatic_test_run"
RESULTS_JSON = OUTPUT_DIR / "results.json"
RESULTS_CSV = OUTPUT_DIR / "results.csv"
SUMMARY_JSON = OUTPUT_DIR / "summary.json"


def clean_text(value: Any) -> str:
    if value is None:
        return ""

    if isinstance(value, list):
        return " ".join(clean_text(x) for x in value)

    if isinstance(value, dict):
        return " ".join(
            f"{clean_text(k)} {clean_text(v)}"
            for k, v in value.items()
        )

    return str(value).lower()


def product_search_text(product: dict[str, Any]) -> str:
    fields = [
        "title",
        "description",
        "features",
        "categories",
        "department",
        "main_category",
        "brand",
        "store",
    ]

    return " ".join(
        clean_text(product.get(field))
        for field in fields
    )


def contains_term(text: str, terms: list[str]) -> bool:
    for term in terms:
        term = term.strip().lower()
        if not term:
            continue

        pattern = rf"(?<![a-z]){re.escape(term)}(?![a-z])"

        if re.search(pattern, text):
            return True

    return False


def target_relevance(product: dict[str, Any]) -> float:
    """
    Simulated user's preference score.

    1.00 = men's + black + shirt/pants
    0.75 = men's + black
    0.50 = any two target attributes
    0.25 = any one target attribute
    0.00 = none
    """
    text = product_search_text(product)

    gender = contains_term(
        text,
        TARGET_PREFERENCE["gender_terms"],
    )

    color = contains_term(
        text,
        TARGET_PREFERENCE["color_terms"],
    )

    item = contains_term(
        text,
        TARGET_PREFERENCE["item_terms"],
    )

    matches = sum([gender, color, item])

    if gender and color and item:
        return 1.00

    if matches == 2:
        return 0.75

    if matches == 1:
        return 0.25

    return 0.00


def simulated_user_ranking(
    product_ids: list[str],
    products_by_id: dict[str, dict[str, Any]],
) -> tuple[list[str], list[float]]:
    """
    Simulate the exact ranking operation a human performs in the UI.

    Products are ranked best -> worst according to the target preference.
    Ties use product ID so the experiment is deterministic.
    """
    scored = [
        (
            product_id,
            target_relevance(products_by_id[product_id]),
        )
        for product_id in product_ids
    ]

    scored.sort(key=lambda x: (-x[1], x[0]))

    return (
        [x[0] for x in scored],
        [x[1] for x in scored],
    )


def precision_at_k(scores: list[float], k: int) -> float:
    top = scores[:k]

    if not top:
        return 0.0

    # 0.75+ means the product satisfies at least two target attributes.
    relevant = sum(score >= 0.75 for score in top)

    return relevant / len(top)


def ndcg_at_k(scores: list[float], k: int) -> float:
    top = np.asarray(scores[:k], dtype=np.float32)

    if len(top) == 0:
        return 0.0

    discounts = 1.0 / np.log2(np.arange(2, len(top) + 2))

    dcg = float(np.sum(top * discounts))

    ideal = np.sort(top)[::-1]
    ideal_dcg = float(np.sum(ideal * discounts))

    if ideal_dcg == 0:
        return 0.0

    return dcg / ideal_dcg


def average_relevance(scores: list[float]) -> float:
    if not scores:
        return 0.0

    return float(np.mean(scores))


def diversity_score(
    product_ids: list[str],
    engine: RecommendationEngine,
) -> float:
    if len(product_ids) < 2:
        return 0.0

    vectors = np.vstack([
        engine.get_embedding(
            engine.get_index(product_id)
        )
        for product_id in product_ids
    ])

    similarity = vectors @ vectors.T
    pairwise = similarity[
        np.triu_indices_from(similarity, k=1)
    ]

    if len(pairwise) == 0:
        return 0.0

    return float(1.0 - np.mean(pairwise))


def load_products() -> list[dict[str, Any]]:
    if not PRODUCTS_PATH.exists():
        raise FileNotFoundError(
            f"Missing {PRODUCTS_PATH}. "
            "Run prepare_dataset.py first."
        )

    with PRODUCTS_PATH.open("r", encoding="utf-8") as f:
        products = json.load(f)

    if not isinstance(products, list):
        raise ValueError("products.json must contain a list.")

    return products


def evaluate_slate(
    product_ids: list[str],
    products_by_id: dict[str, dict[str, Any]],
    engine: RecommendationEngine,
) -> dict[str, Any]:
    scores = [
        target_relevance(products_by_id[product_id])
        for product_id in product_ids
    ]

    ranking, ranking_scores = simulated_user_ranking(
        product_ids,
        products_by_id,
    )

    return {
        "recommended_product_ids": product_ids,
        "recommended_relevance_scores": scores,
        "simulated_user_ranking": ranking,
        "simulated_user_ranking_scores": ranking_scores,
        "precision_at_5": precision_at_k(
            scores,
            min(5, len(scores)),
        ),
        "ndcg_at_5": ndcg_at_k(
            scores,
            min(5, len(scores)),
        ),
        "average_relevance": average_relevance(scores),
        "diversity": diversity_score(
            product_ids,
            engine,
        ),
    }


def run_experiment() -> dict[str, Any]:
    products = load_products()

    products_by_id = {
        str(product["product_id"]): product
        for product in products
        if product.get("product_id")
    }

    engine = RecommendationEngine()

    preference_model = PreferenceModel(
        dimension=engine.embedding_dimension,
        learning_rate=TARGET_PREFERENCE["learning_rate"],
    )

    slate_size = TARGET_PREFERENCE["slate_size"]
    rounds = TARGET_PREFERENCE["rounds"]
    department = TARGET_PREFERENCE["department"]
    diversity = TARGET_PREFERENCE["diversity"]

    shown_product_ids: set[str] = set()
    preference_vector = None

    round_results = []

    # Same behavior as the UI: initial recommendation has no learned
    # preference, so the engine explores using diversity.
    current_indices = engine.recommend(
        preference_vector=None,
        top_k=slate_size,
        department=department,
        excluded_ids=shown_product_ids,
        diversity=diversity,
    )

    current_ids = [
        engine.get_id(index)
        for index in current_indices
    ]

    for round_number in range(1, rounds + 1):

        # ----------------------------------------------------
        # UI STEP 1: show products
        # ----------------------------------------------------
        result = evaluate_slate(
            current_ids,
            products_by_id,
            engine,
        )

        # ----------------------------------------------------
        # UI STEP 2: human ranks products
        # Here we automatically simulate that ranking.
        # ----------------------------------------------------
        ranking_ids = result["simulated_user_ranking"]

        ranking_indices = [
            engine.get_index(product_id)
            for product_id in ranking_ids
        ]

        ranking_embeddings = np.vstack([
            engine.get_embedding(index)
            for index in ranking_indices
        ])

        # Because ranking_embeddings are already best -> worst,
        # the ranking permutation is [0, 1, 2, ...].
        position_ranking = list(range(len(ranking_ids)))

        old_preference = (
            preference_model.preference.copy()
            if preference_model.preference is not None
            else None
        )

        # ----------------------------------------------------
        # UI STEP 3: PreferenceModel.update()
        # ----------------------------------------------------
        preference_vector = preference_model.update(
            ranking_embeddings,
            position_ranking,
        )

        if old_preference is None:
            preference_update_norm = float(
                np.linalg.norm(preference_vector)
            )
        else:
            preference_update_norm = float(
                np.linalg.norm(
                    preference_vector - old_preference
                )
            )

        # ----------------------------------------------------
        # UI STEP 4: mark current products as shown
        # ----------------------------------------------------
        shown_product_ids.update(current_ids)

        # ----------------------------------------------------
        # UI STEP 5: recommend next slate
        # ----------------------------------------------------
        next_indices = engine.recommend(
            preference_vector=preference_vector,
            top_k=slate_size,
            department=department,
            excluded_ids=shown_product_ids,
            diversity=diversity,
        )

        next_ids = [
            engine.get_id(index)
            for index in next_indices
        ]

        # If the catalog is exhausted, use the same practical
        # fallback as the UI and allow repeats.
        if len(next_ids) < slate_size:
            fallback_indices = engine.recommend(
                preference_vector=preference_vector,
                top_k=slate_size,
                department=department,
                excluded_ids=set(),
                diversity=diversity,
            )

            next_ids = [
                engine.get_id(index)
                for index in fallback_indices
            ]

        result["round"] = round_number
        result["preference_update_norm"] = preference_update_norm
        result["next_recommendation_ids"] = next_ids

        result["recommended_products"] = [
            {
                "product_id": product_id,
                "title": products_by_id[product_id].get(
                    "title",
                    "",
                ),
                "store": products_by_id[product_id].get(
                    "store",
                    "",
                ),
                "department": products_by_id[product_id].get(
                    "department",
                    "",
                ),
                "target_relevance": target_relevance(
                    products_by_id[product_id]
                ),
            }
            for product_id in current_ids
            if product_id in products_by_id
        ]

        round_results.append(result)

        current_ids = next_ids

    precision = [
        x["precision_at_5"]
        for x in round_results
    ]

    ndcg = [
        x["ndcg_at_5"]
        for x in round_results
    ]

    relevance = [
        x["average_relevance"]
        for x in round_results
    ]

    diversity_values = [
        x["diversity"]
        for x in round_results
    ]

    summary = {
        "target_preference": TARGET_PREFERENCE,
        "rounds": rounds,
        "slate_size": slate_size,

        "initial_precision_at_5": precision[0],
        "final_precision_at_5": precision[-1],
        "precision_change": precision[-1] - precision[0],

        "initial_ndcg_at_5": ndcg[0],
        "final_ndcg_at_5": ndcg[-1],
        "ndcg_change": ndcg[-1] - ndcg[0],

        "initial_average_relevance": relevance[0],
        "final_average_relevance": relevance[-1],
        "average_relevance_change": (
            relevance[-1] - relevance[0]
        ),

        "initial_diversity": diversity_values[0],
        "final_diversity": diversity_values[-1],

        "mean_precision_at_5": float(np.mean(precision)),
        "mean_ndcg_at_5": float(np.mean(ndcg)),
        "mean_relevance": float(np.mean(relevance)),
        "mean_diversity": float(np.mean(diversity_values)),
    }

    return {
        "experiment": "Closet Canvas automatic UI simulation",
        "target_preference": TARGET_PREFERENCE,
        "round_results": round_results,
        "summary": summary,
    }


def save_results(results: dict[str, Any]) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    with RESULTS_JSON.open("w", encoding="utf-8") as f:
        json.dump(
            results,
            f,
            indent=2,
            ensure_ascii=False,
        )

    with SUMMARY_JSON.open("w", encoding="utf-8") as f:
        json.dump(
            results["summary"],
            f,
            indent=2,
            ensure_ascii=False,
        )

    fieldnames = [
        "round",
        "precision_at_5",
        "ndcg_at_5",
        "average_relevance",
        "diversity",
        "preference_update_norm",
        "recommended_product_ids",
        "simulated_user_ranking",
        "next_recommendation_ids",
    ]

    with RESULTS_CSV.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=fieldnames,
        )

        writer.writeheader()

        for result in results["round_results"]:
            row = {
                key: result.get(key)
                for key in fieldnames
            }

            row["recommended_product_ids"] = ",".join(
                result["recommended_product_ids"]
            )

            row["simulated_user_ranking"] = ",".join(
                result["simulated_user_ranking"]
            )

            row["next_recommendation_ids"] = ",".join(
                result["next_recommendation_ids"]
            )

            writer.writerow(row)


def main() -> None:
    print("=" * 70)
    print("Closet Canvas Automatic 10-Round Evaluation")
    print("=" * 70)

    print("\nTarget preference:")
    print(json.dumps(TARGET_PREFERENCE, indent=2))

    results = run_experiment()
    save_results(results)

    summary = results["summary"]

    print("\nRound-by-round results")
    print("-" * 70)
    print(
        f"{'Round':<8}"
        f"{'P@5':<10}"
        f"{'NDCG@5':<10}"
        f"{'Relevance':<12}"
        f"{'Diversity':<12}"
    )

    for result in results["round_results"]:
        print(
            f"{result['round']:<8}"
            f"{result['precision_at_5']:<10.3f}"
            f"{result['ndcg_at_5']:<10.3f}"
            f"{result['average_relevance']:<12.3f}"
            f"{result['diversity']:<12.3f}"
        )

    print("\nLearning change")
    print("-" * 70)
    print(
        f"Precision@5: "
        f"{summary['initial_precision_at_5']:.3f}"
        f" -> "
        f"{summary['final_precision_at_5']:.3f}"
        f" ({summary['precision_change']:+.3f})"
    )

    print(
        f"NDCG@5:     "
        f"{summary['initial_ndcg_at_5']:.3f}"
        f" -> "
        f"{summary['final_ndcg_at_5']:.3f}"
        f" ({summary['ndcg_change']:+.3f})"
    )

    print(
        f"Relevance:  "
        f"{summary['initial_average_relevance']:.3f}"
        f" -> "
        f"{summary['final_average_relevance']:.3f}"
        f" ({summary['average_relevance_change']:+.3f})"
    )

    print("\nSaved:")
    print(f"  {RESULTS_JSON}")
    print(f"  {RESULTS_CSV}")
    print(f"  {SUMMARY_JSON}")


if __name__ == "__main__":
    main()
