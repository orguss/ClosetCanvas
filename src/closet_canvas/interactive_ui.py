from __future__ import annotations

from pathlib import Path

import gradio as gr
import numpy as np

from .interaction_logger import InteractionLogger
from .preference_model import PreferenceModel
from .recommendation_engine import (
    RecommendationEngine,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]

NUM_RECOMMENDATIONS = 5
DEPARTMENT = None

LEARNING_RATE = 0.20
DIVERSITY = 0.15


engine = RecommendationEngine()

logger = InteractionLogger()

preference_model_template = PreferenceModel(
    embedding_dim=engine.embedding_dimension,
    learning_rate=LEARNING_RATE,
)


def new_preference_vector() -> np.ndarray:
    return np.zeros(
        engine.embedding_dimension,
        dtype=np.float32,
    )


def make_initial_session() -> dict:
    return {
        "session_id": (
            logger.create_session_id()
        ),
        "round": 0,
        "user_embedding": new_preference_vector(),
        "shown_product_ids": [],
        "ranking_history": [],
        "recommendation_history": [],
    }


def get_product_image_path(
    product: dict,
) -> str | None:
    """
    Return the local image path if available.

    Local files are preferred over remote URLs.
    """

    image_path = product.get(
        "image_path"
    )

    if image_path:
        path = Path(image_path)

        if not path.is_absolute():
            path = PROJECT_ROOT / path

        if path.exists() and path.is_file():
            return str(path)

    return None


def format_price(
    price,
) -> str:
    if price is None:
        return ""

    text = str(price).strip()

    if not text:
        return ""

    return f"Price: {text}"


def format_product_metadata(
    product: dict,
) -> str:

    title = str(
        product.get(
            "title",
            "Untitled product",
        )
    )

    store = str(
        product.get(
            "store"
        )
        or product.get(
            "brand"
        )
        or ""
    )

    department = str(
        product.get(
            "department",
            "",
        )
    )

    price = format_price(
        product.get("price")
    )

    rating = product.get(
        "average_rating"
    )

    metadata = []

    if store:
        metadata.append(
            f"Brand: {store}"
        )

    if department:
        metadata.append(
            f"Department: {department.title()}"
        )

    if price:
        metadata.append(
            price
        )

    if rating is not None:
        metadata.append(
            f"Rating: {rating}"
        )

    metadata_text = "\n".join(
        metadata
    )

    if metadata_text:
        return (
            f"### {title}\n\n"
            f"{metadata_text}"
        )

    return f"### {title}"


def product_id_from_index(
    index: int,
) -> str:
    return engine.get_id(
        index
    )


def indices_to_ids(
    indices: list[int],
) -> list[str]:

    return [
        product_id_from_index(index)
        for index in indices
    ]


def ids_to_indices(
    product_ids: list[str],
) -> list[int]:

    return [
        engine.get_index(product_id)
        for product_id in product_ids
    ]


def build_recommendation_outputs(
    indices: list[int],
) -> tuple:

    image_values = []
    metadata_values = []

    for index in indices:
        product = engine.get_product(
            index
        )

        image_path = get_product_image_path(
            product
        )

        image_values.append(
            image_path
        )

        metadata_values.append(
            format_product_metadata(
                product
            )
        )

    while len(image_values) < NUM_RECOMMENDATIONS:
        image_values.append(None)
        metadata_values.append("")

    return (
        image_values,
        metadata_values,
    )


def get_initial_recommendations() -> list[int]:
    """Generate a diverse exploration slate."""

    indices = engine.recommend(
        preference_vector=None,
        top_k=NUM_RECOMMENDATIONS,
        department=DEPARTMENT,
        excluded_ids=set(),
        diversity=DIVERSITY,
    )

    return indices


def initial_ui_state():
    session = make_initial_session()

    indices = get_initial_recommendations()

    product_ids = indices_to_ids(
        indices
    )

    session[
        "current_product_ids"
    ] = product_ids

    session[
        "recommendation_history"
    ].append(
        {
            "round": 0,
            "product_ids": product_ids,
        }
    )

    images, metadata = (
        build_recommendation_outputs(
            indices
        )
    )

    return (
        session,
        *images,
        *metadata,
        *(
            [None]
            * NUM_RECOMMENDATIONS
        ),
        "Round 1: Rank the products from best to worst.",
    )


def validate_ranking(
    rank_values: list,
) -> tuple[bool, str]:

    if any(
        value is None
        or str(value).strip() == ""
        for value in rank_values
    ):
        return (
            False,
            "Please assign a rank to every product.",
        )

    try:
        ranks = [
            int(value)
            for value in rank_values
        ]

    except (
        TypeError,
        ValueError,
    ):
        return (
            False,
            "Ranks must be integers.",
        )

    expected = set(
        range(
            1,
            NUM_RECOMMENDATIONS + 1,
        )
    )

    if set(ranks) != expected:
        return (
            False,
            "Each rank from 1 to "
            f"{NUM_RECOMMENDATIONS} must be used exactly once.",
        )

    return True, ""


def submit_ranking(
    session: dict,
    rank1,
    rank2,
    rank3,
    rank4,
    rank5,
):
    if not session:
        session = make_initial_session()

    rank_values = [
        rank1,
        rank2,
        rank3,
        rank4,
        rank5,
    ]

    valid, error = validate_ranking(
        rank_values
    )

    if not valid:
        empty_images = [None] * NUM_RECOMMENDATIONS
        empty_metadata = [""] * NUM_RECOMMENDATIONS

        return (
            session,
            *empty_images,
            *empty_metadata,
            *rank_values,
            error,
        )

    current_product_ids = session.get(
        "current_product_ids",
        [],
    )

    if len(current_product_ids) != (
        NUM_RECOMMENDATIONS
    ):
        raise ValueError(
            "Session does not contain the "
            "expected number of products."
        )

    current_indices = ids_to_indices(
        current_product_ids
    )

    ranks = [
        int(value)
        for value in rank_values
    ]

    ranked_positions = sorted(
        range(NUM_RECOMMENDATIONS),
        key=lambda position: ranks[position],
    )

    ranked_product_ids = [
        current_product_ids[position]
        for position in ranked_positions
    ]

    ranking_embeddings = np.vstack(
        [
            engine.get_embedding(index)
            for index in current_indices
        ]
    )

    ranking_indices = [
        current_indices[position]
        for position in ranked_positions
    ]

    ordered_embeddings = np.vstack(
        [
            engine.get_embedding(index)
            for index in ranking_indices
        ]
    )

    previous_preference = np.asarray(
        session.get(
            "user_embedding"
        ),
        dtype=np.float32,
    )

    if previous_preference.shape != (
        engine.embedding_dimension,
    ):
        previous_preference = (
            new_preference_vector()
        )

    preference_model = PreferenceModel(
        embedding_dim=engine.embedding_dimension,
        learning_rate=LEARNING_RATE,
    )

    preference_model.preference = (
        previous_preference.copy()
    )

    preference_model.num_updates = int(
        session.get(
            "preference_updates",
            0,
        )
    )

    preference = (
        preference_model.update(
            embeddings=ranking_embeddings,
            ranking=[
                current_indices.index(
                    index
                )
                for index in ranking_indices
            ],
        )
    )

    update_norm = float(
        np.linalg.norm(
            preference
            - previous_preference
        )
    )

    already_shown = set(
        session.get(
            "shown_product_ids",
            [],
        )
    )

    already_shown.update(
        current_product_ids
    )

    next_indices = engine.recommend(
        preference_vector=preference,
        top_k=NUM_RECOMMENDATIONS,
        department=DEPARTMENT,
        excluded_ids=already_shown,
        diversity=DIVERSITY,
    )

    if len(next_indices) < (
        NUM_RECOMMENDATIONS
    ):
        next_indices = engine.recommend(
            preference_vector=preference,
            top_k=NUM_RECOMMENDATIONS,
            department=DEPARTMENT,
            excluded_ids=set(),
            diversity=DIVERSITY,
        )

    next_product_ids = indices_to_ids(
        next_indices
    )

    round_number = int(
        session.get(
            "round",
            0,
        )
    ) + 1

    ranking_history = list(
        session.get(
            "ranking_history",
            [],
        )
    )

    ranking_history.append(
        {
            "round": round_number,
            "product_ids": ranked_product_ids,
            "ranks": {
                product_id: rank
                for product_id, rank
                in zip(
                    current_product_ids,
                    ranks,
                )
            },
        }
    )

    recommendation_history = list(
        session.get(
            "recommendation_history",
            [],
        )
    )

    recommendation_history.append(
        {
            "round": round_number,
            "product_ids": next_product_ids,
        }
    )

    shown_product_ids = list(
        already_shown
    )

    session = {
        "session_id": session[
            "session_id"
        ],
        "round": round_number,
        "user_embedding": preference,
        "preference_updates": (
            preference_model.num_updates
        ),
        "shown_product_ids": (
            shown_product_ids
        ),
        "current_product_ids": (
            next_product_ids
        ),
        "ranking_history": ranking_history,
        "recommendation_history": (
            recommendation_history
        ),
    }

    ranking_scores = {}

    weights = (
        PreferenceModel.ranking_weights(
            NUM_RECOMMENDATIONS
        )
    )

    for position, product_id in enumerate(
        ranked_product_ids
    ):
        ranking_scores[
            product_id
        ] = float(
            weights[position]
        )

    logger.log_round(
        session_id=session[
            "session_id"
        ],
        round_number=round_number,
        shown_product_ids=current_product_ids,
        ranking=ranked_product_ids,
        recommendation_product_ids=next_product_ids,
        ranking_scores=ranking_scores,
        preference_update_norm=update_norm,
    )

    images, metadata = (
        build_recommendation_outputs(
            next_indices
        )
    )

    status = (
        f"Round {round_number + 1}: "
        "Rank these products from best to worst."
    )

    return (
        session,
        *images,
        *metadata,
        *(
            [None]
            * NUM_RECOMMENDATIONS
        ),
        status,
    )


def reset_session():
    return initial_ui_state()


def build_interface():
    initial_session = make_initial_session()

    with gr.Blocks(
        title="Closet Canvas",
    ) as demo:

        gr.Markdown(
            """
# Closet Canvas

An interactive personalized fashion recommender.

Rank the five products from best to worst.
Closet Canvas uses your ranking to update a
preference representation and generate the next
personalized slate.
"""
        )

        session_state = gr.State(
            initial_session
        )

        gr.Markdown(
            "## Recommended products"
        )

        image_components = []
        metadata_components = []

        with gr.Row():
            for _ in range(
                NUM_RECOMMENDATIONS
            ):
                with gr.Column():
                    image = gr.Image(
                        label="",
                        type="filepath",
                        interactive=False,
                        height=280,
                    )

                    metadata = gr.Markdown(
                        ""
                    )

                    image_components.append(
                        image
                    )

                    metadata_components.append(
                        metadata
                    )

        gr.Markdown(
            "## Your ranking"
        )

        rank_components = []

        rank_choices = [
            str(rank)
            for rank in range(
                1,
                NUM_RECOMMENDATIONS + 1,
            )
        ]

        with gr.Row():
            for position in range(
                NUM_RECOMMENDATIONS
            ):
                dropdown = gr.Dropdown(
                    choices=rank_choices,
                    label=(
                        f"Product {position + 1} "
                        "rank"
                    ),
                    value=None,
                    interactive=True,
                )

                rank_components.append(
                    dropdown
                )

        with gr.Row():
            submit_button = gr.Button(
                "Submit ranking",
                variant="primary",
            )

            reset_button = gr.Button(
                "Start new session",
            )

        status = gr.Markdown(
            "Preparing recommendations..."
        )

        submit_button.click(
            fn=submit_ranking,
            inputs=[
                session_state,
                *rank_components,
            ],
            outputs=[
                session_state,
                *image_components,
                *metadata_components,
                *rank_components,
                status,
            ],
        )

        reset_button.click(
            fn=reset_session,
            inputs=[],
            outputs=[
                session_state,
                *image_components,
                *metadata_components,
                *rank_components,
                status,
            ],
        )

        demo.load(
            fn=initial_ui_state,
            inputs=[],
            outputs=[
                session_state,
                *image_components,
                *metadata_components,
                *rank_components,
                status,
            ],
        )

    return demo


def main():
    demo = build_interface()

    demo.launch(
        allowed_paths=[
            str(
                PROJECT_ROOT / "data"
            )
        ],
        show_error=True,
    )


if __name__ == "__main__":
    main()