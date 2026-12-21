"""Onboarding: a fixed template of distinct products that seeds a new user's preference.

The template is chosen by farthest-point sampling over the eligible catalog, so its
products spread across the embedding space instead of clustering. The user picks
``PICK_COUNT`` of them. Each pick is treated as preferred over every unpicked product:
that is a pairwise signal the existing preference and policy updates already consume.
The order among picks is not asked, so no pairs are created between picks.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
from numpy.typing import NDArray

from closet_canvas.recommendation.domain.feedback import ProcessedFeedback
from closet_canvas.recommendation.domain.types import RankingFeedback

TEMPLATE_SIZE = 9
PICK_COUNT = 3
TYPICAL_FRACTION = 0.5


def select_template(
    embeddings: Mapping[str, NDArray[np.floating]],
    size: int = TEMPLATE_SIZE,
    typical_fraction: float = TYPICAL_FRACTION,
) -> tuple[str, ...]:
    """Pick ``size`` products that are far apart in cosine distance.

    Candidates are first limited to the most typical ``typical_fraction`` of the catalog
    (closest to its mean direction). Without this, farthest-point sampling picks outliers
    such as watches listed under apparel. Deterministic: the first product is the most
    central one, then each step adds the product least similar to every product already
    chosen. Ties go to the smaller ID.
    """
    if len(embeddings) < size:
        raise ValueError(f"need at least {size} products to build a template")

    ids = sorted(embeddings)
    matrix = np.asarray(
        [embeddings[product_id] for product_id in ids], dtype=np.float64
    )
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    if np.any(norms == 0.0):
        raise ValueError("embeddings must be non-zero")
    matrix /= norms

    centrality = matrix @ matrix.mean(axis=0)
    typical_count = max(size, int(len(ids) * typical_fraction))
    typical = np.sort(np.argsort(-centrality, kind="stable")[:typical_count])
    ids = [ids[index] for index in typical]
    matrix = matrix[typical]
    centrality = centrality[typical]

    first = int(np.argmax(centrality))
    chosen = [first]
    available = np.ones(len(ids), dtype=bool)
    available[first] = False
    # Highest similarity to any chosen product; the next pick minimises it.
    nearest = matrix @ matrix[first]

    while len(chosen) < size:
        masked = np.where(available, nearest, np.inf)
        candidate = int(np.argmin(masked))
        chosen.append(candidate)
        available[candidate] = False
        nearest = np.maximum(nearest, matrix @ matrix[candidate])

    return tuple(ids[index] for index in chosen)


def onboarding_feedback(
    user_id: str,
    template: Sequence[str],
    picked: Sequence[str],
) -> ProcessedFeedback:
    """Turn the user's picks into pairwise feedback over the template.

    Every pick beats every unpicked product. Rewards are 1.0 for picks and 0.0 otherwise.
    """
    template_ids = tuple(template)
    picked_ids = tuple(picked)

    if len(picked_ids) != PICK_COUNT:
        raise ValueError(f"exactly {PICK_COUNT} products must be picked")
    if len(set(picked_ids)) != len(picked_ids):
        raise ValueError("picked products must be unique")
    if len(set(template_ids)) != len(template_ids):
        raise ValueError("template products must be unique")
    if not set(picked_ids).issubset(template_ids):
        raise ValueError("picked products must come from the template")

    picked_set = set(picked_ids)
    unpicked = tuple(
        product_id for product_id in template_ids if product_id not in picked_set
    )
    ranked = (*picked_ids, *unpicked)

    return ProcessedFeedback(
        feedback=RankingFeedback(
            recommendation_id=f"onboarding-{user_id}",
            user_id=user_id,
            ranked_product_ids=ranked,
        ),
        displayed_positions=tuple(
            (product_id, index) for index, product_id in enumerate(template_ids)
        ),
        pairwise_preferences=tuple(
            (winner, loser) for winner in picked_ids for loser in unpicked
        ),
        rewards=tuple((product_id, 1.0) for product_id in picked_ids)
        + tuple((product_id, 0.0) for product_id in unpicked),
    )
