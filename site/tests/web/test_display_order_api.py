"""Display order over HTTP: the shown order is a shuffle of the model order."""

from __future__ import annotations

import uuid

from sqlalchemy import select

from closet_site.recommendation.adapters.postgres import slate_items
from closet_site.recommendation.application import recommender_service
from closet_site.recommendation.domain.arms import RANDOM_ORDER

SESSION_PATH = "/api/v1/sessions"


def _ready_session(client, service, settings, display_order: str) -> str:
    settings.display_order = display_order
    response = client.post(SESSION_PATH, json={"department": "Men", "onboard": True})
    assert response.status_code == 201, response.text
    session_id = response.json()["session_id"]
    template = client.get(f"{SESSION_PATH}/{session_id}/onboarding").json()["items"]
    picks = [item["product_id"] for item in template[:3]]
    assert (
        client.post(
            f"{SESSION_PATH}/{session_id}/onboarding", json={"product_ids": picks}
        ).status_code
        == 200
    )
    return session_id


def test_random_display_shuffles_the_model_order(
    client, service, settings, stocked, monkeypatch
) -> None:
    # The shuffle is seeded by the session ID. This one's differs from the model order.
    fixed = uuid.UUID(int=1)
    with monkeypatch.context() as patch:
        patch.setattr(recommender_service.uuid, "uuid4", lambda: fixed)
        session_id = _ready_session(client, service, settings, RANDOM_ORDER)

    slate = client.post(f"{SESSION_PATH}/{session_id}/slates").json()

    shown = [item["product_id"] for item in slate["items"]]
    with stocked.connect() as connection:
        model_order = list(
            connection.scalars(
                select(slate_items.c.product_id).order_by(slate_items.c.model_position)
            )
        )
    assert sorted(shown) == sorted(model_order)
    assert shown != model_order


def test_model_display_is_the_default(client, service, settings) -> None:
    session_id = _ready_session(client, service, settings, "model")
    slate = client.post(f"{SESSION_PATH}/{session_id}/slates")
    assert slate.status_code == 200, slate.text
    ids = [item["product_id"] for item in slate.json()["items"]]
    assert len(set(ids)) == len(ids)
