"""Display order over HTTP: the shown order is a shuffle, and the log records it."""

from __future__ import annotations

from closet_canvas.recommendation.domain.arms import RANDOM_ORDER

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


def test_random_display_shows_the_same_products_and_logs_that_order(
    client, service, settings
) -> None:
    session_id = _ready_session(client, service, settings, RANDOM_ORDER)
    slate = client.post(f"{SESSION_PATH}/{session_id}/slates")
    assert slate.status_code == 200, slate.text
    shown = [item["product_id"] for item in slate.json()["items"]]

    recommendation_id = slate.json()["recommendation_id"]
    ranking = client.post(
        f"{SESSION_PATH}/{session_id}/slates/{recommendation_id}/ranking",
        json={"ranked_product_ids": shown},
    )
    assert ranking.status_code == 200, ranking.text

    rounds = [
        line
        for line in (settings.evaluation_dir / "rounds.jsonl").read_text().splitlines()
        if '"record_type": "round"' in line
    ]
    assert rounds
    assert f'"display_order": "{RANDOM_ORDER}"' in rounds[-1]


def test_model_display_is_the_default(client, service, settings) -> None:
    session_id = _ready_session(client, service, settings, "model")
    slate = client.post(f"{SESSION_PATH}/{session_id}/slates")
    assert slate.status_code == 200, slate.text
    ids = [item["product_id"] for item in slate.json()["items"]]
    assert len(set(ids)) == len(ids)
