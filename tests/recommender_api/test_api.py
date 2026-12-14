"""HTTP contract tests for the recommender API."""

from concurrent.futures import ThreadPoolExecutor

import pytest


def _new_user(client) -> str:
    response = client.post("/api/v1/users")
    assert response.status_code == 201
    return response.json()["user_id"]


def _slate(client, user_id, department=None):
    body = {} if department is None else {"department": department}
    response = client.post(f"/api/v1/users/{user_id}/slates", json=body)
    assert response.status_code == 200, response.text
    return response.json()


def _ranking(slate):
    return [item["product_id"] for item in slate["items"]]


def test_create_user_returns_id_and_zero_rounds(client) -> None:
    user_id = _new_user(client)

    summary = client.get(f"/api/v1/users/{user_id}").json()

    assert summary["round_count"] == 0
    assert set(summary) == {"user_id", "round_count", "diagnostics"}


def test_slate_has_five_positioned_items_without_embeddings(client) -> None:
    user_id = _new_user(client)

    slate = _slate(client, user_id)

    assert slate["round"] == 1
    assert [item["position"] for item in slate["items"]] == [0, 1, 2, 3, 4]
    assert len(set(_ranking(slate))) == 5
    assert all("embedding" not in item for item in slate["items"])
    assert all(item["title"] for item in slate["items"])


def test_display_order_is_logged_on_history(client) -> None:
    user_id = _new_user(client)
    slate = _slate(client, user_id)

    history = client.get(f"/api/v1/users/{user_id}/history").json()

    assert history["rounds"][0]["displayed_product_ids"] == _ranking(slate)


def test_submit_ranking_advances_round_and_is_idempotent(client) -> None:
    user_id = _new_user(client)
    slate = _slate(client, user_id)
    ranking = list(reversed(_ranking(slate)))
    url = f"/api/v1/slates/{slate['recommendation_id']}/ranking"

    first = client.post(url, json={"user_id": user_id, "ranked_product_ids": ranking})
    again = client.post(url, json={"user_id": user_id, "ranked_product_ids": ranking})

    assert first.status_code == 200
    assert first.json() == {"round_count": 1, "duplicate": False, "next_slate": None}
    assert again.status_code == 200
    assert again.json()["duplicate"] is True
    assert again.json()["round_count"] == 1


def test_resubmitting_a_different_ranking_is_a_conflict(client) -> None:
    user_id = _new_user(client)
    slate = _slate(client, user_id)
    ranking = _ranking(slate)
    url = f"/api/v1/slates/{slate['recommendation_id']}/ranking"
    client.post(url, json={"user_id": user_id, "ranked_product_ids": ranking})

    response = client.post(
        url,
        json={"user_id": user_id, "ranked_product_ids": list(reversed(ranking))},
    )

    assert response.status_code == 409


def test_concurrent_different_rankings_yield_one_conflict(client) -> None:
    user_id = _new_user(client)
    slate = _slate(client, user_id)
    ranking = _ranking(slate)
    url = f"/api/v1/slates/{slate['recommendation_id']}/ranking"
    payloads = [
        {"user_id": user_id, "ranked_product_ids": ranking},
        {"user_id": user_id, "ranked_product_ids": list(reversed(ranking))},
    ]

    with ThreadPoolExecutor(max_workers=2) as pool:
        statuses = sorted(
            pool.map(lambda body: client.post(url, json=body).status_code, payloads)
        )

    assert statuses == [200, 409]


def test_invalid_ranking_is_unprocessable(client) -> None:
    user_id = _new_user(client)
    slate = _slate(client, user_id)
    ranking = _ranking(slate)[:4]

    response = client.post(
        f"/api/v1/slates/{slate['recommendation_id']}/ranking",
        json={"user_id": user_id, "ranked_product_ids": ranking},
    )

    assert response.status_code == 422


def test_next_slate_is_returned_with_the_ranking(client) -> None:
    user_id = _new_user(client)
    slate = _slate(client, user_id)

    response = client.post(
        f"/api/v1/slates/{slate['recommendation_id']}/ranking",
        json={
            "user_id": user_id,
            "ranked_product_ids": _ranking(slate),
            "next_slate": True,
        },
    )

    body = response.json()
    assert body["next_slate"]["round"] == 2
    assert len(body["next_slate"]["items"]) == 5


def test_unknown_user_and_slate_are_not_found(client) -> None:
    user_id = _new_user(client)
    slate = _slate(client, user_id)
    other = _new_user(client)

    assert client.post("/api/v1/users/missing/slates").status_code == 404
    assert client.get("/api/v1/users/missing").status_code == 404
    assert (
        client.post(
            "/api/v1/slates/missing/ranking",
            json={"user_id": user_id, "ranked_product_ids": ["a", "b"]},
        ).status_code
        == 404
    )
    assert (
        client.post(
            f"/api/v1/slates/{slate['recommendation_id']}/ranking",
            json={"user_id": other, "ranked_product_ids": _ranking(slate)},
        ).status_code
        == 404
    )


def test_catalog_item_and_unknown_item(client) -> None:
    product_id = _slate_product_id(client)

    found = client.get(f"/api/v1/catalog/{product_id}")

    assert found.status_code == 200
    assert found.json()["product_id"] == product_id
    assert found.json()["image_url"].startswith("https://")
    assert client.get("/api/v1/catalog/B999999999").status_code == 404


def _slate_product_id(client) -> str:
    user_id = _new_user(client)
    return _slate(client, user_id)["items"][0]["product_id"]


def test_catalog_map_has_two_coordinates_per_item(client) -> None:
    items = client.get("/api/v1/catalog/map").json()["items"]

    assert len(items) == 12
    assert {"product_id", "x", "y", "department", "clothing_type"} <= set(items[0])


def test_progress_reports_prequential_metrics_per_round(client) -> None:
    user_id = _new_user(client)
    slate = _slate(client, user_id)
    client.post(
        f"/api/v1/slates/{slate['recommendation_id']}/ranking",
        json={"user_id": user_id, "ranked_product_ids": _ranking(slate)},
    )

    progress = client.get(f"/api/v1/users/{user_id}/progress").json()

    assert len(progress["rounds"]) == 1
    entry = progress["rounds"][0]
    assert -1.0 <= entry["kendall_tau"] <= 1.0
    assert 0.0 <= entry["pairwise_accuracy"] <= 1.0


def test_health_reports_ok(client):
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_blank_user_id_is_not_found(client):
    assert client.get("/api/v1/users/%20").status_code == 404


def test_unknown_department_is_unprocessable(client):
    user_id = _new_user(client)

    response = client.post(
        f"/api/v1/users/{user_id}/slates", json={"department": "Nonexistent"}
    )

    assert response.status_code == 422


def test_oversized_ranking_is_rejected_by_schema():
    from pydantic import ValidationError

    from app.recommender_schemas import RankingRequest

    with pytest.raises(ValidationError):
        RankingRequest(user_id="u", ranked_product_ids=[f"X{i}" for i in range(51)])


def test_top_picks_compare_current_with_an_earlier_round(client) -> None:
    user_id = _new_user(client)
    assert client.get(f"/api/v1/users/{user_id}/top-picks").json()["earlier"] is None

    slate = _slate(client, user_id)
    client.post(
        f"/api/v1/slates/{slate['recommendation_id']}/ranking",
        json={
            "user_id": user_id,
            "ranked_product_ids": _ranking(slate),
            "next_slate": True,
        },
    )
    client.post(
        f"/api/v1/users/{user_id}/slates", json={}
    )  # second slate: its decision-time state has one update

    picks = client.get(f"/api/v1/users/{user_id}/top-picks").json()

    assert len(picks["current"]) == 5
    assert {"product_id", "title", "image_url"} <= set(picks["current"][0])
    assert len(picks["earlier"]) == 5
