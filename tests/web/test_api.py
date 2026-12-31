"""Session API: create, slate, ranking, stop rule, picks, errors and idempotency."""

import pytest

SESSION_PATH = "/api/v1/sessions"


def _start(client) -> str:
    response = client.post(SESSION_PATH)
    assert response.status_code == 201
    return response.json()["session_id"]


def _slate(client, session_id: str) -> dict:
    response = client.post(f"{SESSION_PATH}/{session_id}/slates")
    assert response.status_code == 200, response.text
    return response.json()


def _rank(client, session_id, slate, ranked=None):
    ranking = ranked or [item["product_id"] for item in slate["items"]]
    return client.post(
        f"{SESSION_PATH}/{session_id}/slates/{slate['recommendation_id']}/ranking",
        json={"ranked_product_ids": ranking},
    )


def test_new_session_is_active_with_no_rounds(client) -> None:
    session_id = _start(client)

    body = client.get(f"{SESSION_PATH}/{session_id}").json()

    assert body["state"] == "active"
    assert body["round_count"] == 0
    assert body["pending_slate"] is None


def test_slate_has_five_items_with_positions(client) -> None:
    session_id = _start(client)

    slate = _slate(client, session_id)

    assert [item["position"] for item in slate["items"]] == list(range(5))
    assert slate["round"] == 1


def test_pending_slate_is_returned_not_replaced(client) -> None:
    session_id = _start(client)
    first = _slate(client, session_id)

    second = _slate(client, session_id)

    assert second["recommendation_id"] == first["recommendation_id"]


def test_unranked_slate_survives_reload(client) -> None:
    session_id = _start(client)
    slate = _slate(client, session_id)

    status = client.get(f"{SESSION_PATH}/{session_id}").json()

    assert status["pending_slate"]["recommendation_id"] == slate["recommendation_id"]


def test_two_no_change_slates_settle_the_session(client) -> None:
    session_id = _start(client)

    first = _rank(client, session_id, _slate(client, session_id)).json()
    assert first["no_change"] is True
    assert first["state"] == "active"

    second = _rank(client, session_id, _slate(client, session_id)).json()

    assert second["state"] == "settled"
    assert second["round_count"] == 2


def test_a_change_resets_settling(client) -> None:
    session_id = _start(client)
    _rank(client, session_id, _slate(client, session_id))
    slate = _slate(client, session_id)

    changed = list(reversed([item["product_id"] for item in slate["items"]]))
    response = _rank(client, session_id, slate, ranked=changed).json()

    assert response["no_change"] is False
    assert response["state"] == "active"


def test_settled_session_keeps_ranking(client) -> None:
    session_id = _start(client)
    _rank(client, session_id, _slate(client, session_id))
    _rank(client, session_id, _slate(client, session_id))

    response = _rank(client, session_id, _slate(client, session_id))

    assert response.status_code == 200
    assert response.json()["state"] == "settled"


def test_resubmitting_same_ranking_is_idempotent(client) -> None:
    session_id = _start(client)
    slate = _slate(client, session_id)
    first = _rank(client, session_id, slate).json()

    second = _rank(client, session_id, slate).json()

    assert second["duplicate"] is True
    assert second["round_count"] == first["round_count"]


def test_different_ranking_for_same_slate_conflicts(client) -> None:
    session_id = _start(client)
    slate = _slate(client, session_id)
    _rank(client, session_id, slate)

    changed = list(reversed([item["product_id"] for item in slate["items"]]))
    response = _rank(client, session_id, slate, ranked=changed)

    assert response.status_code == 409
    assert response.json()["code"] == "already_ranked"


def test_ranking_must_contain_each_displayed_product(client) -> None:
    session_id = _start(client)
    slate = _slate(client, session_id)
    partial = [item["product_id"] for item in slate["items"]][:3]

    response = _rank(client, session_id, slate, ranked=partial)

    assert response.status_code == 422


def test_round_cap_stops_the_session(client, service) -> None:
    session_id = _start(client)
    for index in range(30):
        slate = _slate(client, session_id)
        ranked = [item["product_id"] for item in slate["items"]]
        response = _rank(client, session_id, slate, ranked=list(reversed(ranked)))
        assert response.status_code == 200, index

    body = client.get(f"{SESSION_PATH}/{session_id}").json()
    assert body["state"] == "stopped"
    assert body["stop_reason"] == "round_cap"
    refused = client.post(f"{SESSION_PATH}/{session_id}/slates")
    assert refused.status_code == 409
    assert refused.json()["code"] == "session_stopped"


def test_picks_return_the_latest_ranked_order(client) -> None:
    session_id = _start(client)
    slate = _slate(client, session_id)
    ranked = list(reversed([item["product_id"] for item in slate["items"]]))
    _rank(client, session_id, slate, ranked=ranked)

    picks = client.get(f"{SESSION_PATH}/{session_id}/picks").json()["items"]

    assert [item["product_id"] for item in picks] == ranked


def test_picks_are_empty_before_any_ranking(client) -> None:
    session_id = _start(client)

    assert client.get(f"{SESSION_PATH}/{session_id}/picks").json() == {"items": []}


@pytest.mark.parametrize("bad_id", ["abc", "../../etc", "G" * 32, "a" * 31])
def test_malformed_session_id_is_not_found(client, bad_id) -> None:
    assert client.get(f"{SESSION_PATH}/{bad_id}").status_code == 404
    assert client.post(f"{SESSION_PATH}/{bad_id}/slates").status_code == 404


def test_unknown_session_is_not_found(client) -> None:
    assert client.get(f"{SESSION_PATH}/{'0' * 32}").status_code == 404


def test_unknown_department_is_unprocessable(client) -> None:
    session_id = _start(client)

    response = client.post(
        f"{SESSION_PATH}/{session_id}/slates",
        json={"department": "Nope"},
    )

    assert response.status_code == 422


def test_product_detail_and_unknown_product(client) -> None:
    session_id = _start(client)
    slate = _slate(client, session_id)
    product_id = slate["items"][0]["product_id"]

    assert client.get(f"/api/v1/catalog/{product_id}").status_code == 200
    assert client.get("/api/v1/catalog/not-a-product").status_code == 404


def test_config_reports_the_stop_rule(client) -> None:
    body = client.get("/api/v1/config").json()

    assert body["no_change_to_settle"] == 2
    assert body["round_cap"] == 30
    assert body["sim_enabled"] is True


def test_random_arm_session_runs_the_full_flow(client, monkeypatch) -> None:
    """Every session forced onto the random arm still settles, picks and stops."""
    from closet_canvas.recommendation.application import recommender_service
    from closet_canvas.recommendation.domain.arms import RANDOM

    monkeypatch.setattr(recommender_service, "assign_arm", lambda *_args: RANDOM)
    session_id = _start(client)

    first = _rank(client, session_id, _slate(client, session_id)).json()
    second = _rank(client, session_id, _slate(client, session_id)).json()

    assert first["no_change"] is True
    assert second["state"] == "settled"
    assert client.post(f"{SESSION_PATH}/{session_id}/stop", json={}).status_code == 200
