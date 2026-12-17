"""Onboarding over HTTP: department choice, the 9-product template, 3 picks, and the gate."""

from pathlib import Path

SESSION_PATH = "/api/v1/sessions"


def _start(client, department=None, onboard=True) -> str:
    response = client.post(
        SESSION_PATH,
        json={"department": department, "onboard": onboard},
    )
    assert response.status_code == 201, response.text
    return response.json()["session_id"]


def _template(client, session_id: str) -> list[dict]:
    response = client.get(f"{SESSION_PATH}/{session_id}/onboarding")
    assert response.status_code == 200, response.text
    return response.json()["items"]


def _onboard(client, session_id: str, product_ids: list[str]):
    return client.post(
        f"{SESSION_PATH}/{session_id}/onboarding",
        json={"product_ids": product_ids},
    )


def test_template_has_nine_distinct_products_in_the_chosen_department(client) -> None:
    session_id = _start(client, department="Men")

    items = _template(client, session_id)

    assert len(items) == 9
    assert len({item["product_id"] for item in items}) == 9
    assert {item["department"] for item in items} == {"Men"}


def test_no_department_template_spans_both_departments(client) -> None:
    session_id = _start(client, department=None)

    departments = {item["department"] for item in _template(client, session_id)}

    assert departments == {"Men", "Women"}


def test_status_reports_department_and_pending_onboarding(client) -> None:
    session_id = _start(client, department="Women")

    status = client.get(f"{SESSION_PATH}/{session_id}").json()

    assert status["department"] == "Women"
    assert status["onboarding_required"] is True


def test_slate_is_blocked_until_three_products_are_picked(client) -> None:
    session_id = _start(client, department="Men")

    blocked = client.post(f"{SESSION_PATH}/{session_id}/slates")
    assert blocked.status_code == 409

    picks = [item["product_id"] for item in _template(client, session_id)[:3]]
    assert _onboard(client, session_id, picks).status_code == 200

    slate = client.post(f"{SESSION_PATH}/{session_id}/slates")
    assert slate.status_code == 200
    assert {item["department"] for item in slate.json()["items"]} == {"Men"}


def test_wrong_pick_count_is_unprocessable(client) -> None:
    session_id = _start(client, department="Men")
    ids = [item["product_id"] for item in _template(client, session_id)]

    assert _onboard(client, session_id, ids[:2]).status_code == 422
    assert _onboard(client, session_id, ids[:4]).status_code == 422


def test_picks_outside_the_template_are_unprocessable(client, service) -> None:
    session_id = _start(client, department="Men")
    template_ids = {item["product_id"] for item in _template(client, session_id)}
    outside = next(
        pid for pid in service.catalog.product_ids if pid not in template_ids
    )

    response = _onboard(client, session_id, [outside, *list(template_ids)[:2]])

    assert response.status_code == 422


def test_repeating_the_same_picks_is_a_noop_and_other_picks_conflict(client) -> None:
    session_id = _start(client, department="Men")
    ids = [item["product_id"] for item in _template(client, session_id)]
    first = ids[:3]

    assert _onboard(client, session_id, first).status_code == 200
    assert _onboard(client, session_id, first).status_code == 200
    assert _onboard(client, session_id, ids[3:6]).status_code == 409


def test_template_is_gone_after_onboarding(client) -> None:
    session_id = _start(client, department="Men")
    ids = [item["product_id"] for item in _template(client, session_id)]
    _onboard(client, session_id, ids[:3])

    assert client.get(f"{SESSION_PATH}/{session_id}/onboarding").status_code == 409
    assert (
        client.get(f"{SESSION_PATH}/{session_id}").json()["onboarding_required"]
        is False
    )


def test_session_without_onboarding_is_unchanged(client) -> None:
    session_id = _start(client, department=None, onboard=False)

    assert client.get(f"{SESSION_PATH}/{session_id}/onboarding").status_code == 409
    assert client.post(f"{SESSION_PATH}/{session_id}/slates").status_code == 200


def test_department_cannot_change_mid_session(client) -> None:
    session_id = _start(client, department="Men", onboard=False)

    response = client.post(
        f"{SESSION_PATH}/{session_id}/slates",
        json={"department": "Women"},
    )

    assert response.status_code == 409


def test_department_is_not_written_to_the_evaluation_log(client, settings) -> None:
    session_id = _start(client, department="Men")
    ids = [item["product_id"] for item in _template(client, session_id)]
    _onboard(client, session_id, ids[:3])
    slate = client.post(f"{SESSION_PATH}/{session_id}/slates").json()
    ranking = [item["product_id"] for item in slate["items"]]
    client.post(
        f"{SESSION_PATH}/{session_id}/slates/{slate['recommendation_id']}/ranking",
        json={"ranked_product_ids": ranking},
    )

    logged = "\n".join(
        path.read_text() for path in Path(settings.evaluation_dir).rglob("*.jsonl")
    )
    assert logged
    assert '"department"' not in logged
    assert "onboard" not in logged.lower()
