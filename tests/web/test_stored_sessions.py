"""Sessions in the database: what is kept, what is deleted, and what a restart changes."""

import logging
from concurrent.futures import ThreadPoolExecutor

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError
from sqlalchemy import func, select, update

from closet_canvas.catalog.adapters.products_table import products
from closet_canvas.platform.adapters.structured_logging import (
    LOGGER_NAME,
    JsonFormatter,
)
from closet_canvas.recommendation import BTUCBPolicy, read_rounds, read_surveys
from closet_canvas.recommendation.adapters.postgres import (
    PostgresOpenSession,
    sessions,
    slate_items,
    slates,
)
from closet_canvas.recommendation.application.recommender_service import ConflictError
from closet_canvas.web import create_app

SESSION_PATH = "/api/v1/sessions"


def _start(client) -> str:
    return client.post(SESSION_PATH).json()["session_id"]


def _slate(client, session_id: str) -> dict:
    response = client.post(f"{SESSION_PATH}/{session_id}/slates")
    assert response.status_code == 200, response.text
    return response.json()


def _ids(slate: dict) -> list[str]:
    return [item["product_id"] for item in slate["items"]]


def _rank(client, session_id: str, slate: dict):
    return client.post(
        f"{SESSION_PATH}/{session_id}/slates/{slate['recommendation_id']}/ranking",
        json={"ranked_product_ids": _ids(slate)},
    )


def _row_counts(engine) -> list[int]:
    with engine.connect() as connection:
        return [
            connection.scalar(select(func.count()).select_from(table))
            for table in (sessions, slates, slate_items)
        ]


def test_stop_keeps_the_session_and_its_picks(client) -> None:
    session_id = _start(client)
    slate = _slate(client, session_id)
    _rank(client, session_id, slate)

    client.post(f"{SESSION_PATH}/{session_id}/stop", json={})

    status = client.get(f"{SESSION_PATH}/{session_id}").json()
    picks = client.get(f"{SESSION_PATH}/{session_id}/picks").json()
    assert (status["state"], status["stop_reason"]) == ("stopped", "user_stop")
    assert _ids(picks) == _ids(slate)


def test_repeating_stop_keeps_the_first_survey_score(client, stocked) -> None:
    session_id = _start(client)
    client.post(f"{SESSION_PATH}/{session_id}/stop", json={"survey_score": 4})

    again = client.post(f"{SESSION_PATH}/{session_id}/stop", json={"survey_score": 1})

    assert again.status_code == 200
    assert [survey["score"] for survey in read_surveys(stocked)] == [4]


def test_survey_is_accepted_after_the_round_cap(client, stocked) -> None:
    session_id = _start(client)
    with stocked.begin() as connection:
        connection.execute(update(sessions).values(round_count=29))
    capped = _rank(client, session_id, _slate(client, session_id)).json()

    client.post(f"{SESSION_PATH}/{session_id}/stop", json={"survey_score": 5})

    assert capped["stop_reason"] == "round_cap"
    assert [survey["score"] for survey in read_surveys(stocked)] == [5]
    status = client.get(f"{SESSION_PATH}/{session_id}").json()
    assert status["stop_reason"] == "round_cap"


@pytest.mark.parametrize("score", [0, 6])
def test_survey_score_out_of_range_is_rejected(client, score) -> None:
    session_id = _start(client)

    response = client.post(
        f"{SESSION_PATH}/{session_id}/stop", json={"survey_score": score}
    )

    assert response.status_code == 422
    assert client.get(f"{SESSION_PATH}/{session_id}").json()["state"] == "active"


def test_delete_removes_every_row_of_the_session(client, stocked) -> None:
    session_id = _start(client)
    _rank(client, session_id, _slate(client, session_id))
    assert _row_counts(stocked) == [1, 1, 5]

    response = client.delete(f"{SESSION_PATH}/{session_id}")

    assert response.status_code == 204
    assert _row_counts(stocked) == [0, 0, 0]
    assert client.get(f"{SESSION_PATH}/{session_id}").status_code == 404


def test_delete_leaves_other_sessions(client) -> None:
    keep, gone = _start(client), _start(client)

    client.delete(f"{SESSION_PATH}/{gone}")

    assert client.get(f"{SESSION_PATH}/{keep}").status_code == 200


@pytest.mark.parametrize("unknown", ["0" * 32, "not-an-id"])
def test_deleting_an_unknown_session_is_not_found(client, unknown) -> None:
    assert client.delete(f"{SESSION_PATH}/{unknown}").status_code == 404


@pytest.mark.parametrize("policy", ["btucb", "linucb", "greedy", "random"])
def test_session_continues_after_a_server_restart(
    settings, stocked, postgres_url, monkeypatch, policy
) -> None:
    monkeypatch.setenv("CC_DATABASE_URL", postgres_url)
    settings.policy = policy
    with TestClient(create_app(settings)) as before:
        session_id = _start(before)
        _rank(before, session_id, _slate(before, session_id))
        pending = _slate(before, session_id)

    with TestClient(create_app(settings)) as after:
        status = after.get(f"{SESSION_PATH}/{session_id}").json()
        ranked = _rank(after, session_id, pending)

    assert status["round_count"] == 1
    assert _ids(status["pending_slate"]) == _ids(pending)
    assert ranked.json()["round_count"] == 2


@pytest.mark.parametrize("value", [None, ""])
def test_server_does_not_start_without_a_database_url(
    settings, monkeypatch, value
) -> None:
    monkeypatch.delenv("CC_DATABASE_URL", raising=False)
    if value is not None:
        monkeypatch.setenv("CC_DATABASE_URL", value)

    with (
        pytest.raises(ValidationError, match="CC_DATABASE_URL"),
        TestClient(create_app(settings)),
    ):
        pass


def test_several_workers_need_the_simulator_off(
    settings, stocked, postgres_url, monkeypatch
) -> None:
    monkeypatch.setenv("CC_DATABASE_URL", postgres_url)
    monkeypatch.setenv("WEB_CONCURRENCY", "2")

    with (
        pytest.raises(RuntimeError, match="CC_SIM_ENABLED=false"),
        TestClient(create_app(settings)),
    ):
        pass

    settings.sim_enabled = False
    with TestClient(create_app(settings)) as client:
        assert client.get("/health").status_code == 200


def test_simultaneous_submits_count_one_round(client, stocked) -> None:
    session_id = _start(client)
    slate = _slate(client, session_id)

    with ThreadPoolExecutor(4) as pool:
        responses = list(pool.map(lambda _: _rank(client, session_id, slate), range(4)))

    assert [response.status_code for response in responses] == [200] * 4
    assert sorted(response.json()["duplicate"] for response in responses) == [
        False,
        True,
        True,
        True,
    ]
    assert [record["round"] for record in read_rounds(stocked)] == [1]


def test_ranking_that_fails_part_way_saves_nothing(client, monkeypatch) -> None:
    session_id = _start(client)
    slate = _slate(client, session_id)

    def fail(*_args) -> None:
        raise RuntimeError("the connection dropped")

    with monkeypatch.context() as patch:
        patch.setattr(PostgresOpenSession, "record_round", fail)
        with pytest.raises(RuntimeError, match="the connection dropped"):
            _rank(client, session_id, slate)

    status = client.get(f"{SESSION_PATH}/{session_id}").json()
    assert status["round_count"] == 0
    assert status["pending_slate"]["recommendation_id"] == slate["recommendation_id"]
    assert _rank(client, session_id, slate).json()["duplicate"] is False


def test_retired_product_can_be_ranked_but_is_not_offered_again(
    client, stocked, start_service
) -> None:
    session_id = _start(client)
    slate = _slate(client, session_id)
    offered = _ids(slate)
    with stocked.begin() as connection:
        connection.execute(
            update(products)
            .where(products.c.product_id.not_in([f"B{i:09d}" for i in range(0, 60)]))
            .values(active=False)
        )
    restarted = start_service()

    result = restarted.submit_ranking(
        session_id, slate["recommendation_id"], tuple(offered)
    )
    following = restarted.create_slate(session_id, None)

    assert result.round_count == 1
    assert max(following.product_ids) < "B000000060"


def test_running_out_of_products_has_its_own_code(
    settings, stocked, start_service
) -> None:
    settings.max_showings = 1
    with stocked.begin() as connection:
        connection.execute(
            update(products)
            .where(products.c.product_id >= "B000000005")
            .values(active=False)
        )
    service = start_service()
    session_id = service.create_session()
    slate = service.create_slate(session_id, None)
    service.submit_ranking(session_id, slate.recommendation_id, slate.product_ids)

    with pytest.raises(ConflictError) as refused:
        service.create_slate(session_id, None)

    assert refused.value.code == "no_products_left"


@pytest.mark.parametrize("policy", ["btucb", "linucb"])
def test_open_session_survives_a_changed_exploration_setting(
    client, settings, policy
) -> None:
    settings.policy = policy
    session_id = _start(client)
    _rank(client, session_id, _slate(client, session_id))
    settings.exploration = 0.25

    second = _slate(client, session_id)

    assert client.get(f"{SESSION_PATH}/{session_id}").status_code == 200
    assert _rank(client, session_id, second).json()["round_count"] == 2


def test_status_tells_a_capped_session_from_an_ended_one(client, stocked) -> None:
    session_id = _start(client)
    with stocked.begin() as connection:
        connection.execute(update(sessions).values(round_count=29))
    _rank(client, session_id, _slate(client, session_id))

    capped = client.get(f"{SESSION_PATH}/{session_id}").json()
    client.post(f"{SESSION_PATH}/{session_id}/stop", json={})
    ended = client.get(f"{SESSION_PATH}/{session_id}").json()

    assert (capped["state"], capped["ended"]) == ("stopped", False)
    assert (ended["state"], ended["ended"]) == ("stopped", True)


def test_simulator_catalog_has_no_retired_products(
    settings, stocked, postgres_url, monkeypatch
) -> None:
    monkeypatch.setenv("CC_DATABASE_URL", postgres_url)
    with stocked.begin() as connection:
        connection.execute(
            update(products)
            .where(products.c.product_id >= "B000000060")
            .values(active=False)
        )

    with TestClient(create_app(settings)) as client:
        simulated = client.app.state.sim_runs.catalog.product_ids

    assert len(simulated) == 60
    assert max(simulated) == "B000000059"


def test_open_session_keeps_its_policy_when_the_setting_changes(
    client, settings, stocked
) -> None:
    session_id = _start(client)
    slate = _slate(client, session_id)
    settings.policy = "greedy"

    assert _rank(client, session_id, slate).status_code == 200
    _slate(client, session_id)

    with stocked.connect() as connection:
        names = set(connection.scalars(select(slates.c.policy_name)))
    assert names == {"btucb"}


def test_slate_from_an_older_policy_version_is_replaced(client, monkeypatch) -> None:
    session_id = _start(client)
    old = _slate(client, session_id)
    monkeypatch.setattr(BTUCBPolicy, "version", "newer")

    refused = _rank(client, session_id, old)
    new = _slate(client, session_id)

    assert refused.status_code == 409
    assert refused.json()["code"] == "slate_replaced"
    assert new["recommendation_id"] != old["recommendation_id"]
    assert _rank(client, session_id, new).status_code == 200


def test_rounds_carry_what_the_pilot_analysis_reads(client, stocked) -> None:
    session_id = _start(client)
    slate = _slate(client, session_id)
    ranked = list(reversed(_ids(slate)))

    client.post(
        f"{SESSION_PATH}/{session_id}/slates/{slate['recommendation_id']}/ranking",
        json={"ranked_product_ids": ranked},
    )

    (record,) = read_rounds(stocked)
    assert record["timestamp"].tzinfo is not None
    del record["timestamp"]
    assert record == {
        "session_id": session_id,
        "arm": "learned",
        "display_order": "model",
        "round": 1,
        "no_change": False,
        "displayed_product_ids": _ids(slate),
        "ranked_product_ids": ranked,
    }


def test_first_slate_is_argmax_and_later_slates_use_the_temperature(
    client, settings, stocked
) -> None:
    settings.temperature = 0.7
    session_id = _start(client)
    _rank(client, session_id, _slate(client, session_id))
    _slate(client, session_id)

    with stocked.connect() as connection:
        temperatures = list(
            connection.scalars(select(slates.c.temperature).order_by("created_at"))
        )
    assert temperatures == [0.0, 0.7]


class _ListHandler(logging.Handler):
    def __init__(self) -> None:
        super().__init__()
        self.messages: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.messages.append(self.format(record))


def test_logs_never_contain_a_raw_session_id(client) -> None:
    handler = _ListHandler()
    handler.setFormatter(JsonFormatter())
    logger = logging.getLogger(LOGGER_NAME)
    logger.addHandler(handler)
    try:
        session_id = _start(client)
        _rank(client, session_id, _slate(client, session_id))
        client.post(f"{SESSION_PATH}/{session_id}/stop", json={"survey_score": 3})
        client.delete(f"{SESSION_PATH}/{session_id}")
    finally:
        logger.removeHandler(handler)

    joined = "\n".join(handler.messages)
    assert session_id not in joined
    assert "session_hash" in joined
    assert "/api/v1/sessions/{session_id}" in joined
