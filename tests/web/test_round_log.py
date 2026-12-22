"""Round records in the evaluation log: the temperature used, and rounds whose log write failed."""

import json
import os

import pytest

from closet_canvas.recommendation.adapters.evaluation_log import ROUNDS_FILE

SESSION_PATH = "/api/v1/sessions"


def _slate(client, session_id: str) -> dict:
    response = client.post(f"{SESSION_PATH}/{session_id}/slates")
    assert response.status_code == 200, response.text
    return response.json()


def _rank(client, session_id: str, slate: dict):
    return client.post(
        f"{SESSION_PATH}/{session_id}/slates/{slate['recommendation_id']}/ranking",
        json={"ranked_product_ids": [item["product_id"] for item in slate["items"]]},
    )


def _logged_rounds(settings) -> list[dict]:
    path = settings.evaluation_dir / ROUNDS_FILE
    records = [json.loads(line) for line in path.read_text().splitlines()]
    return [record for record in records if record["record_type"] == "round"]


def test_first_round_logs_temperature_zero_and_later_rounds_the_setting(
    client, settings
) -> None:
    settings.temperature = 0.7
    session_id = client.post(SESSION_PATH).json()["session_id"]
    _rank(client, session_id, _slate(client, session_id))
    _rank(client, session_id, _slate(client, session_id))

    temperatures = [record["temperature"] for record in _logged_rounds(settings)]

    assert temperatures == [0.0, 0.7]


def test_random_policy_logs_no_temperature(client, settings) -> None:
    settings.policy = "random"
    session_id = client.post(SESSION_PATH).json()["session_id"]
    _rank(client, session_id, _slate(client, session_id))
    _rank(client, session_id, _slate(client, session_id))

    temperatures = [record["temperature"] for record in _logged_rounds(settings)]

    assert temperatures == [None, None]


@pytest.fixture
def unwritable_log(settings):
    """Make the evaluation directory read-only, then restore it."""
    if os.geteuid() == 0:
        pytest.skip("root ignores directory permissions")
    settings.evaluation_dir.mkdir(parents=True)
    settings.evaluation_dir.chmod(0o500)
    yield
    settings.evaluation_dir.chmod(0o700)


def test_resubmit_after_a_failed_log_write_records_the_round(
    client, settings, unwritable_log
) -> None:
    session_id = client.post(SESSION_PATH).json()["session_id"]
    slate = _slate(client, session_id)
    with pytest.raises(PermissionError):
        _rank(client, session_id, slate)
    settings.evaluation_dir.chmod(0o700)

    retry = _rank(client, session_id, slate)

    assert retry.status_code == 200, retry.text
    assert retry.json()["round_count"] == 1
    assert retry.json()["duplicate"] is False
    assert [record["round"] for record in _logged_rounds(settings)] == [1]


def test_next_slate_records_a_round_whose_log_write_failed(
    client, settings, unwritable_log
) -> None:
    session_id = client.post(SESSION_PATH).json()["session_id"]
    slate = _slate(client, session_id)
    with pytest.raises(PermissionError):
        _rank(client, session_id, slate)
    settings.evaluation_dir.chmod(0o700)

    next_slate = _slate(client, session_id)

    assert next_slate["round"] == 2
    assert [record["round"] for record in _logged_rounds(settings)] == [1]


def test_resubmit_of_a_recorded_ranking_logs_nothing_more(client, settings) -> None:
    session_id = client.post(SESSION_PATH).json()["session_id"]
    slate = _slate(client, session_id)
    _rank(client, session_id, slate)

    again = _rank(client, session_id, slate)

    assert again.json()["duplicate"] is True
    assert [record["round"] for record in _logged_rounds(settings)] == [1]
