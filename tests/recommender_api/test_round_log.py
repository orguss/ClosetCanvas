"""Round records in the evaluation log: the temperature each slate was drawn at."""

import json

from closet_canvas.rl_recommender.decision_log import ROUNDS_FILE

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
