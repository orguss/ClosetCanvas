"""Session data lifetime (A1, A6) and the anonymized survey (A7, A11)."""

import json
import logging
from pathlib import Path

import pytest

from app.recommender_main import _assert_single_worker
from closet_canvas.platform.adapters.structured_logging import LOGGER_NAME
from closet_canvas.recommendation.adapters.evaluation_log import (
    ROUNDS_FILE,
    SURVEYS_FILE,
)


def _session_dirs(settings):
    root = settings.session_dir
    return sorted(path.name for path in root.iterdir()) if root.exists() else []


def _start_and_rank(client):
    session_id = client.post("/api/v1/sessions").json()["session_id"]
    slate = client.post(f"/api/v1/sessions/{session_id}/slates").json()
    ranked = [item["product_id"] for item in slate["items"]]
    client.post(
        f"/api/v1/sessions/{session_id}/slates/{slate['recommendation_id']}/ranking",
        json={"ranked_product_ids": ranked},
    )
    return session_id


def test_session_directory_exists_until_stop(client, settings) -> None:
    session_id = client.post("/api/v1/sessions").json()["session_id"]
    assert len(_session_dirs(settings)) == 1

    client.post(f"/api/v1/sessions/{session_id}/stop", json={})

    assert _session_dirs(settings) == []


def test_stop_deletes_only_that_session(client, settings) -> None:
    keep = client.post("/api/v1/sessions").json()["session_id"]
    gone = client.post("/api/v1/sessions").json()["session_id"]

    client.post(f"/api/v1/sessions/{gone}/stop", json={})

    assert client.get(f"/api/v1/sessions/{keep}").status_code == 200
    assert client.get(f"/api/v1/sessions/{gone}").status_code == 404
    assert len(_session_dirs(settings)) == 1


def test_stop_keeps_the_evaluation_log(client, settings) -> None:
    session_id = _start_and_rank(client)
    rounds_path = settings.evaluation_dir / ROUNDS_FILE
    before = rounds_path.read_text()

    client.post(f"/api/v1/sessions/{session_id}/stop", json={})

    after = rounds_path.read_text()
    assert after.startswith(before)
    last = json.loads(after.splitlines()[-1])
    assert last["record_type"] == "stop"
    assert last["reason"] == "user_stop"


def test_clear_sessions_removes_leftovers_at_startup(service, settings) -> None:
    service.create_session()
    assert _session_dirs(settings)

    service.clear_sessions()

    assert _session_dirs(settings) == []


def test_clear_sessions_keeps_the_root_directory(settings, service) -> None:
    # The container user cannot remove the root itself (its parent is root-owned),
    # so clearing must empty the directory, not delete it.
    service.create_session()
    root = Path(settings.session_dir)
    inode_before = root.stat().st_ino

    service.clear_sessions()

    assert root.is_dir()
    assert root.stat().st_ino == inode_before
    assert list(root.iterdir()) == []


def test_clear_sessions_refuses_to_touch_the_evaluation_log(settings, service) -> None:
    service.session_root = settings.evaluation_dir.parent

    with pytest.raises(RuntimeError, match="evaluation"):
        service.clear_sessions()


def test_survey_is_written_with_arm_and_no_session_id(client, settings) -> None:
    session_id = _start_and_rank(client)

    client.post(f"/api/v1/sessions/{session_id}/stop", json={"survey_score": 4})

    lines = (settings.evaluation_dir / SURVEYS_FILE).read_text().splitlines()
    assert len(lines) == 1
    survey = json.loads(lines[0])
    assert set(survey) == {"score", "arm", "timestamp"}
    assert survey["score"] == 4
    assert session_id not in lines[0]


@pytest.mark.parametrize("score", [0, 6])
def test_survey_score_out_of_range_is_rejected(client, score) -> None:
    session_id = client.post("/api/v1/sessions").json()["session_id"]

    response = client.post(
        f"/api/v1/sessions/{session_id}/stop",
        json={"survey_score": score},
    )

    assert response.status_code == 422
    assert client.get(f"/api/v1/sessions/{session_id}").status_code == 200


def test_skipping_the_survey_writes_no_survey(client, settings) -> None:
    session_id = _start_and_rank(client)

    client.post(f"/api/v1/sessions/{session_id}/stop", json={})

    assert not (settings.evaluation_dir / SURVEYS_FILE).exists()


def test_multiple_workers_are_refused(monkeypatch) -> None:
    monkeypatch.setenv("WEB_CONCURRENCY", "2")

    with pytest.raises(RuntimeError, match="one worker"):
        _assert_single_worker()


def test_one_worker_is_allowed(monkeypatch) -> None:
    monkeypatch.setenv("WEB_CONCURRENCY", "1")

    _assert_single_worker()


class _ListHandler(logging.Handler):
    def __init__(self) -> None:
        super().__init__()
        self.messages: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.messages.append(self.format(record))


def test_logs_never_contain_a_raw_session_id(client) -> None:
    from closet_canvas.platform.adapters.structured_logging import JsonFormatter

    handler = _ListHandler()
    handler.setFormatter(JsonFormatter())
    logger = logging.getLogger(LOGGER_NAME)
    logger.addHandler(handler)
    try:
        session_id = _start_and_rank(client)
        client.post(f"/api/v1/sessions/{session_id}/stop", json={"survey_score": 3})
        client.get(f"/api/v1/sessions/{session_id}")
    finally:
        logger.removeHandler(handler)

    joined = "\n".join(handler.messages)
    assert session_id not in joined
    assert "session_hash" in joined
    assert "/api/v1/sessions/{session_id}" in joined


def test_each_ranking_appends_one_anonymized_round(client, settings) -> None:
    session_id = _start_and_rank(client)

    lines = (settings.evaluation_dir / ROUNDS_FILE).read_text().splitlines()
    rounds = [
        json.loads(line) for line in lines if json.loads(line)["record_type"] == "round"
    ]

    assert len(rounds) == 1
    record = rounds[0]
    assert record["round"] == 1
    assert record["arm"] in {"learned", "random"}
    assert record["session_hash"] != session_id
    assert session_id not in lines[0]
    assert len(record["displayed_product_ids"]) == 5
    assert record["no_change"] is True
