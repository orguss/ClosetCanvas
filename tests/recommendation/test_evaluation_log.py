"""Evaluation log: anonymized hashes, append-only lines, survey without session ID."""

import json

import pytest

from closet_canvas.recommendation.adapters.evaluation_log import EvaluationLog

SALT_A = b"a" * 32
SALT_B = b"b" * 32
TS = "2026-01-01T00:00:00+00:00"


def _log(tmp_path, salt=SALT_A):
    return EvaluationLog(tmp_path / "evaluation", salt=salt)


def _round(log, session_id="s" * 32, **overrides):
    fields = {
        "session_id": session_id,
        "arm": "learned",
        "policy_name": "btucb",
        "policy_version": "1.0.0",
        "round_number": 1,
        "displayed_product_ids": ["a", "b"],
        "ranked_product_ids": ["b", "a"],
        "predicted_scores": [0.5, 0.1],
        "no_change": False,
        "pool_size": 100,
        "repeat_count": 0,
        "preference": [0.1, 0.2],
        "stop_reason": None,
        "timestamp": TS,
    }
    fields.update(overrides)
    return log.append_round(**fields)


def _lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_session_hash_is_stable_within_a_salt(tmp_path):
    log = _log(tmp_path)

    assert log.session_hash("abc") == log.session_hash("abc")
    assert "abc" not in log.session_hash("abc")


def test_session_hash_changes_across_server_runs(tmp_path):
    first = _log(tmp_path, SALT_A).session_hash("abc")
    second = _log(tmp_path, SALT_B).session_hash("abc")

    assert first != second


def test_round_record_has_the_pilot_fields(tmp_path):
    record = _round(_log(tmp_path))

    expected = {
        "record_type",
        "session_hash",
        "arm",
        "policy_name",
        "policy_version",
        "round",
        "displayed_product_ids",
        "ranked_product_ids",
        "predicted_scores",
        "no_change",
        "pool_size",
        "repeat_count",
        "preference_hash",
        "stop_reason",
        "display_order",
        "temperature",
        "timestamp",
    }
    assert set(record) == expected
    assert "session_id" not in record


def test_lines_are_appended_not_overwritten(tmp_path):
    log = _log(tmp_path)
    _round(log)
    _round(log, round_number=2)

    lines = _lines(tmp_path / "evaluation" / "rounds.jsonl")
    assert [line["round"] for line in lines] == [1, 2]


def test_stop_event_goes_to_the_rounds_file(tmp_path):
    log = _log(tmp_path)
    log.append_stop(
        session_id="s" * 32, arm="random", rounds=3, reason="user_stop", timestamp=TS
    )

    (line,) = _lines(tmp_path / "evaluation" / "rounds.jsonl")
    assert line["record_type"] == "stop"
    assert line["reason"] == "user_stop"


def test_survey_has_no_session_identifier(tmp_path):
    log = _log(tmp_path)
    log.append_survey(score=4, arm="learned", timestamp=TS)

    (line,) = _lines(tmp_path / "evaluation" / "surveys.jsonl")
    assert line == {"score": 4, "arm": "learned", "timestamp": TS}


@pytest.mark.parametrize("score", [0, 6, True, 3.0])
def test_survey_rejects_out_of_range_scores(tmp_path, score):
    with pytest.raises(ValueError, match="survey score"):
        _log(tmp_path).append_survey(score=score, arm="learned", timestamp=TS)


def test_rejects_short_salt(tmp_path):
    with pytest.raises(ValueError, match="salt"):
        EvaluationLog(tmp_path, salt=b"short")
