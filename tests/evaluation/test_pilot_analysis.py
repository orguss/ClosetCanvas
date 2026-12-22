"""Pilot analysis: settle detection, repeat share, cutoff, display order and the dry-run check."""

import json

import pytest

from scripts import analyze_pilot as analysis
from scripts import dry_run_pilot


def _round(session, arm, number, no_change, repeat_count=0):
    return {
        "record_type": "round",
        "session_hash": session,
        "arm": arm,
        "round": number,
        "displayed_product_ids": ["a", "b", "c", "d", "e"],
        "ranked_product_ids": ["a", "b", "c", "d", "e"],
        "no_change": no_change,
        "repeat_count": repeat_count,
    }


def test_settles_at_the_second_consecutive_no_change():
    rounds = [
        _round("s1", "learned", 1, False),
        _round("s1", "learned", 2, True),
        _round("s1", "learned", 3, True),
    ]

    row = analysis.session_outcomes(rounds)["s1"]

    assert row["settled_at"] == 3


def test_a_break_in_the_streak_does_not_settle():
    rounds = [
        _round("s1", "learned", 1, True),
        _round("s1", "learned", 2, False),
        _round("s1", "learned", 3, True),
    ]

    assert analysis.session_outcomes(rounds)["s1"]["settled_at"] is None


def test_repeat_share_skips_the_first_round():
    rows = [
        _round("s", "learned", 1, False, repeat_count=5),
        _round("s", "learned", 2, False, repeat_count=1),
    ]

    assert analysis.repeat_share(rows) == pytest.approx(1 / 5)


def test_a_round_logged_twice_counts_once():
    rounds = [
        _round("s1", "learned", 1, True),
        _round("s1", "learned", 1, True),
        _round("s1", "learned", 2, False),
    ]

    row = analysis.session_outcomes(rounds)["s1"]

    assert [record["round"] for record in row["rounds"]] == [1, 2]
    assert row["settled_at"] is None


def _write_log(directory, rounds):
    directory.mkdir()
    (directory / "rounds.jsonl").write_text(
        "\n".join(json.dumps(r) for r in rounds) + "\n", encoding="utf-8"
    )


def test_display_order_comparison_uses_learned_sessions_only(tmp_path):
    rounds = [
        {**_round(session, arm, 1, False), "display_order": order}
        for session, arm, order in [
            ("l-model-1", "learned", "model"),
            ("l-model-2", "learned", "model"),
            ("l-shuffled-1", "learned", "random"),
            ("l-shuffled-2", "learned", "random"),
            ("r-shuffled-1", "random", "random"),
            ("r-shuffled-2", "random", "random"),
        ]
    ]
    _write_log(tmp_path / "evaluation", rounds)

    result = analysis.analyse(tmp_path / "evaluation")
    display = next(
        c for c in result["comparisons"] if c["outcome"] == "display_no_change_rate"
    )

    # First group is the shuffled display, second the model order.
    assert (display["n_learned"], display["n_random"]) == (2, 2)


def test_cutoff_compares_instants_not_strings(tmp_path):
    rows = [
        {
            **_round("pilot", "learned", 1, False),
            "timestamp": "2026-12-17T00:00:00.5+00:00",
        }
    ]
    _write_log(tmp_path / "evaluation", rows)

    result = analysis.analyse(tmp_path / "evaluation", since="2026-12-17T00:00:00Z")

    assert result["sessions"] == 1


def test_cutoff_without_utc_offset_is_rejected(tmp_path):
    _write_log(tmp_path / "evaluation", [])

    with pytest.raises(ValueError, match="UTC offset"):
        analysis.analyse(tmp_path / "evaluation", since="2026-12-17T00:00:00")


def test_analyse_reads_the_log_files(tmp_path):
    directory = tmp_path / "evaluation"
    directory.mkdir()
    (directory / "rounds.jsonl").write_text(
        "\n".join(
            json.dumps(r)
            for r in [
                _round("s1", "learned", 1, True),
                _round("s1", "learned", 2, True),
            ]
        )
        + "\n\n".join([]),
        encoding="utf-8",
    )
    (directory / "surveys.jsonl").write_text(
        json.dumps({"score": 4, "arm": "learned", "timestamp": "t"}) + "\n",
        encoding="utf-8",
    )

    result = analysis.analyse(directory)

    assert result["sessions"] == 1
    assert result["surveys"] == 1
    assert "survey_score" in result["skipped"]


def test_skipped_lists_the_display_order_comparisons(tmp_path):
    _write_log(tmp_path / "evaluation", [_round("s1", "learned", 1, True)])

    result = analysis.analyse(tmp_path / "evaluation")

    assert {"display_no_change_rate", "display_rounds_to_settle"} <= set(
        result["skipped"]
    )


def test_dry_run_recovers_a_known_effect(tmp_path):
    dry_run_pilot.write_synthetic_log(
        tmp_path / "evaluation", true_effect=0.5, sessions=60, seed=7
    )

    result = analysis.analyse(tmp_path / "evaluation")
    survey = next(c for c in result["comparisons"] if c["outcome"] == "survey_score")

    assert survey["ci_low"] <= 0.5 <= survey["ci_high"]


def test_cutoff_excludes_rows_before_pilot_start(tmp_path):
    rows = [
        {**_round("dev", "learned", n, True), "timestamp": "2026-12-14T00:00:00+00:00"}
        for n in (1, 2, 3)
    ]
    rows += [
        {
            **_round("pilot", "learned", n, False),
            "timestamp": "2026-12-18T00:00:00+00:00",
        }
        for n in (1, 2)
    ]
    (tmp_path / "rounds.jsonl").write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n"
    )
    (tmp_path / "surveys.jsonl").write_text(
        json.dumps(
            {"score": 2, "arm": "learned", "timestamp": "2026-12-14T00:00:00+00:00"}
        )
        + "\n"
    )
    result = analysis.analyse(tmp_path, since="2026-12-17T00:00:00+00:00")
    assert result["sessions"] == 1
    assert result["surveys"] == 0
    assert result["since"] == "2026-12-17T00:00:00+00:00"


def test_carryover_is_one_when_the_top_product_stays_on_screen():
    rows = [_round("s", "learned", 1, False), _round("s", "learned", 2, False)]
    assert analysis.carryover_share(rows) == 1.0


def test_carryover_is_zero_when_the_top_product_leaves():
    first = _round("s", "learned", 1, False)
    second = {**_round("s", "learned", 2, False), "displayed_product_ids": ["x", "y"]}
    assert analysis.carryover_share([first, second]) == 0.0


def test_carryover_needs_two_rounds():
    assert analysis.carryover_share([_round("s", "learned", 1, False)]) is None
