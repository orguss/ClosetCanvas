"""Pilot analysis: settle detection, repeat share, cutoff, display order and the dry-run check."""

from datetime import UTC, datetime

import pytest

from closet_lab.scripts import analyze_pilot as analysis
from closet_lab.scripts import dry_run_pilot


def _round(session, arm, number, no_change, displayed=("a", "b", "c", "d", "e")):
    return {
        "session_id": session,
        "arm": arm,
        "round": number,
        "displayed_product_ids": list(displayed),
        "ranked_product_ids": list(displayed),
        "no_change": no_change,
        "display_order": "model",
        "timestamp": datetime(2026, 12, 18, tzinfo=UTC),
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


def test_repeat_share_counts_products_seen_in_earlier_rounds():
    rows = [
        _round("s", "learned", 1, False, displayed="abcde"),
        _round("s", "learned", 2, False, displayed="afghi"),
    ]

    assert analysis.repeat_share(rows) == pytest.approx(1 / 5)


def test_display_order_comparison_uses_learned_sessions_only():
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

    result = analysis.analyse(rounds, [])
    display = next(
        c for c in result["comparisons"] if c["outcome"] == "display_no_change_rate"
    )

    # First group is the shuffled display, second the model order.
    assert (display["n_learned"], display["n_random"]) == (2, 2)


def test_cutoff_without_utc_offset_is_rejected():
    with pytest.raises(ValueError, match="UTC offset"):
        analysis.analyse([], [], since="2026-12-17T00:00:00")


def test_cutoff_excludes_rows_before_pilot_start():
    before = datetime(2026, 12, 14, tzinfo=UTC)
    rounds = [
        {**_round("dev", "learned", 1, True), "timestamp": before},
        _round("pilot", "learned", 1, False),
    ]
    surveys = [{"score": 2, "arm": "learned", "timestamp": before}]

    result = analysis.analyse(rounds, surveys, since="2026-12-17T00:00:00Z")

    assert (result["sessions"], result["surveys"]) == (1, 0)


def test_skipped_lists_the_display_order_comparisons():
    result = analysis.analyse([_round("s1", "learned", 1, True)], [])

    assert {"display_no_change_rate", "display_rounds_to_settle"} <= set(
        result["skipped"]
    )


def test_dry_run_recovers_a_known_effect():
    records = dry_run_pilot.synthetic_records(true_effect=0.5, sessions=60, seed=7)

    result = analysis.analyse(*records)
    survey = next(c for c in result["comparisons"] if c["outcome"] == "survey_score")

    assert survey["ci_low"] <= 0.5 <= survey["ci_high"]


def test_carryover_is_one_when_the_top_product_stays_on_screen():
    rows = [_round("s", "learned", 1, False), _round("s", "learned", 2, False)]
    assert analysis.carryover_share(rows) == 1.0


def test_carryover_is_zero_when_the_top_product_leaves():
    first = _round("s", "learned", 1, False)
    second = {**_round("s", "learned", 2, False), "displayed_product_ids": ["x", "y"]}
    assert analysis.carryover_share([first, second]) == 0.0


def test_carryover_needs_two_rounds():
    assert analysis.carryover_share([_round("s", "learned", 1, False)]) is None
