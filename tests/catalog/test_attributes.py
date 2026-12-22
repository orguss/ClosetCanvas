"""Keyword colour and garment features."""

from __future__ import annotations

import pytest

from closet_canvas.catalog.domain.attributes import (
    UNKNOWN,
    accuracy,
    colour_from_text,
    coverage,
    extract_attributes,
)


@pytest.mark.parametrize(
    ("text", "colour"),
    [
        ("Black Slim Suit Jacket", "black"),
        ("Light Gray Hoodie", "grey"),
        ("Navy wool coat", "navy"),
        ("Off-White linen shirt", "white"),
        ("Denim jacket", "blue"),
        ("plain cotton top", None),
    ],
)
def test_colour_from_text(text: str, colour: str | None) -> None:
    assert colour_from_text(text) == colour


def test_whole_word_match_only() -> None:
    assert colour_from_text("Blackberry print dress") is None
    assert colour_from_text("reddish tone") is None


def test_title_wins_over_features() -> None:
    attrs = extract_attributes("Red dress", "available in black", "dress")
    assert attrs.colour == "red"


def test_features_used_when_title_has_no_colour() -> None:
    attrs = extract_attributes("Classic jacket", "Color: black", "jacket")
    assert attrs.colour == "black"


def test_missing_fields_are_unknown() -> None:
    attrs = extract_attributes("", "", "")
    assert attrs.colour == UNKNOWN
    assert attrs.garment == UNKNOWN


def test_garment_is_normalised_lower_case() -> None:
    assert extract_attributes("x", "", " Jacket ").garment == "jacket"


def test_coverage_shares() -> None:
    items = [
        extract_attributes("Black suit", "", "suit"),
        extract_attributes("Plain", "", ""),
    ]
    assert coverage(items) == {"colour_known": 0.5, "garment_known": 0.5}


def test_coverage_of_empty_list_is_zero() -> None:
    assert coverage([]) == {"colour_known": 0.0, "garment_known": 0.0}


def test_accuracy_is_exact_match_share() -> None:
    assert accuracy(["black", "red"], ["black", "blue"]) == 0.5


def test_accuracy_rejects_mismatched_or_empty_inputs() -> None:
    with pytest.raises(ValueError, match="same length"):
        accuracy(["black"], [])
    with pytest.raises(ValueError, match="at least one"):
        accuracy([], [])
