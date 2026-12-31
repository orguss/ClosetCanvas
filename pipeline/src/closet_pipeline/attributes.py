"""Keyword colour and garment-type features from catalog text (local, no model).

Colour is not a catalog field. It is read from the title first, then from
``features_text``, by whole-word match on a fixed colour vocabulary. Garment type is
the catalog's ``clothing_type``, lower-cased. Accuracy is measured against owner-labelled
items (``pipeline/scripts/build_attribute_features.py``); until then these are unvalidated.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

# Canonical colour -> surface forms. Order matters only for ties within a field.
COLOUR_VOCABULARY: Mapping[str, tuple[str, ...]] = {
    "black": ("black",),
    "white": ("white", "ivory", "off-white"),
    "navy": ("navy",),
    "blue": ("blue", "denim", "indigo"),
    "red": ("red", "burgundy", "maroon"),
    "green": ("green", "olive", "khaki"),
    "brown": ("brown", "tan", "camel", "chocolate"),
    "grey": ("grey", "gray", "charcoal"),
    "beige": ("beige", "cream", "nude"),
    "pink": ("pink",),
    "yellow": ("yellow", "mustard"),
    "orange": ("orange",),
    "purple": ("purple", "lilac", "violet"),
}

_SURFACE_TO_COLOUR = {
    form: colour for colour, forms in COLOUR_VOCABULARY.items() for form in forms
}
_COLOUR_PATTERN = re.compile(
    r"(?<![a-z-])("
    + "|".join(sorted(map(re.escape, _SURFACE_TO_COLOUR), key=len, reverse=True))
    + r")(?![a-z-])"
)

UNKNOWN = "unknown"


@dataclass(frozen=True)
class ItemAttributes:
    colour: str
    garment: str


def colour_from_text(text: str) -> str | None:
    """Return the first canonical colour named in ``text``, or None."""
    match = _COLOUR_PATTERN.search(text.lower())
    return _SURFACE_TO_COLOUR[match.group(1)] if match else None


def extract_attributes(
    title: str,
    features_text: str,
    clothing_type: str,
) -> ItemAttributes:
    """Colour from title, then features; garment from clothing_type. Unknown if absent."""
    colour = colour_from_text(title or "") or colour_from_text(features_text or "")
    garment = (clothing_type or "").strip().lower()
    return ItemAttributes(colour=colour or UNKNOWN, garment=garment or UNKNOWN)


def coverage(attributes: Sequence[ItemAttributes]) -> dict[str, float]:
    """Share of items with a known colour and with a known garment type."""
    if not attributes:
        return {"colour_known": 0.0, "garment_known": 0.0}
    total = len(attributes)
    return {
        "colour_known": sum(a.colour != UNKNOWN for a in attributes) / total,
        "garment_known": sum(a.garment != UNKNOWN for a in attributes) / total,
    }


def accuracy(predicted: Sequence[str], labelled: Sequence[str]) -> float:
    """Exact-match accuracy of predicted colours against owner labels."""
    if len(predicted) != len(labelled):
        raise ValueError("predicted and labelled must have the same length.")
    if not labelled:
        raise ValueError("at least one labelled item is required.")
    return sum(p == t for p, t in zip(predicted, labelled, strict=True)) / len(labelled)
