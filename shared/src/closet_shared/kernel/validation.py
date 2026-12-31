"""Value checks shared by every context: identifiers, timestamps, numbers and paths."""

from datetime import datetime
from math import isfinite
from numbers import Real
from pathlib import Path
from typing import Any


def validate_id(value: str, field_name: str) -> None:
    """Ensure an identifier is a non-empty string."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty string.")


def validate_timestamp(value: datetime, field_name: str) -> None:
    """Ensure a timestamp is timezone-aware."""
    if (
        not isinstance(value, datetime)
        or value.tzinfo is None
        or value.utcoffset() is None
    ):
        raise ValueError(f"{field_name} must be a timezone-aware datetime.")


def validate_nonnegative_integer(value: Any, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{field_name} must be a non-negative integer.")

    return value


def validate_finite_number(
    value: Any,
    field_name: str,
    minimum: float | None = None,
    maximum: float | None = None,
) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{field_name} must be a finite number.")

    number = float(value)
    if not isfinite(number):
        raise ValueError(f"{field_name} must be a finite number.")

    if minimum is not None and number < minimum:
        raise ValueError(f"{field_name} must be at least {minimum}.")

    if maximum is not None and number > maximum:
        raise ValueError(f"{field_name} must be at most {maximum}.")

    return number


def normalize_ids(values: tuple[str, ...], field_name: str) -> tuple[str, ...]:
    """Convert identifiers to a tuple and reject empty or duplicate IDs."""
    if isinstance(values, (str, bytes)):
        raise ValueError(f"{field_name} must be a collection of identifiers.")

    try:
        identifiers = tuple(values)
    except TypeError as exc:
        raise ValueError(f"{field_name} must be a collection of identifiers.") from exc

    for identifier in identifiers:
        validate_id(identifier, field_name)

    if len(identifiers) != len(set(identifiers)):
        raise ValueError(f"{field_name} must contain unique identifiers.")

    return identifiers


def validate_positive_integer(value: Any, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{field_name} must be a positive integer.")

    return value


def validate_boolean(value: Any, field_name: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{field_name} must be a boolean.")

    return value


def validate_path(value: str | Path, field_name: str) -> Path:
    if isinstance(value, str) and not value.strip():
        raise ValueError(f"{field_name} must not be empty.")

    try:
        validated_path = Path(value)
    except TypeError as error:
        raise ValueError(f"{field_name} must be a valid path.") from error

    return validated_path
