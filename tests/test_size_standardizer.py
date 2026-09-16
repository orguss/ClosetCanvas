import json
from types import SimpleNamespace

from app.services.size_standardizer import (
    _standard_label_for_bust,
    is_systemic_failure_outcome,
    parse_size_chart,
    process_size_charts,
)


def _fake_completion(content: dict):
    def _completion(**kwargs):
        message = SimpleNamespace(content=json.dumps(content))
        choice = SimpleNamespace(message=message)
        return SimpleNamespace(choices=[choice])

    return _completion


def test_no_digits_skips_llm_call(monkeypatch):
    called = False

    def _completion(**kwargs):
        nonlocal called
        called = True
        raise AssertionError("should not be called")

    monkeypatch.setattr("app.services.size_standardizer.completion", _completion)

    result, outcome = parse_size_chart(
        "Free size, one size fits all", item_name="Scarf"
    )

    assert result == {"is_clothing": False, "gender": "", "sizes": []}
    assert outcome == "no_digits"
    assert called is False


def test_label_is_standardized_from_bust_not_trusted_from_model(monkeypatch):
    monkeypatch.setattr(
        "app.services.size_standardizer.completion",
        _fake_completion(
            {
                "is_clothing": True,
                "gender": "Women",
                "sizes": [{"size": "M", "bust": 85}],
            }
        ),
    )

    result, outcome = parse_size_chart("Bust 85 Size M", item_name="Dress")

    assert outcome == "ok"
    assert result["is_clothing"] is True
    assert (
        result["sizes"][0]["size"] == "S"
    )  # 85cm bust maps to S regardless of the printed "M"


def test_child_gender_keeps_original_label(monkeypatch):
    monkeypatch.setattr(
        "app.services.size_standardizer.completion",
        _fake_completion(
            {
                "is_clothing": True,
                "gender": "Toddler",
                "sizes": [{"size": "3T", "bust": 55}],
            }
        ),
    )

    result, outcome = parse_size_chart("Bust 55 Size 3T", item_name="Kids Romper")

    assert outcome == "ok"
    assert result["sizes"][0]["size"] == "3T"


def test_llm_failure_rejects_item_without_raising(monkeypatch):
    def _completion(**kwargs):
        raise RuntimeError("provider unavailable")

    monkeypatch.setattr("app.services.size_standardizer.completion", _completion)

    result, outcome = parse_size_chart("Bust 85 Waist 66", item_name="Dress")

    assert result == {"is_clothing": False, "gender": "", "sizes": []}
    assert outcome == "llm_error"


def test_invalid_json_rejects_item_without_raising(monkeypatch):
    def _completion(**kwargs):
        message = SimpleNamespace(content="not json")
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])

    monkeypatch.setattr("app.services.size_standardizer.completion", _completion)

    result, outcome = parse_size_chart("Bust 85 Waist 66", item_name="Dress")

    assert result == {"is_clothing": False, "gender": "", "sizes": []}
    assert outcome == "llm_invalid_json"


def test_invalid_gender_rejects_item_without_raising(monkeypatch):
    monkeypatch.setattr(
        "app.services.size_standardizer.completion",
        _fake_completion(
            {
                "is_clothing": True,
                "gender": "Alien",  # not in the allowed schema enum
                "sizes": [{"size": "M", "bust": 85}],
            }
        ),
    )

    result, outcome = parse_size_chart("Bust 85 Size M", item_name="Dress")

    assert result == {"is_clothing": False, "gender": "", "sizes": []}
    assert outcome == "llm_invalid_json"


def test_process_size_charts_drops_non_clothing_and_empty_sizes(monkeypatch):
    def _parse(raw_text, item_name="", model=None):
        if item_name == "Phone Case":
            return {"is_clothing": False, "gender": "", "sizes": []}, "llm_not_clothing"
        return {
            "is_clothing": True,
            "gender": "Women",
            "sizes": [{"size": "M"}],
        }, "ok"

    monkeypatch.setattr("app.services.size_standardizer.parse_size_chart", _parse)

    items = [
        {
            "parent_asin": "A1",
            "name": "Phone Case",
            "image_url": "u1",
            "image_text": "1234",
        },
        {
            "parent_asin": "A2",
            "name": "Dress",
            "image_url": "u2",
            "image_text": "Bust 85",
        },
    ]
    results, outcomes = process_size_charts(items)

    assert [r["parent_asin"] for r in results] == ["A2"]
    assert outcomes == ["llm_not_clothing", "ok"]


def test_ocr_failure_is_distinct_from_ocr_empty(monkeypatch):
    called = False

    def _completion(**kwargs):
        nonlocal called
        called = True

    monkeypatch.setattr("app.services.size_standardizer.completion", _completion)

    result, outcome = parse_size_chart(None, item_name="Dress")

    assert result == {"is_clothing": False, "gender": "", "sizes": []}
    assert outcome == "ocr_failed"
    assert called is False

    result, outcome = parse_size_chart("", item_name="Dress")

    assert outcome == "ocr_empty"


def test_process_size_charts_reports_llm_error_outcomes_without_raising(monkeypatch):
    """process_size_charts itself no longer decides run-wide systemic failure - that
    decision is made once per run, across every batch, by the caller (run_pipeline)
    using the outcomes this function returns. See is_systemic_failure_outcome.
    """

    def _parse(raw_text, item_name="", model=None):
        return {"is_clothing": False, "gender": "", "sizes": []}, "llm_error"

    monkeypatch.setattr("app.services.size_standardizer.parse_size_chart", _parse)

    items = [
        {
            "parent_asin": "A1",
            "name": "Dress",
            "image_url": "u1",
            "image_text": "Bust 85",
        },
        {
            "parent_asin": "A2",
            "name": "Skirt",
            "image_url": "u2",
            "image_text": "Waist 66",
        },
    ]

    results, outcomes = process_size_charts(items)

    assert results == []
    assert outcomes == ["llm_error", "llm_error"]
    assert all(is_systemic_failure_outcome(o) for o in outcomes)


def test_process_size_charts_reports_ocr_failed_outcomes_without_raising(monkeypatch):
    def _parse(raw_text, item_name="", model=None):
        return {"is_clothing": False, "gender": "", "sizes": []}, "ocr_failed"

    monkeypatch.setattr("app.services.size_standardizer.parse_size_chart", _parse)

    items = [
        {
            "parent_asin": "A1",
            "name": "Dress",
            "image_url": "u1",
            "image_text": "Bust 85",
        },
        {
            "parent_asin": "A2",
            "name": "Skirt",
            "image_url": "u2",
            "image_text": "Waist 66",
        },
        {
            "parent_asin": "A3",
            "name": "Shirt",
            "image_url": "u3",
            "image_text": "Chest 90",
        },
    ]

    results, outcomes = process_size_charts(items)

    assert results == []
    assert outcomes == ["ocr_failed", "ocr_failed", "ocr_failed"]
    assert all(is_systemic_failure_outcome(o) for o in outcomes)


def test_legitimate_no_chart_outcomes_are_not_systemic_failures():
    assert is_systemic_failure_outcome("ocr_empty") is False
    assert is_systemic_failure_outcome("no_digits") is False
    assert is_systemic_failure_outcome("ocr_failed") is True
    assert is_systemic_failure_outcome("llm_error") is True
    assert is_systemic_failure_outcome("llm_not_clothing") is False
    assert is_systemic_failure_outcome("ok") is False


def test_process_size_charts_mixed_outcomes(monkeypatch):
    def _parse(raw_text, item_name="", model=None):
        if item_name == "Phone Case":
            return {"is_clothing": False, "gender": "", "sizes": []}, "llm_not_clothing"
        return {"is_clothing": False, "gender": "", "sizes": []}, "llm_error"

    monkeypatch.setattr("app.services.size_standardizer.parse_size_chart", _parse)

    items = [
        {
            "parent_asin": "A1",
            "name": "Phone Case",
            "image_url": "u1",
            "image_text": "1234",
        },
        {
            "parent_asin": "A2",
            "name": "Dress",
            "image_url": "u2",
            "image_text": "Bust 85",
        },
    ]

    results, outcomes = process_size_charts(items)

    assert results == []
    assert outcomes == ["llm_not_clothing", "llm_error"]


def test_completion_uses_structured_response_format_not_json_object(monkeypatch):
    """response_format must be the SizeChart model itself, not a generic
    {"type": "json_object"} dict - the latter doesn't constrain the shape at all (no
    schema enforcement, gender isn't restricted to the allowed set, etc.), which is
    exactly the class of bug test_invalid_gender_rejects_item_without_raising and
    friends are meant to catch, but only if this is wired correctly in the first place.
    """
    captured = {}

    def _completion(**kwargs):
        captured.update(kwargs)
        message = SimpleNamespace(
            content=json.dumps({"is_clothing": False, "gender": "None", "sizes": []})
        )
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])

    monkeypatch.setattr("app.services.size_standardizer.completion", _completion)

    parse_size_chart("Bust 85 Size M", item_name="Dress")

    from app.services.size_standardizer import SizeChart

    assert captured["response_format"] is SizeChart


def test_llm_not_clothing_is_dropped_even_when_sizes_are_present(monkeypatch):
    """is_clothing=false must win over a populated sizes list - the LLM occasionally
    returns both (e.g. it filled sizes in before/despite deciding not-clothing), and
    the item must still be rejected rather than silently accepted because sizes was
    non-empty.
    """
    monkeypatch.setattr(
        "app.services.size_standardizer.completion",
        _fake_completion(
            {
                "is_clothing": False,
                "gender": "None",
                "sizes": [{"size": "M", "bust": 85}],
            }
        ),
    )

    result, outcome = parse_size_chart("Bust 85 Size M", item_name="Phone Case")

    assert outcome == "llm_not_clothing"
    assert result == {"is_clothing": False, "gender": "", "sizes": []}


def test_not_clothing_returns_a_fresh_object_each_call():
    """_not_clothing() must build a new dict (and a new "sizes" list) every call - if
    it goes back to returning dict(SOME_MODULE_CONSTANT), the copy is shallow and every
    call still shares the same "sizes" list, so mutating one caller's result corrupts
    every other item that was ever rejected as not-clothing in the same run.
    """
    from app.services.size_standardizer import _not_clothing

    first = _not_clothing()
    second = _not_clothing()

    assert first is not second
    assert first["sizes"] is not second["sizes"]

    first["sizes"].append("leaked")

    assert second["sizes"] == []


def test_standard_label_boundaries_have_no_gaps():
    assert _standard_label_for_bust(82.4) == "XS"
    assert _standard_label_for_bust(82.5) == "S"
    assert _standard_label_for_bust(200) == "5XL"
