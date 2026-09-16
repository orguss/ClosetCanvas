import logging
from typing import Literal

from litellm import completion
from pydantic import BaseModel, ValidationError

from app.config import DEFAULT_SIZE_MODEL

logger = logging.getLogger(__name__)

DEFAULT_MODEL = DEFAULT_SIZE_MODEL

# Fields expected per size row, values are centimeters. None when the chart doesn't mention it.
SIZE_FIELDS = [
    "size",
    "bust",
    "waist",
    "hip",
    "shoulder",
    "sleeve_length",
    "length",
]

GENDERS = ["Men", "Women", "Boys", "Girls", "Toddler", "Unisex", "None"]
_CHILD_GENDERS = {"Boys", "Girls", "Toddler"}


def _not_clothing() -> dict:
    # A fresh dict (and a fresh "sizes" list) per call - a module-level constant
    # copied with dict(...) would still share one "sizes" list across every call site.
    return {"is_clothing": False, "gender": "", "sizes": []}


class SizeRow(BaseModel):
    size: str = ""
    bust: float | None = None
    waist: float | None = None
    hip: float | None = None
    shoulder: float | None = None
    sleeve_length: float | None = None
    length: float | None = None


class SizeChart(BaseModel):
    is_clothing: bool = False
    # A real (schema-level) enum, unlike "size" below: litellm turns this into a JSON
    # schema `enum` for providers that support structured output, so an out-of-set
    # value fails validation instead of silently passing through as a raw string.
    gender: Literal["Men", "Women", "Boys", "Girls", "Toddler", "Unisex", "None"] = (
        "None"
    )
    # Intentionally NOT constrained to the standard label set: the "size" field here is
    # the label as printed/implied in the source, kept only as a fallback for garments
    # (e.g. children's) that this project doesn't standardize by bust cm. See
    # _standardize_size_label - the label actually used downstream is derived in Python
    # from the bust measurement, not trusted from the model.
    sizes: list[SizeRow] = []


# Standard label for each adult (Men/Women/Unisex/None) bust measurement, in centimeters.
# Interval widths are loosely inspired by EN 13402-3's chest/bust girth grouping (5cm up
# to 97.5cm, a 7cm step to 104.5cm, then 6cm above) rather than reproducing it exactly;
# EN 13402-3 does not itself define letter codes for these intervals, so the XS-5XL
# labels below are a project convention, not a cited standard. Boundaries are contiguous
# (no gaps) so every bust value maps to exactly one label; children/toddlers are handled
# separately since neither EN 13402-3 nor this table apply to their sizing.
_ADULT_BUST_SIZE_TABLE = [
    (82.5, "XS"),
    (87.5, "S"),
    (92.5, "M"),
    (97.5, "L"),
    (104.5, "XL"),
    (110.5, "XXL"),
    (116.5, "XXXL"),
    (122.5, "4XL"),
    (float("inf"), "5XL"),
]


def _standard_label_for_bust(bust_cm: float) -> str:
    for upper_bound, label in _ADULT_BUST_SIZE_TABLE:
        if bust_cm < upper_bound:
            return label
    return _ADULT_BUST_SIZE_TABLE[-1][1]


def _standardize_size_label(row: SizeRow, gender: str) -> str:
    """Return the standardized size label for `row`, or its original label unchanged
    if it can't be reliably standardized (e.g. no adult bust-based table for children).
    """
    if gender in _CHILD_GENDERS:
        return row.size

    bust = row.bust
    if bust is None:
        if row.waist is None:
            return row.size
        bust = row.waist + 13  # bust is typically ~12-14cm larger than waist

    return _standard_label_for_bust(bust)


SYSTEM_PROMPT = f"""You are given a product name and raw OCR text scraped from that product's image. Your job is
to decide whether this is a clothing item with a real size chart, and if so, convert it into structured JSON.

Step 1 - Decide if this is actually clothing with a real size chart:
- Use the product name as the primary signal for what the product is (e.g. "Mustache Costume Accessory",
  "Phone Case", "Necklace" are NOT clothing; "Two Piece Outfit", "Romper", "Jacket" ARE clothing).
- Set "is_clothing" to false and "sizes" to [] whenever ANY of these are true:
  - the product name indicates it is not a wearable clothing item (accessory, costume prop, jewelry,
    electronics, home goods, novelty item, etc.), even if the OCR text contains numbers.
  - the OCR text has no numeric measurements clearly tied to size labels (S/M/L/XL/numeric sizes/etc.) -
    do not treat random numbers, prices, dates, or marketing text as a size chart.
- Only set "is_clothing" to true and fill "sizes" when the product name is plausibly clothing/apparel AND the
  OCR text contains real measurement rows.
- When in doubt, prefer is_clothing=false, sizes=[] over guessing a size chart. Never invent a plausible-looking
  chart just because the product name sounds like clothing - the numbers must actually be present in the OCR text.

Step 2 - Identify gender/age category (only when is_clothing is true):
- Set "gender" to exactly one of: {", ".join(GENDERS)}.
- First, infer it from the product name and any gender/age wording in the OCR text (e.g. "Men's", "Women's",
  "Boys", "Girls", "Toddler", "Kids"). Use "Unisex" only when the product explicitly says it's unisex/for everyone.
- If there is no such wording, fall back to the measurements themselves: a bust/chest measurement of roughly
  60cm or smaller is clear toddler/small-child sizing - in that case set "gender" to "Toddler" even without
  explicit wording. Measurements in the normal adult range are NOT a reliable way to guess Men vs Women (their
  size charts overlap too much) - do not guess between them from numbers alone.
- If neither wording nor measurement range gives a reliable signal, set "gender" to "None" - do not guess, and
  do not drop the item just because gender is unknown; still fill in "sizes" normally.

Step 3 - Build the size rows (only when is_clothing is true):
- One object per size row found in the text (e.g. S, M, L, XL, XXL, 2XL, 38, 40...).
- "size" must be the size label exactly as printed/implied in the source text for that row (do not invent or
  standardize it yourself - that's done separately downstream).
- Every measurement field (all fields except "size") must be a plain number of CENTIMETERS, e.g. 88 not "88cm".
- If the source only gives inches, convert to centimeters (1 inch = 2.54 cm) and round to 1 decimal place.
- If the source gives both cm and inches (e.g. "88cm/34.6\\""), use the cm value directly.
- If a field is not present for a given size, omit it (leave it null).
- Do not invent measurements that are not present in the text.
"""


def parse_size_chart(
    raw_text: str | None, item_name: str = "", model: str = DEFAULT_MODEL
) -> tuple[dict, str]:
    """Returns (chart_dict, outcome). `outcome` is one of: ocr_failed, ocr_empty,
    no_digits, llm_invalid_json, llm_error, llm_not_clothing, llm_no_sizes, ok.
    """
    if raw_text is None:
        # OCR raised for this image (see app/services/ocr.py) - distinct from ocr_empty
        # (OCR ran fine and just found no text), so this doesn't look identical to a
        # blank image in the logs.
        logger.warning("item=%r outcome=ocr_failed", item_name)
        return _not_clothing(), "ocr_failed"

    if not raw_text:
        logger.info("item=%r outcome=ocr_empty", item_name)
        return _not_clothing(), "ocr_empty"

    if not any(ch.isdigit() for ch in raw_text):
        # No measurements at all in the OCR text - skip the LLM call entirely, there's
        # nothing for it to standardize and no risk of it hallucinating a chart.
        logger.info("item=%r outcome=no_digits", item_name)
        return _not_clothing(), "no_digits"

    user_content = f"Product name: {item_name or '(unknown)'}\n\nOCR text from the product image:\n{raw_text}"

    try:
        response = completion(
            model=model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_content},
            ],
            response_format=SizeChart,
            temperature=0,
        )
        content = response.choices[0].message.content
        chart = SizeChart.model_validate_json(content)
    except (ValidationError, TypeError, ValueError) as exc:
        logger.warning("item=%r outcome=llm_invalid_json error=%s", item_name, exc)
        return _not_clothing(), "llm_invalid_json"
    except Exception as exc:  # broad on purpose: rejects just this item on any failure
        logger.warning("item=%r outcome=llm_error error=%s", item_name, exc)
        return _not_clothing(), "llm_error"

    if not chart.is_clothing:
        logger.info("item=%r outcome=llm_not_clothing", item_name)
        return _not_clothing(), "llm_not_clothing"

    if not chart.sizes:
        logger.info("item=%r outcome=llm_no_sizes", item_name)
        return _not_clothing(), "llm_no_sizes"

    normalized = []
    for row in chart.sizes:
        row_dict = row.model_dump()
        row_dict["size"] = _standardize_size_label(row, chart.gender)
        normalized.append(row_dict)

    logger.info("item=%r outcome=ok sizes=%d", item_name, len(normalized))
    return {"is_clothing": True, "gender": chart.gender, "sizes": normalized}, "ok"


# Outcomes reached without the item ever really being attempted - an empty/missing
# OCR result or no digits found in it. These are excluded entirely from the run-wide
# systemic-failure check below: they're neither a success nor a failure of OCR/LLM
# infrastructure, just an item with nothing to work with.
_EXCLUDED_FROM_FAILURE_CHECK = {"ocr_empty", "no_digits"}

# Outcomes that indicate the OCR engine or LLM itself is broken, as opposed to an
# item legitimately having no size chart (llm_not_clothing, llm_no_sizes,
# llm_invalid_json) or succeeding (ok).
_FAILURE_OUTCOMES = {"ocr_failed", "llm_error"}


def is_systemic_failure_outcome(outcome: str) -> bool:
    """True if `outcome` indicates OCR/LLM infrastructure failure on this item, as
    opposed to a legitimate "no chart" result, a success, or an excluded outcome.

    Used to decide, once per run across every batch (see run_pipeline), whether
    every attempted item failed systemically and the whole run should raise -
    not whether any single batch's items all failed.
    """
    return outcome in _FAILURE_OUTCOMES


def is_excluded_from_failure_check(outcome: str) -> bool:
    """True if `outcome` means the item was never really attempted and shouldn't
    count either way toward the run-wide systemic-failure check."""
    return outcome in _EXCLUDED_FROM_FAILURE_CHECK


def process_size_charts(items: list, model: str = DEFAULT_MODEL) -> tuple[list, list]:
    """Run parse_size_chart over a list of dataset.process_items() output items.

    Items that aren't clothing, or have no extractable size information, are dropped
    from the returned results entirely; parse_size_chart logs the reason for every
    drop at INFO/WARNING.

    Returns (results, outcomes) - `outcomes` has one entry per input item, in order,
    so callers processing multiple batches can accumulate outcomes across the whole
    run and decide once, at the end, whether every item failed systemically (see
    is_systemic_failure_outcome). This function itself never raises for that; a
    single batch failing every item doesn't mean the run should fail if other
    batches succeeded.
    """
    results = []
    outcomes = []
    for item in items:
        parsed, outcome = parse_size_chart(
            item.get("image_text", ""), item_name=item.get("name", ""), model=model
        )
        outcomes.append(outcome)
        if not parsed["is_clothing"] or not parsed["sizes"]:
            continue
        results.append(
            {
                "parent_asin": item.get("parent_asin"),
                "name": item.get("name"),
                "image_url": item.get("image_url"),
                "gender": parsed["gender"],
                "sizes": parsed["sizes"],
            }
        )

    return results, outcomes
