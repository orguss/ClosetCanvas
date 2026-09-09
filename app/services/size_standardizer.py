import json
import re

from litellm import completion

from app.config import DEFAULT_SIZE_MODEL

DEFAULT_MODEL = DEFAULT_SIZE_MODEL

# Column-header / size-label words worth keeping even though they have no digits -
# they tell the model which measurement each subsequent number belongs to.
_KEEP_WORDS = {
    "size",
    "bust",
    "chest",
    "waist",
    "hip",
    "hips",
    "shoulder",
    "shoulders",
    "sleeve",
    "length",
    "inseam",
    "neck",
    "xxs",
    "xs",
    "s",
    "m",
    "l",
    "xl",
    "xxl",
    "xxxl",
    "2xl",
    "3xl",
    "4xl",
    "5xl",
}


def clean_ocr_text(raw_text: str) -> str:
    """Strip OCR text down to numbers/measurements and known size-chart keywords,
    dropping unrelated marketing copy/noise before it's sent to the LLM.
    """
    if not raw_text:
        return ""

    tokens = raw_text.split()
    kept = [
        token
        for token in tokens
        if any(ch.isdigit() for ch in token)
        or re.sub(r"[^a-zA-Z0-9]", "", token).lower() in _KEEP_WORDS
    ]
    return " ".join(kept)


# Fields expected per size row, values are centimeters. Blank string when the chart doesn't mention it.
SIZE_FIELDS = [
    "size",
    "bust",
    "waist",
    "hip",
    "shoulder",
    "sleeve_length",
    "length",
]

# Reference bust ranges (cm) used to standardize the "size" label regardless of what
# the source printed (or didn't print) as the label for that row.
STANDARD_SIZE_CHART_CM = """
XS:   up to 82
S:    83-87
M:    88-92
L:    93-97
XL:   98-104
XXL:  105-110
XXXL: 111-116
4XL:  117-122
5XL:  123-128
"""

GENDERS = ["Men", "Women", "Boys", "Girls", "Toddler", "Unisex", "None"]

SYSTEM_PROMPT = f"""You are given a product name and raw OCR text scraped from that product's image. Your job is
to decide whether this is a clothing item with a real size chart, and if so, convert it into structured JSON.

Return ONLY a JSON object of this exact shape, no prose, no markdown fences:
{{
  "is_clothing": true,
  "gender": "",
  "sizes": [
    {{{", ".join(f'"{field}": ""' for field in SIZE_FIELDS)}}}
  ]
}}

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
- When in doubt, prefer {{"is_clothing": false, "gender": "", "sizes": []}} over guessing a size chart. Never
  invent a plausible-looking chart just because the product name sounds like clothing - the numbers must
  actually be present in the OCR text.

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
- Every measurement field (all fields except "size") must be a plain number of CENTIMETERS, e.g. "88" not "88cm" and not "34.6\\"".
- If the source only gives inches, convert to centimeters (1 inch = 2.54 cm) and round to 1 decimal place.
- If the source gives both cm and inches (e.g. "88cm/34.6\\""), use the cm value directly.
- If a field is not present for a given size, leave it as an empty string "".
- Do not invent measurements that are not present in the text.

Standardizing the "size" label:
- Do NOT trust the size label printed in the source text (it may be missing, wrong, or use a different sizing system).
- Instead, derive the correct standard label from the row's bust measurement (in cm) using this reference table:
{STANDARD_SIZE_CHART_CM}
- If bust is missing for a row, estimate it from waist (bust is typically about 12-14cm larger than waist) or from whichever measurement is available, then map that estimate to the table above.
- Always overwrite "size" with the standardized label from the table, even if the source text already showed a label (e.g. a row printed as "M" but with a bust of 85cm must be labeled "S").
- Every row's "size" value must always be one of: XS, S, M, L, XL, XXL, XXXL, 4XL, 5XL. Never leave "size" blank.
"""


def parse_size_chart(
    raw_text: str, item_name: str = "", model: str = DEFAULT_MODEL
) -> dict:
    cleaned_text = clean_ocr_text(raw_text)
    if not any(ch.isdigit() for ch in cleaned_text):
        # No measurements at all in the OCR text - skip the LLM call entirely, there's
        # nothing for it to standardize and no risk of it hallucinating a chart.
        return {"is_clothing": False, "gender": "", "sizes": []}

    user_content = f"Product name: {item_name or '(unknown)'}\n\nOCR text from the product image:\n{cleaned_text}"

    response = completion(
        model=model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ],
        response_format={"type": "json_object"},
        temperature=0,
    )

    content = response["choices"][0]["message"]["content"]

    try:
        parsed = json.loads(content)
    except json.JSONDecodeError:
        return {"is_clothing": False, "gender": "", "sizes": []}

    if not isinstance(parsed, dict):
        return {"is_clothing": False, "gender": "", "sizes": []}

    is_clothing = bool(parsed.get("is_clothing"))
    gender = parsed.get("gender") if parsed.get("gender") in GENDERS else "None"
    sizes = parsed.get("sizes") if isinstance(parsed.get("sizes"), list) else []

    if not is_clothing:
        return {"is_clothing": False, "gender": "", "sizes": []}

    normalized = []
    for row in sizes:
        if not isinstance(row, dict):
            continue
        normalized.append(
            {field: str(row.get(field, "") or "") for field in SIZE_FIELDS}
        )

    return {"is_clothing": is_clothing, "gender": gender, "sizes": normalized}


def process_size_charts(
    items: list, model: str = DEFAULT_MODEL, desc: str = "Parsing size charts"
) -> list:
    """Run parse_size_chart over a list of dataset.process_items() output items.

    Items that aren't clothing, or have no extractable size information, are dropped entirely.
    Runs without its own progress bar since it executes in a background thread alongside
    the next batch's OCR progress bar; see pipeline.py for the batch-level status prints.
    """
    results = []
    for item in items:
        parsed = parse_size_chart(
            item.get("image_text", ""), item_name=item.get("name", ""), model=model
        )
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
    return results
