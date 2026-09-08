import json

from litellm import completion
from tqdm import tqdm

from app.config import DEFAULT_SIZE_MODEL

DEFAULT_MODEL = DEFAULT_SIZE_MODEL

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

SYSTEM_PROMPT = f"""You convert raw OCR text scraped from a clothing size chart image into structured JSON.

Return ONLY a JSON object of this exact shape, no prose, no markdown fences:
{{
  "sizes": [
    {{{", ".join(f'"{field}": ""' for field in SIZE_FIELDS)}}}
  ]
}}

Rules:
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

Dropping items with no usable data:
- If the text contains no extractable size/measurement information at all (no numeric measurements tied to any row), return {{"sizes": []}}.
- Do not fabricate a size chart out of unrelated text (e.g. marketing copy, ingredient lists, random numbers not tied to a size row).
"""


def parse_size_chart(raw_text: str, model: str = DEFAULT_MODEL) -> dict:
    if not raw_text or not raw_text.strip():
        return {"sizes": []}

    response = completion(
        model=model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": raw_text},
        ],
        response_format={"type": "json_object"},
        temperature=0,
    )

    content = response["choices"][0]["message"]["content"]

    try:
        parsed = json.loads(content)
    except json.JSONDecodeError:
        return {"sizes": []}

    if not isinstance(parsed, dict) or not isinstance(parsed.get("sizes"), list):
        return {"sizes": []}

    normalized = []
    for row in parsed["sizes"]:
        if not isinstance(row, dict):
            continue
        normalized.append({field: str(row.get(field, "") or "") for field in SIZE_FIELDS})

    return {"sizes": normalized}


def process_size_charts(items: list, model: str = DEFAULT_MODEL, desc: str = "Parsing size charts") -> list:
    """Run parse_size_chart over a list of dataset.process_items() output items.

    Items with no extractable size information are dropped entirely.
    """
    results = []
    for item in tqdm(items, desc=desc):
        parsed = parse_size_chart(item.get("image_text", ""), model=model)
        if not parsed["sizes"]:
            continue
        results.append(
            {
                "parent_asin": item.get("parent_asin"),
                "name": item.get("name"),
                "image_url": item.get("image_url"),
                **parsed,
            }
        )
    return results
