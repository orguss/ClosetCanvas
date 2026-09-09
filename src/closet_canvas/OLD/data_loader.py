"""
data_loader.py
--------------
Responsible for loading the ~1,000-item clothing product catalog.

Three real-data modes are supported (plus a synthetic fallback):

1. JSONL  (.jsonl): point `load_catalog(path=...)` at a local JSON Lines
   file following the Amazon Reviews 2023 "meta_Clothing_Shoes_and_Jewelry"
   schema (https://amazon-reviews-2023.github.io/).

2. JSON array (.json): a single JSON file whose top-level value is a list
   of records, each with the same field schema as above. This matches the
   ``cc_sample_data.json`` sample file supplied with the project.

3. CSV (.csv): a comma-separated file where each row is one product record.
   List-valued fields (features, categories, description) are accepted as
   either JSON-encoded strings or Python repr strings and are parsed
   accordingly. This matches the ``cc_sample_data.csv`` sample file.

4. SYNTHETIC FALLBACK: if no file is supplied (or not found), a synthetic
   catalog of clothing items is generated so the whole pipeline can be run
   and tested end-to-end without needing to download the multi-GB Amazon
   dataset first. The synthetic generator uses the *same schema* as the
   real dataset, so swapping in real data later requires no code changes
   elsewhere in the project (this is the whole point of separating this
   module out).

Only a subset of fields is used regardless of source:
  title, description, features, categories, store, main_category,
  average_rating, price.

This module intentionally does ONLY data loading / cleaning. No feature
engineering (that's feature_extractor.py) and no RL logic (that's
rl_agent.py) lives here.
"""

from __future__ import annotations

import ast
import csv
import json
import os
import random
from dataclasses import dataclass, field


@dataclass
class Product:
    """A single clothing item with the metadata fields we care about."""

    item_id: str
    title: str
    description: str = ""
    features: list[str] = field(default_factory=list)
    categories: list[str] = field(default_factory=list)
    store: str = ""
    main_category: str = ""
    price: float | None = None
    average_rating: float | None = None

    def text_blob(self) -> str:
        """Concatenate all textual metadata into one string for featurization."""
        parts = [
            self.title,
            self.description,
            " ".join(self.features),
            " ".join(self.categories),
            self.store,
            self.main_category,
        ]
        return " . ".join(p for p in parts if p)

    def short_display(self) -> str:
        cat = self.categories[-1] if self.categories else self.main_category
        price = f"${self.price:.2f}" if self.price is not None else "N/A"
        return f"{self.title}  [{cat}]  by {self.store or 'Unknown'}  ({price})"


# ---------------------------------------------------------------------------
# Synthetic catalog generation (fallback / demo mode)
# ---------------------------------------------------------------------------

_GARMENTS = [
    "T-Shirt", "Hoodie", "Denim Jacket", "Chino Pants", "Maxi Dress",
    "Running Shorts", "Wool Sweater", "Leather Boots", "Sneakers", "Blazer",
    "Cargo Pants", "Sundress", "Flannel Shirt", "Puffer Jacket", "Yoga Leggings",
    "Polo Shirt", "Cardigan", "Trench Coat", "Jumpsuit", "Skinny Jeans",
]
_STYLES = [
    "Casual", "Athletic", "Formal", "Bohemian", "Streetwear", "Minimalist",
    "Vintage", "Outdoor", "Business", "Loungewear",
]
_COLORS = [
    "Black", "Navy", "Olive", "Charcoal", "Ivory", "Burgundy", "Denim Blue",
    "Beige", "Forest Green", "Rust Orange",
]
_MATERIALS = [
    "100% Cotton", "Organic Cotton Blend", "Recycled Polyester", "Merino Wool",
    "Genuine Leather", "Ripstop Nylon", "Bamboo Viscose", "Stretch Denim",
]
_BRANDS = [
    "Northfield Co.", "Urban Thread", "TrailForge", "Aster & Wren",
    "Lumen Apparel", "Basecamp Supply", "Meridian Studio", "Harlow & Co.",
]
_DEPARTMENTS = ["Men", "Women", "Unisex"]


def _generate_synthetic_catalog(n_items: int, seed: int) -> list[Product]:
    rng = random.Random(seed)
    products: list[Product] = []
    for i in range(n_items):
        garment = rng.choice(_GARMENTS)
        style = rng.choice(_STYLES)
        color = rng.choice(_COLORS)
        material = rng.choice(_MATERIALS)
        brand = rng.choice(_BRANDS)
        dept = rng.choice(_DEPARTMENTS)
        title = f"{brand} {style} {color} {garment}"
        description = (
            f"{style} {garment.lower()} made from {material.lower()}. "
            f"Designed for {dept.lower()} for everyday {style.lower()} wear."
        )
        features = [
            material,
            f"{style} fit",
            rng.choice(["Machine washable", "Hand wash only", "Dry clean recommended"]),
        ]
        categories = ["Clothing", dept, garment]
        price = round(rng.uniform(12.0, 180.0), 2)
        rating = round(rng.uniform(3.0, 5.0), 1)
        products.append(
            Product(
                item_id=f"synthetic_{i:05d}",
                title=title,
                description=description,
                features=features,
                categories=categories,
                store=brand,
                main_category="Clothing, Shoes & Jewelry",
                price=price,
                average_rating=rating,
            )
        )
    return products


# ---------------------------------------------------------------------------
# Real-data loader
# ---------------------------------------------------------------------------

def _parse_amazon_record(record: dict, idx: int) -> Product | None:
    """Best-effort parse of a single Amazon Reviews 2023 metadata record."""
    title = record.get("title") or ""
    if not title:
        return None
    description = record.get("description") or []
    if isinstance(description, list):
        description = " ".join(description)
    features = record.get("features") or []
    categories = record.get("categories") or []
    store = record.get("store") or record.get("brand") or ""
    main_category = record.get("main_category") or ""
    price = record.get("price")
    try:
        price = float(price) if price not in (None, "") else None
    except (TypeError, ValueError):
        price = None
    rating = record.get("average_rating")
    try:
        rating = float(rating) if rating not in (None, "") else None
    except (TypeError, ValueError):
        rating = None

    return Product(
        item_id=str(record.get("parent_asin") or record.get("asin") or idx),
        title=title,
        description=description,
        features=list(features),
        categories=list(categories),
        store=store,
        main_category=main_category,
        price=price,
        average_rating=rating,
    )


def _load_from_jsonl(path: str, n_items: int) -> list[Product]:
    """Load products from a JSON Lines file (one JSON object per line)."""
    products: list[Product] = []
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for idx, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            product = _parse_amazon_record(record, idx)
            if product is not None:
                products.append(product)
            if len(products) >= n_items:
                break
    return products


def _load_from_json_array(path: str, n_items: int) -> list[Product]:
    """Load products from a JSON file whose top-level value is a list of records.

    This handles the ``cc_sample_data.json`` format supplied with the project,
    which is a JSON array rather than the line-delimited JSONL variant used by
    the Amazon Reviews 2023 bulk download.
    """
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        raw = json.load(f)
    if not isinstance(raw, list):
        return []
    products: list[Product] = []
    for idx, record in enumerate(raw):
        if not isinstance(record, dict):
            continue
        product = _parse_amazon_record(record, idx)
        if product is not None:
            products.append(product)
        if len(products) >= n_items:
            break
    return products


def _parse_list_field(value) -> list[str]:
    """Coerce a CSV cell that may contain a JSON / Python repr list to a list of strings."""
    if isinstance(value, list):
        return [str(v) for v in value]
    if not value or str(value).strip() in ("", "nan", "None", "[]"):
        return []
    raw = str(value).strip()
    # Try JSON first (double-quoted list)
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, list):
            return [str(v) for v in parsed]
    except (json.JSONDecodeError, ValueError):
        pass
    # Fall back to Python literal_eval (single-quoted list from repr())
    try:
        parsed = ast.literal_eval(raw)
        if isinstance(parsed, list):
            return [str(v) for v in parsed]
        return [str(parsed)]
    except (ValueError, SyntaxError):
        pass
    # Last resort: treat the whole cell as a single-element list
    return [raw]


def _load_from_csv(path: str, n_items: int) -> list[Product]:
    """Load products from a CSV file (e.g. ``cc_sample_data.csv``).

    Each row is one product.  List-valued fields (features, categories,
    description) may be stored as JSON strings or Python repr strings and are
    normalised with ``_parse_list_field`` before being fed into the standard
    ``_parse_amazon_record`` path.
    """
    products: list[Product] = []
    with open(path, "r", encoding="utf-8", errors="replace", newline="") as f:
        reader = csv.DictReader(f)
        for idx, row in enumerate(reader):
            # Normalise list-valued fields before parsing
            record: dict = dict(row)
            for list_field in ("features", "categories"):
                record[list_field] = _parse_list_field(record.get(list_field, ""))
            # description may be a list-encoded string or plain text
            desc_raw = record.get("description", "")
            desc_parsed = _parse_list_field(desc_raw)
            record["description"] = " ".join(desc_parsed) if desc_parsed else desc_raw
            product = _parse_amazon_record(record, idx)
            if product is not None:
                products.append(product)
            if len(products) >= n_items:
                break
    return products


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def load_catalog(
    path: str | None = None,
    n_items: int = 1000,
    seed: int = 42,
) -> list[Product]:
    """
    Load a catalog of clothing products.

    Parameters
    ----------
    path : optional path to a catalog file with real Amazon Clothing metadata.
           Supported formats (auto-detected by file extension):

           * ``.jsonl``  — JSON Lines (one JSON object per line), the format
             used by the Amazon Reviews 2023 bulk download
             (https://amazon-reviews-2023.github.io/).
           * ``.json``   — a JSON array whose top-level value is a list of
             product records (e.g. the ``cc_sample_data.json`` sample).
           * ``.csv``    — comma-separated values where list-valued fields
             (features, categories, description) are JSON/repr encoded strings
             (e.g. the ``cc_sample_data.csv`` sample).

           If ``None`` or the file doesn't exist, falls back to a synthetic
           catalog with the same schema so the system remains runnable.
    n_items : target catalog size (~1000 by default per spec).
    seed : RNG seed for synthetic generation, for reproducibility.
    """
    if path and os.path.exists(path):
        ext = os.path.splitext(path)[1].lower()
        if ext == ".json":
            products = _load_from_json_array(path, n_items)
        elif ext == ".csv":
            products = _load_from_csv(path, n_items)
        else:  # default to JSONL for .jsonl or unknown extensions
            products = _load_from_jsonl(path, n_items)
        if products:
            return products
        # fall through to synthetic if the file produced nothing usable
    return _generate_synthetic_catalog(n_items, seed)


if __name__ == "__main__":
    catalog = load_catalog()
    print(f"Loaded {len(catalog)} products.")
    for p in catalog[:5]:
        print(" -", p.short_display())
