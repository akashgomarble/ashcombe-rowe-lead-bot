"""Data access for the three CSV sources.

Retrieval choice per source (justified in the README):
- properties_for_buyers.csv -> structured, exact filtering (postcode, category,
  status, price) plus fuzzy *name/address* matching for lane C. These are hard
  business rules; a vector search could return a "similar" postcode and wrongly
  qualify a lead.
- seller_coverage.csv -> exact set membership on the normalised postcode.
- faq.csv -> semantic RAG (see rag.py), because visitors phrase questions freely.
"""

from __future__ import annotations

import csv
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from rapidfuzz import fuzz

from .parsing import normalise_postcode

DATA_DIR = Path(__file__).resolve().parents[2] / "data"

NEW_BUILD = "new_build"
RESALE = "resale"
AVAILABLE = "available"


@dataclass(frozen=True)
class Property:
    property_id: str
    property_name: str
    address: str
    town: str
    postcode: str
    listing_category: str
    property_type: str
    bedrooms: int
    bathrooms: int
    price_gbp: int
    status: str
    description: str
    branch: str
    listed_date: str

    @property
    def is_available(self) -> bool:
        return self.status == AVAILABLE

    def short(self) -> str:
        return f"{self.property_name} - {self.bedrooms} bed - £{self.price_gbp:,}"


class PropertyStore:
    def __init__(self, path: Path | None = None) -> None:
        path = path or DATA_DIR / "properties_for_buyers.csv"
        with open(path, newline="", encoding="utf-8") as fh:
            self.properties: list[Property] = [
                Property(
                    **{
                        **row,
                        "postcode": normalise_postcode(row["postcode"]) or row["postcode"].upper(),
                        "bedrooms": int(row["bedrooms"]),
                        "bathrooms": int(row["bathrooms"]),
                        "price_gbp": int(row["price_gbp"]),
                        "status": row["status"].strip().lower(),
                        "listing_category": row["listing_category"].strip().lower(),
                    }
                )
                for row in csv.DictReader(fh)
            ]
        self.by_id = {p.property_id.upper(): p for p in self.properties}

    # ---- postcode / category filtering (lanes A, B) --------------------------------
    def listed(self, postcode: str, category: str) -> list[Property]:
        """All listings (any status) at a postcode in a category."""
        return [p for p in self.properties if p.postcode == postcode and p.listing_category == category]

    def available(self, postcode: str, category: str, max_price: int | None = None) -> list[Property]:
        """Available listings, cheapest first, optionally at or below a budget."""
        hits = [
            p
            for p in self.listed(postcode, category)
            if p.is_available and (max_price is None or p.price_gbp <= max_price)
        ]
        return sorted(hits, key=lambda p: p.price_gbp)

    # ---- lane C lookup by name / address ------------------------------------------
    def find(self, query: str) -> list[Property]:
        """Look a property up by ID, name or address.

        Returns [] (not found), [one] (found) or several (ambiguous: ask which one).
        Strategy: exact ID -> all-tokens-contained match -> fuzzy match with a high
        threshold. Ties are returned together so the bot asks instead of guessing.
        """
        q = _norm(query)
        if not q:
            return []
        if query.strip().upper() in self.by_id:
            return [self.by_id[query.strip().upper()]]

        tokens = q.split()
        contained = [
            p for p in self.properties
            if all(t in _norm(f"{p.property_name} {p.address} {p.postcode}") for t in tokens)
        ]
        if contained:
            exact = [p for p in contained if _norm(p.property_name) == q or _norm(p.address) == q]
            return exact or contained

        scored = []
        for p in self.properties:
            score = max(
                fuzz.token_set_ratio(q, _norm(p.property_name)),
                fuzz.token_set_ratio(q, _norm(p.address)),
            )
            scored.append((score, p))
        scored.sort(key=lambda s: s[0], reverse=True)
        best = scored[0][0]
        if best < 88:
            return []
        return [p for s, p in scored if s >= best - 2]


class SellerCoverage:
    def __init__(self, path: Path | None = None) -> None:
        path = path or DATA_DIR / "seller_coverage.csv"
        with open(path, newline="", encoding="utf-8") as fh:
            self.postcodes = {normalise_postcode(r["postcode"]) for r in csv.DictReader(fh)} - {None}

    def covers(self, postcode: str) -> bool:
        return postcode in self.postcodes


def _norm(text: str) -> str:
    text = text.lower().replace("&", " and ")
    text = re.sub(r"[^a-z0-9 ]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


@lru_cache(maxsize=1)
def property_store() -> PropertyStore:
    return PropertyStore()


@lru_cache(maxsize=1)
def seller_coverage() -> SellerCoverage:
    return SellerCoverage()
