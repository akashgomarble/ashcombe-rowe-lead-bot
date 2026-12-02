"""Lead-qualification rules (deterministic; the LLM never decides these).

Each function maps directly onto decision diamonds in flowchart.png.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .data import NEW_BUILD, RESALE, Property, PropertyStore, SellerCoverage

NEW_BUILD_MIN_BUDGET = 1_000_000
MAX_MATCHES = 5
OFFICE_PHONE = "020 7946 0100"

CLOSING = {
    "M1": "Sorry, we don't cater to new-build properties under £1 million.",
    "M2": "Sorry, we don't cater to the postcode you provided.",
    "M3": "Sorry, we have no available homes matching your requirements right now.",
}


def closing_message(code: str) -> str:
    return (
        f"{CLOSING[code]} If you'd like to speak to someone, please call our office on "
        f"{OFFICE_PHONE}. Goodbye."
    )


@dataclass
class Outcome:
    qualified: bool
    close_code: str | None = None  # M1 / M2 / M3 when not qualified
    matches: list[Property] = field(default_factory=list)


def budget_ok_for_new_build(budget: int) -> bool:
    """A2 / C6: new-build service starts at £1,000,000 (inclusive)."""
    return budget >= NEW_BUILD_MIN_BUDGET


def qualify_new_build(store: PropertyStore, budget: int, postcode: str) -> Outcome:
    """A2 -> A4 -> A5."""
    if not budget_ok_for_new_build(budget):
        return Outcome(False, "M1")
    if not store.listed(postcode, NEW_BUILD):
        return Outcome(False, "M2")
    matches = store.available(postcode, NEW_BUILD, max_price=budget)
    if not matches:
        return Outcome(False, "M3")
    return Outcome(True, matches=matches[:MAX_MATCHES])


def qualify_resale(store: PropertyStore, postcode: str) -> Outcome:
    """B3 -> B4. Budget is recorded only; it is deliberately not a filter."""
    if not store.listed(postcode, RESALE):
        return Outcome(False, "M2")
    matches = store.available(postcode, RESALE)
    if not matches:
        return Outcome(False, "M3")
    return Outcome(True, matches=matches[:MAX_MATCHES])


def qualify_seller(coverage: SellerCoverage, postcode: str) -> Outcome:
    """D2."""
    return Outcome(True) if coverage.covers(postcode) else Outcome(False, "M2")
