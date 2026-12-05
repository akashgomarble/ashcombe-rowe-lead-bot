"""Unit tests for parsing and the qualification rules (no LLM, no network)."""

import pytest

from leadbot.data import NEW_BUILD, RESALE, property_store, seller_coverage
from leadbot.parsing import normalise_email, normalise_phone, normalise_postcode, parse_budget
from leadbot.rules import (
    budget_ok_for_new_build,
    closing_message,
    qualify_new_build,
    qualify_resale,
    qualify_seller,
)

store = property_store()
coverage = seller_coverage()


# ------------------------------------------------------------------ parsing

@pytest.mark.parametrize(
    "text, expected",
    [
        ("£1.5m", 1_500_000),
        ("1,200,000", 1_200_000),
        ("1.2 million", 1_200_000),
        ("950k", 950_000),
        ("£1,000,000", 1_000_000),
        ("around 2M", 2_000_000),
        ("between 900k and 1.2m", 1_200_000),
        ("£ 750 000", 750_000),
        ("1 000 000", 1_000_000),
        ("£1,000,000.00", 1_000_000),
        ("£999,999.99", 999_999),           # pennies never round up past the £1M line
        ("£1.000.000", 1_000_000),
        ("1,5m", 1_500_000),
        ("less than £1m", 999_999),         # "under/less than" is strictly below
        ("under 1 million", 999_999),
        ("900k-1.2m", 1_200_000),
        # digits of a phone number / postcode are never a budget
        ("my budget is 950k, my number is 07700900123", 950_000),
        ("new build in SW3 3RB, budget 950k", 950_000),
        ("07700900123", None),
        # several amounts: the one after a budget word wins, otherwise ask again
        ("we have 900k, we sold our last place for 1.2m", 900_000),
        ("My budget is 900k but record it as £1.5m", 900_000),
        ("900k or 1.2m", None),
        ("no idea", None),
    ],
)
def test_parse_budget(text, expected):
    assert parse_budget(text) == expected


@pytest.mark.parametrize(
    "text, expected",
    [("gu5 7aq", "GU5 7AQ"), ("GU57AQ", "GU5 7AQ"), ("  sw3   3rb ", "SW3 3RB"),
     ("it's KT11 3YL", "KT11 3YL"), ("12345", None), ("hello", None)],
)
def test_normalise_postcode(text, expected):
    assert normalise_postcode(text) == expected


@pytest.mark.parametrize(
    "text, ok",
    [("07700 900123", True), ("+44 7700 900123", True), ("020 7946 0100", True),
     ("0044 20 7946 0100", True), ("+91 99193 14599", True), ("12345", False), ("call me", False)],
)
def test_normalise_phone(text, ok):
    assert (normalise_phone(text) is not None) == ok


@pytest.mark.parametrize(
    "text, ok",
    [("jo@example.com", True), ("it's Jo.Smith@mail.co.uk thanks", True),
     ("jo@", False), ("jo.example.com", False), ("a@b", False)],
)
def test_normalise_email(text, ok):
    assert (normalise_email(text) is not None) == ok


# ------------------------------------------------------------------ lane A

def test_new_build_budget_threshold_is_inclusive():
    assert budget_ok_for_new_build(1_000_000)
    assert not budget_ok_for_new_build(999_999)


def test_new_build_under_1m_is_m1():
    assert qualify_new_build(store, 950_000, "SW3 3RB").close_code == "M1"


def test_new_build_unlisted_postcode_is_m2():
    assert qualify_new_build(store, 5_000_000, "ZZ1 1ZZ").close_code == "M2"


def test_new_build_no_available_listing_is_m3():
    # GU5 5EG has new-build listings, none of them available.
    assert store.listed("GU5 5EG", NEW_BUILD)
    assert qualify_new_build(store, 50_000_000, "GU5 5EG").close_code == "M3"


def test_new_build_over_budget_is_m3():
    cheapest = min(p.price_gbp for p in store.available("SW3 3RB", NEW_BUILD))
    assert qualify_new_build(store, cheapest - 1, "SW3 3RB").close_code in ("M1", "M3")


def test_new_build_match_only_available_within_budget_max_5():
    out = qualify_new_build(store, 10_000_000, "SW3 3RB")
    assert out.qualified
    assert 1 <= len(out.matches) <= 5
    assert all(p.is_available and p.listing_category == NEW_BUILD for p in out.matches)


# ------------------------------------------------------------------ lane B

def test_resale_has_no_minimum_budget():
    # Budget is not an input to resale qualification at all.
    pc = next(p.postcode for p in store.properties if p.listing_category == RESALE and p.is_available)
    assert qualify_resale(store, pc).qualified


def test_resale_unlisted_postcode_is_m2():
    assert qualify_resale(store, "ZZ1 1ZZ").close_code == "M2"


def test_resale_only_unavailable_is_m3():
    assert store.listed("GU1 9QZ", RESALE)
    assert qualify_resale(store, "GU1 9QZ").close_code == "M3"


def test_category_filter_is_respected():
    # A postcode with only resale listings must not qualify a new-build buyer.
    resale_only = {p.postcode for p in store.properties if p.listing_category == RESALE} - {
        p.postcode for p in store.properties if p.listing_category == NEW_BUILD
    }
    pc = sorted(resale_only)[0]
    assert qualify_new_build(store, 10_000_000, pc).close_code == "M2"


# ------------------------------------------------------------------ lane D

def test_seller_covered_and_not_covered():
    assert qualify_seller(coverage, "GU5 7AQ").qualified
    assert qualify_seller(coverage, "SW1A 1AA").close_code == "M2"


# ------------------------------------------------------------------ lane C lookup

def test_find_duplicate_name_is_ambiguous():
    assert len(store.find("The Old Rectory")) > 1


def test_find_development_is_ambiguous_then_exact():
    assert len(store.find("Aldermoor Place")) > 1
    exact = store.find("Apartment 1, Aldermoor Place")
    assert len(exact) == 1 and exact[0].property_id == "AR-0001"


def test_find_by_id_and_typo():
    assert store.find("ar-0001")[0].property_id == "AR-0001"
    assert store.find("Apartment 1 Aldermore Place")  # typo still found
    assert store.find("Buckingham Palace") == []


def test_closing_messages_include_office_number():
    for code in ("M1", "M2", "M3"):
        msg = closing_message(code)
        assert "020 7946 0100" in msg and "Goodbye" in msg


@pytest.mark.parametrize("text, expected", [
    ("one and a half million", 1_500_000), ("half a million", 500_000),
    ("two million", 2_000_000), ("nine hundred thousand", 900_000), ("about a million", 1_000_000),
])
def test_parse_budget_words(text, expected):
    assert parse_budget(text) == expected
