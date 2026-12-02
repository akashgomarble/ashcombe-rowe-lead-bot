"""Deterministic input parsing and validation.

Everything here is pure Python with no LLM involved. The LLM may *extract* a raw
string from free text, but the value is always re-parsed and validated here, so a
model mistake can never turn "950k" into a qualifying £1M budget.
"""

from __future__ import annotations

import re

# --------------------------------------------------------------------------- budget

_BUDGET_RE = re.compile(
    r"""
    (?P<num>\d+(?:[.,]\d+)*)            # 1.5 | 1,200,000 | 950
    \s*
    (?P<unit>m|mil|mill|million|mn|k|thousand|grand|bn|billion)?\b
    """,
    re.IGNORECASE | re.VERBOSE,
)

_MULTIPLIERS = {
    "k": 1_000, "thousand": 1_000, "grand": 1_000,
    "m": 1_000_000, "mil": 1_000_000, "mill": 1_000_000,
    "million": 1_000_000, "mn": 1_000_000,
    "bn": 1_000_000_000, "billion": 1_000_000_000,
}


def parse_budget(text: str) -> int | None:
    """Parse a free-text budget into whole pounds.

    Handles "£1.5m", "1,200,000", "1.2 million", "950k", "£ 2,000,000", "up to 1.1M".
    If a range is given ("between 900k and 1.2m") the *upper* bound is used, because
    the budget is the most the visitor is willing to spend.
    Returns None when no amount can be found.
    """
    if not text:
        return None
    cleaned = _words_to_digits(text.lower()).replace("£", " ").replace("gbp", " ")
    values: list[int] = []
    for m in _BUDGET_RE.finditer(cleaned):
        raw, unit = m.group("num"), (m.group("unit") or "").lower()
        # "1,200,000" -> thousands separators; "1.5" -> decimal.
        if re.fullmatch(r"\d{1,3}(,\d{3})+", raw):
            number = float(raw.replace(",", ""))
        else:
            number = float(raw.replace(",", "."))
        number *= _MULTIPLIERS.get(unit, 1)
        values.append(int(round(number)))
    # Ignore tiny stray numbers like "2" in "2 bed" when a realistic amount exists.
    realistic = [v for v in values if v >= 10_000]
    if realistic:
        return max(realistic)
    return None


_NUMBER_WORDS = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
    "ten": 10, "eleven": 11, "twelve": 12, "fifteen": 15, "twenty": 20, "thirty": 30, "forty": 40,
    "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
}
_NW = "|".join(sorted(_NUMBER_WORDS, key=len, reverse=True))


def _words_to_digits(text: str) -> str:
    """'one and a half million' -> '1.5 million', 'half a million' -> '0.5 million',
    'nine hundred thousand' -> '900 thousand', 'a million' -> '1 million'."""
    text = re.sub(r"\bhalf (a|one) (million|mil|m)\b", r"0.5 \2", text)
    text = re.sub(rf"\b({_NW}) and a half\b", lambda m: f"{_NUMBER_WORDS[m.group(1)]}.5", text)
    text = re.sub(rf"\b({_NW}) hundred\b", lambda m: f"{_NUMBER_WORDS[m.group(1)] * 100}", text)
    text = re.sub(rf"\b({_NW})\b", lambda m: str(_NUMBER_WORDS[m.group(1)]), text)
    text = re.sub(r"\ba (million|mil)\b", r"1 \1", text)
    return text


def format_gbp(amount: int) -> str:
    return f"£{amount:,}"


# ------------------------------------------------------------------------- postcode

# Official-ish UK postcode pattern (outward code + inward code).
_POSTCODE_RE = re.compile(
    r"\b([A-Z]{1,2}\d[A-Z\d]?)\s*(\d[A-Z]{2})\b",
    re.IGNORECASE,
)


def normalise_postcode(text: str) -> str | None:
    """Return a canonical "OUT IN" postcode (e.g. "GU5 7AQ") or None if invalid.

    Accepts any case or spacing: "gu5 7aq", "GU57AQ", "  gu5   7AQ ".
    """
    if not text:
        return None
    match = _POSTCODE_RE.search(text.upper())
    if not match:
        return None
    return f"{match.group(1)} {match.group(2)}".upper()


def outward_code(postcode: str) -> str:
    return postcode.split()[0]


# --------------------------------------------------------------------- phone/email

_EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+'-]+@[A-Za-z0-9-]+(\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}$")


def normalise_email(text: str) -> str | None:
    if not text:
        return None
    candidate = text.strip().strip(".,;").strip()
    # Pull an email out of a sentence like "it's jo@x.com thanks".
    found = re.search(r"[A-Za-z0-9._%+'-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", candidate)
    if found:
        candidate = found.group(0).rstrip(".")
    if _EMAIL_RE.match(candidate) and ".." not in candidate:
        return candidate.lower()
    return None


def normalise_phone(text: str) -> str | None:
    """Validate a phone number and return it in a normalised form.

    UK numbers: 10–11 digits starting with 0 (07700 900123, 020 7946 0100) or
    +44 followed by 9–10 digits. International: "+" and 8–15 digits (E.164).
    """
    if not text:
        return None
    raw = text.strip()
    plus = raw.startswith("+") or raw.startswith("00")
    digits = re.sub(r"\D", "", raw)
    if raw.startswith("00"):
        digits = digits[2:]
    if plus:
        if digits.startswith("44"):
            national = digits[2:].lstrip("0")
            if 9 <= len(national) <= 10:
                return "+44" + national
            return None
        if 8 <= len(digits) <= 15:
            return "+" + digits
        return None
    if digits.startswith("0") and len(digits) in (10, 11):
        return "+44" + digits[1:]
    return None
