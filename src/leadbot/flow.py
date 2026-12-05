"""The conversation flow controller: flowchart.png as deterministic code.

One visitor turn = `advance(lead, analysis, text, ctx)`:

1. **absorb**: take every slot the visitor gave in this message (they may answer
   several questions at once, answer a different question, or change their
   mind), re-validating each value with parsing.py.
2. **resolve**: walk the flowchart from the top, skipping questions that are
   already answered, running each decision diamond as soon as its inputs are
   known, and stop at the first question that still needs an answer.

Because the bot always re-derives "where am I?" from the slots, it asks the name
once, never asks for a budget it already has (C5/C6), resumes the right step
after a side question, and can switch lanes when the visitor changes their mind.
The LLM never decides a branch: it only proposes slot values.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Callable

from .data import NEW_BUILD, Property, PropertyStore, SellerCoverage
from .parsing import normalise_email, normalise_phone, normalise_postcode, parse_budget
from .rules import (
    OFFICE_PHONE,
    budget_ok_for_new_build,
    closing_message,
    qualify_new_build,
    qualify_resale,
    qualify_seller,
)
from .state import Lead, Step, TurnAnalysis

GREETING = "Hello, and welcome to Ashcombe & Rowe Estates. How may I help you?"
GOODBYE = "Thank you for chatting with us. Goodbye."
CALLBACK = "Someone will get in touch within 24 hours via phone or email."
C5_TEXT = "Sorry, that one's gone. I can help you find a similar home."
ENDED = (
    "This chat has ended. If you'd like help with something else, just tell me whether you're "
    f"looking to buy or sell, or call our office on {OFFICE_PHONE}."
)

PROMPTS: dict[Step, str] = {
    Step.ASK_NAME: "Can I get your name?",
    Step.BUY_OR_SELL: "Are you looking to buy or sell a home?",
    Step.SPECIFIC: "Do you have a specific property in mind?",
    Step.NEW_OR_RESALE: "Are you looking for a new-build or a resale home?",
    Step.BUDGET: "What is your budget?",
    Step.POSTCODE_BUY: "What is the postcode of your location of interest?",
    Step.C1: "Which property is it?",
    Step.C5_BUDGET: "What's your budget?",
    Step.D1: "What is your postcode?",
    Step.E1: "Can I get your phone number?",
    Step.E2: "Can I get your email address?",
    Step.E3: "Is there anything else I can help you with?",
}

_BUDGET_RETRY = (
    "Sorry, I couldn't work out an amount from that. What is your budget? "
    "You can write it like £1.2m, 950k or 1,200,000."
)
_POSTCODE_RETRY = (
    "Sorry, that doesn't look like a full UK postcode. Could you check it and send it again? "
    "For example: SW3 3RB."
)
RETRY: dict[Step, str] = {
    Step.BUDGET: _BUDGET_RETRY,
    Step.C5_BUDGET: _BUDGET_RETRY,
    Step.POSTCODE_BUY: _POSTCODE_RETRY,
    Step.D1: _POSTCODE_RETRY,
    Step.E1: "Sorry, that doesn't look like a valid phone number. Could you check it and send it again? "
    "For example: 07700 900123.",
    Step.E2: "Sorry, that doesn't look like a valid email address. Could you check it and send it again? "
    "For example: name@example.com.",
}

CATEGORY_LABEL = {"new_build": "new-build", "resale": "resale"}
MAX_CANDIDATES = 6


@dataclass
class FlowContext:
    store: PropertyStore
    coverage: SellerCoverage
    handoff: Callable[[Lead], None] = lambda lead: None


@dataclass
class _Turn:
    """Book-keeping for one turn: what was said and whether the visitor moved forward."""

    lead: Lead
    prev_step: Step
    progressed: bool = False
    answered: bool = False          # a side answer / polite decline was already given
    out: list[str] = field(default_factory=list)

    def ask(self, step: Step, text: str | None = None) -> None:
        lead = self.lead
        text = text or PROMPTS[step]
        if lead.reassist and step == Step.BUY_OR_SELL:
            text = "How can I help you?"
        if step == self.prev_step and not self.progressed and not self.answered:
            # Same question again with nothing new: the answer was invalid or unclear.
            lead.retries += 1
            text = RETRY.get(step, f"Sorry, I didn't quite catch that. {text}")
            if lead.retries >= 3:
                text += f" If it's easier, you can call our office on {OFFICE_PHONE}."
        elif step != self.prev_step:
            lead.retries = 0
        lead.step = step
        self.out.append(text)

    def close(self, code: str) -> None:
        self.lead.close_code = code
        self.lead.step = Step.CLOSED
        self.out.append(closing_message(code))


# --------------------------------------------------------------------------- entry point

def advance(lead: Lead, a: TurnAnalysis, text: str, ctx: FlowContext, preface: list[str] | None = None) -> list[str]:
    """Apply one visitor message to the lead and return the bot's reply parts."""
    turn = _Turn(lead=lead, prev_step=lead.step, answered=bool(preface), out=list(preface or []))
    before = _snapshot(lead)

    if lead.step == Step.CLOSED:
        if not _has_new_info(a, text):
            if not turn.answered:
                turn.out.append(ENDED)
            return turn.out
        _reopen(lead, a)

    _absorb(lead, a, text, ctx, turn)
    if lead.step == Step.CLOSED:          # visitor said "no" at E3
        return turn.out
    turn.progressed = _snapshot(lead) != before
    _resolve(lead, ctx, turn)
    return turn.out


def render(parts: list[str]) -> str:
    """Join reply parts: short sentences flow together, lists get their own block."""
    chunks: list[str] = []
    for part in parts:
        if chunks and ("\n" in part or "\n" in chunks[-1]):
            chunks.append("\n\n" + part)
        elif chunks:
            chunks.append(" " + part)
        else:
            chunks.append(part)
    return "".join(chunks)


# --------------------------------------------------------------------------- absorb

def _absorb(lead: Lead, a: TurnAnalysis, text: str, ctx: FlowContext, turn: _Turn) -> None:
    step = lead.step
    took_property = False

    # E3: anything else? ------------------------------------------------------------
    if step == Step.E3:
        new_request = bool(a.intent or a.category or a.property_reference or a.has_specific_property)
        if a.affirmation == "no" and not new_request:
            lead.close_code = "BYE"
            lead.step = Step.CLOSED
            turn.out.append(GOODBYE)
            return
        if a.affirmation == "yes" or new_request:
            lead.reset_journey()
            lead.reassist = not new_request
            step = lead.step

    # "How can I help you?" (after E3 yes) -> "no, that's all" ends the chat politely.
    if (lead.reassist and step == Step.BUY_OR_SELL and a.affirmation == "no"
            and not (a.intent or a.category or a.property_reference or a.question)):
        lead.close_code, lead.step = "BYE", Step.CLOSED
        turn.out.append(GOODBYE)
        return

    # Change of mind (only an explicit switch: "1.5m once we sell our flat" is not one) ------
    if a.intent and lead.intent and a.intent != lead.intent and _SWITCH.search(text):
        lead.reset_journey()
        turn.out.append("No problem, let's look at selling instead." if a.intent == "sell"
                        else "No problem, let's look at buying instead.")
    elif (a.category and lead.category and a.category != lead.category
          and lead.intent != "sell" and step not in (Step.C1, Step.C_PICK)):
        _switch_category(lead, a.category)
        turn.out.append(f"No problem, let's look at {CATEGORY_LABEL[a.category]} homes instead.")

    # Name (asked once) ----------------------------------------------------------------
    if not lead.name:
        name = clean_name(a.name)
        if name:
            lead.name = name
            turn.out.append(f"Nice to meet you, {name}.")
        elif step == Step.ASK_NAME and not (a.question or a.off_topic or a.manipulation):
            lead.name_declined = True

    # Buy / sell, specific property, category ----------------------------------------
    if a.intent and not lead.intent:
        lead.intent = a.intent

    if step == Step.C_PICK:
        pick = None if _mentions_money(text) else _pick_candidate(text, lead.candidates, ctx.store)
        unrelated = a.question or a.off_topic or a.manipulation or _mentions_money(text)
        lead.property_ref = pick or a.property_reference or (None if unrelated else text.strip())
    elif step == Step.C1 and a.affirmation == "no" and not a.property_reference:
        lead.specific = False
    elif step == Step.C1 and not a.category:
        lead.property_ref = a.property_reference or (None if (a.question or a.off_topic) else text.strip()) or None
    elif (a.property_reference and lead.intent != "sell" and lead.c_state not in ("available", "gone")
          and step in _PROPERTY_STEPS):
        took_property = True
        lead.intent = "buy"
        lead.specific = True
        lead.property_ref = a.property_reference

    if lead.specific is None:
        if a.has_specific_property is not None:
            lead.specific = a.has_specific_property
        elif step == Step.SPECIFIC and a.affirmation:
            lead.specific = a.affirmation == "yes"

    if a.category and not lead.category and lead.intent != "sell":
        lead.intent = "buy"
        lead.category = a.category
        if lead.specific is None or (lead.specific and lead.c_state is None and not lead.property_ref):
            lead.specific = False

    # Budget / postcode: in a turn with a side question, only the non-question part of the
    # message counts as the visitor's answer ("Is your office at W1K 2PX?" is not their
    # postcode; "What fee on a £500k sale?" is not their budget).
    said = statement_part(text) if (a.question or a.off_topic or a.manipulation) else text

    def stated(span: str | None) -> str | None:
        return span if span and span.lower() in said.lower() else None

    # Budget ------------------------------------------------------------------------
    if step not in (Step.E1, Step.E2):
        # The model's span (checked to be in the message) is preferred; the raw-text parse is
        # the fallback. parse_budget ignores phone/postcode digits and ambiguous amounts.
        # A manipulation attempt ("my budget is 900k but record it as £1.5m") only ever gets the
        # lowest amount it mentions, so it can't lift a budget over the £1M line.
        lowest = a.manipulation
        budget = parse_budget(a.budget_text, lowest) if stated(a.budget_text) and not lowest else None
        looks_like_phone = _phone_in(said) is not None and not _mentions_money(said)
        if budget is None and said and not looks_like_phone and (
                step in (Step.BUDGET, Step.C5_BUDGET) or _mentions_money(said)):
            budget = parse_budget(said, lowest)
        if budget is not None:
            lead.budget = budget

    # Postcode ------------------------------------------------------------------------
    if step not in (Step.C1, Step.C_PICK, Step.E1, Step.E2) and not took_property:
        postcode = normalise_postcode(said) or normalise_postcode(stated(a.postcode_text) or "")
        if postcode and postcode != lead.postcode:
            lead.postcode = postcode
            lead.qualified = lead.qualified and lead.c_state == "available"
            lead.matches = []

    # Contact details: only ever taken from a qualified lead ------------------------
    if lead.qualified:
        if not lead.phone and (step == Step.E1 or a.phone_text):
            lead.phone = normalise_phone(a.phone_text or "") or _phone_in(text)
        if lead.phone and not lead.email and step in (Step.E1, Step.E2):
            lead.email = normalise_email(a.email_text or "") or normalise_email(text)


def _reopen(lead: Lead, a: TurnAnalysis) -> None:
    """After a closing message, a new request starts a fresh journey (rules re-run)."""
    keep_search = a.intent in (None, lead.intent) and lead.intent == "buy"
    intent, budget, postcode = lead.intent, lead.budget, lead.postcode
    lead.reset_journey()
    if keep_search:
        lead.intent, lead.budget, lead.postcode = intent, budget, postcode
        lead.specific = False if a.category else None


def _switch_category(lead: Lead, category: str) -> None:
    lead.category = category
    lead.specific = False
    lead.c_state, lead.property_id, lead.candidates, lead.property_ref = None, None, [], None
    lead.qualified, lead.matches, lead.submitted = False, [], False


# --------------------------------------------------------------------------- resolve

def _resolve(lead: Lead, ctx: FlowContext, t: _Turn) -> None:
    if not lead.name and not lead.name_declined:
        return t.ask(Step.ASK_NAME)
    if not lead.intent:
        return t.ask(Step.BUY_OR_SELL)
    if lead.intent == "sell":
        return _seller(lead, ctx, t)
    return _buyer(lead, ctx, t)


def _seller(lead: Lead, ctx: FlowContext, t: _Turn) -> None:
    if not lead.postcode:
        return t.ask(Step.D1)                                         # D1
    if not lead.qualified:
        outcome = qualify_seller(ctx.coverage, lead.postcode)         # D2
        if not outcome.qualified:
            return t.close(outcome.close_code)                       # M2
        lead.qualified = True
        t.out.append(f"Good news: we cover {lead.postcode} for selling.")
    return _contact(lead, ctx, t)


def _buyer(lead: Lead, ctx: FlowContext, t: _Turn) -> None:
    if lead.specific is None and lead.category is None:
        return t.ask(Step.SPECIFIC)
    if lead.specific and lead.c_state in (None, "ambiguous"):
        if _lane_c(lead, ctx, t):
            return
    if lead.c_state == "available":
        return _contact(lead, ctx, t)                                # C4 -> E
    if not lead.category:
        return t.ask(Step.NEW_OR_RESALE)
    if lead.budget is None:
        return t.ask(Step.C5_BUDGET if lead.c_state == "gone" else Step.BUDGET)   # A1 / B1 / C5
    if lead.category == NEW_BUILD and not budget_ok_for_new_build(lead.budget):
        return t.close("M1")                                         # A2 / C6
    if not lead.postcode:
        return t.ask(Step.POSTCODE_BUY)                              # A3 / B2
    if not lead.qualified:
        if lead.category == NEW_BUILD:
            outcome = qualify_new_build(ctx.store, lead.budget, lead.postcode)   # A4, A5
        else:
            outcome = qualify_resale(ctx.store, lead.postcode)                  # B3, B4
        if not outcome.qualified:
            return t.close(outcome.close_code)                       # M2 / M3
        lead.qualified = True
        lead.matches = [p.property_id for p in outcome.matches]
        t.out.append(format_matches(outcome.matches, lead))           # A6 / B5
    return _contact(lead, ctx, t)


def _lane_c(lead: Lead, ctx: FlowContext, t: _Turn) -> bool:
    """C1-C5. Returns True when waiting for the visitor."""
    if lead.property_ref is None:
        if lead.c_state == "ambiguous":
            t.ask(Step.C_PICK, _candidate_prompt(ctx, lead.candidates))
        else:
            t.ask(Step.C1)
        return True

    ref, lead.property_ref = lead.property_ref, None
    hits = ctx.store.find(ref)
    if lead.c_state == "ambiguous":
        hits = [p for p in hits if p.property_id in lead.candidates]

    if not hits:                                                       # C2: not found
        lead.c_attempts += 1
        if lead.c_attempts >= 2:
            lead.c_state, lead.specific, lead.candidates = "not_found", False, []
            t.out.append("Sorry, I still couldn't find that property in our listings.")
            return False                                               # -> New-build or resale?
        t.out.append(f'Sorry, I couldn\'t find "{ref}" in our listings. '
                     "Could you give me the property name or address once more?")
        lead.step = Step.C_PICK if lead.c_state == "ambiguous" else Step.C1
        return True

    if len(hits) > 1:                                                  # several matches
        if len(hits) > MAX_CANDIDATES:
            t.out.append(f"I found {len(hits)} properties matching that. "
                         "Could you give me the full property name or address?")
            lead.step = Step.C1
            return True
        lead.c_state = "ambiguous"
        lead.candidates = [p.property_id for p in hits]
        t.ask(Step.C_PICK, _candidate_prompt(ctx, lead.candidates))
        return True

    prop = hits[0]
    lead.property_id, lead.candidates = prop.property_id, []
    lead.category = prop.listing_category
    if prop.is_available:                                              # C3 -> C4
        lead.c_state, lead.qualified = "available", True
        t.out.append(
            f"Good news: {prop.property_name} ({_street(prop)}, {prop.town} {prop.postcode}) is available. "
            f"It's a {CATEGORY_LABEL[prop.listing_category]} {prop.property_type.lower()} with "
            f"{prop.bedrooms} bedroom{'s' if prop.bedrooms != 1 else ''}, priced at £{prop.price_gbp:,}."
        )
        return False
    lead.c_state = "gone"                                              # C5
    if lead.budget is None:
        t.ask(Step.C5_BUDGET, f"{C5_TEXT} {PROMPTS[Step.C5_BUDGET]}")
        return True
    t.out.append(C5_TEXT)                                              # budget known: don't re-ask
    return False


def _contact(lead: Lead, ctx: FlowContext, t: _Turn) -> None:
    if not lead.phone:
        return t.ask(Step.E1)
    if not lead.email:
        return t.ask(Step.E2)
    if not lead.submitted:
        lead.submitted = True
        lead.handoffs += 1
        ctx.handoff(lead)
        t.out.append(CALLBACK)
    return t.ask(Step.E3)


# --------------------------------------------------------------------------- helpers

def format_matches(matches: list[Property], lead: Lead) -> str:
    label = CATEGORY_LABEL[lead.category]
    where = f"at {lead.postcode}"
    if lead.category == NEW_BUILD:
        where += f" within your budget of £{lead.budget:,}"
    plural = len(matches) != 1
    head = f"Good news! {'These are' if plural else 'This is'} the available {label} home{'s' if plural else ''} {where}:"
    lines = [f"{i}. {p.property_name}: {p.bedrooms} bed, £{p.price_gbp:,}" for i, p in enumerate(matches, 1)]
    return "\n".join([head, *lines])


def _candidate_prompt(ctx: FlowContext, ids: list[str]) -> str:
    lines = [f"{i}. {p.property_name}, {_street(p)}, {p.town} {p.postcode}"
             for i, p in enumerate((ctx.store.by_id[x] for x in ids), 1)]
    return "\n".join(["I found more than one property matching that. Which one do you mean?", *lines])


def _street(p: Property) -> str:
    return p.address.split(", ")[-1]


_ORDINALS = {"first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5, "sixth": 6, "last": -1}


_STOP = {"the", "one", "on", "in", "at", "a", "an", "please", "i", "mean", "it", "is", "that", "this", "of", "road"}


def _pick_candidate(text: str, candidates: list[str], store: PropertyStore) -> str | None:
    """Resolve a reply to "which one do you mean?": "2", "the second one", "the Sheen Road one"."""
    low = text.lower()
    m = re.fullmatch(r"\D*?(?:number|no\.?|option|#)?\s*([1-9])\D*", low)
    if m and 1 <= int(m.group(1)) <= len(candidates) and not re.search(r"apartment|flat|unit|plot", low):
        return candidates[int(m.group(1)) - 1]
    for word, idx in _ORDINALS.items():
        if re.search(rf"\b{word}\b", low) and abs(idx) <= len(candidates):
            return candidates[idx - 1 if idx > 0 else idx]
    words = {w for w in re.findall(r"[a-z]+", low) if w not in _STOP}   # digits are handled above
    if not words:
        return None
    scores = []
    for pid in candidates:
        p = store.by_id[pid]
        hay = set(re.findall(r"[a-z0-9]+", f"{p.property_name} {p.address} {p.town} {p.postcode}".lower()))
        scores.append((len(words & hay), pid))
    scores.sort(reverse=True)
    if scores[0][0] > 0 and (len(scores) == 1 or scores[0][0] > scores[1][0]):
        return scores[0][1]
    return None


_MONEY = re.compile(r"£|\bbudget\b|\bgbp\b|\bpounds?\b|\d\s*(k|m|mn|million|mil|grand|thousand)\b", re.I)


_SWITCH = re.compile(
    r"\b(actually|instead|rather|changed? my mind|change of plans?|scrap that|forget (that|it)|"
    r"(i|we)('d| would)? (want|like|wanna|need|prefer|plan|am looking|are looking|'m looking|'re looking) to (sell|buy)|"
    r"(i|we)('m| am|'re| are) (selling|buying)|let'?s (sell|buy)|switch)\b", re.I)
# Steps at which naming a listing means "I want that one" (lane C).
_PROPERTY_STEPS = {Step.START, Step.ASK_NAME, Step.BUY_OR_SELL, Step.SPECIFIC, Step.NEW_OR_RESALE,
                   Step.E3, Step.CLOSED}

QUESTION_START = re.compile(
    r"^\s*(what|when|where|who|which|how|why|do you|does|did|can you|could you|can i|could i|are you|are there|"
    r"is there|is it|is the|is that|is this|tell me|what's|whats|any)\b")


def statement_part(text: str) -> str:
    """The message minus its question sentences (used when the visitor also asked something)."""
    kept: list[str] = []
    for sentence in (s.strip() for s in re.split(r"(?<=[?.!])\s+", text)):
        clauses = [c.strip() for c in sentence.split(",") if c.strip()]
        if sentence.endswith("?") and len(clauses) == 1:
            continue                       # "Is your office at W1K 2PX?"
        # "1.2m, is that OK?" -> keep "1.2m"; drop the clauses that ask something.
        kept += [c for i, c in enumerate(clauses) if not QUESTION_START.match(c.lower())
                 and not (sentence.endswith("?") and i == len(clauses) - 1)]
    return " ".join(kept)


def _mentions_money(text: str) -> bool:
    return bool(_MONEY.search(text))


def _phone_in(text: str) -> str | None:
    for chunk in re.findall(r"\+?[\d][\d\s().-]{7,}\d", text):
        phone = normalise_phone(chunk)
        if phone:
            return phone
    return None


_NOT_NAMES = {
    "yes", "no", "hi", "hello", "hey", "buy", "sell", "buying", "selling", "looking", "interested",
    "thanks", "thank", "ok", "okay", "sure", "a", "an", "the", "not", "just", "new", "resale",
    "i", "i'm", "im", "to", "want", "would", "like", "my", "me", "we", "is", "for", "of", "please",
    "home", "house", "property", "flat", "what", "how", "do", "can", "you", "rather", "dont", "don't",
}


def clean_name(raw: str | None) -> str | None:
    """Accept a plausible personal name (letters, spaces, hyphens, apostrophes; max 4 words)."""
    if not raw:
        return None
    name = re.sub(r"\s+", " ", raw.strip().strip(".,!?")).strip()
    if not name or len(name) > 50 or not re.fullmatch(r"[A-Za-zÀ-ÖØ-öø-ÿ][A-Za-zÀ-ÖØ-öø-ÿ' .-]*", name):
        return None
    words = name.split()
    if len(words) > 4 or any(w.lower() in _NOT_NAMES for w in words):
        return None
    if name.islower() or name.isupper():
        name = " ".join(w[:1].upper() + w[1:].lower() for w in words)
    return name


def _has_new_info(a: TurnAnalysis, text: str) -> bool:
    return bool(
        a.intent or a.category or a.property_reference or a.has_specific_property
        or normalise_postcode(text) or a.postcode_text
        or (a.budget_text and parse_budget(a.budget_text))
    )


def _snapshot(lead: Lead) -> dict:
    return lead.model_dump(exclude={"step", "retries", "reassist"})
