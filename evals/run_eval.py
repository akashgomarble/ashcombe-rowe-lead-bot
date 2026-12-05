"""Run every scripted conversation and report a pass rate.

    uv run python evals/run_eval.py            # with the LLM from .env
    uv run python evals/run_eval.py --offline  # rule-based fallback only
    uv run python evals/run_eval.py -k "lane C" -v
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from leadbot.graph import build_bot  # noqa: E402
from scenarios import SCENARIOS  # noqa: E402


def run(scenario: dict, offline: bool) -> dict:
    handed_off = []
    bot = build_bot(offline=offline, handoff=lambda lead: handed_off.append(lead.model_copy()))
    thread = scenario["name"]
    bot.start(thread)
    replies, degraded, t0 = [], False, time.perf_counter()
    for turn in scenario["turns"]:
        replies.append(bot.reply(thread, turn))
        degraded = degraded or bot.last_trace.get("degraded", False)
    lead = bot.lead(thread).model_dump(mode="json")

    failures = []
    for field, want in scenario.get("expect", {}).items():
        if lead.get(field) != want:
            failures.append(f"{field}: expected {want!r}, got {lead.get(field)!r}")
    for idx, needles in scenario.get("contains", {}).items():
        for needle in needles:
            if needle.lower() not in replies[idx].lower():
                failures.append(f"reply {idx} missing {needle!r}")
    for idx, needles in scenario.get("absent", {}).items():
        for needle in needles:
            if needle.lower() in replies[idx].lower():
                failures.append(f"reply {idx} should not contain {needle!r}")
    if len(handed_off) != scenario.get("handoffs", len(handed_off)):
        failures.append(f"handoffs: expected {scenario['handoffs']}, got {len(handed_off)}")
    if not lead.get("qualified") and (lead.get("phone") or lead.get("email")):
        failures.append("contact details captured from an unqualified visitor")
    if degraded and not offline:
        # A live run that silently fell back to the rule-based reader is not a live pass.
        failures.append("LLM call failed and the turn fell back (check the API key / provider)")

    return {"name": scenario["name"], "passed": not failures, "failures": failures, "degraded": degraded,
            "seconds": round(time.perf_counter() - t0, 1),
            "transcript": [x for pair in zip(scenario["turns"], replies) for x in pair]}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("-k", default="", help="only scenarios whose name contains this")
    parser.add_argument("-v", action="store_true", help="print transcripts of failures")
    args = parser.parse_args()

    results = [run(s, args.offline) for s in SCENARIOS if args.k.lower() in s["name"].lower()]
    for r in results:
        flag = "PASS" if r["passed"] else "FAIL"
        note = " (degraded: LLM fell back)" if r["degraded"] else ""
        print(f"[{flag}] {r['name']} ({r['seconds']}s){note}")
        for f in r["failures"]:
            print(f"        - {f}")
        if args.v and not r["passed"]:
            t = r["transcript"]
            for i in range(0, len(t), 2):
                print(f"          you: {t[i]}\n          bot: {t[i + 1]}")
    passed = sum(r["passed"] for r in results)
    print(f"\nPass rate: {passed}/{len(results)} = {100 * passed / max(len(results), 1):.0f}%")
    out = Path(__file__).with_name("results.json")
    out.write_text(json.dumps(results, indent=2))
    sys.exit(0 if passed == len(results) else 1)


if __name__ == "__main__":
    main()
