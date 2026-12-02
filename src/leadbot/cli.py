"""Command-line chat.

    uv run leadbot              # uses LLM_* settings from .env
    uv run leadbot --offline    # no API key: rule-based NLU + template answers
    uv run leadbot --debug      # also print the lead state and timings after each turn
"""

from __future__ import annotations

import argparse
import json
import logging
import uuid

from .config import load_settings
from .graph import build_bot


def main() -> None:
    parser = argparse.ArgumentParser(description="Ashcombe & Rowe Estates lead-qualification chatbot")
    parser.add_argument("--offline", action="store_true", help="run without an LLM (rule-based fallback)")
    parser.add_argument("--debug", action="store_true", help="show state, analysis and timings per turn")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO if args.debug else logging.WARNING, format="%(levelname)s %(message)s")

    settings = load_settings()
    bot = build_bot(settings, offline=args.offline)
    mode = "offline" if (args.offline or settings.offline) else f"{settings.llm_provider} / {settings.llm_model}"
    print(f"[{mode} | embeddings: {settings.embedding_provider if not args.offline else 'hashing'}]"
          "  Type 'quit' to exit.\n")

    thread = str(uuid.uuid4())
    print(f"Bot: {bot.start(thread)}\n")
    while True:
        try:
            text = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if text.lower() in {"quit", "exit"}:
            break
        if not text:
            continue
        print(f"\nBot: {bot.reply(thread, text)}\n")
        if args.debug:
            lead = bot.lead(thread).model_dump(exclude_defaults=True, mode="json")
            print(f"  [lead] {json.dumps(lead)}")
            trace = {k: v for k, v in bot.last_trace.items() if k != "analysis"}
            print(f"  [trace] {json.dumps(trace)}")
            analysis = {k: v for k, v in (bot.last_trace.get("analysis") or {}).items() if v}
            print(f"  [nlu] {json.dumps(analysis)}\n")


if __name__ == "__main__":
    main()
