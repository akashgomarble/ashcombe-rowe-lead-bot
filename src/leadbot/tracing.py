"""Per-turn observability: latency, tokens and cost, plus optional Langfuse traces.

Always on (no extra service): every turn records wall-clock latency per graph
node, input/output tokens per model (LangChain usage metadata) and an estimated
cost. The CLI shows it with --debug, the API returns it in `trace`, and
`TRACE_FILE` (optional) appends one JSON line per turn.

Optional: if LANGFUSE_PUBLIC_KEY / LANGFUSE_SECRET_KEY are set and the
`tracing` extra is installed, a Langfuse callback is attached, so every LLM call,
tool call and graph node shows up as a trace in Langfuse.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path

from langchain_core.callbacks import BaseCallbackHandler, UsageMetadataCallbackHandler

log = logging.getLogger("leadbot")

# USD per 1M tokens (input, output). Override with LLM_PRICE_INPUT / LLM_PRICE_OUTPUT.
PRICES = {
    "gpt-4.1-mini": (0.40, 1.60),
    "gpt-4.1": (2.00, 8.00),
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.00),
    "text-embedding-3-small": (0.02, 0.0),
    "gemini-2.5-flash": (0.30, 2.50),
}


def _price(model: str) -> tuple[float, float]:
    env_in, env_out = os.getenv("LLM_PRICE_INPUT"), os.getenv("LLM_PRICE_OUTPUT")
    if env_in and env_out:
        return float(env_in), float(env_out)
    for name, price in PRICES.items():          # model ids may carry a date suffix
        if model.startswith(name):
            return price
    return (0.0, 0.0)


def summarise_usage(usage: dict) -> dict:
    """{model: usage_metadata} -> tokens and estimated USD cost for the turn."""
    tokens_in = tokens_out = 0
    cost = 0.0
    for model, u in usage.items():
        i, o = u.get("input_tokens", 0), u.get("output_tokens", 0)
        tokens_in, tokens_out = tokens_in + i, tokens_out + o
        p_in, p_out = _price(model)
        cost += i / 1e6 * p_in + o / 1e6 * p_out
    return {"input_tokens": tokens_in, "output_tokens": tokens_out, "cost_usd": round(cost, 6)}


def langfuse_handler() -> BaseCallbackHandler | None:
    if not (os.getenv("LANGFUSE_PUBLIC_KEY") and os.getenv("LANGFUSE_SECRET_KEY")):
        return None
    try:
        from langfuse.langchain import CallbackHandler
    except ImportError:
        log.warning("LANGFUSE_* set but langfuse is not installed: uv sync --extra tracing")
        return None
    return CallbackHandler()


class TurnTracer:
    def __init__(self) -> None:
        self.langfuse = langfuse_handler()
        trace_file = os.getenv("TRACE_FILE")
        self.trace_file = Path(trace_file) if trace_file else None

    def callbacks(self) -> tuple[list[BaseCallbackHandler], UsageMetadataCallbackHandler]:
        usage = UsageMetadataCallbackHandler()
        return ([usage, self.langfuse] if self.langfuse else [usage]), usage

    def record(self, trace: dict) -> None:
        if self.trace_file:
            self.trace_file.parent.mkdir(parents=True, exist_ok=True)
            with open(self.trace_file, "a", encoding="utf-8") as fh:
                fh.write(json.dumps({k: v for k, v in trace.items() if k != "analysis"}) + "\n")
