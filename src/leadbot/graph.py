"""LangGraph wiring: one graph run per visitor message.

    START -> understand -> (answer_side_question) -> advance_flow -> END

- understand            LLM (or fallback) NLU -> TurnAnalysis
- answer_side_question  only if the visitor asked something / went off topic:
                        tool-calling answerer over faq.csv (RAG) + properties
- advance_flow          deterministic flowchart controller (flow.py)

State (the `Lead` plus the transcript) is persisted per `thread_id` by the
checkpointer, which is what lets the flow resume exactly where it was after a
side question, and across process restarts if a persistent saver is used.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated, TypedDict

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

from .answers import MANIPULATION, NOT_IN_DATA, OFF_TOPIC, Answerer, FallbackAnswerer, KnowledgeTools, LLMAnswerer
from .config import Settings, load_settings
from .data import property_store, seller_coverage
from .flow import GREETING, PROMPTS, FlowContext, advance, render
from .llm import build_chat_model, build_embeddings
from .nlu import NLU, HeuristicNLU, LLMNLU
from .rag import FaqIndex
from .state import Lead, TurnAnalysis
from .tracing import TurnTracer, summarise_usage

log = logging.getLogger("leadbot")


class ChatState(TypedDict, total=False):
    messages: Annotated[list[AnyMessage], add_messages]
    lead: dict
    analysis: dict
    preface: list[str]
    degraded: bool
    timings: dict


class JsonlHandoff:
    """Hands a qualified lead to the sales team. Here: append to a JSONL file (a CRM/webhook in production)."""

    def __init__(self, path: Path) -> None:
        self.path = path

    def __call__(self, lead: Lead) -> None:
        record = {
            "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            **lead.model_dump(mode="json", include={
                "name", "intent", "category", "budget", "postcode", "property_id", "matches", "phone", "email"}),
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(record) + "\n")


class LeadBot:
    def __init__(
        self,
        nlu: NLU,
        answerer: Answerer,
        ctx: FlowContext,
        fallback_nlu: NLU | None = None,
        fallback_answerer: Answerer | None = None,
        checkpointer=None,
    ) -> None:
        self.nlu, self.answerer, self.ctx = nlu, answerer, ctx
        self.fallback_nlu = fallback_nlu or nlu
        self.fallback_answerer = fallback_answerer or answerer
        self.last_trace: dict = {}
        self.tracer = TurnTracer()
        self._locks: defaultdict[str, threading.Lock] = defaultdict(threading.Lock)  # one turn at a time per chat
        self.graph = self._build(checkpointer or InMemorySaver())

    # ------------------------------------------------------------------ graph nodes
    def _understand(self, state: ChatState) -> ChatState:
        lead = Lead.model_validate(state.get("lead") or {})
        text = state["messages"][-1].content
        last_bot = next((m.content for m in reversed(state["messages"][:-1]) if isinstance(m, AIMessage)), GREETING)
        t0 = time.perf_counter()
        try:
            analysis = self.nlu.analyse(text, lead, last_bot)
            degraded = False
        except Exception as exc:  # provider down, rate limited after retries, bad output...
            log.warning("NLU failed, using fallback: %s", exc)
            analysis, degraded = self.fallback_nlu.analyse(text, lead, last_bot), True
        timings = {"nlu_ms": round((time.perf_counter() - t0) * 1000)}
        return {"analysis": analysis.model_dump(), "degraded": degraded, "preface": [], "timings": timings}

    def _needs_answer(self, state: ChatState) -> str:
        a = state["analysis"]
        return "answer" if (a.get("question") or a.get("off_topic") or a.get("manipulation")) else "flow"

    def _answer(self, state: ChatState) -> ChatState:
        a = TurnAnalysis.model_validate(state["analysis"])
        lead = Lead.model_validate(state.get("lead") or {})
        if a.manipulation:
            return {"preface": [MANIPULATION]}
        if a.off_topic and not a.question:
            return {"preface": [OFF_TOPIC]}
        t0 = time.perf_counter()
        try:
            text = self.answerer.answer(a.question, a.question_type, lead)
        except Exception as exc:
            log.warning("Answerer failed, using fallback: %s", exc)
            try:
                text = self.fallback_answerer.answer(a.question, a.question_type, lead)
            except Exception as exc2:   # e.g. the embedding provider is down too
                log.warning("Fallback answerer failed: %s", exc2)
                text = NOT_IN_DATA
            return {"preface": [text], "degraded": True}
        timings = {**(state.get("timings") or {}), "answer_ms": round((time.perf_counter() - t0) * 1000)}
        return {"preface": [text], "timings": timings}

    def _flow(self, state: ChatState) -> ChatState:
        lead = Lead.model_validate(state.get("lead") or {})
        a = TurnAnalysis.model_validate(state["analysis"])
        text = state["messages"][-1].content
        try:
            parts = advance(lead, a, text, self.ctx, preface=state.get("preface") or [])
        except Exception:   # never 500 / crash on one odd message: keep the state, ask again
            log.exception("advance_flow failed; keeping the previous state")
            pending = Lead.model_validate(state.get("lead") or {})
            again = PROMPTS.get(pending.step)
            sorry = "Sorry, I didn't quite catch that. Could you say it another way?"
            return {"messages": [AIMessage(f"{sorry} {again}" if again else sorry)], "degraded": True}
        return {"lead": lead.model_dump(mode="json"), "messages": [AIMessage(render(parts))]}

    def _build(self, checkpointer):
        g = StateGraph(ChatState)
        g.add_node("understand", self._understand)
        g.add_node("answer_side_question", self._answer)
        g.add_node("advance_flow", self._flow)
        g.add_edge(START, "understand")
        g.add_conditional_edges("understand", self._needs_answer,
                                {"answer": "answer_side_question", "flow": "advance_flow"})
        g.add_edge("answer_side_question", "advance_flow")
        g.add_edge("advance_flow", END)
        return g.compile(checkpointer=checkpointer)

    # ------------------------------------------------------------------ public API
    def _config(self, thread_id: str) -> dict:
        return {"configurable": {"thread_id": thread_id}}

    def start(self, thread_id: str) -> str:
        self.graph.update_state(self._config(thread_id),
                                {"messages": [AIMessage(GREETING)], "lead": Lead().model_dump(mode="json")},
                                as_node="advance_flow")
        return GREETING

    def reply(self, thread_id: str, text: str) -> str:
        """Send one visitor message; returns the bot's reply (trace kept in last_trace)."""
        reply, self.last_trace = self.turn(thread_id, text)
        return reply

    def turn(self, thread_id: str, text: str) -> tuple[str, dict]:
        """Thread-safe variant for servers: returns (reply, trace). Turns of the same chat are
        serialised (a per-thread lock), so two messages sent at once can't overwrite each other."""
        with self._locks[thread_id]:
            return self._turn(thread_id, text)

    def _turn(self, thread_id: str, text: str) -> tuple[str, dict]:
        callbacks, usage = self.tracer.callbacks()
        config = {**self._config(thread_id), "callbacks": callbacks,
                  "metadata": {"langfuse_session_id": thread_id}, "run_name": "leadbot_turn"}
        t0 = time.perf_counter()
        out = self.graph.invoke({"messages": [HumanMessage(text)]}, config)
        lead = out.get("lead") or {}
        trace = {
            "thread_id": thread_id, "step": lead.get("step"),
            "total_ms": round((time.perf_counter() - t0) * 1000), **(out.get("timings") or {}),
            "degraded": out.get("degraded", False), **summarise_usage(usage.usage_metadata),
            "analysis": out.get("analysis"),
        }
        self.tracer.record(trace)
        return out["messages"][-1].content, trace

    def transcript(self, thread_id: str) -> list[dict]:
        values = self.graph.get_state(self._config(thread_id)).values
        return [{"role": "bot" if isinstance(m, AIMessage) else "visitor", "text": m.content}
                for m in values.get("messages", [])]

    def lead(self, thread_id: str) -> Lead:
        values = self.graph.get_state(self._config(thread_id)).values
        return Lead.model_validate(values.get("lead") or {})


def _faq_index(s: Settings, offline: bool) -> FaqIndex:
    """FAQ index on the configured embeddings; hashing embeddings if offline or the provider fails
    (bad/expired key, outage), so a broken embedding setup degrades retrieval instead of crashing."""
    from .llm import HashingEmbeddings
    if not offline:
        try:
            return FaqIndex(build_embeddings(s), cache_key=f"{s.embedding_provider}_{s.embedding_model}")
        except Exception as exc:
            log.warning("Embedding provider failed (%s); using offline hashing embeddings for the FAQ.", exc)
    return FaqIndex(HashingEmbeddings(), cache_key="hashing")


def build_bot(settings: Settings | None = None, offline: bool = False, handoff=None, checkpointer=None) -> LeadBot:
    """Assemble the bot from environment settings (or fully offline)."""
    s = settings or load_settings()
    store, coverage = property_store(), seller_coverage()
    tools = KnowledgeTools(store, _faq_index(s, offline))
    ctx = FlowContext(store, coverage, handoff or JsonlHandoff(s.leads_file))

    heuristic, fallback = HeuristicNLU(store), FallbackAnswerer(tools)
    llm = None if (offline or s.offline) else build_chat_model(s)
    if llm is None:
        return LeadBot(heuristic, fallback, ctx, checkpointer=checkpointer)
    return LeadBot(LLMNLU(llm, store), LLMAnswerer(llm, tools), ctx,
                   fallback_nlu=heuristic, fallback_answerer=fallback, checkpointer=checkpointer)
