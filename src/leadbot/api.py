"""FastAPI back end.

    uv run uvicorn leadbot.api:app --reload        # http://localhost:8000/docs

POST /sessions                      start a conversation -> greeting
POST /sessions/{id}/messages        send a visitor message -> bot reply (+ state, trace)
GET  /sessions/{id}                 transcript and lead state
GET  /health                        liveness + which provider/model is configured
"""

from __future__ import annotations

import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from .config import load_settings
from .graph import LeadBot, build_bot
from .state import Step

_state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = load_settings()
    _state["bot"] = build_bot(settings)
    _state["mode"] = "offline" if settings.offline else f"{settings.llm_provider}/{settings.llm_model}"
    yield


app = FastAPI(title="Ashcombe & Rowe Estates lead bot", version="1.0", lifespan=lifespan)


def bot() -> LeadBot:
    return _state["bot"]


class MessageIn(BaseModel):
    text: str = Field(..., min_length=1, max_length=2000)


class Reply(BaseModel):
    session_id: str
    reply: str
    step: str
    closed: bool
    qualified: bool
    lead: dict
    trace: dict = {}


def _reply(session_id: str, text: str, trace: dict | None = None) -> Reply:
    lead = bot().lead(session_id)
    return Reply(
        session_id=session_id, reply=text, step=lead.step.value, closed=lead.step == Step.CLOSED,
        qualified=lead.qualified, lead=lead.model_dump(mode="json", exclude_defaults=True),
        trace={k: v for k, v in (trace or {}).items() if k != "analysis"},
    )


def _exists(session_id: str) -> bool:
    return bool(bot().graph.get_state(bot()._config(session_id)).values.get("messages"))


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "mode": _state.get("mode")}


@app.post("/sessions", response_model=Reply)
def start_session() -> Reply:
    session_id = str(uuid.uuid4())
    return _reply(session_id, bot().start(session_id))


@app.post("/sessions/{session_id}/messages", response_model=Reply)
async def send_message(session_id: str, body: MessageIn) -> Reply:
    if not _exists(session_id):
        raise HTTPException(404, "Unknown session. Start one with POST /sessions.")
    # The graph is synchronous (LLM SDK calls block): run it off the event loop.
    text, trace = await run_in_threadpool(bot().turn, session_id, body.text.strip())
    return _reply(session_id, text, trace)


@app.get("/sessions/{session_id}")
def get_session(session_id: str) -> dict:
    if not _exists(session_id):
        raise HTTPException(404, "Unknown session.")
    lead = bot().lead(session_id)
    return {"session_id": session_id, "transcript": bot().transcript(session_id),
            "lead": lead.model_dump(mode="json", exclude_defaults=True)}
