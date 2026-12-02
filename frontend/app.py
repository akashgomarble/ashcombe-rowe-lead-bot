"""Streamlit chat UI for the lead bot. Talks to the FastAPI back end.

    uv run uvicorn leadbot.api:app            # terminal 1 (back end, port 8000)
    uv run streamlit run frontend/app.py      # terminal 2 (front end, port 8501)

Set LEADBOT_API_URL if the API is not on http://localhost:8000.
"""

from __future__ import annotations

import os

import httpx
import streamlit as st

API_URL = os.getenv("LEADBOT_API_URL", "http://localhost:8000").rstrip("/")

st.set_page_config(page_title="Ashcombe & Rowe Estates", page_icon="🏠", layout="wide")


def api(method: str, path: str, **kwargs) -> dict:
    try:
        r = httpx.request(method, f"{API_URL}{path}", timeout=90, **kwargs)
        r.raise_for_status()
        return r.json()
    except httpx.HTTPError as exc:
        st.error(f"Could not reach the chatbot API at {API_URL}: {exc}")
        st.stop()


def new_session() -> None:
    data = api("POST", "/sessions")
    st.session_state.session_id = data["session_id"]
    st.session_state.messages = [{"role": "assistant", "content": data["reply"]}]
    st.session_state.last = data


if "session_id" not in st.session_state:
    new_session()

# ---------------------------------------------------------------------- sidebar
with st.sidebar:
    st.subheader("Ashcombe & Rowe Estates")
    st.caption(f"Back end: {API_URL} · mode: {api('GET', '/health').get('mode')}")
    if st.button("New conversation", use_container_width=True):
        new_session()
        st.rerun()

    last = st.session_state.last
    st.markdown("**Lead state**")
    col1, col2 = st.columns(2)
    col1.metric("Step", last["step"].replace("_", " "))
    col2.metric("Qualified", "yes" if last["qualified"] else "no")
    st.json(last["lead"], expanded=False)
    if last.get("trace"):
        t = last["trace"]
        st.markdown("**Last turn**")
        st.caption(
            f"{t.get('total_ms', 0)} ms · {t.get('input_tokens', 0)} in / {t.get('output_tokens', 0)} out tokens"
            f" · ${t.get('cost_usd', 0):.5f}" + (" · ⚠️ LLM fallback used" if t.get("degraded") else "")
        )

# ------------------------------------------------------------------------- chat
st.title("🏠 Find or sell your home")
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"].replace("\n", "  \n"))

if st.session_state.last["closed"]:
    st.info("This conversation has ended. You can keep typing to start a new enquiry, or start a new conversation.")

if prompt := st.chat_input("Type your message…"):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
    with st.chat_message("assistant"):
        with st.spinner("…"):
            data = api("POST", f"/sessions/{st.session_state.session_id}/messages", json={"text": prompt})
        st.markdown(data["reply"].replace("\n", "  \n"))
    st.session_state.messages.append({"role": "assistant", "content": data["reply"]})
    st.session_state.last = data
    st.rerun()
