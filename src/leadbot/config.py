"""All configuration comes from environment variables (optionally loaded from .env)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]

DEFAULT_MODELS = {
    "openai": "gpt-4.1-mini",
    "gemini": "gemini-2.5-flash",
    "groq": "llama-3.3-70b-versatile",
    "openrouter": "meta-llama/llama-3.3-70b-instruct:free",
    "ollama": "qwen2.5:7b-instruct",
}
DEFAULT_BASE_URLS = {
    "openrouter": "https://openrouter.ai/api/v1",
    "ollama": "http://localhost:11434/v1",
}
DEFAULT_EMBEDDING_MODELS = {
    "openai": "text-embedding-3-small",
    "gemini": "models/gemini-embedding-001",
    "local": "sentence-transformers/all-MiniLM-L6-v2",
    "hashing": "hashing-v1",
}


@dataclass(frozen=True)
class Settings:
    llm_provider: str           # openai | gemini | groq | openrouter | ollama | offline
    llm_model: str
    llm_api_key: str | None
    llm_base_url: str | None
    embedding_provider: str     # openai | gemini | local | hashing
    embedding_model: str
    embedding_api_key: str | None
    llm_timeout: float
    llm_max_retries: int
    leads_file: Path

    @property
    def offline(self) -> bool:
        return self.llm_provider == "offline"


def _env(name: str) -> str | None:
    value = os.getenv(name, "").strip()
    return value or None


def load_settings() -> Settings:
    load_dotenv(ROOT / ".env")
    provider = (_env("LLM_PROVIDER") or "openai").lower()
    api_key = _env("LLM_API_KEY")
    if provider not in ("offline", "ollama") and not api_key:
        provider = "offline"     # no key: run the deterministic fallback instead of crashing

    emb_provider = (_env("EMBEDDING_PROVIDER") or "").lower()
    if not emb_provider:
        emb_provider = provider if provider in ("openai", "gemini") else "hashing"
    emb_key = _env("EMBEDDING_API_KEY") or (api_key if emb_provider == provider else None)
    if emb_provider in ("openai", "gemini") and not emb_key:
        emb_provider = "hashing"

    return Settings(
        llm_provider=provider,
        llm_model=_env("LLM_MODEL") or DEFAULT_MODELS.get(provider, ""),
        llm_api_key=api_key,
        llm_base_url=_env("LLM_BASE_URL") or DEFAULT_BASE_URLS.get(provider),
        embedding_provider=emb_provider,
        embedding_model=_env("EMBEDDING_MODEL") or DEFAULT_EMBEDDING_MODELS[emb_provider],
        embedding_api_key=emb_key,
        llm_timeout=float(_env("LLM_TIMEOUT") or 30),
        llm_max_retries=int(_env("LLM_MAX_RETRIES") or 3),
        leads_file=Path(_env("LEADS_FILE") or ROOT / "leads.jsonl"),
    )
