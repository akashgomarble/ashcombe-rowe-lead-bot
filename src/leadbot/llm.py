"""Provider abstraction: build the chat model and the embedding model from Settings.

Retries with exponential backoff (rate limits, 5xx, timeouts) are delegated to
the provider SDKs via `max_retries`; anything that still fails is caught by the
graph, which falls back to the offline NLU so the visitor always gets a reply.
"""

from __future__ import annotations

import hashlib
import math
import re

from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel

from .config import Settings


def build_chat_model(s: Settings) -> BaseChatModel | None:
    if s.offline:
        return None
    common = {"temperature": 0, "max_retries": s.llm_max_retries, "timeout": s.llm_timeout}
    if s.llm_provider in ("openai", "openrouter", "ollama"):
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(model=s.llm_model, api_key=s.llm_api_key or "ollama", base_url=s.llm_base_url, **common)
    if s.llm_provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(model=s.llm_model, google_api_key=s.llm_api_key, **common)
    if s.llm_provider == "groq":
        from langchain_groq import ChatGroq

        return ChatGroq(model=s.llm_model, api_key=s.llm_api_key, **common)
    raise ValueError(f"Unsupported LLM_PROVIDER: {s.llm_provider}")


def build_embeddings(s: Settings) -> Embeddings:
    if s.embedding_provider == "openai":
        from langchain_openai import OpenAIEmbeddings

        return OpenAIEmbeddings(model=s.embedding_model, api_key=s.embedding_api_key, max_retries=s.llm_max_retries)
    if s.embedding_provider == "gemini":
        from langchain_google_genai import GoogleGenerativeAIEmbeddings

        return GoogleGenerativeAIEmbeddings(model=s.embedding_model, google_api_key=s.embedding_api_key)
    if s.embedding_provider == "local":
        return SentenceTransformerEmbeddings(s.embedding_model)
    return HashingEmbeddings()


class SentenceTransformerEmbeddings(Embeddings):
    """Local embeddings (pip install '.[local-embeddings]'); no API key needed."""

    def __init__(self, model: str) -> None:
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self.model.encode(texts, normalize_embeddings=True).tolist()

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]


class HashingEmbeddings(Embeddings):
    """Dependency-free lexical embeddings (hashed word, bigram and char-4gram features).

    Used for offline runs and the test suite so they need no network or API key.
    Semantic quality is below a real embedding model; production uses OpenAI/Gemini.
    """

    dim = 2048
    _stop = {"the", "a", "an", "is", "are", "do", "does", "you", "your", "i", "can", "what", "of", "to",
             "and", "in", "on", "for", "my", "me", "any", "how", "it", "be", "with", "at", "there", "have"}

    def _tokens(self, text: str) -> list[str]:
        words = [re.sub(r"(ies|s)$", "", w) if len(w) > 3 else w for w in re.findall(r"[a-z0-9£]+", text.lower())]
        return [w for w in words if w not in self._stop]

    def _vector(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        words = self._tokens(text)
        feats = [(w, 1.0) for w in words]
        feats += [(f"{a}_{b}", 0.7) for a, b in zip(words, words[1:])]
        for w in words:
            padded = f"#{w}#"
            feats += [(padded[i:i + 4], 0.25) for i in range(max(1, len(padded) - 3))]
        for feat, weight in feats:
            h = int(hashlib.md5(feat.encode()).hexdigest(), 16)
            vec[h % self.dim] += weight if (h >> 64) & 1 else -weight
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vector(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vector(text)
