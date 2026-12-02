"""FAQ retrieval: RAG over faq.csv with a FAISS vector index.

Each FAQ row is embedded as "question + answer" so a visitor's paraphrase can hit
either side. Vectors are cached on disk keyed by (provider, model, file hash),
so the 47 FAQs are embedded once, not on every start.
"""

from __future__ import annotations

import csv
import hashlib
from dataclasses import dataclass
from pathlib import Path

import faiss
import numpy as np
from langchain_core.embeddings import Embeddings

from .config import ROOT
from .data import DATA_DIR

CACHE_DIR = ROOT / ".faiss_cache"


@dataclass(frozen=True)
class Faq:
    faq_id: str
    category: str
    question: str
    answer: str


@dataclass(frozen=True)
class FaqHit:
    faq: Faq
    score: float   # cosine similarity


class FaqIndex:
    def __init__(self, embeddings: Embeddings, cache_key: str = "default", path: Path | None = None) -> None:
        path = path or DATA_DIR / "faq.csv"
        raw = path.read_bytes()
        with open(path, newline="", encoding="utf-8") as fh:
            self.faqs = [Faq(**row) for row in csv.DictReader(fh)]
        self.embeddings = embeddings

        digest = hashlib.sha256(raw).hexdigest()[:12]
        safe_key = "".join(c if c.isalnum() else "_" for c in cache_key)
        cache = CACHE_DIR / f"{safe_key}_{digest}_v2.npy"
        if cache.exists():
            vectors = np.load(cache)
        else:
            # Two vectors per FAQ: the question alone (matches paraphrased questions) and
            # question + answer (matches questions only the answer text covers).
            docs = [f.question for f in self.faqs] + [f"Question: {f.question}\nAnswer: {f.answer}" for f in self.faqs]
            vectors = _normalise(np.asarray(embeddings.embed_documents(docs), dtype="float32"))
            CACHE_DIR.mkdir(exist_ok=True)
            np.save(cache, vectors)

        self.index = faiss.IndexFlatIP(vectors.shape[1])   # inner product on unit vectors = cosine
        self.index.add(vectors)

    def search(self, query: str, k: int = 3) -> list[FaqHit]:
        q = _normalise(np.asarray([self.embeddings.embed_query(query)], dtype="float32"))
        scores, ids = self.index.search(q, min(2 * k, self.index.ntotal))
        best: dict[int, float] = {}
        for score, i in zip(scores[0], ids[0]):
            if i >= 0:
                faq = int(i) % len(self.faqs)          # both vectors map back to one FAQ
                best[faq] = max(best.get(faq, -1.0), float(score))
        ranked = sorted(best.items(), key=lambda kv: -kv[1])[:k]
        return [FaqHit(self.faqs[i], s) for i, s in ranked]


def _normalise(m: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(m, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return m / norms
