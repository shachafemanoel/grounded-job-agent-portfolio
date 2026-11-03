"""Retrieve the evidence items relevant to a job, so the LLM sees a focused library.

Two embedders share one interface:
- SemanticEmbedder: a local multilingual sentence-embedding model (fastembed / ONNX),
  so Hebrew job text can match English evidence. No API key; the model downloads once.
- HashingEmbedder: hashed word and character n-grams. Dependency-free and deterministic,
  used in tests and as the lexical baseline in the retrieval eval.
"""

import hashlib
import os
import re
from typing import Protocol

import numpy as np

from .models import EvidenceItem, Job, Profile

DEFAULT_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


class Embedder(Protocol):
    name: str

    def embed(self, texts: list[str]) -> np.ndarray:
        """Return one L2-normalised row per text."""
        ...


def _normalise(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.where(norms == 0, 1, norms)


class HashingEmbedder:
    name = "hashing"

    def __init__(self, dims: int = 2048) -> None:
        self.dims = dims

    def _features(self, text: str) -> list[str]:
        words = re.findall(r"[\w+#.]+", text.lower())
        grams = [w[i : i + 3] for w in words if len(w) > 3 for i in range(len(w) - 2)]
        return [f"w:{w}" for w in words] + [f"c:{g}" for g in grams]

    def embed(self, texts: list[str]) -> np.ndarray:
        matrix = np.zeros((len(texts), self.dims), dtype=np.float32)
        for row, text in enumerate(texts):
            for feature in self._features(text):
                digest = hashlib.blake2b(feature.encode(), digest_size=8).digest()
                matrix[row, int.from_bytes(digest, "little") % self.dims] += 1.0
        return _normalise(matrix)


class SemanticEmbedder:
    def __init__(self, model: str = DEFAULT_MODEL, cache_dir: str | None = None) -> None:
        from fastembed import TextEmbedding

        self.name = model.split("/")[-1]
        self._model = TextEmbedding(model, cache_dir=cache_dir or os.environ.get("FASTEMBED_CACHE_PATH"))

    def embed(self, texts: list[str]) -> np.ndarray:
        return _normalise(np.array(list(self._model.embed(texts)), dtype=np.float32))


def get_embedder(name: str) -> Embedder:
    if name == "hashing":
        return HashingEmbedder()
    if name == "semantic":
        return SemanticEmbedder()
    raise ValueError(f"Unknown embedder {name!r}; use 'semantic' or 'hashing'.")


def _item_text(item: EvidenceItem) -> str:
    return item.claim + (" Skills: " + ", ".join(item.skills) if item.skills else "")


class EvidenceIndex:
    def __init__(self, profile: Profile, embedder: Embedder) -> None:
        self.profile = profile
        self.embedder = embedder
        self.items = list(profile.evidence)
        self.matrix = embedder.embed([_item_text(i) for i in self.items])

    def search(self, query: str, k: int = 3) -> list[tuple[EvidenceItem, float]]:
        scores = self.matrix @ self.embedder.embed([query])[0]
        top = np.argsort(-scores)[:k]
        return [(self.items[i], float(scores[i])) for i in top]

    def for_job(self, job: Job, per_requirement: int = 3, max_items: int = 12) -> list[EvidenceItem]:
        """Top items for each requirement and for the title, merged by best score."""
        queries = [job.title] + [r.text for r in job.requirements]
        scores = self.matrix @ self.embedder.embed(queries).T  # items x queries
        best: dict[int, float] = {}
        for q in range(scores.shape[1]):
            for i in np.argsort(-scores[:, q])[:per_requirement]:
                best[int(i)] = max(best.get(int(i), -1.0), float(scores[i, q]))
        ranked = sorted(best, key=lambda i: -best[i])[:max_items]
        return [self.items[i] for i in ranked]

    def focused_profile(self, job: Job, **kwargs) -> Profile:
        return self.profile.model_copy(update={"evidence": self.for_job(job, **kwargs)})
