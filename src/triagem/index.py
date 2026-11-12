"""Índice vetorial em numpy: embeddings normalizados + busca exata por cosseno.

Com 18 chunks, a busca exata é instantânea e auditável. Os prefixos de tarefa
(`search_document: ` / `search_query: `) vêm do model card do nomic-embed-text-v1.5
(Hugging Face, nomic-ai). A página do Ollama não os menciona, então eles são uma variante
testada.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np

from triagem.kb import Chunk, KnowledgeBase
from triagem.ollama_client import CallMetrics, LLMClient

DOC_PREFIX = "search_document: "
QUERY_PREFIX = "search_query: "

EmbedContent = Literal["question", "question_answer"]


@dataclass(frozen=True)
class EmbeddingVariant:
    content: EmbedContent = "question_answer"
    use_prefix: bool = True

    @property
    def name(self) -> str:
        return f"{self.content}{'+prefixo' if self.use_prefix else ''}"

    def doc_text(self, chunk: Chunk) -> str:
        body = chunk.question if self.content == "question" else chunk.text
        return f"{DOC_PREFIX}{body}" if self.use_prefix else body

    def query_text(self, query: str) -> str:
        return f"{QUERY_PREFIX}{query}" if self.use_prefix else query


@dataclass(frozen=True)
class Hit:
    faq_id: str
    score: float
    rank: int


def _normalize(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=-1, keepdims=True)
    return matrix / np.where(norms == 0, 1.0, norms)


class VectorIndex:
    def __init__(
        self, ids: list[str], matrix: np.ndarray, variant: EmbeddingVariant, model: str
    ) -> None:
        if len(ids) != matrix.shape[0]:
            raise ValueError("ids e matriz com tamanhos diferentes")
        self.ids = ids
        self.matrix = _normalize(matrix.astype(np.float32))
        self.variant = variant
        self.model = model

    @classmethod
    def build(
        cls, client: LLMClient, model: str, kb: KnowledgeBase, variant: EmbeddingVariant
    ) -> tuple[VectorIndex, CallMetrics]:
        result = client.embed(model, [variant.doc_text(c) for c in kb.chunks])
        return cls(kb.ids, np.asarray(result.vectors, dtype=np.float32), variant, model), (
            result.metrics
        )

    def embed_query(self, client: LLMClient, query: str) -> tuple[np.ndarray, CallMetrics]:
        result = client.embed(self.model, [self.variant.query_text(query)])
        return np.asarray(result.vectors[0], dtype=np.float32), result.metrics

    def search(self, query_vec: np.ndarray, k: int) -> list[Hit]:
        q = _normalize(query_vec.astype(np.float32))
        scores = self.matrix @ q
        order = np.argsort(-scores, kind="stable")[:k]
        return [
            Hit(self.ids[i], round(float(scores[i]), 6), rank)
            for rank, i in enumerate(order, start=1)
        ]

    # Persistência -----------------------------------------------------------------------
    @staticmethod
    def cache_key(model: str, digest: str, variant: EmbeddingVariant, kb: KnowledgeBase) -> str:
        raw = f"{model}|{digest}|{variant.name}|{kb.content_hash}"
        return hashlib.sha256(raw.encode()).hexdigest()[:16]

    def save(self, directory: Path, key: str) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        np.save(directory / f"{key}.npy", self.matrix)
        meta = {
            "ids": self.ids,
            "model": self.model,
            "content": self.variant.content,
            "use_prefix": self.variant.use_prefix,
        }
        (directory / f"{key}.json").write_text(json.dumps(meta))

    @classmethod
    def load(cls, directory: Path, key: str) -> VectorIndex | None:
        npy, meta_path = directory / f"{key}.npy", directory / f"{key}.json"
        if not (npy.exists() and meta_path.exists()):
            return None
        meta = json.loads(meta_path.read_text())
        variant = EmbeddingVariant(meta["content"], meta["use_prefix"])
        return cls(meta["ids"], np.load(npy), variant, meta["model"])


def load_or_build(
    client: LLMClient,
    model: str,
    digest: str,
    kb: KnowledgeBase,
    variant: EmbeddingVariant,
    directory: Path,
) -> VectorIndex:
    key = VectorIndex.cache_key(model, digest, variant, kb)
    index = VectorIndex.load(directory, key)
    if index is None:
        index, _ = VectorIndex.build(client, model, kb, variant)
        index.save(directory, key)
    return index
