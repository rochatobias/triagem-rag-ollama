from __future__ import annotations

import numpy as np
from fakes import FakeClient, scripted

from triagem.index import EmbeddingVariant, VectorIndex, load_or_build


def test_search_ranks_by_cosine():
    matrix = np.array([[1.0, 0.0], [0.6, 0.8], [0.0, 1.0]])
    index = VectorIndex(["a", "b", "c"], matrix, EmbeddingVariant(), "m")
    hits = index.search(np.array([1.0, 0.1]), k=2)
    assert [h.faq_id for h in hits] == ["a", "b"]
    assert [h.rank for h in hits] == [1, 2]
    assert hits[0].score > hits[1].score
    assert abs(hits[0].score - 1 / np.sqrt(1.01)) < 1e-5


def test_k_larger_than_index():
    index = VectorIndex(["a"], np.array([[1.0, 0.0]]), EmbeddingVariant(), "m")
    assert len(index.search(np.array([1.0, 0.0]), k=3)) == 1


def test_variant_texts(kb):
    chunk = kb.chunks[0]
    v = EmbeddingVariant("question", use_prefix=True)
    assert v.doc_text(chunk) == "search_document: " + chunk.question
    assert v.query_text("oi") == "search_query: oi"
    v2 = EmbeddingVariant("question_answer", use_prefix=False)
    assert v2.doc_text(chunk) == chunk.text and v2.query_text("oi") == "oi"


def test_exact_question_retrieves_its_entry(kb):
    client = FakeClient(scripted("duvida_faq"))
    index, _ = VectorIndex.build(client, "m", kb, EmbeddingVariant("question", False))
    for chunk in kb.chunks:
        qvec, _ = index.embed_query(client, chunk.question)
        assert index.search(qvec, 1)[0].faq_id == chunk.faq_id


def test_index_persistence_roundtrip(kb, tmp_path):
    client = FakeClient(scripted("duvida_faq"))
    variant = EmbeddingVariant("question_answer", True)
    first = load_or_build(client, "m", "digest", kb, variant, tmp_path)
    assert len(client.embed_calls) == 1
    second = load_or_build(client, "m", "digest", kb, variant, tmp_path)
    assert len(client.embed_calls) == 1  # veio do disco
    assert np.allclose(first.matrix, second.matrix) and second.ids == kb.ids
    load_or_build(client, "m", "outro-digest", kb, variant, tmp_path)
    assert len(client.embed_calls) == 2  # digest diferente invalida o cache
