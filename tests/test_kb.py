from __future__ import annotations

import pytest

from triagem.kb import FaqFormatError, parse_faq

HEADER = "Título\nRevisão: 12/2025. Produtos vigentes: A, B e C.\n\n"


def test_real_faq_has_18_entries_in_order(kb):
    assert len(kb.chunks) == 18
    assert kb.ids[0] == "faq-01" and kb.ids[-1] == "faq-18"
    assert kb.chunks[0].question == "Como faço para redefinir minha senha?"
    assert kb.chunks[-1].question == "Onde vejo minhas faturas?"
    assert kb.chunks[0].source_line == 4 and kb.chunks[-1].source_line == 38


def test_real_faq_header_metadata(kb):
    assert kb.revision == "12/2025"
    assert len(kb.products) == 5
    assert kb.products[0] == "Plano Básico"


def test_real_faq_numeric_facts(kb):
    assert kb.get("faq-01").numbers == {"5", "30"}
    assert kb.get("faq-14").numbers == {"600", "3000", "429"}
    assert kb.get("faq-10").numbers == {"15", "500000"}
    assert "3" in kb.get("faq-03").numbers  # "Três causas"


def test_minimal_valid_file():
    kb = parse_faq(HEADER + "P1?\nR1.\nP2?\nR2.\n", expected_entries=2)
    assert [c.faq_id for c in kb.chunks] == ["faq-01", "faq-02"]
    assert kb.products == ("A", "B", "C")


@pytest.mark.parametrize(
    ("body", "match"),
    [
        ("P1?\nR1.\nP2?\n", "ímpar"),
        ("P1\nR1.\nP2?\nR2.\n", "pergunta"),
        ("P1?\nR1?\nP2?\nR2.\n", "resposta"),
    ],
)
def test_malformed_files_fail_loudly(body, match):
    with pytest.raises(FaqFormatError, match=match):
        parse_faq(HEADER + body, expected_entries=None)


def test_wrong_entry_count_fails():
    with pytest.raises(FaqFormatError, match="esperava 18"):
        parse_faq(HEADER + "P1?\nR1.\n")
