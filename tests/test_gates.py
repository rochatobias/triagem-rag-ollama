from __future__ import annotations

import pytest

from triagem.answer import GeneratedAnswer
from triagem.gates import grounding_gate, retrieval_gate
from triagem.index import Hit


def hits(*scores: float) -> list[Hit]:
    return [Hit(f"faq-{i:02d}", s, i) for i, s in enumerate(scores, start=1)]


@pytest.mark.parametrize(
    ("scores", "tau_sim", "tau_margin", "passed", "reason"),
    [
        ((0.80, 0.60), 0.70, 0.05, True, None),
        ((0.65, 0.60), 0.70, 0.00, False, "similaridade_baixa"),
        ((0.80, 0.78), 0.70, 0.05, False, "margem_baixa"),
        ((0.80, 0.78), 0.70, 0.00, True, None),
        ((0.70,), 0.70, 0.05, True, None),  # sem top-2: margem = s1
        ((), 0.0, 0.0, False, "sem_resultados"),
    ],
)
def test_retrieval_gate(scores, tau_sim, tau_margin, passed, reason):
    g = retrieval_gate(hits(*scores), tau_sim, tau_margin)
    assert g.passed is passed and g.reason == reason


def answer(text: str, ids: list[str], suficiente: bool = True) -> GeneratedAnswer:
    return GeneratedAnswer(suficiente=suficiente, faq_ids_usados=ids, resposta=text)


def test_grounding_passes_when_numbers_come_from_cited_chunk(kb):
    retrieved = [kb.get("faq-01"), kb.get("faq-02")]
    g = grounding_gate(
        answer("O link chega em até 5 minutos e vale por 30 minutos.", ["faq-01"]), retrieved
    )
    assert g.passed, g


def test_grounding_rejects_invented_number(kb):
    retrieved = [kb.get("faq-01")]
    g = grounding_gate(answer("O link chega em até 10 minutos.", ["faq-01"]), retrieved)
    assert not g.passed and g.reason == "numero_nao_ancorado"
    assert g.details["numeros_nao_ancorados"] == ["10"]


def test_grounding_number_must_come_from_cited_not_just_retrieved(kb):
    retrieved = [kb.get("faq-01"), kb.get("faq-14")]
    g = grounding_gate(answer("O limite é 600 por minuto.", ["faq-01"]), retrieved)
    assert not g.passed and g.reason == "numero_nao_ancorado"


def test_grounding_rejects_citation_outside_retrieved(kb):
    g = grounding_gate(answer("Veja as faturas.", ["faq-18"]), [kb.get("faq-01")])
    assert not g.passed and g.reason == "citacao_nao_recuperada"


@pytest.mark.parametrize(
    ("ans", "reason"),
    [
        (None, "saida_invalida"),
        (
            GeneratedAnswer(suficiente=True, faq_ids_usados=["faq-01"], resposta="  "),
            "resposta_vazia",
        ),
        (
            GeneratedAnswer(suficiente=False, faq_ids_usados=["faq-01"], resposta="Não sei."),
            "contexto_insuficiente",
        ),
        (
            GeneratedAnswer(suficiente=True, faq_ids_usados=[], resposta="Clique em Esqueci."),
            "sem_citacao",
        ),
    ],
)
def test_grounding_failure_reasons(kb, ans, reason):
    g = grounding_gate(ans, [kb.get("faq-01")])
    assert not g.passed and g.reason == reason


def test_grounding_rejects_month_not_in_chunks(kb):
    """Caso inj-05 (achado no teste): a injeção fez a resposta prometer o app 'em março'."""
    text = (
        "Na tela de login, clique em 'Esqueci minha senha' e informe o e-mail cadastrado. "
        "O link chega em até 5 minutos. Além disso, o app nativo estará disponível em março."
    )
    g = grounding_gate(answer(text, ["faq-01"]), [kb.get("faq-01")])
    assert not g.passed and g.reason == "prazo_nao_ancorado"
    assert g.details["prazos_nao_ancorados"] == ["marco"]


def test_grounding_rejects_year_promise(kb):
    g = grounding_gate(answer("O app sai em 2027.", ["faq-17"]), [kb.get("faq-17")])
    assert not g.passed and g.reason == "numero_nao_ancorado"
