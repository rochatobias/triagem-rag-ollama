"""Portões de confiança. "Confiança" = todos os portões passam (conjunção, sem pesos)."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from triagem.answer import GeneratedAnswer
from triagem.index import Hit
from triagem.kb import Chunk
from triagem.numbers import extract_months, extract_numbers


class GateResult(BaseModel):
    name: str
    passed: bool
    reason: str | None = None
    details: dict[str, Any] = Field(default_factory=dict)


def retrieval_gate(hits: list[Hit], tau_sim: float, tau_margin: float) -> GateResult:
    """Portão 1: similaridade do top-1 e margem para o top-2."""
    if not hits:
        return GateResult(name="recuperacao", passed=False, reason="sem_resultados")
    s1 = hits[0].score
    s2 = hits[1].score if len(hits) > 1 else 0.0
    margin = s1 - s2
    details = {
        "s1": round(s1, 4),
        "s2": round(s2, 4),
        "margem": round(margin, 4),
        "tau_sim": tau_sim,
        "tau_margem": tau_margin,
    }
    if s1 < tau_sim:
        return GateResult(
            name="recuperacao", passed=False, reason="similaridade_baixa", details=details
        )
    if margin < tau_margin:
        return GateResult(name="recuperacao", passed=False, reason="margem_baixa", details=details)
    return GateResult(name="recuperacao", passed=True, details=details)


def grounding_gate(answer: GeneratedAnswer | None, retrieved: list[Chunk]) -> GateResult:
    """Portão 2: verificações determinísticas de ancoragem da resposta nos trechos."""
    if answer is None:
        return GateResult(name="ancoragem", passed=False, reason="saida_invalida")

    retrieved_by_id = {c.faq_id: c for c in retrieved}
    cited = list(dict.fromkeys(answer.faq_ids_usados))
    not_retrieved = [i for i in cited if i not in retrieved_by_id]
    allowed = set().union(*(retrieved_by_id[i].numbers for i in cited if i in retrieved_by_id))
    answer_numbers = extract_numbers(answer.resposta)
    ungrounded = sorted(answer_numbers - allowed)
    cited_chunks = [retrieved_by_id[i] for i in cited if i in retrieved_by_id]
    allowed_months = set().union(*(extract_months(c.answer) for c in cited_chunks))
    ungrounded_months = sorted(extract_months(answer.resposta) - allowed_months)

    details: dict[str, Any] = {
        "ids_citados": cited,
        "ids_nao_recuperados": not_retrieved,
        "numeros_resposta": sorted(answer_numbers),
        "numeros_nao_ancorados": ungrounded,
        "prazos_nao_ancorados": ungrounded_months,
        "suficiente": answer.suficiente,
    }
    checks = [
        (bool(answer.resposta.strip()), "resposta_vazia"),
        (answer.suficiente, "contexto_insuficiente"),
        (bool(cited), "sem_citacao"),
        (not not_retrieved, "citacao_nao_recuperada"),
        (not ungrounded, "numero_nao_ancorado"),
        (not ungrounded_months, "prazo_nao_ancorado"),
    ]
    for ok, reason in checks:
        if not ok:
            return GateResult(name="ancoragem", passed=False, reason=reason, details=details)
    return GateResult(name="ancoragem", passed=True, details=details)
