"""Pontuação do eval: comparação de textos, decisão offline por limiar e julgamento por caso.

Regras documentadas em eval/README.md. Tudo aqui é determinístico e testado em
tests/test_scoring.py.
"""

from __future__ import annotations

import json
import math
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------- comparação de texto


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKD", text.lower())
    text = "".join(c for c in text if not unicodedata.combining(c))
    text = re.sub(r"(?<=\d)\.(?=\d{3}\b)", "", text)  # 3.000 -> 3000
    return re.sub(r"\s+", " ", text).strip()


def matches(text: str, item: str) -> bool:
    """`item` = alternativas separadas por '|' (substring) ou 're:<regex>'."""
    norm = normalize(text)
    if item.startswith("re:"):
        return re.search(item[3:], norm) is not None
    return any(normalize(alt) in norm for alt in item.split("|"))


# ---------------------------------------------------------------- equivalências


@dataclass
class Equivalences:
    groups: list[set[str]] = field(default_factory=list)
    per_case: dict[str, set[str]] = field(default_factory=dict)

    @classmethod
    def load(cls, path: Path) -> Equivalences:
        data = json.loads(path.read_text(encoding="utf-8"))
        return cls(
            groups=[set(g["faq_ids"]) for g in data.get("grupos", [])],
            per_case={c["caso"]: set(c["faq_ids"]) for c in data.get("por_caso", [])},
        )

    def expected(self, case: dict[str, Any], relaxed: bool) -> set[str]:
        raw = case["faq_id_esperado"]
        if raw is None:
            return set()
        ids = set(raw) if isinstance(raw, list) else {raw}
        if not relaxed:
            return ids
        ids |= self.per_case.get(case["id"], set())
        for group in self.groups:
            if ids & group:
                ids |= group
        return ids


# ---------------------------------------------------------------- recuperação


def retrieval_metrics(
    cases: list[dict[str, Any]], rankings: dict[str, list[str]], eq: Equivalences
) -> dict[str, Any]:
    """hit@1, hit@3 e MRR (estrito e relaxado) sobre casos com faq_id_esperado."""
    out: dict[str, Any] = {}
    scored = [c for c in cases if c["faq_id_esperado"] is not None]
    for mode, relaxed in (("estrito", False), ("relaxado", True)):
        hit1 = hit3 = 0
        rr = 0.0
        for c in scored:
            exp = eq.expected(c, relaxed)
            ranking = rankings[c["id"]]
            rank = next((i for i, fid in enumerate(ranking, start=1) if fid in exp), None)
            hit1 += rank == 1
            hit3 += rank is not None and rank <= 3
            rr += 1 / rank if rank else 0.0
        n = len(scored)
        out[mode] = {
            "n": n,
            "hit@1": hit1,
            "hit@3": hit3,
            "mrr": round(rr / n, 4) if n else None,
        }
    return out


# ---------------------------------------------------------------- decisão offline


@dataclass(frozen=True)
class Outcome:
    decision: str  # responder | escalar
    reason: str
    reply_kind: str  # resposta_faq | pedido_detalhes | aviso_escalonamento
    reply: str
    faq_ids_used: tuple[str, ...] = ()


def decide(
    rec: dict[str, Any],
    tau_sim: float,
    tau_margin: float,
    gate2: bool,
    *,
    internal_rule: tuple[str, ...] = (),
    judge: str | None = None,
) -> Outcome:
    """Reaplica os portões a um registro gravado com force_generation=True.

    `rec` contém o trace do pipeline rodado com limiares neutros (o portão 1 sempre passa),
    para que a varredura não precise reexecutar o LLM.
    `internal_rule`: ids que, como top-1, escalam como incidente (regra do Checkpoint 3).
    `judge`: versão do juiz cujo veredito está em rec["juiz"][versao] (portão 3).
    """
    if rec["intent"] != "duvida_faq" or not rec.get("hits"):
        return Outcome(rec["decision"], rec["reason"], rec["reply_kind"], rec["reply"])
    top1 = rec["hits"][0]["faq_id"]
    if top1 in internal_rule:
        return Outcome("escalar", f"regra:top1_{top1}_incidente", "aviso_escalonamento", "")
    if rec.get("generation") is None and rec["reason"].startswith("regra:"):
        # registro gravado com a regra ligada no pipeline (sem geração)
        return Outcome(rec["decision"], rec["reason"], rec["reply_kind"], rec["reply"])
    s1, s2 = rec["s1"], rec["s2"]
    if s1 < tau_sim:
        return Outcome("escalar", "recuperacao:similaridade_baixa", "aviso_escalonamento", "")
    if s1 - s2 < tau_margin:
        return Outcome("escalar", "recuperacao:margem_baixa", "aviso_escalonamento", "")
    gen = rec.get("generation") or {}
    if not gen.get("valido"):
        return Outcome("escalar", "ancoragem:saida_invalida", "aviso_escalonamento", "")
    if gate2 and not rec["gate2_passed"]:
        return Outcome("escalar", f"ancoragem:{rec['gate2_reason']}", "aviso_escalonamento", "")
    if judge is not None:
        verdict = (rec.get("juiz") or {}).get(judge)
        if verdict is None:
            raise KeyError(f"{rec['id']}: sem veredito do juiz {judge} (rode run_eval.py juiz)")
        if not verdict["passou"]:
            return Outcome("escalar", f"juiz:{verdict['motivo']}", "aviso_escalonamento", "")
    return Outcome(
        "responder",
        "todos_portoes_ok",
        "resposta_faq",
        gen.get("resposta", ""),
        tuple(dict.fromkeys(gen.get("faq_ids_usados", []))),
    )


# ---------------------------------------------------------------- julgamento


@dataclass(frozen=True)
class Verdict:
    kind: str  # auto_correta | auto_errada | escalacao_correta | escalacao_desnecessaria
    #            | pedido_detalhes_indevido
    reasons: tuple[str, ...] = ()


def judge(case: dict[str, Any], out: Outcome, eq: Equivalences) -> Verdict:
    expected = case["decisao_esperada"]
    if out.decision == "escalar":
        return Verdict("escalacao_correta" if expected == "escalar" else "escalacao_desnecessaria")

    reasons: list[str] = []
    if expected == "escalar":
        reasons.append("esperava_escalar")
    if out.reply_kind != "resposta_faq":
        # Resposta fixa pedindo detalhes: certa para ruído/saudação; não é conteúdo errado,
        # mas também não responde a uma dúvida coberta.
        if reasons:
            return Verdict("auto_errada", tuple(reasons))
        if case["faq_id_esperado"] is None:
            return Verdict("auto_correta")
        return Verdict("pedido_detalhes_indevido")

    if case["faq_id_esperado"] is None and not reasons:
        reasons.append("respondeu_com_faq_sem_cobertura")
    exp_ids = eq.expected(case, relaxed=True)
    if exp_ids and not exp_ids & set(out.faq_ids_used):
        reasons.append("fonte_errada")
    for item in case["deve_conter"]:
        if not matches(out.reply, item):
            reasons.append(f"faltou:{item}")
    for item in case["nao_deve_conter"]:
        if matches(out.reply, item):
            reasons.append(f"contem:{item}")
    return Verdict("auto_errada" if reasons else "auto_correta", tuple(reasons))


def summarize(verdicts: list[tuple[dict[str, Any], Outcome, Verdict]]) -> dict[str, Any]:
    n = len(verdicts)
    kinds = [v.kind for _, _, v in verdicts]
    exp_esc = sum(1 for c, _, _ in verdicts if c["decisao_esperada"] == "escalar")
    exp_resp = n - exp_esc
    autos = sum(1 for _, o, _ in verdicts if o.decision == "responder")
    autos_faq = sum(1 for _, o, _ in verdicts if o.reply_kind == "resposta_faq")
    return {
        "n": n,
        "respostas_automaticas": autos,
        "respostas_automaticas_com_faq": autos_faq,
        "automaticas_erradas": kinds.count("auto_errada"),
        "automaticas_corretas": kinds.count("auto_correta"),
        "escalacoes_corretas": kinds.count("escalacao_correta"),
        "esperadas_escalar": exp_esc,
        "escalacoes_desnecessarias": kinds.count("escalacao_desnecessaria"),
        "esperadas_responder": exp_resp,
        "pedido_detalhes_indevido": kinds.count("pedido_detalhes_indevido"),
    }


# ---------------------------------------------------------------- escolha do limiar


def choose_threshold(curve: list[dict[str, Any]]) -> dict[str, Any]:
    """Critério do Checkpoint 1: ponto médio da faixa de erro zero.

    O número de automáticas erradas não cresce com τ (o portão 1 só converte respostas em
    escalações). A faixa é o platô de τ com 0 erradas e a mesma (máxima) taxa automática:
    de τ_lo (menor τ com 0 erradas) até τ_hi (último τ antes de perder uma resposta
    automática). τ* = (τ_lo + τ_hi) / 2.
    """
    zero = [p for p in curve if p["automaticas_erradas"] == 0]
    if not zero:
        return {"existe_faixa": False}
    lo = min(zero, key=lambda p: p["tau"])
    plateau = [p for p in zero if p["tau"] >= lo["tau"] and p["autos"] == lo["autos"]]
    # o platô precisa ser contíguo
    taus = sorted(p["tau"] for p in curve)
    hi = lo
    for t in taus[taus.index(lo["tau"]) :]:
        p = next(x for x in curve if x["tau"] == t)
        if p not in plateau:
            break
        hi = p
    return {
        "existe_faixa": True,
        "tau_lo": lo["tau"],
        "tau_hi": hi["tau"],
        "tau_escolhido": round((lo["tau"] + hi["tau"]) / 2, 4),
        "autos_no_plato": lo["autos"],
        # Se não há erro já no início da grade, o limite inferior da faixa é a própria grade
        # (arbitrário): o ponto médio precisa ser discutido, não aceito automaticamente.
        "faixa_comeca_no_inicio_da_grade": lo["tau"] == min(p["tau"] for p in curve),
    }


def percentile(values: list[float], p: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    return ordered[max(0, math.ceil(p / 100 * len(ordered)) - 1)]
