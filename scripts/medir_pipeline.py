"""Mede a latência do pipeline real com mensagens DISTINTAS entre si (sem cache de saída).

- Fria: descarrega os dois modelos antes de cada mensagem do bloco frio.
- Quente: as demais mensagens, em sequência, com os modelos carregados.
- Por estágio, separa leitura do prompt (tokens não cacheados) e geração.
- Mede o pior prompt possível (3 maiores trechos + mensagem no tamanho máximo) para
  justificar `num_ctx`, e o maior `eval_count` da resposta para o teto `num_predict`.

As mensagens daqui são um conjunto de BANCADA, sintético e separado de eval/dataset.jsonl.

Uso: uv run python scripts/medir_pipeline.py [--out eval/resultados/latencia_pipeline.json]
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path
from typing import Any

from triagem.answer import build_messages as answer_messages
from triagem.config import get_settings
from triagem.factory import build_pipeline, make_client
from triagem.pipeline import Trace

COLD = [
    "como mudo meu plano pro enterprise?",
    "quero falar com uma pessoa de verdade por favor",
    "a exportação dos dados vem em qual formato?",
]
WARM_FAQ = [
    "esqueci minha senha, como recupero?",
    "o convite que mandei pro meu colega venceu, quanto tempo ele dura?",
    "qual o limite de chamadas na api no plano enterprise?",
    "perdi uns eventos do webhook semana passada, consigo reenviar?",
    "meu csv deu erro de acentuação na importação, oq faço",
    "tem app pra android?",
    "onde acho as notas fiscais / faturas antigas?",
    "se eu cancelar perco meus dados na hora?",
    "qual a diferença do suporte premium pro normal?",
    "o plano básico tem acesso à api?",
    "consigo importar um arquivo de 50 MB?",
    "minha senha ta certa mas não entra de jeito nenhum",
]
WARM_ESCALATE = [
    "quanto custa o plano pro por mês?",
    "o sistema caiu pra empresa toda, ninguém consegue acessar",
    "me passa o telefone de um atendente humano",
]


def pct(values: list[float], p: float) -> float:
    """Percentil por posto mais próximo (n pequeno: reportar junto com n)."""
    ordered = sorted(values)
    return ordered[max(0, math.ceil(p / 100 * len(ordered)) - 1)]


def summarize(values: list[float]) -> dict[str, Any]:
    if not values:
        return {"n": 0}
    return {
        "n": len(values),
        "p50": round(statistics.median(values), 1),
        "p95": round(pct(values, 95), 1),
        "max": round(max(values), 1),
    }


def stage_record(trace: Trace) -> dict[str, Any]:
    rec: dict[str, Any] = {
        "intent": trace.intent,
        "decision": trace.decision.value,
        "reason": trace.reason,
        "total_ms": trace.total_ms,
        "llm_calls": trace.llm_calls,
        "stages": {},
    }
    for st in trace.stages:
        item: dict[str, Any] = {"wall_ms": st.wall_ms}
        if st.llm:
            llm = st.llm
            item.update(
                {
                    "load_ms": llm["load_ms"],
                    "prompt_eval_count": llm["prompt_eval_count"],
                    "prompt_eval_cached_count": llm["prompt_eval_cached_count"],
                    "prompt_eval_ms": llm["prompt_eval_ms"],
                    "eval_count": llm["eval_count"],
                    "eval_ms": llm["eval_ms"],
                }
            )
        rec["stages"][st.stage] = item
    if trace.generation:
        rec["done_reason"] = trace.generation.get("done_reason")
    return rec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="eval/resultados/latencia_pipeline.json")
    args = ap.parse_args()

    settings = get_settings()
    client = make_client(settings)
    pipeline = build_pipeline(settings, client)

    records: list[dict[str, Any]] = []

    def run(msg: str, phase: str) -> None:
        trace = pipeline.triage(msg)
        rec = {"phase": phase, "message": msg, **stage_record(trace)}
        records.append(rec)
        print(
            f"[{phase}] {trace.total_ms / 1000:6.1f}s  {trace.intent:<20} "
            f"{trace.decision.value:<9} {trace.reason}  | {msg[:50]}"
        )

    for msg in COLD:
        client.unload(settings.gen_model)
        client.unload(settings.embed_model, embedding=True)
        run(msg, "fria")
    for msg in WARM_FAQ + WARM_ESCALATE:
        run(msg, "quente")

    # Pior prompt de geração: 3 maiores trechos + mensagem no limite de caracteres.
    longest = sorted(pipeline.kb.chunks, key=lambda c: len(c.text), reverse=True)[:3]
    filler = ("meu problema é o seguinte e preciso de ajuda com a conta " * 60)[
        : settings.max_message_chars
    ]
    worst = client.chat(
        settings.gen_model,
        answer_messages(filler, longest),
        options={**pipeline._options(1)},
    )

    def collect(phase: str, stage: str, key: str) -> list[float]:
        return [
            r["stages"][stage][key]
            for r in records
            if r["phase"] == phase and stage in r["stages"] and r["stages"][stage].get(key)
        ]

    def uncached(phase: str, stage: str) -> list[float]:
        return [
            r["stages"][stage]["prompt_eval_count"]
            - (r["stages"][stage]["prompt_eval_cached_count"] or 0)
            for r in records
            if r["phase"] == phase and stage in r["stages"]
        ]

    summary: dict[str, Any] = {}
    for phase in ("fria", "quente"):
        summary[phase] = {
            "total_ms_responder_ou_rag": summarize(
                [r["total_ms"] for r in records if r["phase"] == phase and r["llm_calls"] == 2]
            ),
            "total_ms_uma_passada": summarize(
                [r["total_ms"] for r in records if r["phase"] == phase and r["llm_calls"] == 1]
            ),
        }
        for stage in ("intencao", "busca", "geracao"):
            summary[phase][stage] = {
                "wall_ms": summarize(collect(phase, stage, "wall_ms")),
                "load_ms": summarize(collect(phase, stage, "load_ms")),
                "prompt_eval_ms": summarize(collect(phase, stage, "prompt_eval_ms")),
                "prompt_tokens_nao_cacheados": summarize(uncached(phase, stage)),
                "eval_ms": summarize(collect(phase, stage, "eval_ms")),
                "eval_count": summarize(collect(phase, stage, "eval_count")),
            }

    gen_prompts = [
        r["stages"]["geracao"]["prompt_eval_count"] for r in records if "geracao" in r["stages"]
    ]
    gen_outputs = [
        r["stages"]["geracao"]["eval_count"] for r in records if "geracao" in r["stages"]
    ]
    result = {
        "settings": {
            "gen_model": settings.gen_model,
            "embed_model": settings.embed_model,
            "num_ctx": settings.num_ctx,
            "num_thread": settings.num_thread,
            "top_k": settings.top_k,
            "answer_num_predict": settings.answer_num_predict,
            "intent_num_predict": settings.intent_num_predict,
        },
        "summary": summary,
        "prompt_geracao_max_observado": max(gen_prompts, default=None),
        "prompt_geracao_pior_caso": {
            "prompt_eval_count": worst.metrics.prompt_eval_count,
            "descricao": "3 maiores trechos + mensagem com max_message_chars caracteres",
        },
        "saida_geracao_max_observada": max(gen_outputs, default=None),
        "respostas_cortadas_por_num_predict": sum(
            1 for r in records if r.get("done_reason") == "length"
        ),
        "records": records,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({k: result[k] for k in list(result)[1:6]}, ensure_ascii=False, indent=2))
    print(f"salvo em {out}")


if __name__ == "__main__":
    main()
