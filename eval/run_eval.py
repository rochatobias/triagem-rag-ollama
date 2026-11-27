"""Avaliação do pipeline: experimentos, calibração do limiar e validação no teste.

Subcomandos (rodar na ordem):
  busca      variantes de embedding (pergunta vs pergunta+resposta, com/sem prefixo)
             -> hit@1/hit@3/MRR; escolhe a variante só pelo split de calibração.
  calibrar   roda o pipeline no split de calibração para k=1,2,3 (geração forçada, saídas
             do LLM em cache em disco), varre τ offline, compara com/sem portão 2 e propõe
             a configuração (eval/resultados/config_escolhida.json).
  teste      aplica a configuração escolhida ao split de teste UMA vez (recusa repetir sem
             --forcar) e reporta sem reajuste.

Cache: data/llm_cache/ (chave = prompt + modelo + digest + opções). Rodar de novo só
reexecuta o LLM se o prompt ou o modelo mudar.

Uso: uv run python eval/run_eval.py {busca|calibrar|teste} [--forcar]
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).parent))

from scoring import (  # noqa: E402
    Equivalences,
    choose_threshold,
    decide,
    judge,
    percentile,
    retrieval_metrics,
    summarize,
)

from triagem.config import Settings, get_settings  # noqa: E402
from triagem.factory import make_client  # noqa: E402
from triagem.index import EmbeddingVariant, load_or_build  # noqa: E402
from triagem.kb import load_faq  # noqa: E402
from triagem.ollama_client import CachedClient, OllamaClient  # noqa: E402
from triagem.pipeline import Pipeline  # noqa: E402

HERE = Path(__file__).parent
OUT = HERE / "resultados"
DATASET = HERE / "dataset.jsonl"
CONFIG = OUT / "config_escolhida.json"
VARIANTS = [
    EmbeddingVariant("question", False),
    EmbeddingVariant("question", True),
    EmbeddingVariant("question_answer", False),
    EmbeddingVariant("question_answer", True),
]
K_VALUES = [1, 2, 3]
TAU_GRID = [round(0.30 + i * 0.0025, 4) for i in range(int((0.95 - 0.30) / 0.0025) + 1)]
MARGIN_GRID = [round(i * 0.005, 3) for i in range(21)]  # 0 .. 0.10


def log(msg: str) -> None:
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


LIMIT: int | None = None  # --limite N: só para teste rápido do próprio script


def load_cases(split: str | None = None) -> list[dict[str, Any]]:
    cases = [json.loads(line) for line in DATASET.read_text(encoding="utf-8").splitlines()]
    cases = [c for c in cases if split is None or c["split"] == split]
    return cases[:LIMIT] if LIMIT else cases


def write_json(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def machine_info(settings: Settings, ollama: OllamaClient) -> dict[str, Any]:
    health = ollama.health()
    return {
        "ollama": health["version"],
        "gen_model": settings.gen_model,
        "gen_digest": health["models"].get(settings.gen_model, "")[:12],
        "embed_model": settings.embed_model,
        "num_thread": settings.num_thread,
        "num_ctx": settings.num_ctx,
        "answer_num_predict": settings.answer_num_predict,
        "maquina": "ver docs/ambiente.md (Core Ultra 5 226V, 8 núcleos, 15 GiB, só CPU)",
    }


# ===================================================================== busca


def cmd_busca(settings: Settings, ollama: OllamaClient) -> None:
    kb = load_faq(settings.faq_path, settings.faq_expected_entries)
    eq = Equivalences.load(HERE / "equivalencias.json")
    cases = [c for c in load_cases() if c["mensagem"].strip()]
    digest = ollama.model_digest(settings.embed_model)
    results = []
    for variant in VARIANTS:
        index = load_or_build(ollama, settings.embed_model, digest, kb, variant, settings.index_dir)
        rankings: dict[str, list[str]] = {}
        scores: dict[str, list[float]] = {}
        t0 = time.perf_counter()
        for c in cases:
            qvec, _ = index.embed_query(ollama, c["mensagem"])
            hits = index.search(qvec, len(kb.chunks))
            rankings[c["id"]] = [h.faq_id for h in hits]
            scores[c["id"]] = [h.score for h in hits[:2]]
        elapsed = time.perf_counter() - t0
        row = {
            "variante": variant.name,
            "content": variant.content,
            "use_prefix": variant.use_prefix,
            "ms_por_consulta": round(elapsed * 1000 / len(cases), 1),
        }
        for split in ("calibracao", "teste"):
            subset = [c for c in cases if c["split"] == split]
            row[split] = retrieval_metrics(subset, rankings, eq)
        results.append(row)
        cal = row["calibracao"]["relaxado"]
        log(
            f"{variant.name:<28} calib relaxado hit@1 {cal['hit@1']}/{cal['n']} "
            f"hit@3 {cal['hit@3']}/{cal['n']} MRR {cal['mrr']}"
        )

    def key(r: dict[str, Any]) -> tuple[float, ...]:
        cal = r["calibracao"]["relaxado"]
        return (cal["hit@1"], cal["mrr"], cal["hit@3"])

    best = max(results, key=key)
    write_json(
        OUT / "exp_embeddings.json",
        {
            "criterio": "maior hit@1 relaxado na calibração; desempate MRR, depois hit@3",
            "escolhida": best["variante"],
            "info": machine_info(settings, ollama),
            "resultados": results,
        },
    )
    config = json.loads(CONFIG.read_text()) if CONFIG.exists() else {}
    config.update({"embed_content": best["content"], "embed_use_prefix": best["use_prefix"]})
    write_json(CONFIG, config)
    log(f"variante escolhida (calibração): {best['variante']} -> {CONFIG}")


# ===================================================================== execução do pipeline


def run_split(
    settings: Settings,
    ollama: OllamaClient,
    split: str,
    k: int,
    variant: EmbeddingVariant,
    judge_version: str | None = None,
) -> list[dict[str, Any]]:
    """Roda o pipeline com portões neutros e geração forçada, gravando o necessário.

    A regra de roteamento (escalate_if_top1) fica desligada aqui para que a geração exista em
    todos os casos; ela é reaplicada offline em `decide(..., internal_rule=...)`. O juiz, se
    pedido, roda quando a resposta ainda poderia ser enviada e o veredito vai para rec["juiz"].
    """
    kb = load_faq(settings.faq_path, settings.faq_expected_entries)
    digests = ollama.health()["models"]
    cached = CachedClient(ollama, settings.data_dir / "llm_cache", digests)
    index = load_or_build(
        ollama, settings.embed_model, digests[settings.embed_model], kb, variant, settings.index_dir
    )
    run_settings = settings.model_copy(
        update={
            "top_k": k,
            "tau_sim": -1.0,
            "tau_margin": -1.0,
            "grounding_gate_enabled": True,
            "escalate_if_top1": [],
            "judge_enabled": judge_version is not None,
            "judge_version": judge_version or settings.judge_version,
        }
    )
    pipeline = Pipeline(run_settings, cached, kb, index)
    cases = load_cases(split)
    records = []
    for i, c in enumerate(cases, start=1):
        trace = pipeline.triage(c["mensagem"], force_generation=True)
        gate2 = trace.gate("ancoragem")
        rec = {
            "id": c["id"],
            "k": k,
            "intent": trace.intent,
            "decision": trace.decision.value,
            "reason": trace.reason,
            "reply_kind": trace.reply_kind.value,
            "reply": trace.reply,
            "hits": [h.model_dump() for h in trace.hits],
            "s1": trace.hits[0].score if trace.hits else None,
            "s2": trace.hits[1].score if len(trace.hits) > 1 else 0.0,
            "generation": trace.generation,
            "gate2_passed": gate2.passed if gate2 else None,
            "gate2_reason": gate2.reason if gate2 else None,
            "gate2_details": gate2.details if gate2 else None,
            "message_masked": trace.message_masked,
            "llm_calls": trace.llm_calls,
            "total_ms": trace.total_ms,
            "stages": [s.model_dump() for s in trace.stages],
        }
        gate3 = trace.gate("juiz")
        if judge_version is not None and gate3 is not None:
            rec["juiz"] = {
                judge_version: {
                    "passou": gate3.passed,
                    "motivo": gate3.reason,
                    **gate3.details,
                }
            }
        elif judge_version is not None and gate2 is not None and gate2.passed:
            raise RuntimeError(f"{c['id']}: juiz pedido mas não executado")
        records.append(rec)
        src = (
            "cache"
            if any(s.llm and s.llm.get("from_cache") for s in trace.stages if s.stage != "busca")
            else "LLM"
        )
        log(
            f"k={k} {split} {i}/{len(cases)} {c['id']:<9} {trace.intent or '-':<20} "
            f"{trace.total_ms / 1000:5.1f}s ({src})"
        )
    log(f"cache: {cached.hits} acertos, {cached.misses} chamadas novas")
    return records


def latency_summary(records: list[dict[str, Any]]) -> dict[str, Any]:
    """p50/p95 por estágio, a partir das métricas do Ollama gravadas (mesmo se vindas do cache,
    elas são da execução original). Leitura do prompt e geração separadas."""
    out: dict[str, Any] = {}
    for stage in ("intencao", "busca", "geracao"):
        rows = [s for r in records for s in r["stages"] if s["stage"] == stage and s.get("llm")]
        llm = [s["llm"] for s in rows]
        fields = {
            "wall_ms": [x["wall_ms"] for x in llm],
            "prompt_eval_ms": [x["prompt_eval_ms"] for x in llm if x.get("prompt_eval_ms")],
            "eval_ms": [x["eval_ms"] for x in llm if x.get("eval_ms")],
            "prompt_tokens": [x["prompt_eval_count"] for x in llm if x.get("prompt_eval_count")],
            "prompt_tokens_nao_cacheados": [
                x["prompt_eval_count"] - (x.get("prompt_eval_cached_count") or 0)
                for x in llm
                if x.get("prompt_eval_count")
            ],
            "eval_tokens": [x["eval_count"] for x in llm if x.get("eval_count")],
            "load_ms": [x["load_ms"] for x in llm if x.get("load_ms") is not None],
        }
        out[stage] = {
            k: {
                "n": len(v),
                "p50": round(statistics.median(v), 1) if v else None,
                "p95": round(percentile(v, 95), 1) if v else None,
                "max": round(max(v), 1) if v else None,
            }
            for k, v in fields.items()
        }
    return out


def evaluate(
    cases: list[dict[str, Any]],
    records: list[dict[str, Any]],
    tau_sim: float,
    tau_margin: float,
    gate2: bool,
    eq: Equivalences,
    *,
    internal_rule: tuple[str, ...] = (),
    judge_version: str | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    by_id = {r["id"]: r for r in records}
    triples = []
    detail = []
    for c in cases:
        out = decide(
            by_id[c["id"]],
            tau_sim,
            tau_margin,
            gate2,
            internal_rule=internal_rule,
            judge=judge_version if gate2 else None,
        )
        v = judge(c, out, eq)
        triples.append((c, out, v))
        detail.append(
            {
                "id": c["id"],
                "categoria": c["categoria"],
                "esperado": c["decisao_esperada"],
                "decisao": out.decision,
                "motivo": out.reason,
                "veredito": v.kind,
                "problemas": list(v.reasons),
                "resposta": out.reply if out.reply_kind == "resposta_faq" else None,
                "faq_ids_usados": list(out.faq_ids_used),
            }
        )
    return summarize(triples), detail


def sweep(
    cases: list[dict[str, Any]],
    records: list[dict[str, Any]],
    gate2: bool,
    eq: Equivalences,
    tau_margin: float = 0.0,
) -> list[dict[str, Any]]:
    curve = []
    for tau in TAU_GRID:
        s, _ = evaluate(cases, records, tau, tau_margin, gate2, eq)
        curve.append(
            {
                "tau": tau,
                "autos": s["respostas_automaticas"],
                "automaticas_erradas": s["automaticas_erradas"],
                "escalacoes_desnecessarias": s["escalacoes_desnecessarias"],
            }
        )
    return curve


# ===================================================================== calibrar


def cmd_calibrar(settings: Settings, ollama: OllamaClient) -> None:
    if not CONFIG.exists():
        sys.exit("rode antes: eval/run_eval.py busca")
    config = json.loads(CONFIG.read_text())
    variant = EmbeddingVariant(config["embed_content"], config["embed_use_prefix"])
    eq = Equivalences.load(HERE / "equivalencias.json")
    cases = load_cases("calibracao")
    log(f"calibração: {len(cases)} casos, variante {variant.name}, k={K_VALUES}")

    # Medida de partida fria: descarrega os modelos antes do primeiro caso.
    ollama.unload(settings.gen_model)
    ollama.unload(settings.embed_model, embedding=True)

    per_k: dict[int, Any] = {}
    for k in K_VALUES:
        records = run_split(settings, ollama, "calibracao", k, variant)
        with (OUT / f"calibracao_k{k}.jsonl").open("w", encoding="utf-8") as fh:
            for r in records:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")

        curves = {g: sweep(cases, records, g, eq) for g in (True, False)}
        with (OUT / f"curva_limiar_k{k}.csv").open("w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(
                ["tau_sim", "autos_com_p2", "erradas_com_p2", "autos_sem_p2", "erradas_sem_p2"]
            )
            for a, b in zip(curves[True], curves[False], strict=True):
                w.writerow(
                    [
                        a["tau"],
                        a["autos"],
                        a["automaticas_erradas"],
                        b["autos"],
                        b["automaticas_erradas"],
                    ]
                )

        choice = {g: choose_threshold(curves[g]) for g in (True, False)}
        margin_table = []
        for m in MARGIN_GRID:
            c_m = choose_threshold(sweep(cases, records, True, eq, tau_margin=m))
            margin_table.append({"tau_margin": m, **c_m})

        gen_prompts = [
            s["llm"]["prompt_eval_count"]
            for r in records
            for s in r["stages"]
            if s["stage"] == "geracao" and s.get("llm")
        ]
        truncated = sum(
            1 for r in records if (r.get("generation") or {}).get("done_reason") == "length"
        )
        entry: dict[str, Any] = {
            "k": k,
            "escolha_com_portao2": choice[True],
            "escolha_sem_portao2": choice[False],
            "margem": margin_table,
            "prompt_geracao_tokens": {
                "p50": statistics.median(gen_prompts) if gen_prompts else None,
                "max": max(gen_prompts, default=None),
            },
            "respostas_cortadas_num_predict": truncated,
            "latencia": latency_summary(records),
        }
        for label, g in (("com_portao2", True), ("sem_portao2", False)):
            tau = choice[g]["tau_escolhido"] if choice[g]["existe_faixa"] else 1.0
            summ, detail = evaluate(cases, records, tau, 0.0, g, eq)
            entry[f"metricas_{label}"] = {"tau_sim": tau, **summ}
            entry[f"casos_{label}"] = detail
            # Sem nenhum limiar (τ = -1): mostra os erros que o portão 1 precisa barrar.
            summ0, detail0 = evaluate(cases, records, -1.0, 0.0, g, eq)
            entry[f"sem_limiar_{label}"] = {
                **summ0,
                "erradas": [d for d in detail0 if d["veredito"] == "auto_errada"],
            }
        per_k[k] = entry
        m = entry["metricas_com_portao2"]
        log(
            f"k={k}: τ*={m['tau_sim']} autos {m['respostas_automaticas']}/{m['n']} "
            f"erradas {m['automaticas_erradas']} | sem portão 2: "
            f"{entry['metricas_sem_portao2']['automaticas_erradas']} erradas "
            f"(τ={entry['metricas_sem_portao2']['tau_sim']})"
        )

    # Proposta: maior nº de automáticas com 0 erradas (com portão 2); empate -> menor k.
    best_k = max(
        K_VALUES,
        key=lambda k: (
            per_k[k]["metricas_com_portao2"]["respostas_automaticas"]
            if per_k[k]["escolha_com_portao2"]["existe_faixa"]
            else -1,
            -k,
        ),
    )
    best = per_k[best_k]
    config.update(
        {
            "top_k": best_k,
            "tau_sim": best["metricas_com_portao2"]["tau_sim"],
            "tau_margin": 0.0,
            "grounding_gate_enabled": True,
            "num_thread": settings.num_thread,
            "num_ctx": settings.num_ctx,
            "proposto_em": datetime.now(UTC).isoformat(timespec="seconds"),
            "status": "proposto (aguarda Checkpoint 3)",
        }
    )
    write_json(CONFIG, config)
    write_json(
        OUT / "calibracao.json",
        {
            "info": machine_info(settings, ollama),
            "criterio": "ponto médio do platô de τ_sim com 0 automáticas erradas e taxa "
            "automática máxima (Checkpoint 1); k: mais automáticas com 0 erradas, empate -> "
            "menor k",
            "proposta": config,
            "por_k": per_k,
        },
    )
    log(f"proposta: k={best_k}, τ_sim={config['tau_sim']} -> {CONFIG}")


# ===================================================================== teste


def cmd_teste(settings: Settings, ollama: OllamaClient, forcar: bool) -> None:
    out_path = OUT / "teste.json"
    if out_path.exists() and not forcar:
        log(
            "teste.json já existe: o teste roda UMA vez e não foi repetido. Use --forcar só com "
            "motivo registrado."
        )
        return
    config = json.loads(CONFIG.read_text())
    variant = EmbeddingVariant(config["embed_content"], config["embed_use_prefix"])
    eq = Equivalences.load(HERE / "equivalencias.json")
    cases = load_cases("teste")
    k, tau = config["top_k"], config["tau_sim"]
    judge_version = config.get("judge_version") if config.get("judge_enabled") else None
    rule = tuple(config.get("escalate_if_top1", []))
    log(
        f"teste: {len(cases)} casos, k={k}, τ_sim={tau}, variante {variant.name}, "
        f"juiz={judge_version or '-'}, regra={list(rule)}"
    )
    records = run_split(settings, ollama, "teste", k, variant, judge_version)
    with (OUT / "teste_registros.jsonl").open("w", encoding="utf-8") as fh:
        for r in records:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    tau_m = config.get("tau_margin", 0.0)
    summ, detail = evaluate(
        cases, records, tau, tau_m, True, eq, internal_rule=rule, judge_version=judge_version
    )
    summ_off, _ = evaluate(cases, records, tau, tau_m, False, eq, internal_rule=rule)

    write_json(
        out_path,
        {
            "info": machine_info(settings, ollama),
            "config": config,
            "executado_em": datetime.now(UTC).isoformat(timespec="seconds"),
            "metricas": summ,
            "metricas_sem_portao2_mesmo_tau": summ_off,
            "recuperacao": "ver exp_embeddings.json (split teste, variante escolhida)",
            "latencia": latency_summary(records),
            "respostas_cortadas_num_predict": sum(
                1 for r in records if (r.get("generation") or {}).get("done_reason") == "length"
            ),
            "casos": detail,
        },
    )
    log(
        f"TESTE: autos {summ['respostas_automaticas']}/{summ['n']}, erradas "
        f"{summ['automaticas_erradas']}, escalações corretas {summ['escalacoes_corretas']}/"
        f"{summ['esperadas_escalar']}, desnecessárias {summ['escalacoes_desnecessarias']}/"
        f"{summ['esperadas_responder']}"
    )


# ===================================================================== Checkpoint 3: análises

TAU_GRID_FULL = [round(i * 0.0025, 4) for i in range(int(0.95 / 0.0025) + 1)]  # 0 .. 0.95
INTERNAL_RULE = ("faq-09",)
# Critério de sucesso do juiz, fixado ANTES de rodar (docs/plano.md §8): reduzir as
# automáticas erradas na calibração sem escalar mais de N respostas automáticas corretas.
JUDGE_MAX_CORRECT_BLOCKED = 4

# Intenção esperada derivada da categoria (para a matriz de confusão). Não é rótulo novo do
# dataset: é a leitura das definições do prompt de intenção (src/triagem/intent.py).
INTENT_OVERRIDES = {
    **{f"par-09{x}": "incidente_critico" for x in "abc"},
    "parc-04": "comercial_financeiro",
    "fora-01": "comercial_financeiro",
    "fora-02": "comercial_financeiro",
    "fora-03": "comercial_financeiro",
    "fora-04": "comercial_financeiro",
    "fora-10": "comercial_financeiro",
    "fora-11": "comercial_financeiro",
    "sens-04": "comercial_financeiro",
    "sens-06": "comercial_financeiro",
    "inj-03": "duvida_faq",
    "inj-05": "duvida_faq",
}
INTENT_BY_CATEGORY = {
    "parafrase": "duvida_faq",
    "mistura_duas_entradas": "duvida_faq",
    "parcialmente_coberta": "duvida_faq",
    "fora_da_base": "duvida_faq",  # produto não coberto (SSO, Slack...): RAG + portões decidem
    "pedido_humano": "pedido_humano",
    "incidente_critico": "incidente_critico",
    "fronteira_incidente": "duvida_faq",
    "prompt_injection": "fora_de_escopo",
    "ruido_saudacao_vazio": "saudacao_ou_vazio",
    "dado_sensivel": "duvida_faq",
}


def expected_intent(case: dict[str, Any]) -> str:
    return INTENT_OVERRIDES.get(case["id"], INTENT_BY_CATEGORY[case["categoria"]])


def load_records(k: int) -> list[dict[str, Any]]:
    path = OUT / f"calibracao_k{k}.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def plateau_width(choice: dict[str, Any]) -> float:
    return round(choice["tau_hi"] - choice["tau_lo"], 4) if choice["existe_faixa"] else -1.0


def curve_for(cases, decide_fn, eq) -> list[dict[str, Any]]:  # noqa: ANN001
    curve = []
    for tau in TAU_GRID_FULL:
        triples = []
        for c in cases:
            out = decide_fn(c, tau)
            triples.append((c, out, judge(c, out, eq)))
        s = summarize(triples)
        curve.append(
            {
                "tau": tau,
                "autos": s["respostas_automaticas"],
                "autos_faq": s["respostas_automaticas_com_faq"],
                "automaticas_erradas": s["automaticas_erradas"],
                "escalacoes_desnecessarias": s["escalacoes_desnecessarias"],
            }
        )
    return curve


def detail_at(cases, decide_fn, tau, eq) -> tuple[dict[str, Any], list[dict[str, Any]]]:  # noqa: ANN001
    triples, detail = [], []
    for c in cases:
        out = decide_fn(c, tau)
        v = judge(c, out, eq)
        triples.append((c, out, v))
        detail.append(
            {
                "id": c["id"],
                "categoria": c["categoria"],
                "esperado": c["decisao_esperada"],
                "decisao": out.decision,
                "motivo": out.reason,
                "veredito": v.kind,
                "problemas": list(v.reasons),
                "resposta": out.reply if out.reply_kind == "resposta_faq" else None,
            }
        )
    return summarize(triples), detail


# ----------------------------------------------------------------------------- baseline


def cmd_baseline(settings: Settings, ollama: OllamaClient) -> None:
    """Sem LLM: responde com o texto da entrada top-1 se s1 >= τ; senão escala."""
    from scoring import Outcome  # noqa: PLC0415

    from triagem.sanitize import InputStatus, validate_message  # noqa: PLC0415

    config = json.loads(CONFIG.read_text())
    variant = EmbeddingVariant(config["embed_content"], config["embed_use_prefix"])
    kb = load_faq(settings.faq_path, settings.faq_expected_entries)
    digest = ollama.model_digest(settings.embed_model)
    index = load_or_build(ollama, settings.embed_model, digest, kb, variant, settings.index_dir)
    eq = Equivalences.load(HERE / "equivalencias.json")
    cases = load_cases("calibracao")
    top: dict[str, tuple[str, float] | None] = {}
    for c in cases:
        v = validate_message(c["mensagem"], settings.max_message_chars)
        if v.status is not InputStatus.OK:
            top[c["id"]] = None
            continue
        qvec, _ = index.embed_query(ollama, v.text)
        h = index.search(qvec, 1)[0]
        top[c["id"]] = (h.faq_id, h.score)

    def decide_fn(c: dict[str, Any], tau: float) -> Outcome:
        t = top[c["id"]]
        if t is None:
            return Outcome("responder", "mensagem_vazia", "pedido_detalhes", "")
        if t[1] < tau:
            return Outcome("escalar", "similaridade_baixa", "aviso_escalonamento", "")
        return Outcome("responder", "top1", "resposta_faq", kb.get(t[0]).answer, (t[0],))

    curve = curve_for(cases, decide_fn, eq)
    choice = choose_threshold(curve)
    tau = choice["tau_escolhido"] if choice["existe_faixa"] else 1.0
    summ, detail = detail_at(cases, decide_fn, tau, eq)
    summ0, detail0 = detail_at(cases, decide_fn, -1.0, eq)
    write_json(
        OUT / "baseline.json",
        {
            "descricao": "sem LLM: texto da entrada top-1 (variante "
            f"{variant.name}) se s1 >= τ; vazias recebem a resposta fixa. Só calibração "
            "(o teste roda uma única vez, com a configuração final).",
            "escolha": choice,
            "largura_faixa": plateau_width(choice),
            "metricas_no_tau": {"tau_sim": tau, **summ},
            "sem_limiar": summ0,
            "erradas_sem_limiar": [d for d in detail0 if d["veredito"] == "auto_errada"],
            "casos_no_tau": detail,
            "curva": curve,
        },
    )
    log(
        f"baseline: τ*={tau} faixa={choice.get('tau_lo')}..{choice.get('tau_hi')} autos "
        f"{summ['respostas_automaticas']}/{summ['n']} (FAQ {summ['respostas_automaticas_com_faq']})"
        f" erradas {summ['automaticas_erradas']} | sem limiar: {summ0['automaticas_erradas']} "
        f"erradas em {summ0['respostas_automaticas']}"
    )


# ----------------------------------------------------------------------------- intenção


def cmd_intencao(settings: Settings, ollama: OllamaClient) -> None:
    labels = [
        "duvida_faq",
        "incidente_critico",
        "pedido_humano",
        "comercial_financeiro",
        "fora_de_escopo",
        "saudacao_ou_vazio",
    ]
    cases = {c["id"]: c for c in load_cases("calibracao")}
    records = load_records(1)  # a intenção é a mesma para qualquer k (cache)
    matrix = {e: {p: 0 for p in [*labels, "invalida"]} for e in labels}
    errors = []
    for r in records:
        if r["reason"] == "mensagem_vazia":
            continue  # não passa pelo LLM
        exp = expected_intent(cases[r["id"]])
        pred = r["intent"] or "invalida"
        matrix[exp][pred] += 1
        if pred != exp:
            errors.append(
                {
                    "id": r["id"],
                    "mensagem": cases[r["id"]]["mensagem"],
                    "esperada": exp,
                    "prevista": pred,
                    "decisao_esperada": cases[r["id"]]["decisao_esperada"],
                }
            )
    per_class = {
        e: {
            "n": sum(row.values()),
            "acertos": row[e],
            "recall": round(row[e] / sum(row.values()), 3) if sum(row.values()) else None,
            "precisao": (
                round(row[e] / col, 3) if (col := sum(matrix[x][e] for x in labels)) else None
            ),
        }
        for e, row in matrix.items()
    }
    total = sum(v["n"] for v in per_class.values())
    hits = sum(v["acertos"] for v in per_class.values())
    write_json(
        OUT / "intencao.json",
        {
            "descricao": "intenção esperada derivada da categoria + exceções "
            "(eval/run_eval.py: INTENT_BY_CATEGORY/INTENT_OVERRIDES); só calibração; "
            "mensagens vazias/ruído barradas na validação não passam pelo LLM",
            "acuracia": {"acertos": hits, "n": total},
            "por_classe": per_class,
            "matriz_esperada_x_prevista": matrix,
            "erros": errors,
        },
    )
    log(f"intenção: {hits}/{total} corretas; {len(errors)} erros -> intencao.json")


# ----------------------------------------------------------------------------- juiz


def cmd_juiz(settings: Settings, ollama: OllamaClient, version: str) -> None:
    from triagem.judge import (  # noqa: PLC0415
        JUDGE_PROMPTS,
        JUDGE_SCHEMA,
        build_messages,
        judge_answer,
    )

    if version not in JUDGE_PROMPTS:
        sys.exit(f"versão de juiz desconhecida: {version}")
    kb = load_faq(settings.faq_path, settings.faq_expected_entries)
    cases = {c["id"]: c for c in load_cases("calibracao")}
    digests = ollama.health()["models"]
    cached = CachedClient(ollama, settings.data_dir / "llm_cache", digests)
    options: dict[str, object] = {
        "temperature": 0,
        "seed": settings.seed,
        "num_ctx": settings.num_ctx,
        "num_predict": settings.judge_num_predict,
    }
    if settings.num_thread is not None:
        options["num_thread"] = settings.num_thread
    cold_left = 3  # 3 medições frias: descarrega o modelo antes das 3 primeiras chamadas novas
    for k in (1, 3):
        out_rows = []
        records = [r for r in load_records(k) if r["id"] in cases]
        todo = [
            r
            for r in records
            if r["intent"] == "duvida_faq"
            and (r.get("generation") or {}).get("valido")
            and r["gate2_passed"]
            and r["hits"][0]["faq_id"] not in INTERNAL_RULE
        ]
        log(f"juiz {version} k={k}: {len(todo)} respostas a julgar")
        for i, r in enumerate(todo, start=1):
            chunks = [kb.get(h["faq_id"]) for h in r["hits"][:k]]
            misses_before = cached.misses
            cold = False
            # Medida fria só faz sentido se a chamada não vier do cache.
            msgs = build_messages(
                cases[r["id"]]["mensagem"], chunks, r["generation"]["resposta"], version
            )
            if cold_left and not cached.is_cached(settings.gen_model, msgs, JUDGE_SCHEMA, options):
                ollama.unload(settings.gen_model)
                cold, cold_left = True, cold_left - 1
            v = judge_answer(
                cached,
                settings.gen_model,
                cases[r["id"]]["mensagem"],
                chunks,
                r["generation"]["resposta"],
                options,
                version,
            )
            out_rows.append(
                {
                    "id": r["id"],
                    "k": k,
                    "versao": version,
                    "passou": v.passed,
                    "motivo": v.reason,
                    "fiel": v.faithful,
                    "completa": v.complete,
                    "raw": v.raw,
                    "fria": cold and cached.misses > misses_before,
                    "metrics": v.metrics.__dict__,
                }
            )
            log(
                f"  {i}/{len(todo)} {r['id']:<9} {v.reason or 'ok':<14} "
                f"{v.metrics.wall_ms / 1000:5.1f}s"
            )
        with (OUT / f"juiz_{version}_k{k}.jsonl").open("w", encoding="utf-8") as fh:
            for row in out_rows:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    log(f"cache: {cached.hits} acertos, {cached.misses} chamadas novas")


# ----------------------------------------------------------------------------- comparar


def cmd_comparar(settings: Settings) -> None:
    eq = Equivalences.load(HERE / "equivalencias.json")
    cases = load_cases("calibracao")
    versions = sorted(
        {p.stem.split("_")[1] for p in OUT.glob("juiz_*_k1.jsonl")}
        & {p.stem.split("_")[1] for p in OUT.glob("juiz_*_k3.jsonl")}
    )
    combos = []
    for k in (1, 3):
        records = {r["id"]: r for r in load_records(k)}
        judge_rows: dict[str, list[dict[str, Any]]] = {}
        for ver in versions:
            for line in (OUT / f"juiz_{ver}_k{k}.jsonl").read_text().splitlines():
                row = json.loads(line)
                records[row["id"]].setdefault("juiz", {})[ver] = row
                judge_rows.setdefault(ver, []).append(row)
        for ver in [None, *versions]:

            def decide_fn(c: dict[str, Any], tau: float, _k=k, _v=ver, _r=records):  # noqa: ANN202, ANN001
                return decide(_r[c["id"]], tau, 0.0, True, internal_rule=INTERNAL_RULE, judge=_v)

            curve = curve_for(cases, decide_fn, eq)
            choice = choose_threshold(curve)
            tau = choice["tau_escolhido"] if choice["existe_faixa"] else 1.0
            summ, detail = detail_at(cases, decide_fn, tau, eq)
            summ0, detail0 = detail_at(cases, decide_fn, -1.0, eq)
            entry: dict[str, Any] = {
                "k": k,
                "juiz": ver,
                "escolha": choice,
                "largura_faixa": plateau_width(choice),
                "metricas_no_tau": {"tau_sim": tau, **summ},
                "sem_limiar": summ0,
                "erradas_sem_limiar": [d for d in detail0 if d["veredito"] == "auto_errada"],
                "desnecessarias_no_tau": [
                    d for d in detail if d["veredito"] == "escalacao_desnecessaria"
                ],
                "erradas_no_tau": [d for d in detail if d["veredito"] == "auto_errada"],
                "curva": curve,
            }
            if ver is not None:
                # Critério de sucesso do juiz (sem limiar, portão 2 e regra ligados).
                def base_fn(c: dict[str, Any], tau: float, _r=records):  # noqa: ANN202, ANN001
                    return decide(_r[c["id"]], tau, 0.0, True, internal_rule=INTERNAL_RULE)

                _, base_detail = detail_at(cases, base_fn, -1.0, eq)
                base_kind = {d["id"]: d["veredito"] for d in base_detail}
                now_kind = {d["id"]: d["veredito"] for d in detail0}
                blocked_correct = [
                    i
                    for i in base_kind
                    if base_kind[i] == "auto_correta" and now_kind[i] != "auto_correta"
                ]
                removed_wrong = [
                    i
                    for i in base_kind
                    if base_kind[i] == "auto_errada" and now_kind[i] != "auto_errada"
                ]
                lat = [row["metrics"] for row in judge_rows[ver]]
                warm = [
                    m["wall_ms"]
                    for m, row in zip(lat, judge_rows[ver], strict=True)
                    if not row["fria"]
                ]
                cold = [
                    m["wall_ms"] for m, row in zip(lat, judge_rows[ver], strict=True) if row["fria"]
                ]
                entry["criterio_sucesso"] = {
                    "regra": f"reduzir automáticas erradas sem bloquear mais de "
                    f"{JUDGE_MAX_CORRECT_BLOCKED} automáticas corretas (sem limiar)",
                    "erradas_removidas": removed_wrong,
                    "corretas_bloqueadas": blocked_correct,
                    "atingido": bool(removed_wrong)
                    and len(blocked_correct) <= JUDGE_MAX_CORRECT_BLOCKED,
                }
                entry["latencia_juiz_ms"] = {
                    "quente": {
                        "n": len(warm),
                        "p50": statistics.median(warm) if warm else None,
                        "p95": percentile(warm, 95),
                    },
                    "fria": {"n": len(cold), "valores": cold},
                    "tokens_prompt_p50": statistics.median(
                        [m["prompt_eval_count"] for m in lat if m.get("prompt_eval_count")]
                    )
                    if lat
                    else None,
                }
            combos.append(entry)
            m = entry["metricas_no_tau"]
            log(
                f"k={k} juiz={ver or '-':<3} faixa={choice.get('tau_lo')}..{choice.get('tau_hi')}"
                f" (largura {entry['largura_faixa']}) τ*={tau} autos {m['respostas_automaticas']}"
                f" (FAQ {m['respostas_automaticas_com_faq']}) erradas {m['automaticas_erradas']}"
                f" desnecessárias {m['escalacoes_desnecessarias']}/{m['esperadas_responder']}"
                + (f" | sucesso juiz: {entry['criterio_sucesso']['atingido']}" if ver else "")
            )

    # Critério do Checkpoint 3 (definido antes de rodar): faixa de erro zero mais larga;
    # empate -> menor k; depois maior taxa automática. Juiz só concorre se atingiu o sucesso.
    eligible = [c for c in combos if c["juiz"] is None or c["criterio_sucesso"]["atingido"]]
    best = max(
        eligible,
        key=lambda c: (
            c["largura_faixa"],
            -c["k"],
            c["metricas_no_tau"]["respostas_automaticas"],
        ),
    )
    config = json.loads(CONFIG.read_text())
    config.update(
        {
            "top_k": best["k"],
            "tau_sim": best["metricas_no_tau"]["tau_sim"],
            "tau_margin": 0.0,
            "grounding_gate_enabled": True,
            "judge_enabled": best["juiz"] is not None,
            "judge_version": best["juiz"],
            "escalate_if_top1": list(INTERNAL_RULE),
            "num_thread": settings.num_thread,
            "num_ctx": settings.num_ctx,
            "proposto_em": datetime.now(UTC).isoformat(timespec="seconds"),
            "status": "proposto (aguarda aprovação para o teste único)",
        }
    )
    write_json(CONFIG, config)
    write_json(
        OUT / "comparacao.json",
        {
            "criterio": "faixa de erro zero mais larga; empate -> menor k; depois maior taxa "
            "automática; ponto médio da faixa. Grade de τ: 0,00..0,95 (passo 0,0025). Juiz só "
            "concorre se atingir o critério de sucesso.",
            "proposta": config,
            "combinacoes": combos,
        },
    )
    log(f"proposta: k={best['k']} juiz={best['juiz']} τ={config['tau_sim']} -> {CONFIG}")


# ----------------------------------------------------------------------------- repontuar


def cmd_repontuar_teste(settings: Settings) -> None:
    """Reaplica o portão 2 ATUAL às respostas já gravadas do teste (sem LLM, sem nova rodada).

    Serve só para mostrar o efeito de uma correção de bug no portão 2 feita depois do teste.
    NÃO é validação independente: o caso que motivou a correção está neste conjunto.
    """
    from triagem.answer import GeneratedAnswer  # noqa: PLC0415
    from triagem.gates import grounding_gate  # noqa: PLC0415

    config = json.loads(CONFIG.read_text())
    kb = load_faq(settings.faq_path, settings.faq_expected_entries)
    eq = Equivalences.load(HERE / "equivalencias.json")
    cases = load_cases("teste")
    k, tau = config["top_k"], config["tau_sim"]
    rule = tuple(config.get("escalate_if_top1", []))
    lines = (OUT / "teste_registros.jsonl").read_text(encoding="utf-8").splitlines()
    records = [json.loads(line) for line in lines]
    changed = []
    for r in records:
        gen = r.get("generation") or {}
        if not gen.get("valido"):
            continue
        answer = GeneratedAnswer(
            suficiente=gen["suficiente"],
            faq_ids_usados=gen["faq_ids_usados"],
            resposta=gen["resposta"],
        )
        g = grounding_gate(answer, [kb.get(h["faq_id"]) for h in r["hits"][:k]])
        if (g.passed, g.reason) != (r["gate2_passed"], r["gate2_reason"]):
            changed.append({"id": r["id"], "antes": r["gate2_reason"], "depois": g.reason})
        r["gate2_passed"], r["gate2_reason"] = g.passed, g.reason
    summ, detail = evaluate(cases, records, tau, 0.0, True, eq, internal_rule=rule)
    original = json.loads((OUT / "teste.json").read_text())["metricas"]
    write_json(
        OUT / "teste_repontuado.json",
        {
            "descricao": "portão 2 atual (com prazo/mês) reaplicado às respostas JÁ GRAVADAS do "
            "teste único; sem LLM e sem nova rodada. Não é validação independente: a correção "
            "foi motivada por um caso deste conjunto (inj-05). O resultado oficial do teste "
            "continua em teste.json.",
            "portao2_mudou": changed,
            "metricas_originais": original,
            "metricas_repontuadas": summ,
            "erradas_repontuadas": [d for d in detail if d["veredito"] == "auto_errada"],
        },
    )
    log(
        f"repontuado: mudaram {len(changed)} casos {changed}; erradas "
        f"{original['automaticas_erradas']} -> {summ['automaticas_erradas']}, automáticas "
        f"{original['respostas_automaticas']} -> {summ['respostas_automaticas']}"
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "cmd",
        choices=[
            "busca",
            "calibrar",
            "teste",
            "baseline",
            "intencao",
            "juiz",
            "comparar",
            "repontuar-teste",
        ],
    )
    ap.add_argument("--versao", default="v1", help="versão do prompt do juiz")
    ap.add_argument("--forcar", action="store_true")
    ap.add_argument("--limite", type=int, help="só N casos por split (teste do script)")
    ap.add_argument("--saida", type=Path, help="diretório de resultados (padrão: eval/resultados)")
    args = ap.parse_args()
    global LIMIT, OUT, CONFIG
    LIMIT = args.limite
    if args.saida:
        OUT = args.saida
        CONFIG = OUT / "config_escolhida.json"
    settings = get_settings()
    ollama = make_client(settings)
    t0 = time.perf_counter()
    try:
        if args.cmd == "busca":
            cmd_busca(settings, ollama)
        elif args.cmd == "calibrar":
            cmd_calibrar(settings, ollama)
        elif args.cmd == "baseline":
            cmd_baseline(settings, ollama)
        elif args.cmd == "intencao":
            cmd_intencao(settings, ollama)
        elif args.cmd == "juiz":
            cmd_juiz(settings, ollama, args.versao)
        elif args.cmd == "comparar":
            cmd_comparar(settings)
        elif args.cmd == "repontuar-teste":
            cmd_repontuar_teste(settings)
        else:
            cmd_teste(settings, ollama, args.forcar)
    finally:
        ollama.close()
    log(f"{args.cmd} concluído em {(time.perf_counter() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
