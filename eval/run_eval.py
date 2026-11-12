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
    settings: Settings, ollama: OllamaClient, split: str, k: int, variant: EmbeddingVariant
) -> list[dict[str, Any]]:
    """Roda o pipeline com portões neutros e geração forçada, gravando o necessário."""
    kb = load_faq(settings.faq_path, settings.faq_expected_entries)
    digests = ollama.health()["models"]
    cached = CachedClient(ollama, settings.data_dir / "llm_cache", digests)
    index = load_or_build(
        ollama, settings.embed_model, digests[settings.embed_model], kb, variant, settings.index_dir
    )
    run_settings = settings.model_copy(
        update={"top_k": k, "tau_sim": -1.0, "tau_margin": -1.0, "grounding_gate_enabled": True}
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
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    by_id = {r["id"]: r for r in records}
    triples = []
    detail = []
    for c in cases:
        out = decide(by_id[c["id"]], tau_sim, tau_margin, gate2)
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
    log(f"teste: {len(cases)} casos, k={k}, τ_sim={tau}, variante {variant.name}")
    records = run_split(settings, ollama, "teste", k, variant)
    with (OUT / "teste_registros.jsonl").open("w", encoding="utf-8") as fh:
        for r in records:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    summ, detail = evaluate(cases, records, tau, config.get("tau_margin", 0.0), True, eq)
    summ_off, _ = evaluate(cases, records, tau, config.get("tau_margin", 0.0), False, eq)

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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["busca", "calibrar", "teste"])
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
        else:
            cmd_teste(settings, ollama, args.forcar)
    finally:
        ollama.close()
    log(f"{args.cmd} concluído em {(time.perf_counter() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
