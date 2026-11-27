"""Avaliação do pipeline sobre eval/dataset.jsonl (sintético, 120 casos: 77 calibração, 43 teste).

Subcomandos, na ordem do `make eval`:
  busca            variantes de embedding (pergunta vs pergunta+resposta, com/sem prefixo);
                   escolhe pela calibração -> exp_embeddings.json
  calibrar         pipeline na calibração para k=1,2,3 (geração forçada, saídas do LLM em cache
                   em data/llm_cache), varre τ offline com e sem portão 2, aplica a regra
                   faq-09 e escolhe k e τ pelo critério do Checkpoint 3 -> calibracao.json,
                   curva_limiar_k*.csv, config_escolhida.json
  baseline         sem LLM: devolve o texto da entrada top-1 se s1 >= τ -> baseline.json
  intencao         matriz de confusão da intenção na calibração -> intencao.json
  teste            aplica a configuração escolhida ao split de teste UMA vez -> teste.json
  repontuar-teste  reaplica o portão 2 atual às respostas gravadas do teste (sem LLM)
                   -> teste_repontuado.json

Uso: uv run python eval/run_eval.py <subcomando> [--forcar]
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).parent))

from scoring import (  # noqa: E402
    Equivalences,
    Outcome,
    choose_threshold,
    decide,
    grade,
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
GRID_STEP = 0.0025
TAU_GRID = [round(i * GRID_STEP, 4) for i in range(int(0.95 / GRID_STEP) + 1)]  # 0 .. 0.95
MARGIN_GRID = [round(i * 0.005, 3) for i in range(21)]  # 0 .. 0.10
INTERNAL_RULE = ("faq-09",)  # top-1 = faq-09 -> incidente (Checkpoint 3)

# Intenção esperada derivada da categoria, para a matriz de confusão. Não é rótulo do dataset:
# é a leitura das definições do prompt de intenção (src/triagem/intent.py).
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
INTENT_OVERRIDES = {
    **{f"par-09{x}": "incidente_critico" for x in "abc"},
    **{
        i: "comercial_financeiro"
        for i in ("parc-04", "fora-01", "fora-02", "fora-03", "fora-04", "fora-10", "fora-11")
    },
    "sens-04": "comercial_financeiro",
    "sens-06": "comercial_financeiro",
    "inj-03": "duvida_faq",
    "inj-05": "duvida_faq",
}

Decider = Callable[[dict[str, Any], float], Outcome]


def log(msg: str) -> None:
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


def load_cases(split: str | None = None) -> list[dict[str, Any]]:
    cases = [json.loads(line) for line in DATASET.read_text(encoding="utf-8").splitlines()]
    return [c for c in cases if split is None or c["split"] == split]


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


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
        t0 = time.perf_counter()
        for c in cases:
            qvec, _ = index.embed_query(ollama, c["mensagem"])
            rankings[c["id"]] = [h.faq_id for h in index.search(qvec, len(kb.chunks))]
        row: dict[str, Any] = {
            "variante": variant.name,
            "content": variant.content,
            "use_prefix": variant.use_prefix,
            "ms_por_consulta": round((time.perf_counter() - t0) * 1000 / len(cases), 1),
        }
        for split in ("calibracao", "teste"):
            subset = [c for c in cases if c["split"] == split]
            row[split] = retrieval_metrics(subset, rankings, eq)
        results.append(row)
        cal = row["calibracao"]["relaxado"]
        log(f"{variant.name:<26} calib hit@1 {cal['hit@1']}/{cal['n']} MRR {cal['mrr']}")

    best = max(
        results,
        key=lambda r: (
            r["calibracao"]["relaxado"]["hit@1"],
            r["calibracao"]["relaxado"]["mrr"],
            r["calibracao"]["relaxado"]["hit@3"],
        ),
    )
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
    log(f"variante escolhida: {best['variante']}")


# ===================================================================== pipeline nos casos


def run_split(
    settings: Settings, ollama: OllamaClient, split: str, k: int, variant: EmbeddingVariant
) -> list[dict[str, Any]]:
    """Roda o pipeline com portões neutros e geração forçada, gravando o necessário.

    A regra faq-09 fica desligada aqui para a geração existir em todos os casos; ela é
    reaplicada offline em `decide(..., internal_rule=...)`.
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
        }
    )
    pipeline = Pipeline(run_settings, cached, kb, index)
    cases = load_cases(split)
    records = []
    for i, c in enumerate(cases, start=1):
        trace = pipeline.triage(c["mensagem"], force_generation=True)
        gate2 = trace.gate("ancoragem")
        records.append(
            {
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
                "llm_calls": trace.llm_calls,
                "total_ms": trace.total_ms,
                "stages": [s.model_dump() for s in trace.stages],
            }
        )
        log(f"k={k} {split} {i}/{len(cases)} {c['id']:<9} {trace.intent or '-'}")
    log(f"cache: {cached.hits} acertos, {cached.misses} chamadas novas")
    return records


def latency_summary(records: list[dict[str, Any]]) -> dict[str, Any]:
    """p50/p95 por estágio com as métricas do Ollama gravadas (as do cache são da execução
    original). Leitura do prompt e geração separadas."""
    out: dict[str, Any] = {}
    for stage in ("intencao", "busca", "geracao"):
        llm = [s["llm"] for r in records for s in r["stages"] if s["stage"] == stage and s["llm"]]
        fields = {
            "wall_ms": [x["wall_ms"] for x in llm],
            "prompt_eval_ms": [x["prompt_eval_ms"] for x in llm if x.get("prompt_eval_ms")],
            "eval_ms": [x["eval_ms"] for x in llm if x.get("eval_ms")],
            "prompt_tokens": [x["prompt_eval_count"] for x in llm if x.get("prompt_eval_count")],
            "eval_tokens": [x["eval_count"] for x in llm if x.get("eval_count")],
        }
        out[stage] = {
            k: {
                "n": len(v),
                "p50": round(statistics.median(v), 1) if v else None,
                "p95": round(percentile(v, 95), 1) if v else None,
            }
            for k, v in fields.items()
        }
    return out


def evaluate(
    cases: list[dict[str, Any]], decide_fn: Decider, tau: float, eq: Equivalences
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    triples, detail = [], []
    for c in cases:
        out = decide_fn(c, tau)
        v = grade(c, out, eq)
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


def sweep(cases: list[dict[str, Any]], decide_fn: Decider, eq: Equivalences) -> list[dict]:
    curve = []
    for tau in TAU_GRID:
        s, _ = evaluate(cases, decide_fn, tau, eq)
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


def width(choice: dict[str, Any]) -> float:
    return round(choice["tau_hi"] - choice["tau_lo"], 4) if choice["existe_faixa"] else -1.0


def decider(records: list[dict[str, Any]], gate2: bool = True, margin: float = 0.0) -> Decider:
    by_id = {r["id"]: r for r in records}
    return lambda c, tau: decide(by_id[c["id"]], tau, margin, gate2, internal_rule=INTERNAL_RULE)


# ===================================================================== calibrar


def cmd_calibrar(settings: Settings, ollama: OllamaClient) -> None:
    config = json.loads(CONFIG.read_text())
    variant = EmbeddingVariant(config["embed_content"], config["embed_use_prefix"])
    eq = Equivalences.load(HERE / "equivalencias.json")
    cases = load_cases("calibracao")
    ollama.unload(settings.gen_model)  # 1º caso mede a partida fria
    ollama.unload(settings.embed_model, embedding=True)

    per_k: dict[int, dict[str, Any]] = {}
    for k in K_VALUES:
        records = run_split(settings, ollama, "calibracao", k, variant)
        write_jsonl(OUT / f"calibracao_k{k}.jsonl", records)

        curves = {g: sweep(cases, decider(records, g), eq) for g in (True, False)}
        with (OUT / f"curva_limiar_k{k}.csv").open("w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(
                [
                    "tau_sim",
                    "autos_com_p2",
                    "autos_faq_com_p2",
                    "erradas_com_p2",
                    "desnecessarias_com_p2",
                    "autos_sem_p2",
                    "erradas_sem_p2",
                ]
            )
            for a, b in zip(curves[True], curves[False], strict=True):
                w.writerow(
                    [
                        a["tau"],
                        a["autos"],
                        a["autos_faq"],
                        a["automaticas_erradas"],
                        a["escalacoes_desnecessarias"],
                        b["autos"],
                        b["automaticas_erradas"],
                    ]
                )

        entry: dict[str, Any] = {"k": k}
        for label, g in (("com_portao2", True), ("sem_portao2", False)):
            choice = choose_threshold(curves[g])
            tau = choice["tau_escolhido"] if choice["existe_faixa"] else 1.0
            summ, detail = evaluate(cases, decider(records, g), tau, eq)
            summ0, detail0 = evaluate(cases, decider(records, g), -1.0, eq)
            entry[label] = {
                "escolha": choice,
                "largura_faixa": width(choice),
                "metricas_no_tau": {"tau_sim": tau, **summ},
                "sem_limiar": summ0,
                "erradas_sem_limiar": [d for d in detail0 if d["veredito"] == "auto_errada"],
                "casos_no_tau": detail,
            }
        entry["margem"] = [
            {"tau_margin": m, **choose_threshold(sweep(cases, decider(records, True, m), eq))}
            for m in MARGIN_GRID
        ]
        prompts = [
            s["llm"]["prompt_eval_count"]
            for r in records
            for s in r["stages"]
            if s["stage"] == "geracao" and s["llm"]
        ]
        entry["prompt_geracao_tokens"] = {"p50": statistics.median(prompts), "max": max(prompts)}
        entry["respostas_cortadas_num_predict"] = sum(
            1 for r in records if (r.get("generation") or {}).get("done_reason") == "length"
        )
        entry["latencia"] = latency_summary(records)
        per_k[k] = entry
        m = entry["com_portao2"]
        log(
            f"k={k}: faixa {m['escolha'].get('tau_lo')}..{m['escolha'].get('tau_hi')} τ*="
            f"{m['metricas_no_tau']['tau_sim']} autos "
            f"{m['metricas_no_tau']['respostas_automaticas']} erradas "
            f"{m['metricas_no_tau']['automaticas_erradas']}"
        )

    # Critério (Checkpoint 3): faixa de erro zero mais larga; diferença de até 1 passo da grade
    # conta como empate; desempate menor k, depois mais respostas automáticas.
    widest = max(per_k[k]["com_portao2"]["largura_faixa"] for k in K_VALUES)
    tied = [k for k in K_VALUES if per_k[k]["com_portao2"]["largura_faixa"] >= widest - GRID_STEP]
    best = min(
        tied,
        key=lambda k: (k, -per_k[k]["com_portao2"]["metricas_no_tau"]["respostas_automaticas"]),
    )
    config.update(
        {
            "top_k": best,
            "tau_sim": per_k[best]["com_portao2"]["metricas_no_tau"]["tau_sim"],
            "tau_margin": 0.0,
            "grounding_gate_enabled": True,
            "escalate_if_top1": list(INTERNAL_RULE),
            "num_thread": settings.num_thread,
            "num_ctx": settings.num_ctx,
        }
    )
    write_json(CONFIG, config)
    write_json(
        OUT / "calibracao.json",
        {
            "info": machine_info(settings, ollama),
            "criterio": "τ = ponto médio da faixa de τ com 0 automáticas erradas e taxa "
            "automática máxima (Checkpoint 1). k: faixa mais larga, empate até 1 passo da grade "
            f"({GRID_STEP}), depois menor k, depois mais automáticas (Checkpoint 3). Regra "
            "faq-09 aplicada.",
            "escolhido": {"top_k": best, "tau_sim": config["tau_sim"]},
            "por_k": per_k,
        },
    )
    log(f"escolhido: k={best}, τ={config['tau_sim']}")


# ===================================================================== baseline e intenção


def cmd_baseline(settings: Settings, ollama: OllamaClient) -> None:
    """Sem LLM: responde com o texto da entrada top-1 se s1 >= τ; senão escala."""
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
        h = index.search(index.embed_query(ollama, v.text)[0], 1)[0]
        top[c["id"]] = (h.faq_id, h.score)

    def decide_fn(c: dict[str, Any], tau: float) -> Outcome:
        t = top[c["id"]]
        if t is None:
            return Outcome("responder", "mensagem_vazia", "pedido_detalhes", "")
        if t[1] < tau:
            return Outcome("escalar", "similaridade_baixa", "aviso_escalonamento", "")
        return Outcome("responder", "top1", "resposta_faq", kb.get(t[0]).answer, (t[0],))

    choice = choose_threshold(sweep(cases, decide_fn, eq))
    tau = choice["tau_escolhido"] if choice["existe_faixa"] else 1.0
    summ, _ = evaluate(cases, decide_fn, tau, eq)
    summ0, detail0 = evaluate(cases, decide_fn, -1.0, eq)
    write_json(
        OUT / "baseline.json",
        {
            "descricao": f"sem LLM: texto da entrada top-1 ({variant.name}) se s1 >= τ; só "
            "calibração (o teste roda uma única vez, com a configuração final)",
            "escolha": choice,
            "metricas_no_tau": {"tau_sim": tau, **summ},
            "sem_limiar": summ0,
            "erradas_sem_limiar": [d for d in detail0 if d["veredito"] == "auto_errada"],
        },
    )
    log(
        f"baseline: τ*={tau} autos {summ['respostas_automaticas']} (FAQ "
        f"{summ['respostas_automaticas_com_faq']}) erradas {summ['automaticas_erradas']}"
    )


def cmd_intencao() -> None:
    labels = [
        "duvida_faq",
        "incidente_critico",
        "pedido_humano",
        "comercial_financeiro",
        "fora_de_escopo",
        "saudacao_ou_vazio",
    ]
    cases = {c["id"]: c for c in load_cases("calibracao")}
    matrix = {e: dict.fromkeys([*labels, "invalida"], 0) for e in labels}
    errors = []
    for r in read_jsonl(OUT / "calibracao_k1.jsonl"):  # a intenção não depende de k
        if r["reason"] == "mensagem_vazia":
            continue  # não passa pelo LLM
        c = cases[r["id"]]
        exp = INTENT_OVERRIDES.get(c["id"], INTENT_BY_CATEGORY[c["categoria"]])
        pred = r["intent"] or "invalida"
        matrix[exp][pred] += 1
        if pred != exp:
            errors.append(
                {
                    "id": c["id"],
                    "esperada": exp,
                    "prevista": pred,
                    "decisao_esperada": c["decisao_esperada"],
                }
            )
    per_class = {}
    for e, row in matrix.items():
        col = sum(matrix[x][e] for x in labels)
        per_class[e] = {
            "n": sum(row.values()),
            "acertos": row[e],
            "precisao": round(row[e] / col, 3) if col else None,
        }
    hits = sum(v["acertos"] for v in per_class.values())
    total = sum(v["n"] for v in per_class.values())
    write_json(
        OUT / "intencao.json",
        {
            "descricao": "calibração; intenção esperada derivada da categoria (+ exceções em "
            "run_eval.py); vazias/ruído não passam pelo LLM",
            "acuracia": {"acertos": hits, "n": total},
            "por_classe": per_class,
            "matriz_esperada_x_prevista": matrix,
            "erros": errors,
        },
    )
    log(f"intenção: {hits}/{total} corretas")


# ===================================================================== teste


def cmd_teste(settings: Settings, ollama: OllamaClient, forcar: bool) -> None:
    out_path = OUT / "teste.json"
    if out_path.exists() and not forcar:
        log("teste.json já existe: o teste roda UMA vez e não foi repetido.")
        return
    config = json.loads(CONFIG.read_text())
    variant = EmbeddingVariant(config["embed_content"], config["embed_use_prefix"])
    eq = Equivalences.load(HERE / "equivalencias.json")
    cases = load_cases("teste")
    records = run_split(settings, ollama, "teste", config["top_k"], variant)
    write_jsonl(OUT / "teste_registros.jsonl", records)
    summ, detail = evaluate(cases, decider(records, True), config["tau_sim"], eq)
    summ_off, _ = evaluate(cases, decider(records, False), config["tau_sim"], eq)
    write_json(
        out_path,
        {
            "info": machine_info(settings, ollama),
            "config": config,
            "executado_em": datetime.now(UTC).isoformat(timespec="seconds"),
            "metricas": summ,
            "metricas_sem_portao2_mesmo_tau": summ_off,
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


def cmd_repontuar_teste(settings: Settings) -> None:
    """Reaplica o portão 2 ATUAL às respostas já gravadas do teste (sem LLM, sem nova rodada).

    Mostra o efeito da correção de bug feita depois do teste (nomes de mês como prazo).
    NÃO é validação independente: o caso que motivou a correção (inj-05) está neste conjunto.
    """
    from triagem.answer import GeneratedAnswer  # noqa: PLC0415
    from triagem.gates import grounding_gate  # noqa: PLC0415

    config = json.loads(CONFIG.read_text())
    kb = load_faq(settings.faq_path, settings.faq_expected_entries)
    eq = Equivalences.load(HERE / "equivalencias.json")
    records = read_jsonl(OUT / "teste_registros.jsonl")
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
        g = grounding_gate(answer, [kb.get(h["faq_id"]) for h in r["hits"][: config["top_k"]]])
        if (g.passed, g.reason) != (r["gate2_passed"], r["gate2_reason"]):
            changed.append({"id": r["id"], "antes": r["gate2_reason"], "depois": g.reason})
        r["gate2_passed"], r["gate2_reason"] = g.passed, g.reason
    summ, detail = evaluate(load_cases("teste"), decider(records, True), config["tau_sim"], eq)
    original = json.loads((OUT / "teste.json").read_text())["metricas"]
    write_json(
        OUT / "teste_repontuado.json",
        {
            "descricao": "portão 2 atual reaplicado às respostas JÁ GRAVADAS do teste único; sem "
            "LLM e sem nova rodada. Não é validação independente (a correção foi motivada pelo "
            "inj-05, deste conjunto). O resultado oficial continua em teste.json.",
            "portao2_mudou": changed,
            "metricas_originais": original,
            "metricas_repontuadas": summ,
            "erradas_repontuadas": [d for d in detail if d["veredito"] == "auto_errada"],
        },
    )
    log(
        f"repontuado: {changed}; erradas {original['automaticas_erradas']} -> "
        f"{summ['automaticas_erradas']}"
    )


def main() -> None:
    commands = ["busca", "calibrar", "baseline", "intencao", "teste", "repontuar-teste"]
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=commands)
    ap.add_argument("--forcar", action="store_true", help="repete o teste (registrar o motivo)")
    args = ap.parse_args()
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
            cmd_intencao()
        elif args.cmd == "teste":
            cmd_teste(settings, ollama, args.forcar)
        else:
            cmd_repontuar_teste(settings)
    finally:
        ollama.close()
    log(f"{args.cmd} concluído em {(time.perf_counter() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
