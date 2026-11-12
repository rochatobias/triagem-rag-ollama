"""Mede a latência fria vs. quente do Ollama (geração e embedding).

Usa só a biblioteca padrão. Os tempos e as contagens de tokens vêm dos campos que o próprio
Ollama devolve (durações em ns; ver docs/api.md do Ollama). Também mede o tempo de parede
do lado do cliente.

Uso: python3 scripts/medir_ollama.py [--warm-runs 5] [--out eval/resultados/ambiente_latencia.json]
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import time
import urllib.request
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434")
GEN_MODEL = os.environ.get("GEN_MODEL", "llama3.1:8b")
EMBED_MODEL = os.environ.get("EMBED_MODEL", "nomic-embed-text:v1.5")

# Prompt sintético e curto, parecido com uma pergunta de suporte.
GEN_PROMPT = "Responda em uma frase, em português: como redefinir a senha de um sistema web?"
EMBED_INPUT = "search_query: esqueci minha senha e o link não chegou"
NS = 1e9
FIELDS = (
    "total_duration",
    "load_duration",
    "prompt_eval_count",
    "prompt_eval_duration",
    "eval_count",
    "eval_duration",
)


def post(
    path: str, payload: dict[str, Any], timeout: float = 600.0
) -> tuple[dict[str, Any], float]:
    req = urllib.request.Request(
        f"{OLLAMA_URL}{path}",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    start = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = json.loads(resp.read())
    return body, time.perf_counter() - start


def unload(model: str, endpoint: str) -> None:
    if endpoint == "generate":
        post("/api/generate", {"model": model, "keep_alive": 0})
    else:
        post("/api/embed", {"model": model, "input": "x", "keep_alive": 0})
    time.sleep(2)


def gen_call(options: dict[str, Any]) -> dict[str, Any]:
    body, wall = post(
        "/api/generate",
        {"model": GEN_MODEL, "prompt": GEN_PROMPT, "stream": False, "options": options},
    )
    rec = {k: body.get(k) for k in FIELDS}
    rec["wall_s"] = round(wall, 3)
    if body.get("eval_count") and body.get("eval_duration"):
        rec["tokens_per_s"] = round(body["eval_count"] / body["eval_duration"] * NS, 2)
    if body.get("prompt_eval_count") and body.get("prompt_eval_duration"):
        rec["prompt_tokens_per_s"] = round(
            body["prompt_eval_count"] / body["prompt_eval_duration"] * NS, 2
        )
    rec["response"] = body.get("response", "")
    return rec


def embed_call() -> dict[str, Any]:
    body, wall = post("/api/embed", {"model": EMBED_MODEL, "input": EMBED_INPUT})
    rec = {k: body.get(k) for k in ("total_duration", "load_duration", "prompt_eval_count")}
    rec["wall_s"] = round(wall, 3)
    rec["dim"] = len(body["embeddings"][0])
    return rec


def summarize(runs: list[dict[str, Any]], key: str) -> dict[str, float] | None:
    vals = [r[key] for r in runs if r.get(key) is not None]
    if not vals:
        return None
    return {"min": min(vals), "median": statistics.median(vals), "max": max(vals)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--warm-runs", type=int, default=5)
    ap.add_argument("--out", default="eval/resultados/ambiente_latencia.json")
    args = ap.parse_args()

    # Opções fixas para reprodutibilidade; num_ctx explícito (padrão documentado do Ollama: 4096).
    options = {"temperature": 0, "seed": 42, "num_ctx": 4096, "num_predict": 64}

    with urllib.request.urlopen(f"{OLLAMA_URL}/api/version", timeout=10) as r:
        version = json.loads(r.read()).get("version")

    print(f"Ollama {version} | gen={GEN_MODEL} | embed={EMBED_MODEL}")
    unload(GEN_MODEL, "generate")
    gen_cold = gen_call(options)
    print(f"gen fria: {gen_cold['wall_s']}s (load {gen_cold['load_duration'] / NS:.2f}s)")
    gen_warm = [gen_call(options) for _ in range(args.warm_runs)]
    print(f"gen quente: {[r['wall_s'] for r in gen_warm]}")

    unload(EMBED_MODEL, "embed")
    emb_cold = embed_call()
    print(f"embed frio: {emb_cold['wall_s']}s")
    emb_warm = [embed_call() for _ in range(args.warm_runs)]
    print(f"embed quente: {[r['wall_s'] for r in emb_warm]}")

    result = {
        "measured_at": datetime.now(UTC).isoformat(),
        "ollama_version": version,
        "host": {"machine": platform.machine(), "cpus": os.cpu_count()},
        "gen_model": GEN_MODEL,
        "embed_model": EMBED_MODEL,
        "gen_options": options,
        "gen_prompt": GEN_PROMPT,
        "generate": {
            "cold": gen_cold,
            "warm_runs": gen_warm,
            "warm_summary": {
                k: summarize(gen_warm, k)
                for k in ("wall_s", "tokens_per_s", "prompt_tokens_per_s", "eval_count")
            },
        },
        "embed": {
            "cold": emb_cold,
            "warm_runs": emb_warm,
            "warm_summary": {"wall_s": summarize(emb_warm, "wall_s")},
        },
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(f"salvo em {out}")


if __name__ == "__main__":
    main()
