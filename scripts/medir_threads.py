"""Mede a vazão de leitura de prompt e de geração do LLM em função de `num_thread`.

Cada chamada usa um prompt único (um nonce no início) para impedir o reaproveitamento do
cache de prompt do Ollama. A primeira chamada de cada configuração é descartada: trocar
`num_thread` recarrega o modelo. Os valores vêm dos campos do Ollama (`*_count`, `*_duration`).

Uso: uv run python scripts/medir_threads.py [--threads 2 4 6 8] [--runs 3]
"""

from __future__ import annotations

import argparse
import json
import statistics
import uuid
from pathlib import Path

from triagem.config import get_settings
from triagem.factory import make_client
from triagem.kb import load_faq


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, nargs="+", default=[2, 4, 6, 8])
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--out", default="eval/resultados/threads.json")
    args = ap.parse_args()

    settings = get_settings()
    client = make_client(settings)
    kb = load_faq(settings.faq_path)
    # Prompt de tamanho realista: 3 trechos do FAQ (como no k=3) + pedido de resumo.
    context = "\n".join(c.text for c in kb.chunks[3:6])

    results = []
    for n in args.threads:
        options = {
            "temperature": 0,
            "seed": 42,
            "num_ctx": 4096,
            "num_predict": 48,
            "num_thread": n,
        }
        runs = []
        for i in range(args.runs + 1):
            prompt = f"[{uuid.uuid4().hex}] Resuma em uma frase:\n{context}"
            r = client.chat(
                settings.gen_model, [{"role": "user", "content": prompt}], options=options
            )
            m = r.metrics
            if i == 0:
                continue  # aquecimento / recarga
            uncached = (m.prompt_eval_count or 0) - (m.prompt_eval_cached_count or 0)
            runs.append(
                {
                    "prompt_eval_count": m.prompt_eval_count,
                    "prompt_eval_cached_count": m.prompt_eval_cached_count,
                    "prompt_tok_s": round(uncached / (m.prompt_eval_ms or 1) * 1000, 2),
                    "eval_count": m.eval_count,
                    "gen_tok_s": round((m.eval_count or 0) / (m.eval_ms or 1) * 1000, 2),
                    "wall_ms": m.wall_ms,
                }
            )
        row = {
            "num_thread": n,
            "prompt_tok_s_median": statistics.median(r["prompt_tok_s"] for r in runs),
            "gen_tok_s_median": statistics.median(r["gen_tok_s"] for r in runs),
            "runs": runs,
        }
        print(
            f"num_thread={n}: leitura {row['prompt_tok_s_median']} tok/s, "
            f"geração {row['gen_tok_s_median']} tok/s"
        )
        results.append(row)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps({"gen_model": settings.gen_model, "results": results}, indent=2) + "\n"
    )
    print(f"salvo em {out}")


if __name__ == "__main__":
    main()
