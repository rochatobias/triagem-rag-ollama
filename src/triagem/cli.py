"""CLI: `python -m triagem ask "mensagem"` imprime o trace de forma legível."""

from __future__ import annotations

import argparse
import sys

from triagem.config import get_settings
from triagem.factory import build_pipeline, make_client
from triagem.ollama_client import OllamaError
from triagem.pipeline import Trace
from triagem.store import Store


def _fmt_ms(ms: float) -> str:
    return f"{ms / 1000:.2f}s" if ms >= 1000 else f"{ms:.0f}ms"


def render(trace: Trace) -> str:
    out: list[str] = []
    marker = (
        "RESPOSTA AUTOMÁTICA" if trace.decision.value == "responder" else "ESCALADO PARA HUMANO"
    )
    out.append(f"=== {marker} ===  (motivo: {trace.reason})")
    out.append(f"mensagem (mascarada): {trace.message_masked}")
    out.append(f"intenção: {trace.intent}  [entrada: {trace.input_status}]")
    if trace.hits:
        out.append("busca (top-k, cosseno):")
        for h in trace.hits:
            out.append(f"  {h.rank}. {h.faq_id}  {h.score:.4f}  {h.question}")
    for g in trace.gates:
        status = "PASSOU" if g.passed else f"FALHOU ({g.reason})"
        out.append(f"portão {g.name}: {status}  {g.details}")
    if trace.priority:
        out.append("PRIORIDADE: incidente crítico")
    if trace.attendant_note:
        out.append(f"nota ao atendente: {trace.attendant_note}")
    out.append(f"\nresposta ao cliente:\n  {trace.reply}")
    if trace.faq_ids_used:
        out.append(f"fontes: {', '.join(trace.faq_ids_used)}")
    out.append("\ntempos por estágio:")
    for st in trace.stages:
        extra = ""
        if st.llm and st.llm.get("eval_count") is not None:
            extra = (
                f"  (prompt {st.llm['prompt_eval_count']} tok, saída {st.llm['eval_count']} tok,"
                f" carga {_fmt_ms(st.llm['load_ms'] or 0)})"
            )
        out.append(f"  {st.stage:<10} {_fmt_ms(st.wall_ms):>8}{extra}")
    out.append(f"  {'total':<10} {_fmt_ms(trace.total_ms):>8}  chamadas LLM: {trace.llm_calls}")
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="triagem")
    sub = parser.add_subparsers(dest="cmd", required=True)
    ask = sub.add_parser("ask", help="tria uma mensagem e imprime o trace")
    ask.add_argument("mensagem")
    ask.add_argument("--json", action="store_true", help="imprime o trace em JSON")
    ask.add_argument("--no-store", action="store_true", help="não grava no SQLite")
    args = parser.parse_args(argv)

    settings = get_settings()
    client = make_client(settings)
    try:
        pipeline = build_pipeline(settings, client)
        trace = pipeline.triage(args.mensagem)
    except OllamaError as exc:
        print(f"erro: {exc}. O Ollama está no ar? (docker compose up -d)", file=sys.stderr)
        return 2
    finally:
        client.close()
    if not args.no_store:
        Store(settings.db_path).record(trace)
    print(trace.model_dump_json(indent=2) if args.json else render(trace))
    return 0
