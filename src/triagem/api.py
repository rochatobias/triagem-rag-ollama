"""API FastAPI: POST /triage, GET /escalations, GET /health e a página de demonstração."""

from __future__ import annotations

import threading
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from triagem.config import ROOT, Settings, get_settings
from triagem.factory import build_pipeline, make_client
from triagem.ollama_client import OllamaClient, OllamaError, OllamaUnavailableError
from triagem.pipeline import Pipeline, Trace
from triagem.store import Store

WEB_DIR = ROOT / "web"
# Limite do corpo, acima do max_message_chars do pipeline: mensagens longas chegam ao
# pipeline e são escaladas com motivo "mensagem_longa"; só o abuso é recusado aqui.
MAX_BODY_CHARS = 20_000


class TriageRequest(BaseModel):
    mensagem: str = Field(..., max_length=MAX_BODY_CHARS, description="Texto do cliente")


class State:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.client: OllamaClient = make_client(settings)
        self.store = Store(settings.db_path)
        self._pipeline: Pipeline | None = None
        self._lock = threading.Lock()

    def pipeline(self) -> Pipeline:
        with self._lock:
            if self._pipeline is None:
                self._pipeline = build_pipeline(self.settings, self.client)
            return self._pipeline

    def warmup(self) -> None:
        """Carrega índice e modelos em segundo plano, para a 1ª mensagem não pagar a carga."""
        try:
            pipeline = self.pipeline()
            pipeline.triage("oi")
        except OllamaError:
            pass  # /health mostra o problema; a UI mostra o estado de erro


state: State | None = None


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    global state
    state = State(get_settings())
    threading.Thread(target=state.warmup, daemon=True).start()
    yield
    state.client.close()


app = FastAPI(title="Triagem RabbITech", version="0.1.0", lifespan=lifespan)


def _state() -> State:
    if state is None:
        raise HTTPException(503, "aplicação iniciando")
    return state


@app.post("/triage", response_model=Trace)
def triage(req: TriageRequest) -> Trace:
    st = _state()
    try:
        trace = st.pipeline().triage(req.mensagem)
    except OllamaUnavailableError as exc:
        raise HTTPException(
            503, f"Ollama indisponível: o modelo local não está no ar ({exc})."
        ) from exc
    except OllamaError as exc:
        raise HTTPException(502, f"Erro ao consultar o modelo local: {exc}") from exc
    st.store.record(trace)
    return trace


@app.get("/escalations")
def escalations(limit: int = Query(50, ge=1, le=500)) -> list[dict[str, Any]]:
    return _state().store.escalations(limit)


@app.get("/health")
def health() -> dict[str, Any]:
    st = _state()
    s = st.settings
    config = {
        "gen_model": s.gen_model,
        "embed_model": s.embed_model,
        "top_k": s.top_k,
        "tau_sim": s.tau_sim,
        "num_ctx": s.num_ctx,
        "num_thread": s.num_thread,
        "judge_enabled": s.judge_enabled,
    }
    try:
        info = st.client.health()
    except OllamaError as exc:
        return {"status": "degradado", "ollama": None, "erro": str(exc), "config": config}
    missing = [m for m in (s.gen_model, s.embed_model) if m not in info["models"]]
    return {
        "status": "ok" if not missing else "degradado",
        "ollama": info["version"],
        "modelos_ausentes": missing,
        "config": config,
    }


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(WEB_DIR / "index.html")


if Path(WEB_DIR / "static").is_dir():
    app.mount("/static", StaticFiles(directory=WEB_DIR / "static"), name="static")
