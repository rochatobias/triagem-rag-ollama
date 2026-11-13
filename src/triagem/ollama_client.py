"""Cliente HTTP mínimo para o Ollama local (httpx).

Registra, por chamada, os campos de tempo e tokens que o próprio Ollama devolve
(durações em ns, convertidas para ms). Referência: docs/api.md do Ollama
(/api/chat com `format` = JSON schema; /api/embed com `input`).
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Protocol

import httpx

NS_PER_MS = 1_000_000


class OllamaError(RuntimeError):
    """Falha ao falar com o Ollama."""


class OllamaUnavailableError(OllamaError):
    """O Ollama não está acessível (container parado, porta errada etc.)."""


@dataclass
class CallMetrics:
    model: str
    endpoint: str
    wall_ms: float
    total_ms: float | None = None
    load_ms: float | None = None
    prompt_eval_count: int | None = None
    prompt_eval_cached_count: int | None = None
    prompt_eval_ms: float | None = None
    eval_count: int | None = None
    eval_ms: float | None = None
    from_cache: bool = False

    @classmethod
    def from_response(
        cls, model: str, endpoint: str, wall_ms: float, body: dict[str, Any]
    ) -> CallMetrics:
        def ms(key: str) -> float | None:
            v = body.get(key)
            return round(v / NS_PER_MS, 2) if isinstance(v, int | float) else None

        return cls(
            model=model,
            endpoint=endpoint,
            wall_ms=round(wall_ms, 2),
            total_ms=ms("total_duration"),
            load_ms=ms("load_duration"),
            prompt_eval_count=body.get("prompt_eval_count"),
            prompt_eval_cached_count=body.get("prompt_eval_cached_count"),
            prompt_eval_ms=ms("prompt_eval_duration"),
            eval_count=body.get("eval_count"),
            eval_ms=ms("eval_duration"),
        )


@dataclass
class ChatResult:
    content: str
    metrics: CallMetrics
    done_reason: str | None = None


@dataclass
class EmbedResult:
    vectors: list[list[float]]
    metrics: CallMetrics


class LLMClient(Protocol):
    def chat(
        self,
        model: str,
        messages: list[dict[str, str]],
        *,
        schema: dict[str, Any] | None = None,
        options: dict[str, Any] | None = None,
    ) -> ChatResult: ...

    def embed(self, model: str, inputs: list[str]) -> EmbedResult: ...


class OllamaClient:
    def __init__(self, base_url: str, *, timeout_s: float = 300.0, keep_alive: str = "30m") -> None:
        # trust_env=False: ignora variáveis de proxy; o tráfego fica no loopback.
        self._http = httpx.Client(base_url=base_url, timeout=timeout_s, trust_env=False)
        self.keep_alive = keep_alive

    def close(self) -> None:
        self._http.close()

    def _post(self, path: str, payload: dict[str, Any]) -> tuple[dict[str, Any], float]:
        start = time.perf_counter()
        try:
            resp = self._http.post(path, json=payload)
        except httpx.ConnectError as exc:
            raise OllamaUnavailableError(f"Ollama indisponível em {self._http.base_url}") from exc
        except httpx.TimeoutException as exc:
            raise OllamaError(f"Tempo esgotado em {path}") from exc
        wall_ms = (time.perf_counter() - start) * 1000
        if resp.status_code != 200:
            raise OllamaError(f"{path} respondeu {resp.status_code}: {resp.text[:300]}")
        return resp.json(), wall_ms

    def chat(
        self,
        model: str,
        messages: list[dict[str, str]],
        *,
        schema: dict[str, Any] | None = None,
        options: dict[str, Any] | None = None,
    ) -> ChatResult:
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "stream": False,
            "keep_alive": self.keep_alive,
            "options": options or {},
        }
        if schema is not None:
            payload["format"] = schema
        body, wall_ms = self._post("/api/chat", payload)
        return ChatResult(
            content=body.get("message", {}).get("content", ""),
            metrics=CallMetrics.from_response(model, "chat", wall_ms, body),
            done_reason=body.get("done_reason"),
        )

    def embed(self, model: str, inputs: list[str]) -> EmbedResult:
        payload = {"model": model, "input": inputs, "keep_alive": self.keep_alive}
        body, wall_ms = self._post("/api/embed", payload)
        return EmbedResult(
            vectors=body["embeddings"],
            metrics=CallMetrics.from_response(model, "embed", wall_ms, body),
        )

    def unload(self, model: str, *, embedding: bool = False) -> None:
        if embedding:
            self._post("/api/embed", {"model": model, "input": "x", "keep_alive": 0})
        else:
            self._post("/api/generate", {"model": model, "keep_alive": 0})

    def health(self) -> dict[str, Any]:
        try:
            version = self._http.get("/api/version").json()
            tags = self._http.get("/api/tags").json()
        except httpx.HTTPError as exc:
            raise OllamaUnavailableError(f"Ollama indisponível em {self._http.base_url}") from exc
        return {
            "version": version.get("version"),
            "models": {m["name"]: m["digest"] for m in tags.get("models", [])},
        }

    def model_digest(self, model: str) -> str:
        models = self.health()["models"]
        if model not in models:
            raise OllamaError(f"modelo {model!r} não encontrado no Ollama (rode o pull)")
        return str(models[model])


class CachedClient:
    """Envolve um cliente e guarda as saídas do chat em disco.

    Chave = sha256(modelo + digest + mensagens + schema + options). Usado no eval para
    varrer limiares e portões sem reexecutar o LLM (decisão do Checkpoint 1). As métricas
    guardadas são as da execução original, marcadas com `from_cache=True`.
    """

    def __init__(self, inner: LLMClient, cache_dir: Path, digests: dict[str, str]) -> None:
        self.inner = inner
        self.cache_dir = cache_dir
        self.digests = digests
        self.hits = 0
        self.misses = 0
        cache_dir.mkdir(parents=True, exist_ok=True)

    def _key(self, model: str, payload: dict[str, Any]) -> str:
        raw = json.dumps(
            {"model": model, "digest": self.digests.get(model, ""), **payload},
            sort_keys=True,
            ensure_ascii=False,
        )
        return hashlib.sha256(raw.encode()).hexdigest()

    def is_cached(
        self,
        model: str,
        messages: list[dict[str, str]],
        schema: dict[str, Any] | None,
        options: dict[str, Any] | None,
    ) -> bool:
        key = self._key(model, {"messages": messages, "schema": schema, "options": options})
        return (self.cache_dir / f"{key}.json").exists()

    def chat(
        self,
        model: str,
        messages: list[dict[str, str]],
        *,
        schema: dict[str, Any] | None = None,
        options: dict[str, Any] | None = None,
    ) -> ChatResult:
        key = self._key(model, {"messages": messages, "schema": schema, "options": options})
        path = self.cache_dir / f"{key}.json"
        if path.exists():
            data = json.loads(path.read_text())
            self.hits += 1
            metrics = CallMetrics(**{**data["metrics"], "from_cache": True})
            return ChatResult(data["content"], metrics, data.get("done_reason"))
        result = self.inner.chat(model, messages, schema=schema, options=options)
        self.misses += 1
        path.write_text(
            json.dumps(
                {
                    "content": result.content,
                    "done_reason": result.done_reason,
                    "metrics": asdict(result.metrics),
                },
                ensure_ascii=False,
            )
        )
        return result

    def embed(self, model: str, inputs: list[str]) -> EmbedResult:
        return self.inner.embed(model, inputs)
