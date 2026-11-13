"""Cliente Ollama falso e determinístico para testes unitários."""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from collections.abc import Callable
from typing import Any

from triagem.ollama_client import CallMetrics, ChatResult, EmbedResult

DIM = 256


def _tokens(text: str) -> list[str]:
    text = unicodedata.normalize("NFKD", text.lower())
    text = "".join(c for c in text if not unicodedata.combining(c))
    text = re.sub(r"^search_(query|document): ", "", text)
    return re.findall(r"[a-z0-9]+", text)


def bag_of_words(text: str) -> list[float]:
    """Embedding determinístico: contagem de tokens em buckets por hash."""
    vec = [0.0] * DIM
    for tok in _tokens(text):
        vec[int(hashlib.md5(tok.encode()).hexdigest(), 16) % DIM] += 1.0
    return vec


ChatHandler = Callable[[str, list[dict[str, str]], dict[str, Any] | None], str]


class FakeClient:
    """`handler` recebe (modelo, mensagens, schema) e devolve o conteúdo da resposta."""

    def __init__(self, handler: ChatHandler):
        self.handler = handler
        self.chat_calls: list[dict[str, Any]] = []
        self.embed_calls: list[list[str]] = []

    def chat(
        self,
        model: str,
        messages: list[dict[str, str]],
        *,
        schema: dict[str, Any] | None = None,
        options: dict[str, Any] | None = None,
    ) -> ChatResult:
        self.chat_calls.append({"messages": messages, "schema": schema, "options": options})
        content = self.handler(model, messages, schema)
        metrics = CallMetrics(model, "chat", 1.0, prompt_eval_count=100, eval_count=10)
        return ChatResult(content, metrics, "stop")

    def embed(self, model: str, inputs: list[str]) -> EmbedResult:
        self.embed_calls.append(inputs)
        return EmbedResult([bag_of_words(t) for t in inputs], CallMetrics(model, "embed", 1.0))


def scripted(
    intent: str, answer: dict[str, Any] | None = None, judge: dict[str, Any] | None = None
) -> ChatHandler:
    """Handler: `intent` para o classificador, `answer` para a geração, `judge` para o juiz."""

    def handler(model: str, messages: list[dict[str, str]], schema: dict[str, Any] | None) -> str:
        assert schema is not None
        if "intencao" in schema["properties"]:
            return json.dumps({"intencao": intent})
        if "fiel" in schema["properties"]:
            return json.dumps(judge or {"fiel": True, "completa": True})
        return json.dumps(answer or {"suficiente": False, "faq_ids_usados": [], "resposta": ""})

    return handler
