from __future__ import annotations

import pytest
from fakes import FakeClient, scripted
from fastapi.testclient import TestClient

from triagem import api
from triagem.index import EmbeddingVariant, VectorIndex
from triagem.ollama_client import OllamaUnavailableError
from triagem.pipeline import Pipeline
from triagem.store import Store

GOOD = {
    "suficiente": True,
    "faq_ids_usados": ["faq-01"],
    "resposta": "Clique em Esqueci minha senha; o link chega em até 5 minutos.",
}


class FakeState:
    def __init__(self, settings, kb, handler, health=None):
        self.settings = settings
        self.client = FakeClient(handler)
        index, _ = VectorIndex.build(self.client, "m", kb, EmbeddingVariant("question", False))
        self._pipeline = Pipeline(settings, self.client, kb, index)
        self.store = Store(settings.db_path)
        self.client.health = health or (  # type: ignore[method-assign]
            lambda: {"version": "x", "models": {settings.gen_model: "d", settings.embed_model: "d"}}
        )

    def pipeline(self):
        return self._pipeline


@pytest.fixture
def client_for(monkeypatch, settings, kb):
    def make(handler, health=None):
        monkeypatch.setattr(api, "state", FakeState(settings, kb, handler, health))
        return TestClient(api.app)

    return make


def test_triage_returns_trace_and_queues_escalation(client_for):
    c = client_for(scripted("pedido_humano"))
    r = c.post("/triage", json={"mensagem": "quero um atendente, email ana@exemplo.com"})
    assert r.status_code == 200
    body = r.json()
    assert body["decision"] == "escalar" and body["reason"] == "pedido_humano"
    assert "exemplo.com" not in body["message_masked"]
    queue = c.get("/escalations").json()
    assert len(queue) == 1 and queue[0]["request_id"] == body["request_id"]


def test_triage_auto_answer(client_for):
    c = client_for(scripted("duvida_faq", GOOD))
    body = c.post("/triage", json={"mensagem": "Como faço para redefinir minha senha?"}).json()
    assert body["decision"] == "responder" and body["reply"] == GOOD["resposta"]
    assert [h["faq_id"] for h in body["hits"]][:1] == ["faq-01"] and len(body["hits"]) == 3
    assert c.get("/escalations").json() == []


@pytest.mark.parametrize("payload", [{}, {"mensagem": 123}, {"mensagem": "x" * 20_001}])
def test_triage_validation_errors(client_for, payload):
    c = client_for(scripted("duvida_faq"))
    assert c.post("/triage", json=payload).status_code == 422


def test_triage_ollama_down_is_503(client_for):
    def down(*_):
        raise OllamaUnavailableError("conexão recusada")

    c = client_for(down)
    r = c.post("/triage", json={"mensagem": "oi, preciso de ajuda com a senha"})
    assert r.status_code == 503 and "Ollama indisponível" in r.json()["detail"]


def test_health_ok_and_degraded(client_for, settings):
    assert client_for(scripted("x")).get("/health").json()["status"] == "ok"

    def broken():
        raise OllamaUnavailableError("fora")

    body = client_for(scripted("x"), health=broken).get("/health").json()
    assert body["status"] == "degradado" and body["ollama"] is None


def test_index_page_is_served(client_for):
    r = client_for(scripted("x")).get("/")
    assert r.status_code == 200 and "text/html" in r.headers["content-type"]
