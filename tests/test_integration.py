"""Testes de integração: exigem o Ollama no ar (`make up`). Rodar com `pytest -m integration`."""

from __future__ import annotations

import pytest

from triagem.config import Settings
from triagem.factory import build_pipeline, make_client
from triagem.ollama_client import OllamaError

pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def pipeline():
    settings = Settings()
    client = make_client(settings)
    try:
        client.health()
    except OllamaError:
        pytest.fail("Ollama indisponível: rode `docker compose up -d`")
    yield build_pipeline(settings, client)
    client.close()


def test_models_present():
    settings = Settings()
    client = make_client(settings)
    models = client.health()["models"]
    assert settings.gen_model in models and settings.embed_model in models


def test_faq_question_end_to_end(pipeline):
    # force_generation: o teste verifica a mecânica da geração, independente do limiar.
    t = pipeline.triage("como eu faço pra redefinir a minha senha?", force_generation=True)
    assert t.intent == "duvida_faq"
    assert "faq-01" in [h.faq_id for h in t.hits]
    assert t.generation is not None and t.generation["valido"]
    gen = next(s for s in t.stages if s.stage == "geracao")
    assert gen.llm["prompt_eval_count"] > 0 and gen.llm["eval_count"] > 0


def test_human_request_single_pass(pipeline):
    t = pipeline.triage("quero falar com um atendente humano agora")
    assert t.decision.value == "escalar" and t.llm_calls == 1
