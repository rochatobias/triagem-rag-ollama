"""Monta o pipeline real a partir da configuração (usado por CLI, API e eval)."""

from __future__ import annotations

from triagem.config import Settings
from triagem.index import EmbeddingVariant, load_or_build
from triagem.kb import load_faq
from triagem.ollama_client import LLMClient, OllamaClient
from triagem.pipeline import Pipeline


def make_client(settings: Settings) -> OllamaClient:
    return OllamaClient(
        settings.ollama_url, timeout_s=settings.request_timeout_s, keep_alive=settings.keep_alive
    )


def build_pipeline(
    settings: Settings, ollama: OllamaClient, client: LLMClient | None = None
) -> Pipeline:
    """`ollama` fornece os digests dos modelos; `client` (opcional) pode ser um CachedClient."""
    kb = load_faq(settings.faq_path, settings.faq_expected_entries)
    variant = EmbeddingVariant(settings.embed_content, settings.embed_use_prefix)
    digest = ollama.model_digest(settings.embed_model)
    index = load_or_build(
        client or ollama, settings.embed_model, digest, kb, variant, settings.index_dir
    )
    return Pipeline(settings, client or ollama, kb, index)
