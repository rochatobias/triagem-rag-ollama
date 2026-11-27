SHELL := /bin/bash
UV ?= $(shell command -v uv 2>/dev/null || echo $(HOME)/.local/bin/uv)
COMPOSE ?= docker compose

.PHONY: help setup up down test test-integration lint eval latencia demo dev

help: ## lista os alvos
	@grep -E '^[a-z-]+:.*## ' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  %-18s %s\n", $$1, $$2}'

setup: ## instala Python 3.12 + dependências (uv) e cria .env
	$(UV) python install 3.12
	$(UV) sync
	@test -f .env || cp .env.example .env

up: ## sobe o Ollama (127.0.0.1:11434) e baixa os modelos que faltarem
	$(COMPOSE) up -d ollama
	./scripts/pull-models.sh

down: ## derruba os containers (o volume com os modelos é mantido)
	$(COMPOSE) down

test: ## testes unitários (sem Ollama)
	$(UV) run pytest -q

test-integration: ## testes de integração (exigem o Ollama no ar)
	$(UV) run pytest -q -m integration

lint: ## ruff (lint + formatação)
	$(UV) run ruff check .
	$(UV) run ruff format --check .

eval: ## avaliação completa: embeddings, calibração (k=1,2,3), baseline, intenção, teste único
	$(UV) run python eval/run_eval.py busca
	$(UV) run python eval/run_eval.py calibrar
	$(UV) run python eval/run_eval.py baseline
	$(UV) run python eval/run_eval.py intencao
	$(UV) run python eval/run_eval.py teste
	$(UV) run python eval/run_eval.py repontuar-teste
	$(UV) run python scripts/medir_pipeline.py

latencia: ## mede só a latência fria/quente do pipeline
	$(UV) run python scripts/medir_pipeline.py

demo: ## sobe Ollama + app em containers; abra http://127.0.0.1:8000
	$(COMPOSE) up -d --build ollama app
	./scripts/pull-models.sh
	@echo "Abra http://127.0.0.1:8000 (a 1a resposta pode levar ~30 s: carga do modelo)"

dev: ## roda o app localmente (uvicorn) contra o Ollama do compose
	$(UV) run uvicorn triagem.api:app --host 127.0.0.1 --port 8000
