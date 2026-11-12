#!/usr/bin/env bash
# Espera o Ollama (docker compose) ficar saudável e baixa os modelos que faltarem.
# Os nomes vêm do .env (GEN_MODEL/EMBED_MODEL) ou dos padrões do projeto.
set -euo pipefail

cd "$(dirname "$0")/.."
if [[ -f .env ]]; then
  set -a; source .env; set +a
fi
GEN_MODEL="${GEN_MODEL:-llama3.1:8b}"
EMBED_MODEL="${EMBED_MODEL:-nomic-embed-text:v1.5}"
OLLAMA_URL="${OLLAMA_URL:-http://127.0.0.1:11434}"

for _ in $(seq 1 60); do
  curl -fsS "${OLLAMA_URL}/api/version" >/dev/null 2>&1 && break
  sleep 2
done
curl -fsS "${OLLAMA_URL}/api/version" >/dev/null || { echo "Ollama não respondeu em ${OLLAMA_URL}" >&2; exit 1; }

installed="$(docker compose exec -T ollama ollama list | awk 'NR>1 {print $1}')"
for model in "${GEN_MODEL}" "${EMBED_MODEL}"; do
  if grep -qx "${model}" <<<"${installed}"; then
    echo "modelo já presente: ${model}"
  else
    echo "baixando ${model}..."
    docker compose exec -T ollama ollama pull "${model}"
  fi
done
