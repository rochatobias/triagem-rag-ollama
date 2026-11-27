# Imagem do app de triagem. Build: dependências com uv (versão fixada); runtime enxuto,
# sem uv, sem compiladores, usuário não-root. Nenhuma chamada externa em tempo de execução:
# o app só fala com o Ollama (OLLAMA_URL), na rede interna do compose.
FROM ghcr.io/astral-sh/uv:0.13.8 AS uv

FROM python:3.12.12-slim AS build
COPY --from=uv /uv /bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never
WORKDIR /app
COPY pyproject.toml uv.lock .python-version ./
RUN uv sync --frozen --no-dev --no-install-project --python /usr/local/bin/python3
COPY src ./src
RUN uv sync --frozen --no-dev --python /usr/local/bin/python3

FROM python:3.12.12-slim
RUN useradd --uid 10001 --create-home --shell /usr/sbin/nologin app
WORKDIR /app
COPY --from=build /app/.venv /app/.venv
COPY src ./src
COPY input ./input
COPY web ./web
RUN mkdir -p /app/data && chown app:app /app/data
ENV PATH=/app/.venv/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    OLLAMA_URL=http://ollama:11434
USER app
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4)"
CMD ["uvicorn", "triagem.api:app", "--host", "0.0.0.0", "--port", "8000"]
