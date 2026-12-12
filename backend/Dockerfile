FROM python:3.12-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev

COPY app ./app
COPY knowledge ./knowledge
RUN useradd --create-home --uid 10001 vesper && mkdir -p /app/data && chown vesper /app/data
USER vesper

ENV PATH="/app/.venv/bin:$PATH" DATABASE_PATH=/app/data/vesper.db \
    RAG_CHROMA_PATH=/app/data/chroma RAG_MODEL_CACHE=/app/data/models
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s CMD python -c "import urllib.request,sys; urllib.request.urlopen('http://localhost:8000/health'); sys.exit(0)"
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--proxy-headers"]
