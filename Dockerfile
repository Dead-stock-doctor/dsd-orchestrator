# Build context is the repo root: docker build -f services/orchestrator/Dockerfile .
FROM python:3.12-slim
COPY --from=ghcr.io/astral-sh/uv:0.14 /uv /uvx /bin/
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never PYTHONUNBUFFERED=1
WORKDIR /repo
COPY . .
RUN uv sync --frozen --no-dev --package dsd-orchestrator
WORKDIR /repo/services/orchestrator
EXPOSE 8010
CMD ["/repo/.venv/bin/uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8010"]
