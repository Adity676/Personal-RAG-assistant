# Grounded RAG API + UI image
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_LINK_MODE=copy

WORKDIR /app

# Install uv for fast, reproducible installs.
RUN pip install --no-cache-dir uv

# Copy project metadata first for better layer caching.
COPY pyproject.toml uv.lock ./

# Install dependencies (CPU torch index is used only by the optional torch extra).
RUN uv sync --frozen --no-dev --extra ui

# Copy application source.
COPY src ./src
COPY ui ./ui
COPY eval ./eval
COPY scripts ./scripts

# Default command serves the API; the ui service overrides CMD.
EXPOSE 8000
CMD ["uv", "run", "uvicorn", "grounded_rag.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
