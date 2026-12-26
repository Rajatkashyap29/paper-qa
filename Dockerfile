FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PQA_STORAGE_DIR=/data/api_store \
    PQA_EMBEDDING_MODEL=st-all-mpnet-base-v2 \
    PQA_RERANKER_MODEL=ncbi/MedCPT-Cross-Encoder \
    PQA_RERANKER_FALLBACK_MODEL=cross-encoder/ms-marco-MiniLM-L-6-v2 \
    PQA_RERANKER_LOCAL_ONLY=false \
    PQA_LLM_MODEL=openai/gpt-4o-mini \
    HF_HOME=/data/hf_cache

# System deps for curl healthcheck and building wheels if needed
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Install uv for fast reproducible installs
COPY --from=ghcr.io/astral-sh/uv:0.11.7 /uv /usr/local/bin/uv

WORKDIR /app

# Copy project metadata and local workspace packages first for layer caching
COPY pyproject.toml uv.lock README.md LICENSE ./
COPY packages ./packages
COPY src ./src

# Install paper-qa with local sentence-transformers, pymupdf, and FastAPI extras
RUN uv pip install --system --no-cache \
    -e ".[api,local,pymupdf]"

# Create persistent storage mount points
RUN mkdir -p /data/api_store /data/papers /data/hf_cache

VOLUME ["/data"]

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --start-period=20s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

CMD ["uvicorn", "paperqa.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
