# model-service: FastAPI container hosting the models
# Build context must be the repo root:
#   docker build -f build/model-service/Dockerfile -t model-service .
# Build args mirror the .env variables (compose passes them automatically):
#   PYTORCH_BUILD=cpu|gpu selects the torch wheel variant
#   IN_MEMORY_DATA=chunk|full, DEVICE=cpu|cuda become runtime defaults

FROM python:3.11.17-slim

ARG PYTORCH_BUILD=cpu
ARG IN_MEMORY_DATA=chunk
ARG DEVICE=cpu

RUN apt-get update && \
    apt-get install -y --no-install-recommends git build-essential && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY project_package /app/project_package
COPY build/model-service/requirements-*.txt /app/
# uv installs deps much faster than pip; pinned, bump deliberately
COPY --from=ghcr.io/astral-sh/uv:0.14.0 /uv /usr/local/bin/uv
# torch/torchvision pins live in requirements-cpu.txt / requirements-gpu.txt;
# PYTORCH_BUILD (from .env) selects which one gets installed.
# unsafe-best-match = pip's default multi-index behavior: uv's default
# first-index strategy refuses PyPI versions when the torch index mirrors a
# package at a different version (e.g. tqdm). Both indexes are trusted.
RUN if [ "$PYTORCH_BUILD" = "gpu" ]; then \
        uv pip install --system --no-cache --index-strategy unsafe-best-match -r /app/requirements-gpu.txt; \
    else \
        uv pip install --system --no-cache --index-strategy unsafe-best-match -r /app/requirements-cpu.txt; \
    fi

COPY service_app /app/service_app

ENV ROOT_DIRECTORY=/app \
    NTLK_DATA_PATH=/data/nltk_data \
    FLASHRANK_PATH=/data/model/flashrank_models \
    EMBEDDING_PATH=/data/model/embedding_cache \
    IN_MEMORY_DATA=${IN_MEMORY_DATA} \
    DEVICE=${DEVICE}

EXPOSE 8001

CMD ["python", "-m", "service_app.main"]