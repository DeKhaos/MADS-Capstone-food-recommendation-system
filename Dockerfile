# Legacy single-container image (all services in 1 container).
# Build args mirror the .env variables; use `make docker-build` which reads .env,
# or pass them manually:
#   docker build --build-arg PYTORCH_BUILD=gpu --build-arg DEVICE=cuda -t capstone_image .
FROM python:3.11.17

ARG PYTORCH_BUILD=cpu
ARG DEVICE=cpu
ARG IN_MEMORY_DATA=chunk

WORKDIR /app

RUN apt-get update && \
    apt-get install -y git && \
    rm -rf /var/lib/apt/lists/*

COPY --parents project_package dash_app /app/
COPY pyproject.toml README.md LICENSE setup.cfg /app/
# torch/torchvision pins live in requirements-cpu.txt / requirements-gpu.txt;
# PYTORCH_BUILD (from .env) selects which one gets installed.
# unsafe-best-match = pip's default multi-index behavior: uv's default
# first-index strategy refuses PyPI versions when the torch index mirrors a
# package at a different version (e.g. tqdm). Both indexes are trusted.
COPY requirements*.txt /app/
# uv installs deps much faster than pip; pinned, bump deliberately
COPY --from=ghcr.io/astral-sh/uv:0.14.0 /uv /usr/local/bin/uv
RUN if [ "$PYTORCH_BUILD" = "gpu" ]; then \
        uv pip install --system --no-cache --index-strategy unsafe-best-match -r /app/requirements-gpu.txt; \
    else \
        uv pip install --system --no-cache --index-strategy unsafe-best-match -r /app/requirements-cpu.txt; \
    fi

RUN ["mkdir", "-p","/data/model"]

ENV NTLK_DATA_PATH=/data/nltk_data \
    FLASHRANK_PATH=/data/model/flashrank_models \
    EMBEDDING_PATH=/data/model/embedding_cache \
    IN_MEMORY_DATA=${IN_MEMORY_DATA} \
    DEVICE=${DEVICE}

EXPOSE 8080

ENTRYPOINT ["python","-m","dash_app.app"]
