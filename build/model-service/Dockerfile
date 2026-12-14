# model-service: FastAPI container hosting the embedding model, FlashRank
# reranker, rectools SVD/LightFM models, torch ingredient classifier and the
# recipe datasets. Build context must be the repo root:
#   docker build -f build/model-service/Dockerfile -t model-service .
FROM python:3.11.17-slim

RUN apt-get update && \
    apt-get install -y --no-install-recommends git build-essential && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY project_package /app/project_package
COPY build/model-service/requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

COPY build/model-service/app /app/service

ENV ROOT_DIRECTORY=/app \
    NTLK_DATA_PATH=/data/nltk_data \
    FLASHRANK_PATH=/data/model/flashrank_models \
    EMBEDDING_PATH=/data/model/embedding_cache \
    IN_MEMORY_DATA=chunk \
    DEVICE=cpu

EXPOSE 8001

CMD ["python", "-m", "service.main"]