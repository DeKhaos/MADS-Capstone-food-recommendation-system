# Thin Dash UI container: renders only, delegates all model/data compute to the
# model-service. Build context must be the repo root:
#   docker build -f build/ui/Dockerfile -t ui .
FROM python:3.11.17-slim

WORKDIR /app

COPY dash_app /app/dash_app
COPY project_package /app/project_package
COPY build/ui/requirements.txt /app/requirements.txt
# The thin UI reads data/processed/ui_feature_constraints.csv at render time
# (project_package/dash_utilities/filters.py, modals.py); add it to image so
# container is self-contained in kubernetes mode, where the ui has no data volume.
COPY data/processed/ui_feature_constraints.csv /app/data/processed/
# uv installs deps much faster than pip; pinned, bump deliberately
COPY --from=ghcr.io/astral-sh/uv:0.14.0 /uv /usr/local/bin/uv
RUN uv pip install --system --no-cache -r requirements.txt

# ROOT_DIRECTORY points at the mounted ui_feature_constraints.csv (data volume)
ENV ROOT_DIRECTORY=/app \
    MODEL_SERVICE_URL=http://model-service:8001

EXPOSE 8080

# gunicorn serves the Flask app (server = app.server in dash_app/app.py) with
# pre-fork workers. --timeout must stay above model_client._TIMEOUT (120s) or
# slow /recommend proxy calls get their worker killed mid-request.
CMD ["gunicorn", "--bind", "0.0.0.0:8080", "--workers", "2", "--timeout", "150", "dash_app.app:server"]