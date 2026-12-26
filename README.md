<h1 align="center">
  <img src="references/readme_banner.svg" alt="Food Recipe Recommendation System" width="800">
</h1>

<div align="center">

**Find your next meal — recipe recommendations with semantic search, reranked filtering & computer vision.**

[![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.8-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org)
[![Dash](https://img.shields.io/badge/Dash-4.0-1F77B4?style=flat-square)](https://dash.plotly.com)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.168-009688?style=flat-square&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)
[![Chroma](https://img.shields.io/badge/Chroma-vector%20store-555555?style=flat-square)](https://www.trychroma.com)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)](https://scikit-learn.org)
[![Docker](https://img.shields.io/badge/Docker-compose-2496ED?style=flat-square&logo=docker&logoColor=white)](https://www.docker.com)
[![Kubernetes](https://img.shields.io/badge/Kubernetes-Helm-326CE5?style=flat-square&logo=kubernetes&logoColor=white)](https://helm.sh)
[![License](https://img.shields.io/github/license/DeKhaos/MADS-Capstone-food-recommendation-system?style=flat-square&color=6E7781)](LICENSE)

</div>

## Table of Contents
- [About this project](#about-this-project)
- [What you can do](#what-you-can-do)
- [Getting started](#getting-started)
    - [Environment Setup](#environment-setup)
    - [Data & models access](#data--models-access)
    - [Credentials & configuration](#credentials--configuration)
    - [UI initialization](#ui-initialization)
    - [Containerized services](#containerized-services)
    - [Kubernetes (Helm)](#kubernetes-helm)
    - [Legacy Docker single-container](#legacy-docker-single-container)
- [Support materials](#support-materials)
    - [Image multiclassification](#image-multiclassification)
    - [Recommendation models](#recommendation-models)
    - [AWS Bedrock feature engineering](#aws-bedrock-feature-engineering)
- [Project Organization](#project-organization)
- [Contributors](#contributors)

## About this project

A food recipe recommendation system built to help users find matching recipes based on search criteria. It supports long-term and short-term preferences through a query-modification technique, and the UI supports a wide range of filter criteria and different recommendation models.

## What you can do

- 🔍 **Semantic recipe search** — find recipes with natural-language queries via Chroma vector search
- 📷 **Search by ingredient image** — classify ingredients in photo with a PyTorch model and discover recipes that use it
- 🧠 **Long- & short-term preferences** — the query-modification technique adapts suggestions to both your recent and lasting taste
- 🎯 **Multiple recommendation models** — BM25, SVD, or LightFM for recommendation , reranked with FlashRank
- 🐳 **Runs anywhere** — local Python, Docker Compose (CPU or GPU), or Kubernetes/Helm (single-node kind or a multi-node cluster)

![Food recipe recommendation system](references/readme_image.JPG)

## Getting started

This project requires `pip` and the `make` command to work. It runs stable on Python 3.11.

### Environment Setup

Create the virtual environment in the main directory.

```
python -m venv venv
```

Activate the virtual environment

```
source venv/bin/activate
```

From the main directory, the users can install the package requirements using the PIP command. `requirements.txt` deliberately excludes `torch` — install the CPU or GPU torch variant on top of it, since pip can't detect your machine's CUDA version upfront:

```
pip install -r requirements-cpu.txt   # CPU-only machines
# or
pip install -r requirements-gpu.txt   # CUDA machines (torch==2.8.0+cu129)
```

or use the Makefile command, which also creates the `.env` variables from the template (`PYTORCH_BUILD=cpu|gpu` in `.env` selects the torch wheels, default `cpu`):

```
make setup
```

If you need a different torch/CUDA build than the pinned one, install it yourself, e.g. `pip install torch --index-url https://download.pytorch.org/whl/cu126`.

### Data & models access

The data we used for this project is a combination of two datasets which are available for download from Kaggle.

- [Food.com - Recipes and Reviews](https://www.kaggle.com/datasets/irkaal/foodcom-recipes-and-reviews)
- [foodRecSys-V1](https://www.kaggle.com/datasets/elisaxxygao/foodrecsysv1)

We only saved a few small chunks of the processed datasets in the repository for demo purposes. To download the entire datasets, vector databases, and models trained on the full dataset, please refer to Kaggle dataset [Food recipes & reviews for recommendation system](https://www.kaggle.com/datasets/dekhaos/food-recipes-and-reviews-for-recommendation-system) for the full installation guide.

<u>NOTE:</u>

To run the UI application as a demo with at least the chunk dataset, you need to download:
- Chunk Chroma vectorstore cache to `data/processed/first_chunk_chroma_db`
- Image classification model to `models/ingredient_models`

### Credentials & configuration

The `.env` file (or `.env_template` if you haven't run `make setup`) holds the configuration; some variables are required to host the application in AWS. If you don't plan to deploy to the cloud, just fill in the paths to store the models and run the application locally. The important ones:

| Variable | Effect |
|---|---|
| `PYTORCH_BUILD` | `cpu` or `gpu`: selects which torch wheels get installed in the `model-service` image (and the legacy root image via `make docker-build`), and which root `requirements-<value>.txt` file `make requirements` installs |
| `DEVICE` | `cpu` or `cuda`: passed into the containers and read by the app/model-service at runtime. Keep `cpu` unless you also set `PYTORCH_BUILD=gpu` and GPU passthrough — `DEVICE=cuda` in a CPU-only container fails with "Torch not compiled with CUDA enabled" |
| `NVIDIA_RUNTIME` | empty (default): CPU containers. Set to `nvidia` (together with `DEVICE=cuda` and `PYTORCH_BUILD=gpu`) to switch on GPU: `make compose-up` then includes `docker-compose.gpu.yml` (nvidia GPU reservation for `model-service`) and `make docker-run` passes `--gpus all`. Requires an NVIDIA driver visible to Docker (e.g. Docker Desktop with the WSL2 backend and GPU support enabled) |
| `IN_MEMORY_DATA` | `chunk` (default) or `full` dataset mode |
| `DASH_DEBUG_MODE` | `false` (default) or `true`: Dash UI debug mode|
| `THIN_MODE` | `false` (default) or `true`: use to test the UI skeleton in development (works with the legacy Dockerfile & local UI run); can normally be ignored|
| `CHROMA_PERSIST_DIR` | host directory mounted as the chroma data volume |
| `NTLK_DATA_PATH`, `FLASHRANK_PATH`, `EMBEDDING_PATH` | host cache directories mounted into `model-service`; empty/unset falls back to a named Docker volume, where the modules auto-download their caches on first start |
| `CHROMA_HOST_IP` | unset/empty uses the bundled chroma container; set to a remote host to use an external Chroma server instead |
| `CHROMA_ACCESS_KEY` | chroma client token; the bundled chroma container runs without auth, so any value works |

### UI initialization

We have a few models available in `models/recommendation_models/first_chunk` trained using the first chunk of datasets only. Models trained on the full dataset can be downloaded from Kaggle and copied to `models/recommendation_models/full_dataset` to use.

For image classification models, due to storage limits on GitHub we can't commit a toy version. Please follow the instructions in the relevant notebooks to retrain the models and copy them to `models/ingredient_models` to use the `image_search` page, or refer to [Data & models access](#data--models-access) on how to download.

To run the web UI locally, you can run the following command, it will host the application on local port 8080. Please note if this is the first time you run the application, it will attempt to download some embedding models and nltk packages.

```
python -m dash_app.app
```

### Containerized services

The application can run as three Docker containers orchestrated by `docker-compose.yml`:

- `chroma`: the official `chromadb/chroma` vector store image (pinned to 1.5.9 to match the Python client)
- `model-service`: the FastAPI app (source in `service_app/`) hosting the embedding model, FlashRank reranker, rectools recommendation models and the torch ingredient classifier
- `ui`: the thin Dash app; all model compute happens in `model-service` over HTTP

From the repository root:

```
docker compose up -d
```

To utilize your nvidia GPU to run models instead (`DEVICE=cuda` + `PYTORCH_BUILD=gpu` in `.env`), set `NVIDIA_RUNTIME=nvidia` and run:

```
make compose-up
```

The UI is served on http://localhost:8080 and the model-service API on http://localhost:8001 (chroma stays on the internal compose network).

The thin-UI HTTP mode is enabled; this is meant to run together with the other containers to reduce the load on the frontend when running as a single `docker-compose` stack. In the `ui` container the same Flask app is served by gunicorn (`dash_app.app:server`, see `build/ui/Dockerfile`).

The model-service can also run standalone outside Docker (with the root requirements installed and `.env` filled in): run `python -m service_app.main` from the repository root.

<u>NOTE:</u>

Built images are reused on subsequent `make` runs, so to change `PYTORCH_BUILD` you need to delete the images and build again.

### Kubernetes (Helm)

The `helm/` chart deploys the same three services (chroma + model-service + ui) as the compose setup — the Kubernetes counterpart of `docker-compose.yml`. It works against a local single-node cluster (e.g. Docker Desktop kind) or a multi-node cluster (e.g. Raspberry Pi). You need `helm` and `kubectl` pointed at your cluster.

1. Set the two **required** path keys in `helm/values.yaml`. They must be paths as seen by the cluster *nodes* (the chart fails with a helpful message when they are empty):
   - `modelService.repoHostPath`: the repo root — `data/` + `models/` are mounted read-only into model-service
   - `chroma.hostPath`: the Chroma store dir (`data/processed/first_chunk_chroma_db` in chunk mode, `chroma_db` in full mode)

   Optional: set `nfs.enabled/server/share` to serve those paths from an NFS server instead of each node's disk (requires the csi-driver-nfs plugin), and `modelService.{ntlkDataPath,flashrankPath,embeddingPath}` for cache directories (empty falls back to one shared dynamic PVC, like compose's named volumes).

2. Build the app images with the `.env`-driven args:

   ```
   make helm-build
   ```

   A cluster can only run images that exist on the nodes scheduling the pods. A single-node local cluster uses the images you just built; on a **multi-node cluster, push the images to a registry** so every node can pull them:

   ```
   docker tag model-service:latest <registry>/model-service:latest
   docker tag ui:latest <registry>/ui:latest
   docker push <registry>/model-service:latest
   docker push <registry>/ui:latest
   ```

   and point `modelService.image` / `ui.image` in `helm/values.yaml` at the pushed references (or build on every node instead).

3. Deploy:

   ```
   make helm-up
   ```

   `make helm-down` removes the release.

### Legacy Docker single-container

The root `Dockerfile` builds an all-in-one image (UI + models in one container). It reads the same `.env`-driven variables as the compose setup, via Makefile targets that interpolate `.env` at build/run time:

From the repository root:

```
make docker-build        
make docker-run
```

The UI is served on http://localhost:8080.

## Support materials 

The `notebooks` directory contains the support notebooks for the data preprocessing and model training pipeline.

There is a built-in `project_package` package which stores all the functionality used in the notebooks and the Dash UI application. You can import it directly with `import project_package`.

### Image multiclassification

To retrain the `torch` models used in the UI for image tasks, please look at notebook No.4. The trained model should be saved to path `models/ingredient_models/best_ingredient_model_cosine.pth`.

### Recommendation models

To retrain the recommendation models on the full dataset, please take a look at notebook No.6.

### AWS Bedrock feature engineering

The `scripts` directory contains the support scripts for the AWS feature-engineering step, the database schema, and the data migration to RDS.

## Project Organization

```
├── LICENSE            <- Open-source license.
├── Makefile           <- Makefile with convenience commands.
├── README.md          <- The top-level README.
├── dash_app
│   ├── pages          <- Web UI pages.
│   └── assets         <- Web UI assets such as css, png files,etc.
│
├── service_app        <- FastAPI model-service app (hosted by the model-service container).
│
├── build              <- Dockerfiles and pinned requirements for each container image.
│
├── docker-compose.yml <- Orchestrates the chroma, model-service and ui containers.
│
├── helm               <- Kubernetes/Helm chart deploying the same three services.
│
├── data
│   ├── external       <- Store dummy datasets.
│   └── processed      <- The final, canonical data sets for modeling.
│
├── models             <- Trained and serialized models, model predictions, or model summaries
│
├── notebooks          <- Jupyter notebooks. Naming convention is a number (for ordering), 
│                         e.g. `1.1. Review_data_collection.ipynb`, `1.2. Recipe_data_collection.ipynb`.
│
├── pyproject.toml     <- Project configuration file with package metadata for 
│                         project_package and configuration for tools like black
│
├── references         <- Reference materials.
│
├── reports            <- Store project report.
│
├── scripts            <- Store all script for feature engineering in AWS and Database creation.
│
├── requirements.txt   <- Base pip requirements (no torch); the torch wheels
│                         come from requirements-cpu.txt / requirements-gpu.txt
│
├── setup.cfg          <- Configuration file for flake8
│
└── project_package   <- Source code for use in this project.
```

## Contributors
* Kha Nguyen - Maintainer (minhkha@umich.edu)
* Naiwen Duan (nduan@umich.edu)
* Susan Oseili (susanhat@umich.edu)
* Jordan Huang (jordanhu@umich.edu)

--------

