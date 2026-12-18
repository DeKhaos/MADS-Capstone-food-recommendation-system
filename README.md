# Food recipe recommendation system

## Table of Contents
- [About this project](#about-this-project)
- [Getting started](#getting-started)
    - [Environment Setup](#environment-setup)
    - [Data access](#data-access)
    - [Credentials](#credentials)
    - [UI initialization](#ui-initialization)
    - [Containerized services](#containerized-services)
- [Support materials](#support-materials)
    - [Image multiclassification](#image-multiclassification)
    - [Recommendation models](#recommendation-models)
    - [AWS Bedrock feature engineering](#aws-bedrock-feature-engineering)
- [Project Organization](#project-organization)
- [Contributors](#contributors)

## About this project

A food recipe recommendation system built to help users find matching recipes based on searching criteria, it can support long-term and short-term preferences by using query modification technique. The UI support a large change of filter criterias and support different recommendation models.

![Food recipe recommendation system](references/readme_image.JPG)

## Getting started

This project requires the installation of `pip` and `make` command to work. The project runs stable on Python version 3.11.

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

or you can also use the customized Makefile command, which include creating .env variables from template (`PYTORCH_BUILD=cpu|gpu` in `.env` selects the torch wheels, default `cpu`):

```
make setup
```

If you need a different torch/CUDA build than the pinned one, install it yourself, e.g. `pip install torch --index-url https://download.pytorch.org/whl/cu126`.

### Data access

The data we used for this project is a combination of two datasets which are available for download from Kaggle.

- [Food.com - Recipes and Reviews](https://www.kaggle.com/datasets/irkaal/foodcom-recipes-and-reviews)
- [foodRecSys-V1](https://www.kaggle.com/datasets/elisaxxygao/foodrecsysv1)

NOTE: 

We have already cut the cleaned & processed dataset into chunks which allowed us to save the data in the repository. To combine the chunks into full datasets, you can use the utility function at in `project_package.data_collection.utility` or take a look at notebook No.6 for implementation.

### Credentials

In the `.env` file (or `.env_template` if you haven't run `make setup`). There are some key variables that are required to host the application in AWS. If you don't play to deploy it in the cloud, you can just fill in the path to store the models then run the application locally.

### UI initialization

We have a few models in `models/recommendation_models/first_chunk` trained using the first chunk of csv files only. Models trained on fulldataset can be downloaded from Kaggle and copy to `models/recommendation_models/full_dataset` to use.

For image classification models, due to storage limit in Github we can't create a toy version. Please follow the instruction in the relevant notebooks to train the models and copy it to `models/ingredient_models` to use the `image_search` page.

To run the web UI locally, you can run the following command, it will host the application in local port 8080. Please note if this is the first time you run the application, it will download some embedding models and nltk packages.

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

The UI is served on http://localhost:8080 and the model-service API on http://localhost:8001 (chroma stays on the internal compose network).

Compose reads the `.env` file (see `.env_template`) for configuration:

| Variable | Effect |
|---|---|
| `PYTORCH_BUILD` | `cpu` or `gpu`: selects which torch wheels get installed in the `model-service` image, and which root `requirements-<value>.txt` file `make requirements` installs |
| `DEVICE` | passed into the containers; keep `cpu` for CPU-only containers — `cuda` also requires GPU passthrough (e.g. `runtime: nvidia`) |
| `IN_MEMORY_DATA` | `chunk` (default) or `full` dataset mode |
| `CHROMA_PERSIST_DIR` | host directory mounted as the chroma data volume |
| `NTLK_DATA_PATH`, `FLASHRANK_PATH`, `EMBEDDING_PATH` | host cache directories mounted into `model-service`; empty/unset falls back to a named Docker volume, where the modules auto-download their caches on first start |
| `CHROMA_HOST_IP` | unset/empty uses the bundled chroma container; set to a remote host to use an external Chroma server instead |
| `CHROMA_ACCESS_KEY` | chroma client token; the bundled chroma container runs without auth, so any value works |

Data and model files are bind-mounted from the host and never baked into the images, so make sure the required artifacts (recipe/review CSVs, chroma stores, recommendation `.pkl` and ingredient `.pth` models) exist before starting — see [UI initialization](#ui-initialization).

The thin-UI HTTP mode is enabled by setting `MODEL_SERVICE_URL`, this is meant to run together with other containers to reduce the load on the frontend when running on only 1 process with `docker-compose`. In the `ui` container the same Flask app is served by gunicorn (`dash_app.app:server`, see `build/ui/Dockerfile`). Running this as standalone in thin-UI mode will show you the skeleton of the web UI.

The model-service can also run standalone outside Docker (with the root requirements installed and `.env` filled in): run `python -m service_app.main` from the repository root, then point a thin UI at it via `MODEL_SERVICE_URL=http://localhost:8001`.

## Support materials 

In the `notebooks` directory. There are many support notebooks used for data preprocessing and model training pipeline.

There is a inbuilt `project_package` package for the project which store all functionalities used in the notebook and the Dash UI application. You can be import it directly with `import project_package`.

### Image multiclassification

To create the `torch` models used in the UI for image tasks, please look at notebook No.4. The trained model should be saved to `models/ingredient_models/best_ingredient_model_cosine.pth`.

### Recommendation models

To retrain the the recommendation models on full dataset (saved in `data`), please take a look at notebook No.6.

### AWS Bedrock feature engineering

The `scripts` directory contains all support scripts for preproducing the feature engineering step in AWS, database schema, and data migration to RDS.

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
* Kha Nguyen (minhkha@umich.edu)
* Naiwen Duan (nduan@umich.edu)
* Susan Oseili (susanhat@umich.edu)
* Jordan Huang (jordanhu@umich.edu)

--------

