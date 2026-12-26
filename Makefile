#################################################################################
# GLOBALS                                                                       #
#################################################################################

PROJECT_NAME = MADS-Capstone-food-recommendation-system
PYTHON_VERSION = 3.11
PYTHON_INTERPRETER = python
PYTORCH_BUILD := $(or $(PYTORCH_BUILD),$(shell sed -n 's/^PYTORCH_BUILD=//p' .env 2>/dev/null | tail -n 1 | tr -d '\r'),cpu)
DEVICE := $(or $(DEVICE),$(shell sed -n 's/^DEVICE=//p' .env 2>/dev/null | tail -n 1 | tr -d '\r'),cpu)
IN_MEMORY_DATA := $(or $(IN_MEMORY_DATA),$(shell sed -n 's/^IN_MEMORY_DATA=//p' .env 2>/dev/null | tail -n 1 | tr -d '\r'),chunk)

# Cache paths: scripts/native_env.py reads them from .env and rewrites each to the
# current OS's native path. `helm-up` passes them to helm only when
# POSIX-absolute (start with /) — Windows (E:\...) or relative values fall back to
# the shared dynamic cache PVC, since a hostPath PV can never reference them from a
# Linux node. Env/CLI overrides win, like above.
NTLK_DATA_PATH := $(or $(NTLK_DATA_PATH),$(shell $(PYTHON_INTERPRETER) scripts/native_env.py NTLK_DATA_PATH))
FLASHRANK_PATH := $(or $(FLASHRANK_PATH),$(shell $(PYTHON_INTERPRETER) scripts/native_env.py FLASHRANK_PATH))
EMBEDDING_PATH := $(or $(EMBEDDING_PATH),$(shell $(PYTHON_INTERPRETER) scripts/native_env.py EMBEDDING_PATH))

# GPU switch: empty/unset = CPU containers; "nvidia" makes compose-up include
# docker-compose.gpu.yml (deploy GPU reservation) and docker-run pass --gpus all
NVIDIA_RUNTIME := $(shell sed -n 's/^NVIDIA_RUNTIME=//p' .env 2>/dev/null | tail -n 1 | tr -d '\r')

#################################################################################
# COMMANDS                                                                      #
#################################################################################


## Install Python dependencies (PYTORCH_BUILD=cpu|gpu selects the torch wheels)
.PHONY: requirements
requirements:
	$(PYTHON_INTERPRETER) -m pip install -U pip
	$(PYTHON_INTERPRETER) -m pip install -r requirements-$(PYTORCH_BUILD).txt

## Environment variable setup
.PHONY: env
env:
	@if [ ! -f .env ]; then \
		cp .env_template .env; \
		echo ".env file created from .env_template"; \
	else \
		echo ".env file already exists. Skipping..."; \
	fi

## Initial combined set up
setup: requirements env
	@echo "Environment and dependencies are ready."


## docker compose up; includes docker-compose.gpu.yml (GPU reservation for
## model-service) when NVIDIA_RUNTIME=nvidia in .env
.PHONY: compose-up
compose-up:
	docker compose down
	docker compose -f docker-compose.yml $(if $(filter nvidia,$(NVIDIA_RUNTIME)),-f docker-compose.gpu.yml,) up -d

## Build the legacy single-container image; .env drives PYTORCH_BUILD/DEVICE/IN_MEMORY_DATA
.PHONY: docker-build
docker-build:
	docker build --build-arg PYTORCH_BUILD=$(PYTORCH_BUILD) --build-arg DEVICE=$(DEVICE) --build-arg IN_MEMORY_DATA=$(IN_MEMORY_DATA) -t capstone_image .

## Run the legacy single-container image. --env-file passes .env at runtime, but the
## container-side paths below are forced with -e (-e wins over --env-file)
.PHONY: docker-run
docker-run:
	docker rm -f capstone_ui
	docker run -d --name capstone_ui --env-file .env \
		-e ROOT_DIRECTORY=/app \
		-e IN_MEMORY_DATA=$(IN_MEMORY_DATA) \
		-e DEVICE=$(DEVICE) \
		-e NTLK_DATA_PATH=/data/nltk_data \
		-e FLASHRANK_PATH=/data/model/flashrank_models \
		-e EMBEDDING_PATH=/data/model/embedding_cache \
		$(if $(filter nvidia,$(NVIDIA_RUNTIME)),--gpus all,) \
		-v $(PWD)/data:/app/data:ro \
		-v $(PWD)/data/processed/first_chunk_chroma_db:/app/data/processed/first_chunk_chroma_db \
		-v $(PWD)/data/processed/chroma_db:/app/data/processed/chroma_db \
		-v $(PWD)/models:/app/models:ro \
		-v $(if $(strip $(NTLK_DATA_PATH)),$(strip $(NTLK_DATA_PATH)),nltk_data):/data/nltk_data \
		-v $(if $(strip $(FLASHRANK_PATH)),$(strip $(FLASHRANK_PATH)),flashrank_models):/data/model/flashrank_models \
		-v $(if $(strip $(EMBEDDING_PATH)),$(strip $(EMBEDDING_PATH)),embedding_cache):/data/model/embedding_cache \
		-p 8080:8080 capstone_image

## Delete all compiled Python files
.PHONY: clean
clean:
	find . -type f -name "*.py[co]" -delete
	find . -type d -name "__pycache__" -delete


## Lint using flake8, black, and isort (use `make format` to do formatting)
.PHONY: lint
lint:
	flake8 project_package
	isort --check --diff project_package
	black --check project_package

## Format source code with black
.PHONY: format
format:
	isort project_package
	black project_package



## Run tests
.PHONY: test
test:
	python -m pytest tests




#################################################################################
# KUBERNETES (helm)                                                           #
################################################################################

HELM_RELEASE := $(or $(HELM_RELEASE),capstone)
HELM_NAMESPACE := $(or $(HELM_NAMESPACE),capstone)

# nfs.enabled in helm/values.yaml
NFS_ENABLED := $(shell awk '/^nfs:/{f=1;next} f&&/enabled:/{print $$2;exit}' helm/values.yaml 2>/dev/null | tr -d '\r')

## Build the model-service + ui images for kubernetes mode (.env drives PYTORCH_BUILD/DEVICE/IN_MEMORY_DATA).
## Cluster only sees images built by its own daemon, so we might need to push it to a registry later.
.PHONY: helm-build
helm-build:
	docker build -f build/model-service/Dockerfile \
		--build-arg PYTORCH_BUILD=$(PYTORCH_BUILD) \
		--build-arg IN_MEMORY_DATA=$(IN_MEMORY_DATA) \
		--build-arg DEVICE=$(DEVICE) \
		-t model-service:latest .
	docker build -f build/ui/Dockerfile -t ui:latest .

## helm upgrade --install into the HELM_NAMESPACE; includes values-gpu.yaml
## when NVIDIA_RUNTIME=nvidia in .env (mirrors compose-up). Passes IN_MEMORY_DATA/DEVICE and
## the POSIX-absolute NTLK_DATA_PATH/FLASHRANK_PATH/EMBEDDING_PATH from .env as --set.
## The required static-mount paths (modelService.repoHostPath, chroma.hostPath) and the
## NFS-mode block (nfs.enabled/server/share) are set in helm/values.yaml — they must be
## paths that exist on the cluster nodes (or an NFS server reachable from them), not .env values.
## When nfs.enabled=true, the cluster is checked for the csi-driver-nfs CSI driver first;
## helm-up aborts with install instructions when it is missing.
.PHONY: helm-up
helm-up:
ifeq ($(NFS_ENABLED),true)
	@if ! kubectl get csidriver nfs.csi.k8s.io >/dev/null 2>&1; then \
		echo "ERROR: nfs.enabled=true in helm/values.yaml, but the NFS CSI driver"; \
		echo "(nfs.csi.k8s.io) is not available in the cluster. Install the"; \
		echo "csi-driver-nfs driver first and follow its instructions:"; \
		echo "  https://github.com/kubernetes-csi/csi-driver-nfs"; \
		exit 1; \
	fi
endif
	helm upgrade --install $(HELM_RELEASE) ./helm -n $(HELM_NAMESPACE) --create-namespace \
		--set modelService.inMemoryData=$(IN_MEMORY_DATA) \
		--set modelService.device=$(DEVICE) \
		$(if $(filter /%,$(NTLK_DATA_PATH)),--set modelService.ntlkDataPath=$(NTLK_DATA_PATH),) \
		$(if $(filter /%,$(FLASHRANK_PATH)),--set modelService.flashrankPath=$(FLASHRANK_PATH),) \
		$(if $(filter /%,$(EMBEDDING_PATH)),--set modelService.embeddingPath=$(EMBEDDING_PATH),) \
		$(if $(filter nvidia,$(NVIDIA_RUNTIME)),-f helm/values-gpu.yaml,)

## Remove the helm release (the dynamic cache PVC is deleted with it; static hostPath dirs survive)
.PHONY: helm-down
helm-down:
	helm uninstall $(HELM_RELEASE) -n $(HELM_NAMESPACE)


################################################################################
# PROJECT RULES                                                                 #
#################################################################################


## Make dataset
.PHONY: data
data:  # Example command
	$(PYTHON_INTERPRETER) project_package/data_collection/example_dataset.py


#################################################################################
# Self Documenting Commands                                                     #
#################################################################################

.DEFAULT_GOAL := help

define PRINT_HELP_PYSCRIPT
import re, sys; \
lines = '\n'.join([line for line in sys.stdin]); \
matches = re.findall(r'\n## (.*)\n[\s\S]+?\n([a-zA-Z_-]+):', lines); \
print('Available rules:\n'); \
print('\n'.join(['{:25}{}'.format(*reversed(match)) for match in matches]))
endef
export PRINT_HELP_PYSCRIPT

help:
	@$(PYTHON_INTERPRETER) -c "${PRINT_HELP_PYSCRIPT}" < $(MAKEFILE_LIST)
