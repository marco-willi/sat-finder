#################################################################################
# GLOBALS                                                                       #
#################################################################################

ifneq (,$(wildcard ./.env))
    include .env
    export
endif

#################################################################################
# COMMANDS                                                                      #
#################################################################################

.PHONY: help
help: ## Show all available commands
	@# firstword, not $(MAKEFILE_LIST): `include .env` above adds .env to that
	@# list, and grep over two files prefixes every match with "Makefile:",
	@# which awk then reports as the target name for every single target.
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(firstword $(MAKEFILE_LIST)) | awk 'BEGIN {FS = ":.*?## "}; {printf "\033[36m%-20s\033[0m %s\n", $$1, $$2}'

##### DATA

REGION ?= vienna_pilot_inner

.PHONY: data
data: ## Download tiles of REGION (resumable), e.g. make data REGION=vienna_central_v1
	uv run python -u scripts/download_region.py $(REGION)

.PHONY: data-vienna
data-vienna: ## Download all Vienna tiles (city boundary only, ~40.7k tiles, ~0.7 GB)
	uv run python -u scripts/download_region.py vienna_full --boundary vienna

.PHONY: extract
extract: ## Extract DINOv3-SAT embeddings for REGION on the GPU (resumable)
	uv run python -u scripts/extract_features.py $(REGION)

DEPLOY_CODEC ?= $(shell awk '/^codec:/ {print $$2}' configs/deploy.yaml)

.PHONY: build-vienna
build-vienna: ## All-Vienna build (resumable): raw extraction on the GPU, then the deploy codec (configs/deploy.yaml)
	uv run python -u scripts/extract_features.py vienna_full --boundary vienna
	uv run python -u scripts/compress_store.py $(DEPLOY_CODEC) --exclude-eval pilot

.PHONY: eval-data
eval-data: ## Evaluation sets from Vienna FMZK open data for every area in configs/eval/vienna.yaml (needs the raw store)
	uv run python -u scripts/build_eval_dataset.py --config vienna

.PHONY: bench-discover
bench-discover: ## End-to-end /api/discover latency on the deploy store, 2 pinned cores (B.8)
	uv run python -u scripts/bench_discover.py --seeds 10

SERVE_ARGS ?= --preload

SERVE_REGION ?=

.PHONY: serve
serve: ## Run the v2 app on the deploy.yaml store (SERVE_REGION=... overrides the region; http://localhost:7860/static/v2/index.html)
	uv run python scripts/serve.py $(if $(SERVE_REGION),--region $(SERVE_REGION)) $(SERVE_ARGS)

##### SPACE (docs/designs/publish_demo.md, Phase 7)

SPACE ?= marco-willi/sat-finder
# Xet uploads fail with an I/O error when their cache sits on the Windows-mounted workspace (WSL)
export HF_XET_CACHE ?= /tmp/hf-xet
URL ?= http://localhost:7860
COLD ?=

.PHONY: publish-store
publish-store: ## Upload the deploy.yaml store to the HF Dataset; prints the revision for deploy.yaml
	uv run python scripts/publish_store.py

# option 2 (design §3): the default area is deploy.yaml default_blocks; DEFAULT_AROUND="lat lon" picks the DEFAULT_N nearest blocks instead
DEFAULT_AROUND ?=
DEFAULT_N ?= 12

.PHONY: default-store
default-store: ## Option 2: write the default store from deploy.yaml default_blocks (or DEFAULT_AROUND="lat lon" DEFAULT_N=12)
	uv run python scripts/make_default_store.py $(if $(DEFAULT_AROUND),--around $(DEFAULT_AROUND) --n $(DEFAULT_N),--deploy)

.PHONY: docker
docker: ## Build the Space image and run it like CPU Basic (2 vCPU, 16 GB) on http://localhost:7860
	mkdir -p data/default
	docker build -t satfinder-app .
	docker run --rm --cpus=2 --memory=16g -p 7860:7860 satfinder-app

.PHONY: space-backup-v1
space-backup-v1: ## Tag v1's Space commit v1-final and snapshot it to data/v1_space (before the first push)
	uv run python scripts/space_push.py backup-v1 --space $(SPACE)

.PHONY: space-push
space-push: ## Deploy v2 into the Space in one commit (removes v1's files; needs space-backup-v1 first)
	uv run python scripts/space_push.py push --space $(SPACE)

.PHONY: space-restore-v1
space-restore-v1: ## Print the git reset that makes the Space v1 again (a commit is refused by the 1 GB cap)
	uv run python scripts/space_push.py restore-v1 --space $(SPACE)

.PHONY: cloudrun-deploy
cloudrun-deploy: ## Fallback host (design §10): deploy the same image to Google Cloud Run
	gcloud run deploy satfinder --source . --region europe-west1 --cpu 2 --memory 6Gi \
		--min-instances 0 --max-instances 1 --no-cpu-throttling --allow-unauthenticated \
		--set-env-vars SATFINDER_PRELOAD=0

.PHONY: e2e
e2e: ## Browser test against a running app (URL=..., COLD=1 for a cold start)
	uvx --from playwright python scripts/e2e_ui.py --url $(URL) $(if $(COLD),--cold)

.PHONY: e2e-space
e2e-space: ## Browser test against the Space (URL=https://<space>.hf.space COLD=1)
	uvx --from playwright python scripts/e2e_ui.py --url $(URL) $(if $(COLD),--cold)

.PHONY: e2e-first-minute
e2e-first-minute: ## G1 first-minute path: Try it -> click -> 2 Like + 2 Not, < 60 s (URL=... COLD=1)
	uvx --from playwright python scripts/e2e_first_minute.py --url $(URL) $(if $(COLD),--cold)

.PHONY: serve-v1
serve-v1: ## Run the legacy v1 Gradio app (http://localhost:7860)
	uv run python scripts/v1/app.py

##### VIEWER TILES

TILES_IMAGE ?= assets/map.jpg
TILES_OUT ?= static/tiles/scene

.PHONY: tiles
tiles: ## Generate DeepZoom tiles for the viewer (TILES_IMAGE=..., TILES_OUT=...)
	@mkdir -p $(dir $(TILES_OUT))
	uv run python -c "import pyvips; pyvips.Image.new_from_file('$(TILES_IMAGE)').dzsave('$(TILES_OUT)', tile_size=256, overlap=0, suffix='.jpg[Q=90]')"

##### TRAIN & DEV

.PHONY: tests
tests: ## Run tests (no GPU / network-only tests)
	uv run pytest -m "not gpu"

.PHONY: tests-gpu
tests-gpu: ## Run GPU tests (v1 regression)
	uv run pytest -m gpu

##### LAMBDA GPU BOX

LAMBDA_DIR := scripts/lambda

.PHONY: lambda-list
lambda-list: ## List Lambda instances and available GPU types
	@$(LAMBDA_DIR)/list_instances.sh

.PHONY: lambda-ip
lambda-ip: ## Print the IP of the first active Lambda instance
	@$(LAMBDA_DIR)/get_instance_ip.sh

.PHONY: lambda-up
lambda-up: ## Launch a Lambda GPU instance
	@$(LAMBDA_DIR)/setup_instance.sh

.PHONY: lambda-terminate
lambda-terminate: ## Terminate the Lambda instance
	@$(LAMBDA_DIR)/terminate_instance.sh
