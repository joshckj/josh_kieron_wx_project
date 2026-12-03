# Makefile for the two containers. Run the commands from the project root.
#   Development container (JupyterLab, to open and run eda.ipynb): make full-dev
#   Pipeline container (runs the pipeline and prints the metrics):  make deploy
# Docker Desktop must be running.

DEV_IMAGE = egt309_dev

.PHONY: help full-dev build-dev run-dev deploy build-pipeline run-pipeline test-model

help:
	@echo Development container, JupyterLab for eda.ipynb
	@echo   make full-dev        build the development image and start JupyterLab
	@echo   make build-dev       only build the development image
	@echo   make run-dev         only start JupyterLab, the image must already be built
	@echo Pipeline container, trains the model and prints the metrics
	@echo   make deploy          build the pipeline image and run the pipeline
	@echo   make build-pipeline  only build the pipeline image
	@echo   make run-pipeline    only run the pipeline, the image must already be built
	@echo   make test-model      test the saved model in saved_models, nothing is retrained

# ---------------------------------------------------------------------------
# Development container
# ---------------------------------------------------------------------------

# Build the image, then start JupyterLab in it
full-dev: build-dev run-dev

build-dev:
	docker build -f build/dev.Dockerfile -t $(DEV_IMAGE) .

# The project folder is mounted at /app, so eda.ipynb opens in the browser
# and the changes and outputs you save are written to your project folder.
# Open the http://127.0.0.1:8888 link with the token that is printed below. Press Ctrl+C to stop.
# If config/.env exists, its ANTHROPIC_API_KEY is passed in for the AI assistant (see config/.env.example).
run-dev:
	docker run --rm -p 8888:8888 $(if $(wildcard config/.env),--env-file config/.env) -v "$(CURDIR):/app" $(DEV_IMAGE)

# ---------------------------------------------------------------------------
# Pipeline container (see docker-compose.yaml and build/pipeline.Dockerfile)
# ---------------------------------------------------------------------------

# Train a NEW model: build the image, then run the whole pipeline in it.
# The evaluation report (recall, precision, F1, PR-AUC, confusion matrix and
# feature importance) is printed at the end of the output.
# The new model is saved to saved_models/gradient_boosting.joblib on your computer
# (the folder is mounted), and it replaces the model that was there.
# config/config.yaml is mounted, so a change to it is used without rebuilding.
deploy: build-pipeline run-pipeline

build-pipeline:
	docker compose build pipeline

run-pipeline:
	docker compose run --rm pipeline

# Test the model that is already saved in saved_models/: it is loaded and
# evaluated on the test split, the same report is printed, nothing is retrained.
test-model: build-pipeline
	docker compose run --rm pipeline python -m src.main --mode evaluate
