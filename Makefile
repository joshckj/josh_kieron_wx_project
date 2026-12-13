# Makefile for the two containers. Run the commands from the project root.
#   Development container (JupyterLab, to open and run eda.ipynb): make full-dev
#   Pipeline container (runs the pipeline and prints the metrics):  make deploy
#   Train only some models:  make train-random-forest, make train-logistic-regression,
#                            or make train MODELS="random_forest logistic_regression"
# Docker Desktop must be running.

DEV_IMAGE = egt309_dev

# Models for "make train" and "make test-model". Empty means all three.
# Names: logistic_regression gradient_boosting random_forest
MODELS ?=
MODELS_ARG = $(if $(strip $(MODELS)),--models $(MODELS))

# Experiment for "make compare-models": others, scoring or split. Empty means all three.
ONLY ?=
ONLY_ARG = $(if $(strip $(ONLY)),--only $(ONLY))

# Options for "make predict". Empty means the values in the inference section of config.yaml.
# INPUT and OUTPUT must be inside the inference/ folder, because only that folder is mounted.
MODEL ?=
INPUT ?=
OUTPUT ?=
PREDICT_ARGS = $(if $(strip $(MODEL)),--model $(MODEL)) $(if $(strip $(INPUT)),--input $(INPUT)) $(if $(strip $(OUTPUT)),--output $(OUTPUT))

.PHONY: help full-dev build-dev run-dev deploy build-pipeline run-pipeline test-model \
	train train-logistic-regression train-gradient-boosting train-random-forest predict \
	compare-models logs logs-config logs-eval

help:
	@echo Development container, JupyterLab for eda.ipynb
	@echo   make full-dev        build the development image and start JupyterLab
	@echo   make build-dev       only build the development image
	@echo   make run-dev         only start JupyterLab, the image must already be built
	@echo Pipeline container, trains the models and prints the metrics
	@echo   make deploy          build the pipeline image and train all three models
	@echo   make build-pipeline  only build the pipeline image
	@echo   make run-pipeline    only run the pipeline, the image must already be built
	@echo   make train-logistic-regression   train and save only Logistic Regression
	@echo   make train-gradient-boosting     train and save only Gradient Boosting
	@echo   make train-random-forest         train and save only Random Forest
	@echo   make train MODELS=\"random_forest logistic_regression\"   train the models you list
	@echo   make test-model      test the saved models in saved_models, nothing is retrained
	@echo                        add MODELS=... to test only some of them
	@echo   make predict         predict the rows in inference/input.csv with the saved model
	@echo                        add MODEL=..., INPUT=inference/... or OUTPUT=inference/... to change them
	@echo   make compare-models  try other models and checks: the evidence behind the model choice, nothing is saved
	@echo                        add ONLY=others, ONLY=scoring or ONLY=split to run one experiment
	@echo   make logs            view the latest run log in logs/runs/
	@echo   make logs-config     view the latest config.yaml snapshot in logs/configs/
	@echo   make logs-eval       view the evaluation report of each model in logs/evaluations/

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

# Train NEW models: build the image, then run the whole pipeline in it.
# All three models (Logistic Regression, Gradient Boosting, Random Forest) are
# trained on the same train/test split, and an evaluation report (recall,
# precision, F1, PR-AUC, confusion matrix and feature importance) is printed for each.
# Each model is saved to saved_models/<name>.joblib on your computer
# (the folder is mounted), and it replaces the model that was there.
# config/config.yaml is mounted, so a change to it is used without rebuilding.
deploy: build-pipeline run-pipeline

build-pipeline:
	docker compose build pipeline

run-pipeline:
	docker compose run --rm pipeline

# Train only the models in MODELS (all of them when MODELS is empty).
# Only their files in saved_models/ are replaced; the other saved models are kept.
train: build-pipeline
	docker compose run --rm pipeline python -m src.main $(MODELS_ARG)

train-logistic-regression:
	$(MAKE) train MODELS=logistic_regression

train-gradient-boosting:
	$(MAKE) train MODELS=gradient_boosting

train-random-forest:
	$(MAKE) train MODELS=random_forest

# Test the models that are already saved in saved_models/: they are loaded and
# evaluated on the test split, the same report is printed, nothing is retrained.
test-model: build-pipeline
	docker compose run --rm pipeline python -m src.main --mode evaluate $(MODELS_ARG)

# Predict new readings with a saved model. Reads inference/input.csv (one reading
# per row, no maintenance_required column) and writes inference/predictions.csv
# with the probability and the predicted class for each row. Nothing is retrained.
predict: build-pipeline
	docker compose run --rm pipeline python -m src.inference.predict $(PREDICT_ARGS)

# Compare models without touching the saved ones (experiments/model_comparison.py).
# others: eight models that are not in the pipeline. scoring: the tuning metric.
# split: the random split against a time-based split. Nothing is saved, and it takes a few minutes.
compare-models: build-pipeline
	docker compose run --rm pipeline python -m experiments.model_comparison $(ONLY_ARG)

# ---------------------------------------------------------------------------
# Logs, config snapshots, and evaluation reports (saved under logs/)
# ---------------------------------------------------------------------------

# Print the most recent execution log from logs/runs/
logs:
	@ls -t logs/runs/run_*.log 2>/dev/null | head -n 1 | xargs -r cat

# Print the most recent config.yaml snapshot from logs/configs/
logs-config:
	@ls -t logs/configs/config_*.yaml 2>/dev/null | head -n 1 | xargs -r cat

# Print the evaluation report of each model from logs/evaluations/ (written by the last run)
logs-eval:
	@if ls logs/evaluations/*_report.txt >/dev/null 2>&1; then cat logs/evaluations/*_report.txt; else echo No evaluation reports yet. Run make deploy first.; fi
