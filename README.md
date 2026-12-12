# EGT309 Project: Machine Maintenance Prediction

**Group name:** Josh+Kieron+Weixiang

**Members:** Josh, Kieron, Weixiang

The pipeline predicts `maintenance_required` from the machine sensor readings in `data/proj_machine_readings.csv`.

## Who wrote what

Based on the git history (`git blame` for the current code). Each member walks through their own files in the presentation.

| Member | .py files | Other files | Main file for the code quality assessment |
| --- | --- | --- | --- |
| Josh | `src/pipeline/data_loader.py`, `src/pipeline/transformation.py`, `src/models/base_model.py`, `src/models/gradient_boosting.py`, `src/evaluation/evaluate.py`, `src/utils/config_loader.py`, `src/utils/logger.py` (first version), `src/utils/jupyter_server_config.py`, `src/main.py` (pipeline steps and train/evaluate modes), part of `src/pipeline/feature_engineering.py` (column selection, binning) | `eda.ipynb`, `build/dev.Dockerfile`, `build/pipeline.Dockerfile`, `Makefile` (container targets), `config/config.yaml` (features, transformation, models, evaluation) | `src/pipeline/data_loader.py` |
| Kieron | `src/pipeline/feature_engineering.py` (threshold flags, rolling features, column dropping), `src/models/random_forest.py`, `src/inference/predict.py`, `src/main.py` (model list, choosing models with `--models`) | `run.sh`, `inference/input.csv`, `Makefile` (`train` and `predict` targets), `config/config.yaml` (random forest and inference settings) | `src/pipeline/feature_engineering.py` |
| Weixiang | `src/pipeline/preprocessing.py`, `src/models/logistic_regression.py`, `src/utils/run_tracker.py`, `src/utils/logger.py` (file logging), `src/main.py` (run logging, config snapshots, saving evaluation reports) | `docker-compose.yaml` (first version, `logs/` mount), `Makefile` (`logs` targets), `config/config.yaml` (data, preprocessing and logistic regression settings) | `src/pipeline/preprocessing.py` |

## Instructions on how to run the pipeline

Refer to [readme/INSTRUCTIONS.md](readme/INSTRUCTIONS.md)

## Instructions on how to start the Docker development environment

Refer to [readme/INSTRUCTIONS.md](readme/INSTRUCTIONS.md)

## Summary of key findings of the EDA

Refer to [readme/FINDINGS.md](readme/FINDINGS.md)

## Explanation and justification of the engineered features

Refer to [readme/FEATURES.md](readme/FEATURES.md)

## Choice of models and justification of tuning methods

Refer to [readme/MODELS.md](readme/MODELS.md)

## Choice of metrics

Refer to [readme/METRICS.md](readme/METRICS.md)

## File structure

```
.
├── README.md                     this file
├── readme/
│   ├── INSTRUCTIONS.md           how to run the pipeline and start the development environment
│   ├── FINDINGS.md               EDA summary
│   ├── FEATURES.md               engineered features
│   ├── MODELS.md                 choice of models and tuning
│   └── METRICS.md                choice of metrics
├── config/
│   ├── config.yaml               all settings: data paths, features, preprocessing, model parameters, tuning
│   └── .env.example              template for the Anthropic API key (copy to .env, which git ignores)
├── data/
│   ├── proj_machine_readings.csv the dataset
│   └── machine_readings.db       SQLite copy written by data_loader.py
├── src/
│   ├── main.py                   entry point, runs the steps below in order
│   ├── pipeline/
│   │   ├── data_loader.py        loads the CSV into SQLite and reads it back
│   │   ├── preprocessing.py      cleaning and the train/test split
│   │   ├── feature_engineering.py  row-level features
│   │   └── transformation.py     imputation, encoding and scaling, fitted on the train split only
│   ├── models/
│   │   ├── base_model.py         shared training, tuning, save and load
│   │   ├── gradient_boosting.py
│   │   ├── logistic_regression.py
│   │   └── random_forest.py
│   ├── evaluation/evaluate.py    metrics and feature importance on the test split
│   ├── inference/predict.py      predicts new readings from a CSV with a saved model
│   └── utils/                    config loader, logger, run tracker and JupyterLab AI settings
├── saved_models/                 trained models (.joblib)
├── logs/                         run logs, config snapshots and evaluation reports (created on each run)
├── inference/                    input.csv to predict, predictions.csv is written here
├── build/                        Dockerfiles for the development and pipeline containers
├── .github/pull_request_template.md
├── eda.ipynb                     exploratory data analysis
├── Makefile                      shortcuts for the Docker commands
├── docker-compose.yaml
├── requirements.txt              packages for the pipeline
├── requirements-dev.txt          pipeline packages plus Jupyter and plotting
├── run.sh                        runs the pipeline without Docker (passes its arguments to src/main.py)
├── .dockerignore
└── .gitignore
```
