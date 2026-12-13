# Instructions

[Back to README](../README.md)

## Before you start

| You need | For |
| --- | --- |
| Docker Desktop, running | Running the pipeline and the development environment in containers (recommended) |
| Python 3.11 and `pip install -r requirements.txt` | Running without Docker (the containers use the same Python version and the same package versions) |
| GNU `make` (Linux, macOS, WSL) | Optional. Every `make` command has a `docker compose` or `docker` equivalent for Windows PowerShell below |

The dataset (`data/proj_machine_readings.csv`) is in the repository, so nothing needs to be downloaded.

## How to run the pipeline

Every setting is in `config/config.yaml`. Change it and run again, no code edits are needed.

**What a run does.** It loads the data, cleans it, builds the features, splits the rows, then trains, tunes, evaluates and saves all three models (the steps are listed at the top of `src/main.py`). It prints an evaluation report for each model and writes the models to `saved_models/`. Hyper-parameter tuning is on (`models.tuning.enabled: true` in `config/config.yaml`), so training all three models takes about 3 to 4 minutes. Set it to `false` for a faster run with the settings in the config.

### With Docker (recommended)

Docker Desktop must be running. Run these from the project root.

#### Using `make` (Linux / macOS / WSL)

| Command | What it does |
| --- | --- |
| `make deploy` | Builds the pipeline image, trains all three models, prints the evaluation report and saves the models to `saved_models/`. |
| `make train-logistic-regression` | Trains and saves only Logistic Regression. |
| `make train-gradient-boosting` | Trains and saves only Gradient Boosting. |
| `make train-random-forest` | Trains and saves only Random Forest. |
| `make train MODELS="random_forest logistic_regression"` | Trains and saves only the models listed. |
| `make test-model` | Loads the models already in `saved_models/` and evaluates them on the test split. Nothing is retrained (add `MODELS=...` to test only some). |

#### On Windows PowerShell (without `make`)

```powershell
# Build the pipeline image and train all three models
docker compose build pipeline
docker compose run --rm pipeline

# Train only specific models
docker compose run --rm pipeline python -m src.main --models random_forest logistic_regression

# Evaluate saved models without retraining
docker compose run --rm pipeline python -m src.main --mode evaluate

# Evaluate only specific saved models
docker compose run --rm pipeline python -m src.main --mode evaluate --models random_forest
```

`config/` and `saved_models/` are mounted into the container, so a config change is used without rebuilding and the trained model is written to your computer.

### Without Docker

```bash
pip install -r requirements.txt
python -m src.main                                              # train, evaluate and save all models
python -m src.main --models random_forest logistic_regression   # train only specific models
python -m src.main --mode evaluate                              # evaluate all saved models only
python -m src.main --mode evaluate --models random_forest       # evaluate only specific saved models
```

### With run.sh

`run.sh` runs the same command from the project root and passes on every argument, so it works from any folder. Install the packages first (`pip install -r requirements.txt`).

```bash
./run.sh                                              # train, evaluate and save all three models
./run.sh --models random_forest logistic_regression   # train only the models listed
./run.sh --mode evaluate                              # evaluate the saved models, nothing is retrained
```

If you get "permission denied", run `chmod +x run.sh` once, or use `bash run.sh`.

### What you should see

For each model the run prints a report with recall, precision, F1, PR-AUC, the confusion matrix, precision and recall at thresholds from 0.1 to 0.9, and the feature importance. The last lines say where the models were saved. At the default threshold of 0.5, all three models should score a recall of about 0.41 and a precision of 0.99 or higher (see [METRICS.md](METRICS.md) for the exact results and what they mean). The same reports are written to `logs/evaluations/`.

### Predicting new readings

`src/inference/predict.py` loads a saved model and predicts `maintenance_required` for new readings. Train the models first (any command above), because it uses the files in `saved_models/`.

**Input.** A CSV with one reading per row and these columns: `timestamp`, `machine_id`, `temperature`, `vibration`, `humidity`, `pressure`, `energy_consumption`. These are the same columns as the dataset, without the target and the five derived columns. `inference/input.csv` is an example with 6 rows. A blank `temperature` is allowed (it is filled with a random draw from the training temperatures), and a negative `vibration` is converted with `abs()`, the same as in training. If the file also has the derived columns or `maintenance_required`, they are ignored.

**Output.** `inference/predictions.csv`: the input columns plus two new ones.

| Column | Meaning |
| --- | --- |
| `maintenance_required_probability` | The model's score for the reading needing maintenance. The class weights raise it (readings below both cut-offs get about 0.37 although 12.7% of them need maintenance), so use it to rank readings and to set the threshold, not as a true probability |
| `predicted_maintenance_required` | 1 if the probability is at or above `evaluation.threshold` (0.5), else 0 |

The rows go through the same cleaning and feature engineering as in training, and the saved pipeline imputes and scales them with the values it learned from the training split. Nothing is retrained.

```bash
make predict                                              # Docker: inference/input.csv with Random Forest
make predict MODEL=logistic_regression                    # use another saved model
make predict INPUT=inference/my_rows.csv OUTPUT=inference/my_predictions.csv

python -m src.inference.predict                           # without Docker, same defaults
python -m src.inference.predict --input my_rows.csv --model gradient_boosting
```

The default model and the input and output paths are in the `inference` section of `config/config.yaml`. With Docker, only the `inference/` folder is mounted, so the input and output files must be inside it. On Windows PowerShell without `make`, run `docker compose run --rm pipeline python -m src.inference.predict`.

### Viewing logs, config snapshots, and evaluation reports

Every run automatically saves timestamped outputs under `logs/`:
- `logs/runs/run_<timestamp>.log` — execution logs
- `logs/configs/config_<timestamp>.yaml` — snapshot of `config/config.yaml` used for that run
- `logs/evaluations/<model>_report.txt`, `<model>_metrics.json` and `<model>_thresholds.csv` — the evaluation report of each model (the next run overwrites them)

```bash
make logs             # view the latest execution log
make logs-config      # view the latest config.yaml snapshot
make logs-eval        # view the evaluation report of each model
```

## How to start the development environment

The development container runs JupyterLab so `eda.ipynb` can be opened and run in the browser.

```bash
make full-dev
```

Open the `http://127.0.0.1:8888` link printed in the terminal (it includes the access token). The project folder is mounted at `/app`, so saved changes to the notebook are written to your computer. Press Ctrl+C to stop.

`make build-dev` only builds the image and `make run-dev` only starts it.

On Windows PowerShell without `make`, run the same two steps (from the project root):

```powershell
docker build -f build/dev.Dockerfile -t egt309_dev .
docker run --rm -p 8888:8888 -v "${PWD}:/app" egt309_dev
```

Add `--env-file config/.env` to the `docker run` command to use the AI assistant below.

### Reproducing the experiments behind the model choices

`experiments/model_comparison.py` produces the numbers in [MODELS.md](MODELS.md) for the models that are not in the pipeline, for the choice of tuning metric, and for the check that the random split does not flatter the scores. It uses the same cleaning, features, split and transformation as the pipeline, and saves nothing. It needs the development packages (`requirements-dev.txt`, or the development container). It takes several minutes.

On a normal laptop `others` takes about a minute and `split` about four minutes. `scoring` tunes six models, so it takes longer. Run one experiment at a time: two runs at once can lock the SQLite file.

```bash
make compare-models                                     # Docker, all three experiments
make compare-models ONLY=others                         # Docker, one experiment: others, scoring or split
python -m experiments.model_comparison                  # without Docker, all three experiments
python -m experiments.model_comparison --only others    # only the models that are not in the pipeline
python -m experiments.model_comparison --only scoring   # only the tuning metric
python -m experiments.model_comparison --only split     # only the random split against a time-based split
```

On Windows PowerShell without `make`: `docker compose build pipeline`, then `docker compose run --rm pipeline python -m experiments.model_comparison` (add `--only others`, `--only scoring` or `--only split` to run one experiment).

### AI assistant in JupyterLab (optional)

JupyterLab includes Jupyter AI, a chat sidebar that uses Claude.

1. Copy `config/.env.example` to `config/.env` and paste your Anthropic API key. `config/.env` is ignored by git and docker, so the key is never committed or built into the image.
2. Run `make full-dev` and open JupyterLab.
3. Click the chat icon in the left sidebar and start typing. The assistant uses `claude-sonnet-5-5`, set in `src/utils/jupyter_server_config.py` (the development image copies this file into JupyterLab). Do not pick a model from the settings dropdown, because that list is out of date.

In a notebook cell, run `%load_ext jupyter_ai_magics`, then start a cell with `%%ai anthropic-chat:claude-sonnet-5-5` to ask a question. Notebook content sent to the assistant goes to Anthropic.
