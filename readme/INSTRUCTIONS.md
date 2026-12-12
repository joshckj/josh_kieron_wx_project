# Instructions

[Back to README](../README.md)

## How to run the pipeline

Every setting is in `config/config.yaml`. Change it and run again, no code edits are needed.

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

### Predicting new readings

`src/inference/predict.py` loads a saved model and predicts `maintenance_required` for new readings. Train the models first (any command above), because it uses the files in `saved_models/`.

**Input.** A CSV with one reading per row and these columns: `timestamp`, `machine_id`, `temperature`, `vibration`, `humidity`, `pressure`, `energy_consumption`. These are the same columns as the dataset, without the target and the five derived columns. `inference/input.csv` is an example with 6 rows. A blank `temperature` is allowed (it is filled with the median from training), and a negative `vibration` is converted with `abs()`, the same as in training. If the file also has the derived columns or `maintenance_required`, they are ignored.

**Output.** `inference/predictions.csv`: the input columns plus two new ones.

| Column | Meaning |
| --- | --- |
| `maintenance_required_probability` | The model's probability that the reading needs maintenance |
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
- `logs/evaluations/eval_<timestamp>.json` — evaluation reports

```bash
make logs             # view the latest execution log
make logs-config      # view the latest config.yaml snapshot
make logs-eval        # view the latest evaluation report
```
## How to start the development environment

The development container runs JupyterLab so `eda.ipynb` can be opened and run in the browser.

```bash
make full-dev
```

Open the `http://127.0.0.1:8888` link printed in the terminal (it includes the access token). The project folder is mounted at `/app`, so saved changes to the notebook are written to your computer. Press Ctrl+C to stop.

`make build-dev` only builds the image and `make run-dev` only starts it.

### AI assistant in JupyterLab (optional)

JupyterLab includes Jupyter AI, a chat sidebar that uses Claude.

1. Copy `config/.env.example` to `config/.env` and paste your Anthropic API key. `config/.env` is ignored by git and docker, so the key is never committed or built into the image.
2. Run `make full-dev` and open JupyterLab.
3. Click the chat icon in the left sidebar and start typing. The assistant uses `claude-sonnet-5-5`, set in `build/dev.Dockerfile`. Do not pick a model from the settings dropdown, because that list only has retired models.

In a notebook cell, run `%load_ext jupyter_ai_magics`, then start a cell with `%%ai anthropic-chat:claude-sonnet-5-5` to ask a question. Notebook content sent to the assistant goes to Anthropic.
