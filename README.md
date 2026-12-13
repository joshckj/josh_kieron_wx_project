# EGT309 Project: Machine Maintenance Prediction

**Group name:** Josh+Kieron+Weixiang

**Members:** Josh, Kieron, Weixiang

**GitHub repository:** https://github.com/joshckj/josh_kieron_wx_project

The pipeline predicts `maintenance_required` (1 = the machine needs maintenance) from the sensor readings of 50 machines in `data/proj_machine_readings.csv` (100,000 readings, one per minute). It loads and cleans the data, builds features, trains and tunes three models (Logistic Regression, Random Forest, Gradient Boosting), evaluates them on a held-out test split and saves them for prediction. Every setting is in `config/config.yaml`, and the pipeline runs in Docker.

## Results at a glance

Test split of 20,000 readings (3,939 need maintenance), threshold 0.5, saved models:

| Model | Recall | Precision | F1 | PR-AUC |
| --- | --- | --- | --- | --- |
| Logistic Regression | 0.407 | 0.999 | 0.579 | 0.599 |
| Random Forest | 0.407 | 0.991 | 0.578 | 0.600 |
| Gradient Boosting | 0.407 | 0.999 | 0.579 | 0.583 |

- **All three models find the same 41% of the readings that need maintenance, and almost every alert is correct.** They learned the rule the EDA found: at or above 90 °C or 80 mm/s, 99.9% of readings need maintenance. Of the other 59% of the maintenance readings, 4.7 points are readings at or above 90 °C whose temperature is null, which no model can see, and for the remaining 54.7% the sensors do not differ from the readings that need no maintenance, so no model can do better with the sensors alone ([readme/FINDINGS.md](readme/FINDINGS.md)). Seven other classifiers reach the same recall ([readme/MODELS.md](readme/MODELS.md)).
- **Most important features** (permutation importance, all three models): `temperature` (mainly through `temperature_over_90`) first, `vibration` second. `humidity`, `pressure` and `energy_consumption` contribute almost nothing.
- **Recommended model: Random Forest, but it is a close call.** Its PR-AUC is the highest (0.600, only 0.001 above Logistic Regression), and its probabilities for the readings below both cut-offs vary, so the threshold table can show a trade between precision and recall. The three models have the same recall, Logistic Regression and Gradient Boosting have the highest precision (0.999), and Logistic Regression is the easiest to explain ([readme/MODELS.md](readme/MODELS.md), "Model selection").

## Who wrote what

Based on the git history (`git blame` for the current code). Each member walks through their own files in the presentation.

| Member | .py files | Other files | Main file for the code quality assessment |
| --- | --- | --- | --- |
| Josh | `src/pipeline/data_loader.py`, `src/pipeline/transformation.py`, `src/models/base_model.py`, `src/models/gradient_boosting.py`, `src/evaluation/evaluate.py`, `src/utils/config_loader.py`, `src/utils/paths.py`, `src/utils/logger.py` (first version), `src/utils/jupyter_server_config.py`, `src/main.py` (pipeline steps and train/evaluate modes), part of `src/pipeline/feature_engineering.py` (column selection, binning), `experiments/model_comparison.py` (the model, tuning metric and split comparisons in [readme/MODELS.md](readme/MODELS.md)) | `eda.ipynb`, `build/dev.Dockerfile`, `build/pipeline.Dockerfile`, `Makefile` (container targets), `config/config.yaml` (features, transformation, models, evaluation), oversaw other files for the team | `src/pipeline/data_loader.py` |
| Kieron | `src/pipeline/feature_engineering.py` (threshold flags, rolling features, column dropping), `src/models/random_forest.py`, `src/inference/predict.py`, `src/main.py` (model list, choosing models with `--models`) | `run.sh`, `inference/input.csv`, `Makefile` (`train` and `predict` targets), `config/config.yaml` (random forest and inference settings) | `src/pipeline/feature_engineering.py` |
| Weixiang | `src/pipeline/preprocessing.py`, `src/models/logistic_regression.py`, `src/utils/run_tracker.py`, `src/utils/logger.py` (file logging), `src/main.py` (run logging, config snapshots, saving evaluation reports) | `docker-compose.yaml` (first version, `logs/` mount), `Makefile` (`logs` targets), `config/config.yaml` (data, preprocessing and logistic regression settings) | `src/pipeline/preprocessing.py` |

## Instructions on how to run the pipeline

Full instructions, with Docker, without Docker, `run.sh`, prediction and logs, are in [readme/INSTRUCTIONS.md](readme/INSTRUCTIONS.md). In short, from the project root:

```bash
make deploy        # Docker (Docker Desktop must be running): build, train all three models, print the reports
./run.sh           # without Docker (after: pip install -r requirements.txt)
make predict       # predict the rows in inference/input.csv with the saved Random Forest
```

On Windows PowerShell without `make`, use `docker compose build pipeline` then `docker compose run --rm pipeline` (see INSTRUCTIONS.md). Training all three models with tuning takes about 3 to 4 minutes.

**What the pipeline does** (`src/main.py`):

```mermaid
flowchart TD
    A[Raw CSV data] --> B[data_loader: load into SQLite and read back]
    B --> C[preprocessing.clean: drop duplicates, fix negative vibration]
    C --> D[feature_engineering: add the two threshold flags, keep only the chosen columns]
    D --> E[preprocessing.split: stratified train and test split]
    E -- train rows --> F[Model pipeline: impute and scale, then classifier, tuned with cross validation]
    E -- test rows --> G[evaluation: metrics, thresholds, feature importance]
    F --> G
    F --> H[Saved models]
    G --> I[Run log, config snapshot and report in logs]
    H --> J[predict.py: predict rows from input csv]
```

1. `data_loader`: loads the CSV into SQLite once and reads it back with SQL.
2. `preprocessing.clean`: drops duplicate rows and converts negative `vibration` with `abs()`.
3. `feature_engineering`: adds the two threshold features, then keeps only the columns listed in `features.sensors` (plus the id, timestamp and target). Everything else, including the five leaking columns, is discarded.
4. `preprocessing.split`: stratified train/test split (80/20, seeded).
5. `transformation`: imputes `temperature`, scales and encodes. It sits inside each model's pipeline, so it is fitted on the training rows only, including in every cross-validation fold.
6. `models`: trains and tunes Logistic Regression, Random Forest and Gradient Boosting (random search, 5-fold stratified cross-validation).
7. `evaluation`: recall, precision, F1, PR-AUC, confusion matrix, threshold table and permutation feature importance on the test split.
8. Saves each model to `saved_models/`, and the run log, config snapshot and report to `logs/`.

## Instructions on how to start the Docker development environment

```bash
make full-dev      # builds the development image and starts JupyterLab for eda.ipynb
```

Open the `http://127.0.0.1:8888` link that is printed. The PowerShell commands and the optional AI assistant are in [readme/INSTRUCTIONS.md](readme/INSTRUCTIONS.md).

## Summary of key findings of the EDA

The full analysis, with plots and an insight under each output, is in `eda.ipynb`. The details and figures are in [readme/FINDINGS.md](readme/FINDINGS.md).

- **Data:** 100,000 readings, 50 machines, 13 columns, one reading per minute from 1 Jan to 11 Mar 2025.
- **Imbalanced target:** 19.7% need maintenance, so always predicting "No" is 80.3% accurate. We judge the models on recall, precision, F1 and PR-AUC, not accuracy.
- **Nulls:** 14% of `temperature` is null, spread evenly over the classes and machines (chi-square p = 0.31 and 0.90). Filling with the median would put 14% of the rows on one value (17.4% of the rows within 0.5 of the median, against 3.9% originally). We fill with a random draw from the known training temperatures, which keeps the distribution. Forward fill, backward fill and neighbour averages need the rows in time order and cannot be fitted on the training split only, and nothing predicts temperature anyway (neighbouring readings are unrelated, correlation 0.007). The draw costs Random Forest some precision (0.986 against 0.996 with a median fill) and a drawn value can look like a breach, so the strengths, weaknesses and alternatives are listed in [readme/FINDINGS.md](readme/FINDINGS.md#why-we-keep-the-random-draw-strengths-and-weaknesses).
- **Invalid values:** 6.7% of `vibration` is negative, with the same spread and maintenance rate as the positive values, so we use `abs()`.
- **Outliers:** all the high `temperature` and `vibration` outliers need maintenance, so they are kept.
- **The effect is a jump:** the maintenance rate is flat, then 100% at or above 90 °C and at or above 80 mm/s. These two levels explain 40.6% of the maintenance readings. Another 4.7% are readings at or above 90 °C whose temperature is null (all 922 have `anomaly_flag` = 1 and need maintenance), and the sensors do not explain the other 54.7%.
- **Leakage:** the five derived columns (`machine_status`, `anomaly_flag`, `predicted_remaining_life`, `failure_type`, `downtime_risk`) determine the target exactly, so they are not in the list of columns the models may use (`features.sensors`).
- **No effect of machine or time** (chi-square p-values 0.24, 0.35 and 0.72), and the sensors are not correlated with each other.

## Explanation and justification of the engineered features

Details and leakage checks: [readme/FEATURES.md](readme/FEATURES.md).

- **`temperature_over_90` and `vibration_over_80`** (1 if the reading is at or above the level). The EDA found that the maintenance rate jumps to 99.9% at these levels. Logistic Regression draws a straight line through each input and cannot represent a jump, so the flags give it one (without them its precision falls from 0.999 to 0.290). The tree models find the cut-offs themselves, but the flags still help them: without the flags their precision falls from about 0.99 to about 0.91. A likely reason is that the flags are made before the nulls are filled, so a filled temperature can never look like a breach.
- **Not used:** the five leaking columns, `machine_id` and `timestamp` (no effect). `humidity`, `pressure` and `energy_consumption` are kept so that their importance can be shown, and it is almost zero.
- **Processing:** random-draw imputation of `temperature`, `StandardScaler` for Logistic Regression only, a stratified split, and balanced class weights (they do not change recall or precision at the 0.5 threshold, they only raise the predicted probabilities, see [readme/METRICS.md](readme/METRICS.md)). All of it is fitted on the training rows only.
- **Leakage checks:** the split comes before anything is fitted, and a time-based split gives almost the same scores as the random split.

## Explanation of the choice of models and justification of the tuning methods

Details, with a criteria table for each model and the evidence: [readme/MODELS.md](readme/MODELS.md).

| Model | Why it is in the pipeline | Chosen by tuning |
| --- | --- | --- |
| Logistic Regression | The simple, explainable baseline. One weight per input, fast, and it needs the threshold features | `C` 0.01, lbfgs |
| Random Forest | Bagged trees. Finds the cut-offs itself, is not pulled by the outliers, and gives probabilities that can be used to choose a threshold | 100 trees, depth 10, leaf 1 |
| Gradient Boosting | Boosted trees (`HistGradientBoostingClassifier`). Fast on 100,000 rows, finds the cut-offs itself | learning rate 0.03, 100 iterations, depth 3 |

- **Why these three:** they cover three families (linear, bagging, boosting). We tested eight other classifiers (Decision Tree, Extra Trees, AdaBoost, k-NN, Naive Bayes, linear and RBF SVM, neural network) with `experiments/model_comparison.py` (`make compare-models`). Each is a variant of one of the three or has a weakness for this data, and none scores clearly better (Extra Trees, Naive Bayes and the linear SVM tie with them).
- **Tuning:** random search over a parameter grid (10 tries), scored with stratified 5-fold cross-validation on the training split, with `balanced_accuracy`, because the target is imbalanced. The test split is never used for tuning. Train and CV scores are compared to check for overfitting. Scoring the search with PR-AUC instead would raise Gradient Boosting from 0.583 to 0.601 and change nothing for the other two ([readme/METRICS.md](readme/METRICS.md)).
- **Tuning and the settings** are in `config/config.yaml` (`models.tuning`), and can be switched off or changed without editing the code.

## Choice of metrics

Details, the full results and the feature importance table: [readme/METRICS.md](readme/METRICS.md).

- **Recall of the "maintenance required" class is the main metric.** A missed reading is a machine that needs maintenance and gets none, which is the failure the alert system is meant to prevent.
- **Precision** measures the cost of false alarms, **F1** combines the two, and **PR-AUC** measures how well the readings are ranked at any threshold. It suits a rare class: guessing scores 0.197.
- **Balanced accuracy** scores cross-validation and tuning, because flagging everything or nothing both give only 0.5.
- **How they work together:** recall is the result we judge by, but all three models reach the same recall (0.407, limited by the sensors), so precision and PR-AUC are what separate the models.
- **Accuracy is not used for decisions.** The "always No" baseline already scores 0.803.
- **The threshold** (0.5) is in the config. The report shows precision and recall from 0.1 to 0.9, so the balance can be changed without retraining.

## File structure

```
.
├── README.md                     this file
├── readme/
│   ├── INSTRUCTIONS.md           how to run the pipeline and start the development environment
│   ├── FINDINGS.md               EDA summary
│   ├── FEATURES.md               engineered features
│   ├── MODELS.md                 choice of models, tuning and model selection
│   ├── METRICS.md                choice of metrics and results
│   └── images/                   figures from eda.ipynb used in FINDINGS.md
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
│   └── utils/                    config loader, shared paths, logger, config snapshot and JupyterLab AI settings
├── experiments/
│   └── model_comparison.py       reproduces the model comparisons in MODELS.md (other models, tuning metric, split check)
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
├── .gitattributes                keeps run.sh and the Makefile on LF line endings
└── .gitignore
```
