# EGT309 Project: Machine Maintenance Prediction

**Group name:** Josh+Kieron+Weixiang

**Members:** Josh, Kieron, Weixiang

The pipeline predicts `maintenance_required` from the machine sensor readings in `data/proj_machine_readings.csv`.

## Contents

1. [Who wrote what](#1-who-wrote-what)
2. [Project structure](#2-project-structure)
3. [How to run the pipeline](#3-how-to-run-the-pipeline)
4. [How to start the development environment](#4-how-to-start-the-development-environment)
5. [Summary of EDA findings](#5-summary-of-eda-findings)
6. [Engineered features](#6-engineered-features)
7. [Choice of models and tuning](#7-choice-of-models-and-tuning)
8. [Choice of metrics](#8-choice-of-metrics)

## 1. Who wrote what

| Member | Files |
| --- | --- |
| Josh | TBD |
| Kieron | TBD |
| Weixiang | TBD |

## 2. Project structure

```
.
├── config/config.yaml            all settings: data paths, features, preprocessing, model parameters, tuning
├── data/proj_machine_readings.csv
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
│   └── utils/                    config loader, logger and JupyterLab AI settings
├── saved_models/                 trained model (.joblib)
├── build/                        Dockerfiles for the development and pipeline containers
├── eda.ipynb                     exploratory data analysis
├── Makefile                      shortcuts for the Docker commands
├── docker-compose.yaml
├── requirements.txt              packages for the pipeline
└── requirements-dev.txt          pipeline packages plus Jupyter and plotting
```

## 3. How to run the pipeline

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

To run `eda.ipynb` locally without Docker:

```bash
pip install -r requirements-dev.txt
jupyter lab eda.ipynb
```

## 4. How to start the development environment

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

## 5. Summary of EDA findings

The full analysis, with plots and insights under each output, is in `eda.ipynb` (Steps 1 to 6).

**Dataset.** 100,000 readings from 50 machines, one reading per minute from 1 Jan to 11 Mar 2025, with no missing minutes and no duplicate rows. There are 13 columns: `timestamp`, `machine_id`, five sensors (`temperature`, `vibration`, `humidity`, `pressure`, `energy_consumption`), five derived columns (`machine_status`, `anomaly_flag`, `predicted_remaining_life`, `failure_type`, `downtime_risk`) and the target `maintenance_required`.

**Target.** 80.3% of readings are 0 (no maintenance) and 19.7% are 1 (maintenance required). A model that always predicts 0 would be 80.3% accurate, so accuracy alone is not a good metric.

**Data quality**

| Issue | Finding | Handling |
| --- | --- | --- |
| Nulls | Only `temperature` has nulls: 14,000 (14%), spread evenly over both classes (14.1% and 13.8%) and over all machines (12.6% to 15.7%) | Filled with the median (`SimpleImputer`) |
| Invalid values | 6,703 `vibration` readings (6.7%) are negative. They have the same spread as the positive readings and the maintenance rate is the same (19.6% vs 19.7%) | Converted with `abs()` |
| Outliers | All 298 high `temperature` outliers (above 102.03) and all 350 high `vibration` outliers (above 90.30) have `maintenance_required` = 1 | Kept |
| Types | `timestamp` is text, `machine_id` is a number but is a label | Converted to datetime and category |
| `humidity`, `pressure`, `energy_consumption` | Uniform distributions, no nulls, no outliers | No cleaning |

**Key findings**
- **Only `temperature` and `vibration` differ between the classes.** Their correlations with the target are 0.26 and 0.11. The means of `humidity`, `pressure` and `energy_consumption` are the same for both classes.
- **The effect is a jump, not a trend.** The maintenance rate is flat (about 12% to 14% for temperature, 17% to 18% for vibration) and then becomes 100% at or above 90 °C and at or above 80 mm/s. 99.9% of the 5,841 readings at or above 90 °C and of the 2,288 readings at or above 80 mm/s need maintenance. Together the two levels explain 40.6% of the maintenance readings and only 8 of the 80,303 others.
- **The sensors alone are limited for the other 59.4%.** For the 9,296 maintenance readings without a breach and with a known temperature, the sensor averages equal those of the readings that need no maintenance (for example temperature 73.63 vs 73.63). Recall from the sensors is therefore expected to be limited.
- **The five derived columns are data leakage.** Maintenance is required for all 19,697 readings with `machine_status` = 2, `anomaly_flag` = 1, `failure_type` other than Normal, or `predicted_remaining_life` below 20, and for none of the other 80,303. A model given these columns would only learn this rule, so they are excluded from the inputs.
- **The sensors are not correlated with each other** (largest correlation 0.01), so there is no multicollinearity.
- **Machine and time have no effect.** The maintenance rate varies between 17.3% and 21.5% across machines, but a chi-square test finds no significant difference for machine (p = 0.24), hour of day (p = 0.35) or day of week (p = 0.72).

**How the findings affect model development**
- Imbalanced target: stratified split, class weights, and metrics other than accuracy (section 8).
- The effect is a jump: threshold features for Logistic Regression (section 6), and tree models that find the cut-offs on their own.
- Leakage: the five derived columns, `machine_id` and the time features are not used as inputs.

## 6. Engineered features

The model inputs are the five sensors and two new threshold features. They are built from `features` and `feature_engineering` in `config/config.yaml`.

### Threshold features

| Feature | Definition | Justification |
| --- | --- | --- |
| `temperature_over_90` | 1 if `temperature` >= 90, else 0 | At or above 90 °C, 99.9% of readings need maintenance (5,835 of 5,841). Below 90 the rate is 13.9%. |
| `vibration_over_80` | 1 if `vibration` >= 80, else 0 | At or above 80 mm/s, 99.9% of readings need maintenance (2,286 of 2,288). Below 80 the rate is 17.8%. |

- **Why they are needed.** Logistic Regression draws a straight line through each feature, so it cannot represent a jump. The flags give it the jump. Random Forest and Gradient Boosting find the cut-offs on their own, so the flags are mainly for Logistic Regression.
- **How they are made.** `vibration` is converted with `abs()` first, so the flag uses the absolute value. Both flags use "at or above" (>=), the same as the EDA. The cut-offs are set in `features.thresholds` and the flags are switched on with `feature_engineering.add_threshold_flags`.
- **Limitation.** Readings with a null temperature are filled with the median before the flag is made, so `temperature_over_90` is 0 for them even if the real temperature was higher.

### Columns not used as features

| Columns | Reason |
| --- | --- |
| `machine_status`, `anomaly_flag`, `predicted_remaining_life`, `failure_type`, `downtime_risk` | They determine the target exactly (data leakage). Listed in `features.exclude_leakage`. |
| `machine_id`, `timestamp` | No significant effect on the target. `encode_machine_id` is `false`, so `machine_id` is dropped. |

`humidity`, `pressure` and `energy_consumption` showed no difference between the classes but are kept for now. Their importance is checked with permutation importance, and they can be removed in `features.sensors`.

### Processing applied to the features

| Processing | Applied to | Reason |
| --- | --- | --- |
| Median imputation | All models, fitted on the training split only | `temperature` has 14% nulls. The median is used because the column has outliers. Median of the same machine and `IterativeImputer` on the other sensors were no more accurate. The one version that was more accurate needs the derived columns, which leak the target. |
| `StandardScaler` | Logistic Regression only | The sensors have very different ranges (pressure 1 to 5, vibration up to 114). Trees only compare a value with a cut-off, so they do not need it. |
| Stratified split | All models | Keeps 19.7% "Yes" in both the train and test sets. |
| Class weights (`balanced`) | Logistic Regression and Gradient Boosting (set in `config/config.yaml`). Random Forest TBD | The target is imbalanced. A "Yes" reading counts about 4 times as much as a "No" reading. |

No categorical encoding is needed, because the only text and category columns are not used as inputs. Rolling-window features exist in the code (`add_rolling_features`) but are switched off, because they look at earlier rows.

## 7. Choice of models and tuning

Three models are trained, each a subclass of `BaseModel` (`src/models/base_model.py`). The imputation, encoding and scaling step sits inside each model's scikit-learn pipeline, so it is refitted on the training rows only, including in every cross-validation fold and tuning candidate. Nothing is learned from the test split.

### Logistic Regression

TBD

### Random Forest

Uses scikit-learn's `RandomForestClassifier` (`src/models/random_forest.py`).

**Why this model**

The table follows the algorithm selection factors from the course notes (dataset, assumptions of the algorithm, interpretability) and adds overfitting.

| Criterion | How it applies to this data | Strength or weakness |
| --- | --- | --- |
| Imbalanced target | Only 19.7% of the readings need maintenance. `class_weight: balanced` in `config.yaml` gives a "Yes" reading about 4 times the weight of a "No" reading when each tree chooses its splits. | Strength, with a limit. As with Gradient Boosting, the class weights did not raise recall in our tests (0.400 with and without them), and precision barely changed (0.999 to 0.997). For the readings with no breach, the sensors do not separate the classes, so there is nothing more for the weights to find. |
| Outliers | The high `temperature` and `vibration` outliers are kept because all of them need maintenance (EDA Steps 2.5 and 2.6). Trees only compare a value with a cut-off, so an extreme value has no more pull than a value just above the cut-off. | Strength. A linear model would be pulled by them. |
| Scaling | The sensors have very different ranges, but trees do not use distances or coefficients, so they are not scaled (`scaler_override = "none"`). | Strength. Only Logistic Regression uses the scaler. |
| Assumptions of the algorithm | There is no assumption of a straight-line relationship. Each tree learns the jump at 90 °C and 80 mm/s as a split. Each tree is trained on a random sample of the rows (bootstrap), and each split only looks at a random 2 of the 7 inputs (`max_features: sqrt`). The trees therefore make different mistakes, and the vote of all trees averages them out. | Strength. The two threshold flags are not needed for it. |
| Dataset size | About 100,000 rows and 7 inputs. The trees are independent, so they are built in parallel on all CPU cores (`n_jobs = -1` by default in the class). 200 trees take about 5 seconds. | Strength. It is slower than Gradient Boosting (about 1.4 seconds), because it searches the exact values for each split instead of 255 bins. |
| Interpretability | A forest of 200 trees cannot be read like a single tree. It does have built-in `feature_importances_` (mean decrease in impurity), returned by `feature_importances()`. | Partly a strength. Impurity importance shares the credit between features that hold the same information. It gives the flags 0.31 (`temperature_over_90`) and 0.13 (`vibration_over_80`), but permutation importance (the pipeline's main ranking) gives them only 0.017 and 0.004, because the raw `temperature` and `vibration` already hold that information. Both methods agree that `humidity`, `pressure` and `energy_consumption` add almost nothing (impurity 0.01 or less, permutation about 0). |
| Overfitting | With no limits, each tree grows until every leaf holds one class, so it memorises the training rows. In our tests the unlimited forest scored 1.0 balanced accuracy on train but 0.698 on test, precision fell to 0.914, and the saved model was 370 MB. With `max_depth: 10` and `min_samples_leaf: 20`, train, CV and test balanced accuracy were 0.704, 0.704 and 0.700, precision was 0.997, and the model was 3.8 MB. | Weakness when unlimited. Averaging lowers the variance between trees but does not stop each tree from fitting the noise, so the depth and leaf limits below are needed. `cross_validate()` compares the train score with the CV score. |

**Why not a single decision tree.** A single tree learns the same cut-offs and is easier to read, but it changes a lot when the training rows change. We tested both with the same limits (depth 10, at least 20 readings per leaf) on 5 random splits. The single tree had precision between 0.83 and 0.92 and PR-AUC between 0.58 and 0.60. The forest had precision between 0.990 and 0.997 and PR-AUC between 0.61 and 0.62. Recall was about the same for both (0.40 to 0.43). The random choice of inputs at each split also matters. Letting every split use all 7 inputs (`max_features: null`, bagging only) lowered precision to 0.948 and took 14 seconds instead of 6, because the trees become alike and their mistakes no longer cancel out.

**Settings** (`models.random_forest.params` in `config/config.yaml`)

| Parameter | Value |
| --- | --- |
| `n_estimators` | 200 |
| `max_depth` | 10 |
| `min_samples_leaf` | 20 |
| `max_features` | sqrt |
| `class_weight` | balanced |

- The scores stop changing from 50 trees (PR-AUC 0.609 for 50 to 400 trees). 200 keeps the averaged probabilities stable and trains in about 5 seconds.
- Depths 6 and 10 gave the same test scores. 10 is used so the trees still have room if more features are switched on (for example the rolling features).

**Tuning**
- Tuning is controlled by `models.tuning` in `config/config.yaml`. It is off by default (`enabled: false`), so the settings above are used as they are.
- When switched on, it runs `GridSearchCV` (`method: grid`) or `RandomizedSearchCV` (`method: random`, `n_iter: 10`). Both use stratified 5-fold cross-validation on the training split and are scored with `balanced_accuracy`, because the target is imbalanced.
- The search values are `n_estimators` in [100, 200, 400], `max_depth` in [6, 10, 15] and `min_samples_leaf` in [1, 20, 50]. That is 27 combinations, so a random search with 10 tries covers part of them. Unlimited depth (`None`) is left out because it overfits and makes a very large model file.
- The best settings are refitted on all the training rows.
- `cross_validate()` reports the train score against the CV score to check for overfitting.

### Gradient Boosting

Uses scikit-learn's `HistGradientBoostingClassifier` (`src/models/gradient_boosting.py`).

**Why this model**

The table follows the algorithm selection factors from the course notes (dataset, assumptions of the algorithm, interpretability) and adds overfitting.

| Criterion | How it applies to this data | Strength or weakness |
| --- | --- | --- |
| Imbalanced target | Only 19.7% of the readings need maintenance. Boosting gives a higher weight to the minority class, and `class_weight: balanced` in `config.yaml` adds to this. | Strength, with a limit. In our tests the class weights did not raise recall and lowered precision slightly (0.999 to 0.976 on one split). The EDA explains why: for the readings with no breach, the sensors do not separate the classes. |
| Outliers | The high `temperature` and `vibration` outliers are kept because all of them need maintenance (EDA Steps 2.5 and 2.6). Trees only compare a value with a cut-off, so an extreme value has no more pull than a value just above the cut-off. | Strength. A linear model would be pulled by them. |
| Scaling | The sensors have very different ranges, but trees do not use distances or coefficients, so they are not scaled (`scaler_override = "none"`). | Strength. Only Logistic Regression uses the scaler. |
| Assumptions of the algorithm | There is no assumption of a straight-line relationship or of uncorrelated inputs. It finds the jump at 90 °C and 80 mm/s on its own, and can combine the sensors. | Strength. The two threshold flags are not needed for it. |
| Dataset size | About 100,000 rows and 7 inputs. The histogram method groups each feature into at most 255 bins, so training takes a few seconds. | Strength. |
| Interpretability | A boosted model is a sum of many trees. It is harder to explain than Logistic Regression coefficients, and `HistGradientBoostingClassifier` has no built-in `feature_importances_`. | Weakness. The pipeline ranks features with permutation importance instead (`evaluation` section of `config/config.yaml`). It shuffles one feature at a time on the test split and measures the drop in `average_precision`. |
| Overfitting | Boosting adds trees one after another and can fit the noise. The EDA shows that 59.4% of the maintenance readings are not explained by the sensors, so there is a lot of noise to fit. In our tests, bigger models (depth 10 to 12, 500 to 1,000 iterations) lowered the test accuracy (0.882 to 0.874) and precision (0.98 to 0.88) without raising recall. | Weakness. This is why the settings below are moderate, and `cross_validate()` compares the train score with the CV score. |

**Why not XGBoost or the older scikit-learn class.** The older `GradientBoostingClassifier` is not used because it finds exact splits and is much slower on 100,000 rows. XGBoost uses the same histogram method, so speed is not the difference. We tested it on 5 random splits. With matching regularisation it scores the same (accuracy 0.881, PR-AUC 0.616). At the same size with its default depth-wise tree growth it overfits more (precision 0.820 against 0.957), because it allows more leaves per tree and needs `min_child_weight`, `reg_lambda` and a smaller depth set by hand to match. `HistGradientBoostingClassifier` limits each tree to 31 leaves with at least 20 readings per leaf, which suits this noisy target without tuning. XGBoost's advantages are built-in feature importances and more regularisation settings (`gamma`, L1, subsampling). Neither is needed here, because permutation importance already works for any model.

**Settings** (`models.gradient_boosting.params` in `config/config.yaml`)

| Parameter | Value |
| --- | --- |
| `learning_rate` | 0.1 |
| `max_iter` | 200 |
| `max_depth` | 6 |
| `class_weight` | balanced |

**Tuning**
- Tuning is controlled by `models.tuning` in `config/config.yaml`. It is off by default (`enabled: false`), so the settings above are used as they are.
- When switched on, it runs `GridSearchCV` (`method: grid`) or `RandomizedSearchCV` (`method: random`, `n_iter: 10`). Both use stratified 5-fold cross-validation on the training split and are scored with `balanced_accuracy`, because the target is imbalanced.
- The search values are `learning_rate` in [0.03, 0.1, 0.3], `max_iter` in [100, 200, 400] and `max_depth` in [3, 6, 10]. That is 27 combinations, so a random search with 10 tries covers part of them.
- The best settings are refitted on all the training rows.
- `cross_validate()` reports the train score against the CV score to check for overfitting.

## 8. Choice of metrics

TODO
