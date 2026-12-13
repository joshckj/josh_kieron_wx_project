# Engineered features

[Back to README](../README.md)

The model inputs are the five sensors and two new threshold features. They are built from `features` and `feature_engineering` in `config/config.yaml`.

## Threshold features

| Feature | Definition | Justification |
| --- | --- | --- |
| `temperature_over_90` | 1 if `temperature` >= 90, else 0 | At or above 90 °C, 99.9% of readings need maintenance (5,835 of 5,841). Below 90 the rate is 13.9%. |
| `vibration_over_80` | 1 if `vibration` >= 80, else 0 | At or above 80 mm/s, 99.9% of readings need maintenance (2,286 of 2,288). Below 80 the rate is 17.8%. |

- **Why they are needed.** Logistic Regression draws a straight line through each feature, so it cannot represent a jump. The flags give it the jump. Random Forest and Gradient Boosting can find the cut-offs on their own, but the flags still help them: with the tuned settings, precision falls from 0.991 to 0.915 (Random Forest) and from 0.999 to 0.909 (Gradient Boosting) when `feature_engineering.add_threshold_flags` is `false`. The flags are made before the nulls are filled, so a filled temperature can never look like a breach.
- **How they are made.** `vibration` is converted with `abs()` first, so the flag uses the absolute value. Both flags use "at or above" (>=), the same as the EDA. The cut-offs are set in `features.thresholds` and the flags are switched on with `feature_engineering.add_threshold_flags`.
- **Limitation.** The flag is made before the nulls are filled, so a reading with a null temperature has `temperature_over_90` = 0 even if the real temperature was higher. About 950 of the 14,000 null temperatures are expected to be at or above 90 °C (6.8% of the known readings are), and 922 show up as readings with `anomaly_flag` = 1, no visible breach and a null temperature. All 922 need maintenance and no model can flag them (see [FINDINGS.md](FINDINGS.md)).

## Columns not used as features

| Columns | Reason |
| --- | --- |
| `machine_status`, `anomaly_flag`, `predicted_remaining_life`, `failure_type`, `downtime_risk` | They determine the target exactly (data leakage). Not listed in `features.sensors`, so the column selection discards them. |
| `machine_id`, `timestamp` | No significant effect on the target. `encode_machine_id` is `false`, so `machine_id` is dropped. |

`humidity`, `pressure` and `energy_consumption` showed no difference between the classes but are kept for now. Their importance is checked with permutation importance, and they can be removed in `features.sensors`.

## Processing applied to the features

| Processing | Applied to | Reason |
| --- | --- | --- |
| Random-draw imputation (`SampleImputer`) | All models, fitted on the training split only | `temperature` has 14% nulls. Each null gets a random value from the known training temperatures, so the distribution keeps its shape. The median would put 14% of the rows on one value (17.4% of the rows within 0.5 of the median, against 3.9% originally) and lower the standard deviation from 10.04 to 9.31. Nothing predicts temperature (the machine, the other sensors and the neighbouring readings are unrelated to it), so no method is more accurate per row than the median, and the draw has a higher error (RMSE 14.2 against 10.1). Forward fill, backward fill and the average of the neighbours give the same distribution as the draw, but they need the rows in time order, so they cannot be fitted on the training split only or used on a single new reading. The one version that was more accurate needs the derived columns, which leak the target. The strengths and weaknesses of the draw, and why we kept it, are in [FINDINGS.md](FINDINGS.md#why-we-keep-the-random-draw-strengths-and-weaknesses). |
| `StandardScaler` | Logistic Regression only | The sensors have very different ranges (pressure 1 to 5, vibration up to 114). Trees only compare a value with a cut-off, so they do not need it. |
| Stratified split | All models | Keeps 19.7% "Yes" in both the train and test sets. |
| Class weights (`balanced`) | All three models (set in `config/config.yaml`) | The target is imbalanced. A "Yes" reading counts about 4 times as much as a "No" reading. In our tests they do not change recall or precision at the 0.5 threshold, they only raise the predicted probabilities ([METRICS.md](METRICS.md)). |

No categorical encoding is needed, because the only text and category columns are not used as inputs. Rolling-window features exist in the code (`add_rolling_features`) but are switched off, because they look at earlier rows.

## Checks for data leakage

Leakage means the model learns from information it would not have when it makes a real prediction, so the test scores look better than they will be in use. The pipeline prevents it in four ways:

| Risk | How it is handled |
| --- | --- |
| Columns that give away the target | The five derived columns determine `maintenance_required` exactly ([FINDINGS.md](FINDINGS.md)), so they are left out of `features.sensors`, the list of columns the models may use. Every column that is not listed is discarded in `FeatureEngineer.transform`, before the split, and a new column in the data stays out until someone lists it. |
| Statistics learned from the test rows | The split is made before anything is fitted. The imputer and the scaler sit inside each model's pipeline, so they are fitted on the training rows only, and refitted in every cross-validation fold. |
| Steps before the split | Only steps that learn nothing from the data run before the split: `abs()` on vibration, the threshold flags (fixed cut-offs from the config) and dropping exact duplicate rows. None of them uses the target. Dropping duplicates before the split also stops the same reading from appearing in both train and test. |
| Features that look at other rows | The rolling-window features are switched off (`add_rolling_features: false`). |

We also tested the two places where some leakage could still happen:

- **The 90 °C and 80 mm/s cut-offs were found in the EDA on all 100,000 readings, including the rows that later form the test split.** We repeated the search on the training split only. It gives the same cut-offs: in the training rows, 4,664 of the 4,669 readings at or above 90 °C and 1,857 of the 1,858 readings at or above 80 mm/s need maintenance, against 13.9% and 17.8% below them. The test rows are not needed to find the cut-offs.
- **The readings are a time series, one per minute per machine, but the split is random.** A random split puts neighbouring minutes of the same machine in both train and test, and the model could learn from the "future". We trained again with a time-based split (`preprocessing.split.strategy: time`): the models train on the readings up to 25 Feb 2025 and are tested on the readings after it. The scores barely change:

| Model | Split | Recall | Precision | PR-AUC | Balanced accuracy |
| --- | --- | --- | --- | --- | --- |
| Logistic Regression | Random (stratified) | 0.407 | 0.999 | 0.599 | 0.704 |
| Logistic Regression | Time-based | 0.405 | 1.000 | 0.597 | 0.702 |
| Random Forest | Random (stratified) | 0.407 | 0.991 | 0.600 | 0.703 |
| Random Forest | Time-based | 0.406 | 0.982 | 0.594 | 0.702 |

The models use each reading on its own, and the EDA found no effect of time ([FINDINGS.md](FINDINGS.md)), so nearby rows give the model nothing extra. The stratified split is kept because it holds the "Yes" share at 19.7% in both splits. The time-based split remains in the config for anyone who wants to repeat the check, and `python -m experiments.model_comparison --only split` reproduces this table (the tables above use the saved models' settings, with tuning on).
