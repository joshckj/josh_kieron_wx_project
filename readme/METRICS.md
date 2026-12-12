# Choice of metrics

[Back to README](../README.md)

The metrics are computed in `src/evaluation/evaluate.py` on the test split (20,000 readings, 3,939 of them "Yes"). The settings are in the `evaluation` section of `config/config.yaml`.

## Why not accuracy

80.3% of the readings need no maintenance, so a model that always predicts "No" is 80.3% accurate while finding no machine that needs maintenance. Accuracy is printed in the report, next to this 0.803 baseline, but no decision is based on it.

## Metrics used

| Metric | What it measures | Why it matters for this problem |
| --- | --- | --- |
| **Recall** ("Yes" class) | Of the readings that need maintenance, the share the model flags | **Main metric.** A missed reading is a machine that needs maintenance and gets none, which can lead to an unscheduled breakdown during production. Avoiding that is the purpose of the alert system in the problem statement. |
| **Precision** ("Yes" class) | Of the readings the model flags, the share that really need maintenance | The cost of false alarms. If precision is low, the maintenance team is sent to machines that are fine and may start to ignore the alerts. |
| **F1** | Combines recall and precision into one number | Shows whether a gain in recall is paid for with too many false alarms. |
| **PR-AUC** (average precision) | Precision and recall over all thresholds, not only 0.5 | Measures how well the model ranks "Yes" readings above "No" readings, whatever threshold is chosen later. It is suited to a rare class: random guessing scores 0.197 (the share of "Yes"), so the baseline is clear. ROC-AUC is also printed, but with a rare class it can look good even when precision is poor. |
| **Balanced accuracy** | The average of the recall on "Yes" and the recall on "No" | Used to score cross-validation and tuning (`models.scoring`). It cannot be gamed: flagging every reading gives recall 1.0 but balanced accuracy only 0.5, and flagging none gives 0.5 too. Tuning on recall alone would pick the model that flags everything. |
| **Confusion matrix** | The counts of correct alerts, missed readings and false alarms | Turns the rates into numbers the maintenance team can picture. |

## Threshold

A reading is predicted "Yes" when the predicted probability is at or above `evaluation.threshold` (0.5). The report also shows precision and recall at thresholds from 0.1 to 0.9. A lower threshold catches more of the readings that need maintenance but raises more false alarms. The threshold can be changed in `config/config.yaml` without retraining, so the company can choose the balance it wants.

## Results on the test split (threshold 0.5)

| Model | Recall | Precision | F1 | PR-AUC | Balanced accuracy | Readings found (of 3,939) | False alarms (of 16,061) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Logistic Regression | 0.407 | 0.999 | 0.579 | 0.597 | 0.704 | 1,604 | 2 |
| Gradient Boosting | 0.409 | 0.976 | 0.576 | 0.614 | 0.703 | 1,611 | 39 |
| Random Forest | 0.407 | 0.996 | 0.578 | 0.615 | 0.703 | 1,604 | 6 |

All three models beat the baselines by a wide margin (PR-AUC about 0.6 against 0.197), and all three reach almost the same recall and precision at the 0.5 threshold. The EDA explains why:

- The test split has 1,606 readings at or above 90 °C or 80 mm/s. Almost all of them need maintenance, and these are the readings every model flags. At the 0.5 threshold, all three models have in effect learned the rule that the EDA found.
- The other 2,335 readings that need maintenance are below both cut-offs. For these, the sensor values are the same as for the readings that need no maintenance (EDA Step 4.3, Insight 10), so no model can separate them with the sensors alone. A recall of about 0.41 is the limit of what the sensors can show, not a sign that the models are poorly built. The derived columns would raise it, but they leak the target ([FINDINGS.md](FINDINGS.md)).

The models differ when the threshold is lowered to 0.4:

| Model | Recall | Precision | Readings flagged |
| --- | --- | --- | --- |
| Logistic Regression | 0.407 | 0.999 | 1,606 |
| Gradient Boosting | 0.548 | 0.432 | 4,995 |
| Random Forest | 0.539 | 0.458 | 4,635 |

Logistic Regression gives every reading below both cut-offs almost the same probability (0.34 to 0.39), so it can only flag all of them or none of them. The tree models give these readings different probabilities. Lowering the threshold to 0.4 lets them catch about 520 to 550 more of the readings that need maintenance, at the cost of about 2,500 to 2,800 more false alarms.

## Which features contribute most

The problem statement asks which features contribute most to `maintenance_required`. The pipeline uses **permutation importance** for every model. It shuffles one input at a time on the test split and measures the drop in PR-AUC (`evaluation.permutation_scoring: average_precision`). This works the same way for all three models, unlike the built-in importances, which differ between models and which `HistGradientBoostingClassifier` does not have.

| Feature | Logistic Regression | Random Forest | Gradient Boosting |
| --- | --- | --- | --- |
| `temperature` | 0.001 | **0.143** | 0.016 |
| `temperature_over_90` | **0.310** | 0.011 | **0.137** |
| `vibration` | 0.000 | 0.024 | 0.002 |
| `vibration_over_80` | 0.076 | 0.004 | 0.029 |
| `humidity`, `pressure`, `energy_consumption` | 0.001 or less | 0.001 or less | 0.001 or less |

- **Temperature is the most important feature, and vibration is second, in all three models.** Each model takes the information from either the raw sensor or its flag. Logistic Regression needs the flag. Random Forest uses the raw value, because it finds the cut-off itself. Once one of the two is used, the other adds little, because they hold the same information.
- **`humidity`, `pressure` and `energy_consumption` contribute almost nothing**, as the EDA found (Step 4.2). They are kept in `features.sensors` so that this can be shown, and they can be removed there.
- `timestamp` and `machine_id` also appear in the report, with an importance of 0.000. Permutation importance shuffles the columns given to the whole pipeline, and the transformation step drops these two columns (`encode_machine_id: false`), so shuffling them cannot change the result. The 0.000 confirms that the models do not use them.
