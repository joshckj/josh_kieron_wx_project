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

**How the metrics are used together.** Recall is the metric the result is judged by, because it measures the failure the alert system must prevent. It cannot choose between these models, because all three reach the same recall (0.407, limited by the sensors, see below). So each metric has its own job:
- **Balanced accuracy** scores the tuning and the cross-validation, because it cannot be gamed by flagging everything or nothing.
- **Precision and PR-AUC** compare the models once recall is tied: precision shows the cost of false alarms, and PR-AUC shows how well each model ranks the readings.
- **Recall** is reported for every model and at every threshold in the threshold table, so the company can see what it would gain by accepting more false alarms.

## Threshold

A reading is predicted "Yes" when the predicted probability is at or above `evaluation.threshold` (0.5). The report also shows precision and recall at thresholds from 0.1 to 0.9. A lower threshold catches more of the readings that need maintenance but raises more false alarms. The threshold can be changed in `config/config.yaml` without retraining, so the company can choose the balance it wants.

**The probabilities are scores, not true probabilities.** `class_weight: balanced` raises them: the readings below both cut-offs get about 0.37 although 12.7% of them need maintenance (a Random Forest trained without class weights gives 0.128). The class weights did not change recall, precision or PR-AUC at the 0.5 threshold in our tests, so they are kept as the usual answer to an imbalanced target, but a value of 0.37 should be read as a ranking score.

## Results on the test split (threshold 0.5)

| Model | Recall | Precision | F1 | PR-AUC | Balanced accuracy | Readings found (of 3,939) | False alarms (of 16,061) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Logistic Regression | 0.407 | 0.999 | 0.579 | 0.599 | 0.704 | 1,604 | 2 |
| Gradient Boosting | 0.407 | 0.999 | 0.579 | 0.583 | 0.704 | 1,604 | 2 |
| Random Forest | 0.407 | 0.991 | 0.578 | 0.600 | 0.703 | 1,605 | 14 |

These are the saved models in `saved_models/`: trained with hyper-parameter tuning on (`models.tuning.enabled: true`, 10 random-search tries scored with `balanced_accuracy`) and with the random-draw imputation of `temperature`. A rerun with the same seeds gives the same numbers.

All three models beat the baselines by a wide margin (PR-AUC about 0.6 against 0.197), and all three reach almost the same recall and precision at the 0.5 threshold. The EDA explains why:

- The test split has 1,606 readings at or above 90 °C or 80 mm/s. Almost all of them need maintenance, and these are the readings every model flags. At the 0.5 threshold, all three models have in effect learned the rule that the EDA found.
- The other 2,335 readings that need maintenance are below both cut-offs. 172 of them are hot readings hidden by a null temperature (`anomaly_flag` = 1, EDA Step 4.6), which no model can see. For the other 2,163, the sensor values are the same as for the readings that need no maintenance (EDA Steps 4.3 and 4.6), so no model can separate them with the sensors alone. A recall of about 0.41 is the limit of what the sensors can show with the null temperatures (about 0.45 if they were all known), not a sign that the models are poorly built. The derived columns would raise it, but they leak the target ([FINDINGS.md](FINDINGS.md)).

The models differ a little when the threshold is lowered to 0.4:

| Model | Recall | Precision | Readings flagged |
| --- | --- | --- | --- |
| Logistic Regression | 0.408 | 0.999 | 1,608 |
| Gradient Boosting | 0.423 | 0.828 | 2,012 |
| Random Forest | 0.430 | 0.780 | 2,172 |

Logistic Regression gives the readings below both cut-offs probabilities between 0.34 and 0.40, so the 0.1 steps of the table jump from 1,608 readings flagged at 0.4 to all 20,000 at 0.3. On a finer threshold it can trade too (0.39: 1,854 flagged, recall 0.416, precision 0.883; 0.38: 5,400 flagged, recall 0.535, precision 0.390; set `evaluation.threshold` in `config/config.yaml` and run `--mode evaluate` to see it), but the extra readings are almost a random pick: about 13% of them need maintenance, against 12.7% of all readings below both cut-offs. The tree models give these readings more varied probabilities, so at 0.4 they catch 60 to 90 more of the readings that need maintenance, at the cost of 340 to 460 more false alarms. That is about 5 false alarms for each extra reading found (15% to 16% of the extra readings need maintenance). The gain is small because the sensors do not separate these readings and because the tuned models are small (see "The tuning metric" below).

## The tuning metric

Tuning and cross-validation are scored with `balanced_accuracy` (`models.scoring` in `config/config.yaml`), because it cannot be gamed by flagging everything or nothing (see the table above). We checked what changes if the search is scored with PR-AUC (`average_precision`) instead (`python -m experiments.model_comparison --only scoring`, test split, threshold 0.5):

| Model | Tuned with | Recall | Precision | PR-AUC | Settings chosen |
| --- | --- | --- | --- | --- | --- |
| Logistic Regression | balanced accuracy | 0.407 | 0.999 | 0.599 | `C` 0.01, lbfgs |
| Logistic Regression | PR-AUC | 0.407 | 0.999 | 0.599 | `C` 0.01, liblinear |
| Gradient Boosting | balanced accuracy | 0.407 | 0.999 | 0.583 | learning rate 0.03, 100 iterations, depth 3 |
| Gradient Boosting | PR-AUC | 0.407 | 0.999 | **0.601** | learning rate 0.1, 100 iterations, depth 3 |
| Random Forest | balanced accuracy | 0.407 | 0.991 | 0.600 | 100 trees, depth 10, leaf 1 |
| Random Forest | PR-AUC | 0.411 | 0.957 | 0.600 | 400 trees, depth 6, leaf 50 |

- **Balanced accuracy cannot separate the candidates here.** At the 0.5 threshold, every setting that learns the 90 °C / 80 mm/s rule reaches the same balanced accuracy (0.703 to 0.704), so the search picks among tied settings. For Gradient Boosting it picked the slowest-learning model in the grid (learning rate 0.03), which ranks the other readings worst (PR-AUC 0.583).
- **PR-AUC separates them.** Scoring the search with it raises the PR-AUC of Gradient Boosting from 0.583 to 0.601. It makes no difference to Logistic Regression, and Random Forest keeps the same PR-AUC with a smaller, more regular forest (depth 6, at least 50 readings per leaf) at the cost of some precision (0.957).
- **Recall does not change with the metric** (0.407 to 0.411), because the sensors limit it (see above).
- **Decision.** The pipeline keeps `balanced_accuracy`, which is the metric argued for in this document, and the results above are the saved models. Changing `models.scoring` to `average_precision` in `config/config.yaml` is all that is needed to switch, with no code change. If the aim is the best ranking of the readings, PR-AUC is the better tuning metric.

## Imputation and the scores

Before the random draw, the null temperatures were filled with the median. The PR-AUC of the tree models was higher then, and the cause is the imputer, not the retraining (`python -m experiments.model_comparison` uses the same split; tuning off, test split, threshold 0.5):

| Imputer of `temperature` | Logistic Regression | Gradient Boosting | Random Forest |
| --- | --- | --- | --- |
| Median | 0.597 | 0.614 | 0.615 |
| Random draw (the saved models) | 0.599 | 0.599 | 0.601 |
| Random draw + "was missing" column | 0.615 | 0.615 | 0.614 |

- **Why the median scored higher.** Every null temperature became exactly 75.09, so the trees could pick the filled rows out and treat them as "temperature unknown". That is useful: the unknown rows contain the breaches that could not be seen (19.4% of the null rows need maintenance, against 13.9% of the known readings below 90 °C). The random draw spreads the filled rows over the whole range, which removes the spike but also removes this hidden flag.
- **The fix keeps both.** A "was missing" column (`transformation.add_missing_indicator: true`) gives the models the same information openly, and it is known when a new reading arrives, so it is not leakage. With it, the random draw scores 0.614 to 0.615 on all three models, as high as the median did, and the distribution keeps its shape. The cost is some precision for the tree models (Gradient Boosting 0.935, Random Forest 0.982) and a slightly higher recall (0.410 to 0.415).
- **Decision.** We keep the random draw without the missing column for all three models (`transformation.imputer_strategy: sample` and `add_missing_indicator: false` in `config/config.yaml`). The saved models and every result in this document use it. The strengths and weaknesses of this choice are below.

### Why we keep the random draw: strengths and weaknesses

**Strengths**

| Strength | Evidence |
| --- | --- |
| It keeps the shape of the temperature distribution | The standard deviation is 10.05 against 10.04 before filling, and 4.0% of the rows are within 0.5 of the median against 3.9%. The median fill gives 9.31 and 17.4% ([FINDINGS.md](FINDINGS.md), EDA Step 3.5). |
| It fits what the EDA found about the nulls | The nulls look random (chi-square p = 0.31 for the class and 0.90 for the machine), and nothing predicts temperature. A draw from the known training readings is therefore as good a guess as any other, and it does not invent a single value for 14% of the rows. |
| One rule for all three models | The same imputer is fitted on the training rows only, inside each model's pipeline and in every cross-validation fold. The model comparison is not decided by a difference in preprocessing. |
| The models cannot lean on a filler artefact | With the median, every filled row has exactly the same value (75.09), so the trees can pick them out and use them as a hidden "was missing" signal. The scores then partly reflect how the nulls were filled. With the draw, the scores come from the sensor values and the two flags. |
| It works on a single new reading | It needs no row order and no neighbouring rows, unlike forward fill or the average of the neighbours. |
| It is neutral or better for two of the three models | Logistic Regression is not affected. Gradient Boosting with the saved settings has a higher PR-AUC with the draw than with the median: 0.588 against 0.574 (5-fold cross-validation on the training split only). This depends on the settings: with the untuned starting settings in the table above, Gradient Boosting scores higher with the median (0.614 against 0.599). |

**Weaknesses**

| Weakness | Evidence and effect |
| --- | --- |
| A higher error for each filled value | RMSE 14.2 against 10.1 for the median. This is the price of keeping the distribution, because the true value cannot be predicted. |
| Random Forest is less precise than with the median | Mean of 4 random splits (saved settings, no tuning, test split): precision 0.986 against 0.996, PR-AUC 0.598 against 0.614, and about 23.5 against 6.5 false alarms per 20,000 readings. 5-fold cross-validation on the training split agrees: PR-AUC 0.595 against 0.612 and precision 0.982 against 0.996. Recall does not change. |
| A drawn value can look like a breach | 731 training rows get a drawn temperature of 90 or more, and only 17.6% of them need maintenance, so the trees see "hot, but no maintenance" rows. 10 of the 14 Random Forest false alarms in the test split are readings with a null temperature. The two flags are not affected, because they are made before the nulls are filled. |
| The hidden hot readings stay hidden | The 922 readings at or above 90 °C with a null temperature ([FINDINGS.md](FINDINGS.md)) cannot be recovered by any filling method. Only a "was missing" signal ranks them higher, and that costs precision (see above). |
| A single blank temperature always gets the same fill | The imputer is seeded on every call, so one reading with a blank temperature always receives the same drawn value, while in a batch each row gets a different draw. In our check this did not change a decision (0 of 2,000 blank-temperature readings were flagged), but the score of such a reading depends on the batch. |
| Tuning cannot see the difference | `balanced_accuracy` gives every imputer the same score (0.7027 or 0.7024), so tuning would never have chosen between them. |

**The alternatives for Random Forest** (mean of 4 random splits, saved settings, no tuning, test split, per 20,000 readings). These were one-off checks made for this document and are not part of `experiments/model_comparison.py`.

| Imputer of `temperature` | Precision | PR-AUC | False alarms |
| --- | --- | --- | --- |
| Random draw (the saved models) | 0.986 | 0.598 | 23.5 |
| Median | 0.996 | 0.614 | 6.5 |
| Mean | 0.995 | 0.613 | 7.3 |
| Random draw capped below 90 | 0.995 | 0.595 | 7.5 |
| Raw temperature dropped, the 90 °C flag kept | 0.995 | 0.595 | 8.8 |
| Median or draw + "was missing" column | 0.971 to 0.975 | 0.613 to 0.614 | 42 to 48 |
| A value of -1 for the nulls | 0.966 to 0.978 | 0.614 | 36 to 56 |

**Why we did not switch.**
- The median and the mean give Random Forest a better score, but they put 14% of the rows on one value, and with the saved settings they would lower Gradient Boosting's score, so they would need a different imputer for each model.
- The capped draw and dropping the raw temperature fix the precision, but they do not recover the PR-AUC, and the capped draw needs a new class.
- The "was missing" column and the -1 value raise the PR-AUC, but they cost precision.
- Every alternative changes the saved models and would need a new search for the best settings and new numbers for every model. The gain is small, because recall is the same (0.407) with every imputer.

**When to revisit it.** If the company cares more about false alarms than about missed readings, Random Forest could use the median through a small per-model setting, like the `scaler_override` that Logistic Regression already has. The models would then be tuned again.

## Which features contribute most

The problem statement asks which features contribute most to `maintenance_required`. The pipeline uses **permutation importance** for every model. It shuffles one input at a time on the test split and measures the drop in PR-AUC (`evaluation.permutation_scoring: average_precision`). This works the same way for all three models, unlike the built-in importances, which differ between models and which `HistGradientBoostingClassifier` does not have.

| Feature | Logistic Regression | Random Forest | Gradient Boosting |
| --- | --- | --- | --- |
| `temperature` | 0.003 | 0.012 | 0.000 |
| `temperature_over_90` | **0.284** | **0.162** | **0.195** |
| `vibration` | 0.000 | 0.024 | 0.000 |
| `vibration_over_80` | 0.076 | 0.002 | 0.089 |
| `humidity`, `pressure`, `energy_consumption` | 0.002 or less | 0.004 or less | 0.002 or less |

- **Temperature is the most important feature, and vibration is second, in all three models.** Each model takes the information from either the raw sensor or its flag, and once one of the two is used, the other adds little because they hold the same information. Logistic Regression and Gradient Boosting rely on the two flags. Random Forest also uses the raw `vibration` (0.024) and `temperature` (0.012) a little, to separate readings near the cut-offs. Grouped by sensor (a one-off check that shuffles a sensor together with its flag), temperature costs 0.355, 0.332 and 0.269 of PR-AUC (Logistic Regression, Gradient Boosting, Random Forest) and vibration costs 0.094, 0.153 and 0.219. The order is the same, and Random Forest relies on vibration more than the per-column table shows.
- **`humidity`, `pressure` and `energy_consumption` contribute almost nothing**, as the EDA found (Step 4.2). They are kept in `features.sensors` so that this can be shown, and they can be removed there.
- `timestamp` and `machine_id` also appear in the report, with an importance of 0.000. Permutation importance shuffles the columns given to the whole pipeline, and the transformation step drops these two columns (`encode_machine_id: false`), so shuffling them cannot change the result. The 0.000 confirms that the models do not use them.
