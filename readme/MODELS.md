# Choice of models and tuning

[Back to README](../README.md)

Three models are trained, each a subclass of `BaseModel` (`src/models/base_model.py`). The imputation, encoding and scaling step sits inside each model's scikit-learn pipeline, so it is refitted on the training rows only, including in every cross-validation fold and tuning candidate. Nothing is learned from the test split.

## Logistic Regression

Uses scikit-learn's `LogisticRegression` (`src/models/logistic_regression.py`). It is the baseline: the simplest of the three models, and the one the tree models must beat to be worth their extra complexity.

**Why this model**

The table follows the algorithm selection factors from the course notes (dataset, assumptions of the algorithm, interpretability) and adds overfitting.

| Criterion | How it applies to this data | Strength or weakness |
| --- | --- | --- |
| Imbalanced target | Only 19.7% of the readings need maintenance. `class_weight: balanced` in `config.yaml` gives a "Yes" reading about 4 times the weight of a "No" reading in the loss. | Strength, with a limit. In our tests the class weights did not change recall or precision at the 0.5 threshold (0.407 and 0.999 with and without them). They only move the predicted probabilities: for readings below both cut-offs, the probability is between 0.34 and 0.40 with the weights and between 0.11 and 0.14 without them. The real rate for these readings is 12.7%, so without weights the probabilities are closer to the truth. With the weights, the threshold table shows that any threshold of 0.3 or lower flags every reading. |
| Outliers | The high `temperature` and `vibration` outliers are kept because all of them need maintenance (EDA Steps 2.5 and 2.6). A linear model can be pulled by extreme values, because they change the slope of the line. | Weakness in general, small here. All the outliers are above the cut-offs, so the threshold flags already mark them as "Yes". The fitted weight on the raw `temperature` (0.013) and `vibration` (0.009) is very small, so the outliers have little pull on the result. |
| Scaling | The sensors have very different ranges (pressure 1 to 5, vibration up to 114). Logistic Regression multiplies each input by a weight, and the regularisation (`C`) penalises all the weights the same way, so the inputs must be on the same scale for the weights to be compared fairly. | Needs `StandardScaler`, which is fitted on the training split only. It is the only model that uses the scaler (`scaler_override = None`). Without scaling, the scores in our tests were the same, but training took about 5 times longer (0.73 against 0.13 seconds), because the solver needs more steps to converge. |
| Assumptions of the algorithm | It assumes that each input has a straight-line effect on the log-odds of "Yes", and that the inputs are not strongly correlated with each other. The second holds (largest correlation between sensors 0.01, EDA Step 4.1). The first does not: the effect of temperature and vibration is a jump at 90 °C and 80 mm/s (EDA Step 4.3). | Weakness on its own, fixed by the threshold features. The two flags turn each jump into a 0/1 input, which a straight line can use. See "Why the threshold features are needed" below. |
| Dataset size | About 100,000 rows and 7 inputs. | Strength. It is by far the fastest model: training takes about 0.1 seconds, against about 2.7 seconds for Gradient Boosting and for Random Forest. |
| Interpretability | Each input has one weight. The sign shows the direction and, because the inputs are scaled, the size can be compared between inputs. The weights are the model's coefficients. The model class also has a `feature_importances()` method that returns their absolute values, but the pipeline does not call it: the pipeline ranks features with permutation importance. | Strength. It is the easiest model to explain. The weights on the scaled inputs, with the starting settings (`C` = 1), are 2.03 for `temperature_over_90` and 1.28 for `vibration_over_80`, and between -0.017 and 0.015 for the five raw sensors. The saved model (`C` = 0.01) has smaller weights: 1.46 and 0.92 for the two flags, and 0.02 or less for the raw sensors. Permutation importance gives the same ranking (0.284, 0.076 and 0.003 or less). The model is in effect the rule "maintenance if temperature >= 90 or vibration >= 80" that the EDA found. |
| Overfitting | There are only 8 numbers to learn (7 weights and an intercept), so it cannot memorise 80,000 rows. | Strength. Train, CV and test balanced accuracy were 0.703, 0.703 and 0.704. On 5 other random splits, recall was between 0.401 and 0.416 and PR-AUC between 0.591 and 0.604. |

**Why the threshold features are needed.** We trained the same model without the two flags (`feature_engineering.add_threshold_flags: false`). Without the flags it can only draw a straight line through the raw sensors, so it cannot put the jump at the right place. Precision fell from 0.999 to 0.290 (most of its alarms were false), PR-AUC fell from 0.599 to 0.450, and balanced accuracy fell from 0.704 to 0.624. Recall rose to 0.618 only because the model flagged far more readings. With the flags, Logistic Regression scores the same recall and precision as the two tree models at the 0.5 threshold.

**Starting settings** (`models.logistic_regression.params` in `config/config.yaml`, used as they are when tuning is off)

| Parameter | Value |
| --- | --- |
| `C` | 1.0 |
| `max_iter` | 1000 |
| `class_weight` | balanced |
| `solver` | lbfgs |

- `C` is the inverse of the regularisation strength. A smaller value keeps the weights smaller. In our tests, 0.01, 0.1, 1.0 and 10 gave the same scores (recall 0.407, PR-AUC 0.599), because with only 7 inputs and 80,000 rows there is almost nothing to overfit. The scikit-learn default of 1.0 is kept.
- `lbfgs` is the scikit-learn default solver and works well for this size of data. `liblinear` gave the same scores and was slower (0.23 against 0.13 seconds).
- `max_iter: 1000` gives the solver enough steps to converge. The default of 100 may stop before the solver converges.

**Tuning**
- Tuning is controlled by `models.tuning` in `config/config.yaml`. It is **on** (`enabled: true`): the settings above are only the starting values, and the search below picks the final ones. Set `enabled: false` to train with the settings above as they are.
- It runs `GridSearchCV` (`method: grid`) or `RandomizedSearchCV` (`method: random`, `n_iter: 10`, the current setting). Both use stratified 5-fold cross-validation on the training split and are scored with `balanced_accuracy` (`models.scoring`), because the target is imbalanced. The test split is never used for tuning.
- The search values are `C` in [0.01, 0.1, 1.0, 10.0] and `solver` in [lbfgs, liblinear]. That is 8 combinations, so the random search with 10 tries covers all of them.
- **Chosen:** `C = 0.01`, `solver = lbfgs`, with a CV balanced accuracy of 0.7027 (the default settings score the same). This agrees with the results above: the regularisation strength makes no difference for this data.
- The best settings are refitted on all the training rows.
- `cross_validate()` reports the train score against the CV score to check for overfitting.

## Random Forest

Uses scikit-learn's `RandomForestClassifier` (`src/models/random_forest.py`).

**Why this model**

The table follows the algorithm selection factors from the course notes (dataset, assumptions of the algorithm, interpretability) and adds overfitting.

| Criterion | How it applies to this data | Strength or weakness |
| --- | --- | --- |
| Imbalanced target | Only 19.7% of the readings need maintenance. `class_weight: balanced` in `config.yaml` gives a "Yes" reading about 4 times the weight of a "No" reading when each tree chooses its splits. | Strength, with a limit. As with Gradient Boosting, the class weights did not raise recall in our tests (0.407 with and without them), and precision fell slightly (0.999 to 0.989). For the readings with no breach, the sensors do not separate the classes, so there is nothing more for the weights to find. |
| Outliers | The high `temperature` and `vibration` outliers are kept because all of them need maintenance (EDA Steps 2.5 and 2.6). Trees only compare a value with a cut-off, so an extreme value has no more pull than a value just above the cut-off. | Strength. A linear model would be pulled by them. |
| Scaling | The sensors have very different ranges, but trees do not use distances or coefficients, so they are not scaled (`scaler_override = "none"`). | Strength. Only Logistic Regression uses the scaler. |
| Assumptions of the algorithm | There is no assumption of a straight-line relationship. Each tree learns the jump at 90 °C and 80 mm/s as a split. Each tree is trained on a random sample of the rows (bootstrap), and each split only looks at a random 2 of the 7 inputs (`max_features: sqrt`). The trees therefore make different mistakes, and the vote of all trees averages them out. | Strength. The flags are not needed to find the cut-offs, but they still help: with the tuned settings, precision is 0.991 with the flags and 0.915 without them (`feature_engineering.add_threshold_flags: false`; 0.989 and 0.914 with the starting settings). |
| Dataset size | About 100,000 rows and 7 inputs. The trees are independent, so they are built in parallel on all CPU cores (`n_jobs = -1` by default in the class). 200 trees take about 2.6 seconds. | Strength. It takes about as long as Gradient Boosting (2.7 seconds), although it searches the exact values for each split instead of 255 bins, because the trees are built in parallel. |
| Interpretability | A forest of 200 trees cannot be read like a single tree. It does have built-in `feature_importances_` (mean decrease in impurity). The model class wraps it in `feature_importances()`, which the pipeline does not call. | Partly a strength. Impurity importance shares the credit between features that hold the same information. With the starting settings it gives the flags 0.37 (`temperature_over_90`) and 0.13 (`vibration_over_80`), and the raw `temperature` 0.32 and `vibration` 0.17. The saved forest gives 0.36, 0.12, 0.32 and 0.17. Permutation importance (the pipeline's main ranking) gives `temperature_over_90` 0.162 but `vibration_over_80` only 0.002, because the raw `vibration` already holds that information. Both methods agree that `humidity`, `pressure` and `energy_consumption` add almost nothing (impurity 0.01 or less, permutation 0.004 or less). |
| Overfitting | With no limits, each tree grows until every leaf holds one class, so it memorises the training rows. In our tests the unlimited forest scored 1.0 balanced accuracy on train but 0.703 on test (the same as the limited forest), precision fell to 0.960, and the saved model was 370 MB. With `max_depth: 10` and `min_samples_leaf: 20`, train, CV and test balanced accuracy were 0.705, 0.702 and 0.703, precision was 0.989, and the model was 4.3 MB. | Weakness when unlimited. Averaging lowers the variance between trees but does not stop each tree from fitting the noise. The limits do not change the test balanced accuracy, but they keep the model file small (370 MB against 4 MB) and the precision higher, so they are used. `cross_validate()` compares the train score with the CV score. |

**Why not a single decision tree.** A single tree learns the same cut-offs and is easier to read, but it changes a lot when the training rows change. We tested both with the same limits (depth 10, at least 20 readings per leaf) on 5 random splits. The single tree had precision between 0.883 and 0.932 and PR-AUC between 0.543 and 0.576. The forest had precision between 0.954 and 0.996 and PR-AUC between 0.592 and 0.606. Recall was about the same for both (0.40 to 0.42). The random choice of inputs at each split does not change the scores here: letting every split use all 7 inputs (`max_features: null`, bagging only) gave the same precision (0.991) and PR-AUC (0.601), but took about twice as long (5.0 instead of 2.6 seconds).

**Starting settings** (`models.random_forest.params` in `config/config.yaml`, used as they are when tuning is off)

| Parameter | Value |
| --- | --- |
| `n_estimators` | 200 |
| `max_depth` | 10 |
| `min_samples_leaf` | 20 |
| `max_features` | sqrt |
| `class_weight` | balanced |

- The scores stop changing from 50 trees (PR-AUC 0.601 for 50 to 400 trees). 200 keeps the averaged probabilities stable and trains in about 2.6 seconds.
- Depths 6 and 10 gave the same test scores. 10 is used so the trees still have room if more features are switched on (for example the rolling features).

**Tuning**
- Tuning is controlled by `models.tuning` in `config/config.yaml`. It is **on** (`enabled: true`): the settings above are only the starting values, and the search below picks the final ones. Set `enabled: false` to train with the settings above as they are.
- It runs `GridSearchCV` (`method: grid`) or `RandomizedSearchCV` (`method: random`, `n_iter: 10`, the current setting). Both use stratified 5-fold cross-validation on the training split and are scored with `balanced_accuracy` (`models.scoring`), because the target is imbalanced. The test split is never used for tuning.
- The search values are `n_estimators` in [100, 200, 400], `max_depth` in [6, 10, 15] and `min_samples_leaf` in [1, 20, 50]. That is 27 combinations, so a random search with 10 tries covers part of them. Unlimited depth (`None`) is left out because it overfits and makes a very large model file.
- **Chosen:** `n_estimators = 100`, `max_depth = 10`, `min_samples_leaf = 1`, with a CV balanced accuracy of 0.7024. Train balanced accuracy was 0.7087, so the gap to the CV score is 0.006, which shows no serious overfitting. Many combinations score almost the same, so the choice between them is partly luck (see "The tuning metric" below).
- The best settings are refitted on all the training rows.
- `cross_validate()` reports the train score against the CV score to check for overfitting.

## Gradient Boosting

Uses scikit-learn's `HistGradientBoostingClassifier` (`src/models/gradient_boosting.py`).

**Why this model**

The table follows the algorithm selection factors from the course notes (dataset, assumptions of the algorithm, interpretability) and adds overfitting.

| Criterion | How it applies to this data | Strength or weakness |
| --- | --- | --- |
| Imbalanced target | Only 19.7% of the readings need maintenance. Boosting gives a higher weight to the minority class, and `class_weight: balanced` in `config.yaml` adds to this. | Strength, with a limit. In our tests the class weights did not raise recall and lowered precision slightly (0.999 to 0.982). The EDA explains why: for the readings with no breach, the sensors do not separate the classes. |
| Outliers | The high `temperature` and `vibration` outliers are kept because all of them need maintenance (EDA Steps 2.5 and 2.6). Trees only compare a value with a cut-off, so an extreme value has no more pull than a value just above the cut-off. | Strength. A linear model would be pulled by them. |
| Scaling | The sensors have very different ranges, but trees do not use distances or coefficients, so they are not scaled (`scaler_override = "none"`). | Strength. Only Logistic Regression uses the scaler. |
| Assumptions of the algorithm | There is no assumption of a straight-line relationship or of uncorrelated inputs. It finds the jump at 90 °C and 80 mm/s on its own, and can combine the sensors. | Strength. The flags are not needed to find the cut-offs, but they still help: with the tuned settings, precision is 0.999 with the flags and 0.909 without them (0.982 and 0.893 with the starting settings). |
| Dataset size | About 100,000 rows and 7 inputs. The histogram method groups each feature into at most 255 bins, so training takes a few seconds. | Strength. |
| Interpretability | A boosted model is a sum of many trees. It is harder to explain than Logistic Regression coefficients, and `HistGradientBoostingClassifier` has no built-in `feature_importances_`. | Weakness. The pipeline ranks features with permutation importance instead (`evaluation` section of `config/config.yaml`). It shuffles one feature at a time on the test split and measures the drop in `average_precision`. |
| Overfitting | Boosting adds trees one after another and can fit the noise. The EDA shows that 54.7% of the maintenance readings have no sensor signal (and another 4.7% are hidden by null temperatures), so there is a lot of noise to fit. In our tests, bigger models (depth 10 to 12, 500 to 1,000 iterations) did not raise recall (0.409) and lowered precision (0.972 to 0.977 against 0.982) and PR-AUC (0.597 to 0.598 against 0.599) slightly, with the same accuracy (0.881 to 0.882). | Weakness. This is why the settings below are moderate, and `cross_validate()` compares the train score with the CV score. |

**Why not XGBoost or the older scikit-learn class.** The older `GradientBoostingClassifier` is not used because it finds exact splits and is much slower on 100,000 rows: 68 seconds against 2.7 seconds for the same size, with the same scores (PR-AUC 0.600). XGBoost uses the same histogram method, so speed is not the difference. We tested XGBoost 3.2 on the same split (`experiments/model_comparison.py` adds it when `xgboost` is installed, because it is not a pipeline dependency). With a small model (depth 3, 100 trees) it scores the same as ours (precision 0.999, PR-AUC 0.600). At our size with class weights (depth 6, 200 trees, `scale_pos_weight` 4) its precision falls to 0.910 against 0.982 for ours, and its defaults (depth 6, 100 trees, no weights) give 0.993 and a PR-AUC of 0.596. It grows trees depth-wise, so a depth-6 tree can have 64 leaves, and it needs `min_child_weight` and `reg_lambda` set by hand to match. `HistGradientBoostingClassifier` limits each tree to 31 leaves with at least 20 readings per leaf, which suits this noisy target without tuning. XGBoost's advantages are built-in feature importances and more regularisation settings (`gamma`, L1, subsampling). Neither is needed here, because permutation importance already works for any model.

**Starting settings** (`models.gradient_boosting.params` in `config/config.yaml`, used as they are when tuning is off)

| Parameter | Value |
| --- | --- |
| `learning_rate` | 0.1 |
| `max_iter` | 200 |
| `max_depth` | 6 |
| `class_weight` | balanced |

**Tuning**
- Tuning is controlled by `models.tuning` in `config/config.yaml`. It is **on** (`enabled: true`): the settings above are only the starting values, and the search below picks the final ones. Set `enabled: false` to train with the settings above as they are.
- It runs `GridSearchCV` (`method: grid`) or `RandomizedSearchCV` (`method: random`, `n_iter: 10`, the current setting). Both use stratified 5-fold cross-validation on the training split and are scored with `balanced_accuracy` (`models.scoring`), because the target is imbalanced. The test split is never used for tuning.
- The search values are `learning_rate` in [0.03, 0.1, 0.3], `max_iter` in [100, 200, 400] and `max_depth` in [3, 6, 10]. That is 27 combinations, so a random search with 10 tries covers part of them.
- **Chosen:** `learning_rate = 0.03`, `max_iter = 100`, `max_depth = 3`, with a CV balanced accuracy of 0.7027. This is the smallest model in the grid. At the 0.5 threshold every model that learns the 90 °C / 80 mm/s rule scores the same balanced accuracy, so the search cannot tell them apart (see "The tuning metric" below).
- The best settings are refitted on all the training rows.
- `cross_validate()` reports the train score against the CV score to check for overfitting.

## Model selection

All three models are saved and can be used. The table puts them side by side on the test split (20,000 readings), with the settings that tuning chose.

| | Logistic Regression | Random Forest | Gradient Boosting |
| --- | --- | --- | --- |
| Recall at 0.5 | 0.407 | 0.407 | 0.407 |
| Precision at 0.5 | 0.999 | 0.991 | 0.999 |
| PR-AUC | 0.599 | 0.600 | 0.583 |
| Recall / precision at 0.4 | 0.408 / 0.999 | 0.430 / 0.780 | 0.423 / 0.828 |
| Can the threshold be used to trade precision for recall? | Only on a finer threshold than the 0.1 steps. Its probabilities for the readings below both cut-offs are between 0.34 and 0.40: 1,608 readings are flagged at 0.4, 1,854 at 0.39, 5,400 at 0.38 and all 20,000 at 0.3 | Yes, between 0.4 and 0.5. At 0.3 it flags almost every reading | Yes, between 0.4 and 0.5. At 0.3 it flags every reading |
| Explained by | One weight per input | Permutation importance | Permutation importance |
| Saved model size | 0.6 MB | 3.8 MB | 0.7 MB |

**The three models cannot be told apart at the default threshold.** They have the same recall, and their precision is within 0.01. The sensors limit the recall (EDA Step 4.3, [METRICS.md](METRICS.md)), so no model is better at the main metric. The choice is made on the other criteria.

**Recommendation: Random Forest** (the default in `inference.model` in `config/config.yaml`).
- It has the highest PR-AUC (0.600, level with Logistic Regression's 0.599 and above Gradient Boosting's 0.583).
- Its probabilities vary across the readings below the two cut-offs, so the threshold table (0.1 steps) shows a trade between precision and recall. Lowering the threshold from 0.5 to 0.4 catches 0.430 of the maintenance readings instead of 0.407, with a precision of 0.78. Logistic Regression can make a similar trade, but only on a finer threshold (0.38 to 0.39, see the table above). Neither trade is a good one: it costs about 5 false alarms for each extra reading found, because the sensors do not separate the readings below both cut-offs.
- It needs no threshold features and no scaling, and it is not pulled by the outliers.

**Logistic Regression is the model to use when the result must be explained.** It reaches the same recall and the same PR-AUC with 8 numbers and the highest precision. Its weights show the rule directly. It depends on the two threshold features (see "Why the threshold features are needed" above).

**Gradient Boosting** scores the same recall and precision but the lowest PR-AUC with the settings that balanced-accuracy tuning picked. When the search is scored with PR-AUC it reaches 0.601 ([METRICS.md](METRICS.md), "The tuning metric"), so its place depends on the tuning metric, not on the algorithm.

**How firm this is.** The differences in PR-AUC between the three models are 0.017 or less, and this is one split and one seed, so another split could change the order. Recall is the same for all three. The recommendation is about what each model allows the company to do, not about a clear win in the metrics.

A check on 6 other random splits (`preprocessing.split.random_state` 1 to 6, the saved settings, no tuning) points the same way. Random Forest has the highest PR-AUC on 4 of them and Logistic Regression on 2, never by more than 0.005. Gradient Boosting is the lowest on all 6, and Logistic Regression has a higher precision than Random Forest on all 6 (0.998 to 1.000 against 0.969 to 0.993). Recall is the same for all three models on every split (0.401 to 0.417). So Random Forest is not a clear winner, and Logistic Regression is a good choice when precision and an explanation matter most. The imputation also matters for Random Forest: with the random draw its precision is 0.991 here, and with a median fill it would be about 0.996 with fewer false alarms, but with the saved settings the median would lower Gradient Boosting's score. We kept the random draw for all three models, and the reasons, strengths and weaknesses are in [FINDINGS.md](FINDINGS.md#why-we-keep-the-random-draw-strengths-and-weaknesses). For Logistic Regression and Gradient Boosting the train and cross-validation balanced accuracy are the same (0.7027). The train-against-CV check therefore shows no overfitting, but it cannot show underfitting either: both models only learn the rule.

## Why the other models were not used

We tested the other common classifiers on the same split and the same 7 inputs, with sensible settings and no tuning (`experiments/model_comparison.py`, see [INSTRUCTIONS.md](INSTRUCTIONS.md)). Test split, threshold 0.5:

| Model | Recall | Precision | F1 | PR-AUC | Trains in | Why it is not in the pipeline |
| --- | --- | --- | --- | --- | --- | --- |
| Decision Tree (depth 10, leaf 20) | 0.416 | 0.891 | 0.567 | 0.580 | 0.7 s | Less precise and less stable than the forest, which averages many trees (see "Why not a single decision tree" above) |
| Extra Trees (200 trees, depth 10) | 0.407 | 0.999 | 0.579 | 0.600 | 1.6 s | Scores the same as Random Forest on recall and PR-AUC, and has a higher precision (0.999 against 0.991). It is a second forest, so it would add a model to explain and no new kind of model to compare |
| AdaBoost (100 stumps) | 0.407 | 0.999 | 0.579 | 0.523 | 8.6 s | The lowest PR-AUC of all, and slower than Gradient Boosting, which is the stronger boosting method |
| k-Nearest Neighbours (k = 25) | 0.407 | 0.999 | 0.579 | 0.581 | 0.3 s | Compares distances, but 3 of the 5 sensors are unrelated noise (EDA Step 4.2), so they add noise to every distance. The saved model has to keep all 80,000 training rows |
| Gaussian Naive Bayes | 0.407 | 0.999 | 0.579 | 0.599 | 0.05 s | Scores the same as Logistic Regression, which is also simple and fast. Naive Bayes probabilities tend to be pushed towards 0 and 1, so they are less useful for the threshold table |
| Linear SVM | 0.407 | 0.999 | 0.579 | 0.599 | 0.2 s | A linear model like Logistic Regression with the same score. It gives no probabilities, which the threshold table and PR-AUC in the report use |
| RBF SVM (10,000 training rows) | 0.407 | 0.999 | 0.579 | 0.596 | 5.2 s | Its training time grows with the square of the rows, so it was trained on 10,000 of the 80,000 rows. No gain over the linear model |
| Neural network (64, 32) | 0.407 | 0.999 | 0.579 | 0.595 | 4.8 s | Same score, more settings to tune, no built-in feature importance and the hardest to explain to a maintenance team |

**What the table shows.**
- **The limit is the data, not the algorithm.** Seven of the eight models reach a recall of 0.407 and a precision of 0.999, the same as the three pipeline models. They all learn the rule that the EDA found (at or above 90 °C or 80 mm/s), and none of them can find more in the sensors for the other 54.7% of the maintenance readings that have no sensor signal, and none can see the 4.7% hidden by null temperatures (EDA Steps 4.3 and 4.6). A more complex model does not raise the recall.
- **So the choice is made on the other criteria:** how well the model ranks the readings (PR-AUC), how easily it can be explained, whether it gives usable probabilities, and its size and speed.
- **The three pipeline models cover three different families.** Logistic Regression is the linear and explainable baseline, Random Forest is bagged trees, and Gradient Boosting is boosted trees. Each other model is either a variant of one of these (Linear SVM and Naive Bayes behave like Logistic Regression, Extra Trees like Random Forest, AdaBoost like Gradient Boosting) or has a weakness for this data (k-Nearest Neighbours on noisy inputs, the RBF SVM and the neural network on size and explainability). None scores better, so adding them would only make the pipeline longer. The course asks for at least three models, and these three are the smallest set that compares a simple model with the two main tree ensembles.
- The tests use the default settings, so a tuned version of another model could score a little differently. The differences in PR-AUC between the models that learn the rule (0.595 to 0.600) are small, and there is no recall to gain.
