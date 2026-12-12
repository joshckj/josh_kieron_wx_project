# Choice of models and tuning

[Back to README](../README.md)

Three models are trained, each a subclass of `BaseModel` (`src/models/base_model.py`). The imputation, encoding and scaling step sits inside each model's scikit-learn pipeline, so it is refitted on the training rows only, including in every cross-validation fold and tuning candidate. Nothing is learned from the test split.

## Logistic Regression

Uses scikit-learn's `LogisticRegression` (`src/models/logistic_regression.py`). It is the baseline: the simplest of the three models, and the one the tree models must beat to be worth their extra complexity.

**Why this model**

The table follows the algorithm selection factors from the course notes (dataset, assumptions of the algorithm, interpretability) and adds overfitting.

| Criterion | How it applies to this data | Strength or weakness |
| --- | --- | --- |
| Imbalanced target | Only 19.7% of the readings need maintenance. `class_weight: balanced` in `config.yaml` gives a "Yes" reading about 4 times the weight of a "No" reading in the loss. | Strength, with a limit. In our tests the class weights did not change recall or precision at the 0.5 threshold (0.407 and 0.999 with and without them). They only move the predicted probabilities: for readings below both cut-offs, the probability is between 0.34 and 0.39 with the weights and between 0.11 and 0.14 without them. The real rate for these readings is 12.7%, so without weights the probabilities are closer to the truth. With the weights, the threshold table shows that any threshold of 0.3 or lower flags every reading. |
| Outliers | The high `temperature` and `vibration` outliers are kept because all of them need maintenance (EDA Steps 2.5 and 2.6). A linear model can be pulled by extreme values, because they change the slope of the line. | Weakness in general, small here. All the outliers are above the cut-offs, so the threshold flags already mark them as "Yes". The fitted weight on the raw `temperature` (0.013) and `vibration` (0.009) is very small, so the outliers have little pull on the result. |
| Scaling | The sensors have very different ranges (pressure 1 to 5, vibration up to 114). Logistic Regression multiplies each input by a weight, and the regularisation (`C`) penalises all the weights the same way, so the inputs must be on the same scale for the weights to be compared fairly. | Needs `StandardScaler`, which is fitted on the training split only. It is the only model that uses the scaler (`scaler_override = None`). Without scaling, the scores in our tests were the same, but training took about 5 times longer (0.38 against 0.08 seconds), because the solver needs more steps to converge. |
| Assumptions of the algorithm | It assumes that each input has a straight-line effect on the log-odds of "Yes", and that the inputs are not strongly correlated with each other. The second holds (largest correlation between sensors 0.01, EDA Step 4.1). The first does not: the effect of temperature and vibration is a jump at 90 °C and 80 mm/s (EDA Step 4.3). | Weakness on its own, fixed by the threshold features. The two flags turn each jump into a 0/1 input, which a straight line can use. See "Why the threshold features are needed" below. |
| Dataset size | About 100,000 rows and 7 inputs. | Strength. It is by far the fastest model: training takes under 0.1 seconds, against about 1.4 seconds for Gradient Boosting and about 5 seconds for Random Forest. |
| Interpretability | Each input has one weight. The sign shows the direction and, because the inputs are scaled, the size can be compared between inputs. `feature_importances()` returns the absolute weights. | Strength. It is the easiest model to explain. The weights on the scaled inputs are 2.05 for `temperature_over_90` and 1.28 for `vibration_over_80`, and between -0.017 and 0.013 for the five raw sensors. Permutation importance gives the same ranking (0.310, 0.076 and 0.001 or less). The model is in effect the rule "maintenance if temperature >= 90 or vibration >= 80" that the EDA found. |
| Overfitting | There are only 8 numbers to learn (7 weights and an intercept), so it cannot memorise 80,000 rows. | Strength. Train, CV and test balanced accuracy were 0.703, 0.703 and 0.704. On 5 other random splits, recall was between 0.406 and 0.410 and PR-AUC between 0.596 and 0.599. |

**Why the threshold features are needed.** We trained the same model without the two flags (`feature_engineering.add_threshold_flags: false`). Without the flags it can only draw a straight line through the raw sensors, so it cannot put the jump at the right place. Precision fell from 0.999 to 0.294 (most of its alarms were false), PR-AUC fell from 0.597 to 0.482, and balanced accuracy fell from 0.704 to 0.624. Recall rose to 0.604 only because the model flagged far more readings. With the flags, Logistic Regression scores the same recall and precision as the two tree models at the 0.5 threshold.

**Settings** (`models.logistic_regression.params` in `config/config.yaml`)

| Parameter | Value |
| --- | --- |
| `C` | 1.0 |
| `max_iter` | 1000 |
| `class_weight` | balanced |
| `solver` | lbfgs |

- `C` is the inverse of the regularisation strength. A smaller value keeps the weights smaller. In our tests, 0.01, 0.1, 1.0 and 10 gave the same scores (recall 0.407, PR-AUC 0.597 to 0.598), because with only 7 inputs and 80,000 rows there is almost nothing to overfit. The scikit-learn default of 1.0 is kept.
- `lbfgs` is the scikit-learn default solver and works well for this size of data. `liblinear` gave the same scores and was slightly slower (0.11 against 0.08 seconds).
- `max_iter: 1000` gives the solver enough steps to converge. The default of 100 may stop before the solver converges.

**Tuning**
- Tuning is controlled by `models.tuning` in `config/config.yaml`. It is off by default (`enabled: false`), so the settings above are used as they are.
- When switched on, it runs `GridSearchCV` (`method: grid`) or `RandomizedSearchCV` (`method: random`, `n_iter: 10`). Both use stratified 5-fold cross-validation on the training split and are scored with `balanced_accuracy`, because the target is imbalanced.
- The search values are `C` in [0.01, 0.1, 1.0, 10.0] and `solver` in [lbfgs, liblinear]. That is 8 combinations, so the random search with 10 tries covers all of them.
- In our test the search picked `C = 0.01` with a CV balanced accuracy of 0.7027, the same as the default settings. This agrees with the results above: the regularisation strength makes no difference for this data.
- The best settings are refitted on all the training rows.
- `cross_validate()` reports the train score against the CV score to check for overfitting.

## Random Forest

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

## Gradient Boosting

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
