# Summary of EDA findings

[Back to README](../README.md)

The full analysis, with plots and insights under each output, is in `eda.ipynb` (Steps 1 to 6).

**Dataset.** 100,000 readings from 50 machines, one reading per minute from 1 Jan to 11 Mar 2025, with no missing minutes and no duplicate rows. There are 13 columns: `timestamp`, `machine_id`, five sensors (`temperature`, `vibration`, `humidity`, `pressure`, `energy_consumption`), five derived columns (`machine_status`, `anomaly_flag`, `predicted_remaining_life`, `failure_type`, `downtime_risk`) and the target `maintenance_required`.

**Target.** 80.3% of readings are 0 (no maintenance) and 19.7% are 1 (maintenance required). A model that always predicts 0 would be 80.3% accurate, so accuracy alone is not a good metric.

**Data quality**

| Issue | Finding | Handling |
| --- | --- | --- |
| Nulls | Only `temperature` has nulls: 14,000 (14%), spread evenly over both classes (14.1% and 13.8%) and over all machines (12.6% to 15.7%) | Filled with a random draw from the known temperatures (`SampleImputer`), which keeps the shape of the distribution. The median would put 14% of the rows on one value |
| Invalid values | 6,703 `vibration` readings (6.7%) are negative. They have the same spread as the positive readings and the maintenance rate is the same (19.6% vs 19.7%) | Converted with `abs()` |
| Outliers | All 298 high `temperature` outliers (above 102.03) and all 350 high `vibration` outliers (above 90.30) have `maintenance_required` = 1 | Kept |
| Types | `timestamp` is text, `machine_id` is a number but is a label | Converted to datetime and category |
| `humidity`, `pressure`, `energy_consumption` | Uniform distributions, no nulls, no outliers | No cleaning |

**How the null temperatures were handled (EDA Step 3.5)**

- **Why the nulls can be filled from the known readings.** A chi-square test finds no link between a null temperature and the class (p = 0.31) or the machine (p = 0.90), so the nulls look random.
- **Nothing predicts temperature.** The machine, the other sensors and the neighbouring readings are unrelated to it (correlation with the previous reading 0.007, or -0.002 for the same machine). So no method can guess the real value better than the median does.
- **The median creates a spike.** It puts 14% of the rows on one value: 17.4% of the rows end up within 0.5 of the median (3.9% originally), and the standard deviation falls from 10.04 to 9.31.
- **Choice: a random draw from the known training temperatures (`SampleImputer`).** It keeps the shape (standard deviation 10.05, 4.0% near the median). Its error per filled value is higher than the median's (RMSE 14.2 against 10.1), which is the price of keeping the distribution, because the true value cannot be predicted.
- **Why not forward fill, backward fill or the average of the neighbours.** They keep the shape too, but they need the rows in time order. The pipeline splits the rows randomly, so a training null could be filled from a test row, a single new reading has no neighbours, and they cannot be fitted on the training split only. The random draw gives the same distribution and the same error without these problems.
- **The one method with a lower error** also uses the derived columns, which determine the target, so it is not allowed.
- **Strengths and weaknesses of the random draw.** It keeps the distribution and uses one rule for all models, but it costs Random Forest some precision (0.986 against 0.996 with a median fill, mean of 4 splits) and a drawn value can look like a breach. The evidence and the alternatives are in [Why we keep the random draw](#why-we-keep-the-random-draw-strengths-and-weaknesses) below.

![Temperature before filling, after a median fill, and after the random draw](images/temperature_before_after.png)

![Error and spike for each imputation method](images/imputation_comparison.png)

**Key findings**
- **Only `temperature` and `vibration` differ between the classes.** Their correlations with the target are 0.24 and 0.11 (0.28 for `temperature` on the rows with a known temperature, lower after filling because the filled values are random). The means of `humidity`, `pressure` and `energy_consumption` are the same for both classes.
- **The effect is a jump, not a trend.** The maintenance rate is flat (about 12% to 14% for temperature, 17% to 18% for vibration) and then becomes 100% at or above 90 °C and at or above 80 mm/s. 99.9% of the 5,841 readings at or above 90 °C and of the 2,288 readings at or above 80 mm/s need maintenance. Together the two levels explain 40.6% of the maintenance readings and only 8 of the 80,303 others.

  ![Maintenance rate by temperature bin and by vibration bin](images/maintenance_rate_by_level.png)

- **The other 59.4% of the maintenance readings (11,703) are not one group.**
  - **4.7% (922 readings) are hot readings hidden by null temperatures.** They have `anomaly_flag` = 1, no visible breach and a null `temperature`, and all 922 need maintenance. `anomaly_flag` is 1 for 7,994 of the 8,002 readings at or above a level, so these are very likely readings at or above 90 °C whose temperature was lost. The null rate predicts about 950 of them (6.8% of the known temperatures are at or above 90, and 14,000 are null), which is close to 922. No model can find them from the sensors. Counting them, the two levels would explain 45.3% of the maintenance readings, not 40.6% (EDA Step 4.6).
  - **54.7% (10,781 readings) have no sensor signal.** 9,296 of them have a known temperature and 1,485 have a null one. For the 9,296, the sensor averages equal those of the readings that need no maintenance (for example temperature 73.63 vs 73.63), and a Kolmogorov-Smirnov test of the whole distributions finds no difference for any of the five sensors (all p-values above 0.05, EDA Step 4.6).
  - **So the sensors alone are limited:** recall is about 0.41 with the null temperatures, and would be about 0.45 if they were all known.
- **The five derived columns are data leakage.** Maintenance is required for all 19,697 readings with `machine_status` = 2, `anomaly_flag` = 1, `failure_type` other than Normal, or `predicted_remaining_life` below 20, and for none of the other 80,303. A model given these columns would only learn this rule, so they are excluded from the inputs.
- **The sensors are not correlated with each other** (largest correlation 0.01), so there is no multicollinearity. The heatmap below shows this, and also that the derived columns (`machine_status`, `anomaly_flag`, `predicted_remaining_life`, `downtime_risk`) are the ones most correlated with the target, which is the leakage described above.

  ![Pearson correlation between the numeric columns and the target](images/correlation_heatmap.png)

  The numbers in this table are printed by the cell after the heatmap in `eda.ipynb`, Step 4.1.

  | What the heatmap shows | Decision |
  |---|---|
  | `temperature` (0.24) and `vibration` (0.11) correlate weakly with the target, yet the maintenance rate jumps to 100% at 90 °C and 80 mm/s. Pearson correlation only measures a straight line, so it understates a jump. The two threshold flags correlate much more strongly with the target: 0.50 for `temperature_over_90` and 0.31 for `vibration_over_80`. | Build the two threshold flags (`FEATURES.md`). |
  | `humidity`, `pressure` and `energy_consumption` have a correlation of 0.00 with the target (largest magnitude 0.004), which agrees with their equal class means. | They carry no signal. We still keep them as model inputs so that the permutation importance can show they add nothing (`MODELS.md`). |
  | `downtime_risk` correlates 1.00 with `anomaly_flag`. It is a score that is 0 exactly when `anomaly_flag` = 0 and between 0.88 and 1.0 when it is 1. | `downtime_risk` is only non-zero when `anomaly_flag` = 1, so it carries the same signal as `anomaly_flag` and is no independent evidence. Both are in the leakage rule and are dropped. |
  | `machine_status` correlates 0.50 with the target but at most 0.004 with any sensor. | It is not computed from the sensors, so it cannot be used at prediction time. It is dropped as leakage. |

- **Machine and time have no effect.** The maintenance rate varies between 17.3% and 21.5% across machines, but a chi-square test finds no significant difference for machine (p = 0.24), hour of day (p = 0.35) or day of week (p = 0.72).

**How the findings affect model development**
- Imbalanced target: stratified split, class weights, and metrics other than accuracy ([METRICS.md](METRICS.md)).
- The effect is a jump: threshold features for Logistic Regression ([FEATURES.md](FEATURES.md)), and tree models that find the cut-offs on their own.
- Leakage: the five derived columns, `machine_id` and the time features are not used as inputs.

## Why we keep the random draw: strengths and weaknesses

**Strengths**

| Strength | Evidence |
| --- | --- |
| It keeps the shape of the temperature distribution | The standard deviation is 10.05 against 10.04 before filling, and 4.0% of the rows are within 0.5 of the median against 3.9%. The median fill gives 9.31 and 17.4% (EDA Step 3.5). |
| It fits what the EDA found about the nulls | The nulls look random (chi-square p = 0.31 for the class and 0.90 for the machine), and nothing predicts temperature. A draw from the known training readings is therefore as good a guess as any other, and it does not invent a single value for 14% of the rows. |
| One rule for all three models | The same imputer is fitted on the training rows only, inside each model's pipeline and in every cross-validation fold. The model comparison is not decided by a difference in preprocessing. |
| The models cannot lean on a filler artefact | With the median, every filled row has exactly the same value (75.09), so the trees can pick them out and use them as a hidden "was missing" signal. The scores then partly reflect how the nulls were filled. With the draw, the scores come from the sensor values and the two flags. |
| It works on a single new reading | It needs no row order and no neighbouring rows, unlike forward fill or the average of the neighbours. |
| It is neutral or better for two of the three models | Logistic Regression is not affected. Gradient Boosting with the saved settings has a higher PR-AUC with the draw than with the median: 0.588 against 0.574 (5-fold cross-validation on the training split only). This depends on the settings: with the untuned starting settings in the [imputation table in METRICS.md](METRICS.md#imputation-and-the-scores), Gradient Boosting scores higher with the median (0.614 against 0.599). |

**Weaknesses**

| Weakness | Evidence and effect |
| --- | --- |
| A higher error for each filled value | RMSE 14.2 against 10.1 for the median. This is the price of keeping the distribution, because the true value cannot be predicted. |
| Random Forest is less precise than with the median | Mean of 4 random splits (saved settings, no tuning, test split): precision 0.986 against 0.996, PR-AUC 0.598 against 0.614, and about 23.5 against 6.5 false alarms per 20,000 readings. 5-fold cross-validation on the training split agrees: PR-AUC 0.595 against 0.612 and precision 0.982 against 0.996. Recall does not change. |
| A drawn value can look like a breach | 731 training rows get a drawn temperature of 90 or more, and only 17.6% of them need maintenance, so the trees see "hot, but no maintenance" rows. 10 of the 14 Random Forest false alarms in the test split are readings with a null temperature. The two flags are not affected, because they are made before the nulls are filled. |
| The hidden hot readings stay hidden | The 922 readings at or above 90 °C with a null temperature (see the data quality section above) cannot be recovered by any filling method. Only a "was missing" signal ranks them higher, and that costs precision ([METRICS.md](METRICS.md#imputation-and-the-scores)). |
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
