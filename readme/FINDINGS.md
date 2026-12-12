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

![Temperature before filling, after a median fill, and after the random draw](images/temperature_before_after.png)

![Error and spike for each imputation method](images/imputation_comparison.png)

**Key findings**
- **Only `temperature` and `vibration` differ between the classes.** Their correlations with the target are 0.24 and 0.11 (0.28 for `temperature` on the rows with a known temperature, lower after filling because the filled values are random). The means of `humidity`, `pressure` and `energy_consumption` are the same for both classes.
- **The effect is a jump, not a trend.** The maintenance rate is flat (about 12% to 14% for temperature, 17% to 18% for vibration) and then becomes 100% at or above 90 °C and at or above 80 mm/s. 99.9% of the 5,841 readings at or above 90 °C and of the 2,288 readings at or above 80 mm/s need maintenance. Together the two levels explain 40.6% of the maintenance readings and only 8 of the 80,303 others.

  ![Maintenance rate by temperature bin and by vibration bin](images/maintenance_rate_by_level.png)

- **The sensors alone are limited for the other 59.4%.** For the 9,296 maintenance readings without a breach and with a known temperature, the sensor averages equal those of the readings that need no maintenance (for example temperature 73.63 vs 73.63). Recall from the sensors is therefore expected to be limited.
- **The five derived columns are data leakage.** Maintenance is required for all 19,697 readings with `machine_status` = 2, `anomaly_flag` = 1, `failure_type` other than Normal, or `predicted_remaining_life` below 20, and for none of the other 80,303. A model given these columns would only learn this rule, so they are excluded from the inputs.
- **The sensors are not correlated with each other** (largest correlation 0.01), so there is no multicollinearity.
- **Machine and time have no effect.** The maintenance rate varies between 17.3% and 21.5% across machines, but a chi-square test finds no significant difference for machine (p = 0.24), hour of day (p = 0.35) or day of week (p = 0.72).

**How the findings affect model development**
- Imbalanced target: stratified split, class weights, and metrics other than accuracy ([METRICS.md](METRICS.md)).
- The effect is a jump: threshold features for Logistic Regression ([FEATURES.md](FEATURES.md)), and tree models that find the cut-offs on their own.
- Leakage: the five derived columns, `machine_id` and the time features are not used as inputs.
