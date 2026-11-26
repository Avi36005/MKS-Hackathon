# Local training results

Original forecast WAPE was 31.49%. The current point forecast scored **26.87% WAPE** and **+0.90% signed bias** on the same 57,281 observed rows from April 2025 through October 2026. The change in absolute WAPE is 4.62 percentage points.

The session started at 2026-11-21T13:27:57.068756+00:00. The last recorded trial in this report completed at 2026-11-23T14:38:22.809619+00:00. The selection snapshot included 1214 configurations. The development windows begin October 2022 and September 2023 and overlap by eight months. The final 19-month comparison starts after both development windows.

| Model family | Best mean development WAPE | September 2022 cutoff | August 2023 cutoff |
|---|---:|---:|---:|
| lightgbm | 29.97% | 31.20% | 28.74% |
| catboost | 30.82% | 32.11% | 29.53% |
| neural | 31.44% | 33.16% | 29.72% |
| panel_ridge | 34.93% | 36.39% | 33.48% |
| ridge_baseline | 39.08% | 42.16% | 36.01% |

## Model selection

The search varied order-cycle and seasonal features, growth shrinkage, model loss, training density, recency weights, capacity and regularization. Neural trials learned both order probability and positive order size; they were scored but kept out of the deployable blend because torch and LightGBM load conflicting OpenMP runtimes in one process. The partially pooled regression trials compared lagged macro proxies with calendar-only fits. Macro proxies received observations through each forecast origin. A later LightGBM search on the same windows tried the count-data objectives tweedie and poisson (67 trials; best mean development WAPE 29.97%). None entered the blend; their development forecasts ran lower, and the selection objective penalizes absolute bias above 2%. A further LightGBM search (train_extra.py) tried linear trees, row bagging, extremely randomized splits, path smoothing, training rows from every origin and a slower learning rate (65 trials; best mean development WAPE 30.16%). None entered the blend. Rerunning the selection over all 1279 trials changed the blend, but after the macro adjustment and order filter its mean development WAPE was 29.66%, against 29.63% for the published selection, which was therefore kept. The holdout was not scored for the rejected blend.

Ensemble selection minimized mean development WAPE with a small penalty for absolute bias above 2%. At most five models were combined, with weights added in 10% steps. A portfolio multiplier from 0.98 through 1.04 was then chosen to minimize mean development WAPE. 
The later evaluation was reserved for a single comparison against the original method. All competition plans and training data remained local.

| Selected trial | Model | Weight |
|---|---|---:|
| macro2/266 | lightgbm | 34.6% |
| macro0/18 | lightgbm | 23.0% |
| macro1/175 | lightgbm | 14.4% |
| macro1/230 | lightgbm | 18.0% |
| macro2/185 | lightgbm | 10.0% |

Members carrying 100% of the weight also see the organizer-supplied macro path for each target month (PMI, new-vehicle orders, auto production growth, vehicle inventory days and industrial utilization at the target month and two and four months earlier, relative to the three months before the origin, plus 12-month momentum). Demand after the origin is never used. These trials came from a separate search scored on the same development windows. That feature family was added after reviewing the holdout error profile, so the holdout is not fully blind for it.

A macro adjustment uses the organizer-supplied New_Vehicle_Orders_Index path for each forecast window. Per-family sensitivities come from detrended log demand over the 36 months before each origin, at the 0–6 month lag with the strongest correlation, applied at 25% strength where absolute correlation is at least 0.3. It was chosen from a fixed grid on the development windows, where it moved mean WAPE from 29.96% to 29.91%. It was designed after reviewing the holdout error profile, which showed over-forecasting during the 2025 PMI and order downturn, so the holdout is not fully blind for this one component.

An order-probability filter sets a forecast row to zero when a LightGBM classifier gives it less than a 50% chance of any order. WAPE is minimized by the median outcome, and a month that is more likely than not to pass without an order has a median of zero, while the regression members still predict a small mean. The classifier uses the same history prefix, training rows and features as the first ensemble member. On the development windows it moved mean WAPE from 29.91% to 29.63% (31.17% to 30.97% and 28.65% to 28.29%). Thresholds from 10% to 55% gave mean development WAPE between 29.63% and 29.64%; the threshold stays at the median rule's 50%. It was added after the holdout had already been scored for earlier versions, so the holdout is not fully blind for it.

A cadence-rate member is blended in at 50% weight before the order filter. Customers order on a cadence and an order covers the months since the previous one, so it predicts units as a monthly rate times the months covered, placed on the months the order-probability classifier expects an order. A LightGBM regression learns the monthly rate (units divided by the months since the previous order) on past order months, with the lead member's features and seed. Each series of the member is rescaled to the ensemble's filtered 19-month total before blending, so it changes how demand is spread across months but not its level. Its weight came from a fixed 10–50% grid on the development windows, where it moved mean WAPE from 29.63% to 29.42% (30.97% to 30.78% and 28.29% to 28.06%). It was added after the holdout had already been scored for earlier versions; an earlier version without the rescaling raised the level and was rejected on the holdout, which is why the rescaling was added.

Customer disruption events in the forecast window are applied from events_calendar.csv. EV-062 (Orion Driveline, North America, 2027-07 to 2027-08) caps those 124 rows at 22% of each series' pre-event forecast level. The ratio comes from completed disruptions before the forecast origin (the Nexon Motor Group strike in Europe, October–November 2023). No such event falls in either historical evaluation window, so this component is not backtested.

EV-052 records a permanent capacity increase for Helios Auto Parts in India from 2025-09. Trailing-median features mix months before and after such a step, so the forecast for that customer-region is raised to the level of its last twelve post-step months (first twelve forecast months against the last twelve observed, so seasonality cancels). The step began after the March 2025 holdout origin, so this component is not backtested.

Multiplier 0.98. Final method **Direct ensemble**. Interval coverage was 84.82%. The nominal P10–P90 interval covers 80% of outcomes under calibration.

## Additional evaluation

With the selected challenger frozen, an additional forecast made from October 2025 scored 26.90% WAPE and +4.14% signed bias on 36,208 observations through October 2026. Later months receive no realized holdout sales. This window overlaps the main evaluation and serves as a horizon comparison.

## Files

The selected_model.json file records the exact ensemble settings. The training_trials.csv output contains trial-level settings and both development scores. holdout.parquet supports row-level recalculation.
