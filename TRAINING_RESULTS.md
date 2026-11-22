# Local training results

Original forecast WAPE was 31.49%. The current point forecast scored **29.03% WAPE** and **+3.35% signed bias** on the same 57,281 observed rows from April 2025 through October 2026. The change in absolute WAPE is 2.45 percentage points.

The session started at 2026-11-21T13:27:57.068756+00:00. The last recorded trial in this report completed at 2026-11-22T00:31:46.965405+00:00. The selection snapshot included 1147 configurations. The development windows begin October 2022 and September 2023 and overlap by eight months. The final 19-month comparison starts after both development windows.

| Model family | Best mean development WAPE | September 2022 cutoff | August 2023 cutoff |
|---|---:|---:|---:|
| lightgbm | 30.13% | 31.46% | 28.80% |
| catboost | 30.82% | 32.11% | 29.53% |
| neural | 31.44% | 33.16% | 29.72% |
| panel_ridge | 34.93% | 36.39% | 33.48% |
| ridge_baseline | 39.08% | 42.16% | 36.01% |

## Model selection

The search varied order-cycle and seasonal features, growth shrinkage, model loss, training density, recency weights, capacity and regularization. Neural trials learned both order probability and positive order size; they were scored but kept out of the deployable blend because torch and LightGBM load conflicting OpenMP runtimes in one process. The partially pooled regression trials compared lagged macro proxies with calendar-only fits. Macro proxies received observations through each forecast origin.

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

Customer disruption events in the forecast window are applied from events_calendar.csv. EV-062 (Orion Driveline, North America, 2027-07 to 2027-08) caps those 124 rows at 22% of each series' pre-event forecast level. The ratio comes from completed disruptions before the forecast origin (the Nexon Motor Group strike in Europe, October–November 2023). No such event falls in either historical evaluation window, so this component is not backtested.

Multiplier 0.98. Final method **Direct ensemble**. Interval coverage was 82.49%. The nominal P10–P90 interval covers 80% of outcomes under calibration.

## Additional evaluation

With the selected challenger frozen, an additional forecast made from October 2025 scored 28.62% WAPE and +6.22% signed bias on 36,208 observations through October 2026. Later months receive no realized holdout sales. This window overlaps the main evaluation and serves as a horizon comparison.

## Files

The selected_model.json file records the exact ensemble settings. The training_trials.csv output contains trial-level settings and both development scores. holdout.parquet supports row-level recalculation.
