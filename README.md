# Celeris demand planning control tower

The forecast covers 58,219 combinations of delivery month, SKU and region from November 2026 through May 2028. The submitted point plan totals **2,629,072 units**. Each row predicts unconstrained customer demand under the competition’s supply assumption.

- **Live dashboard:** https://avi36005.github.io/MKS-Hackathon/ (static page, no server needed)
- **Repository:** https://github.com/Avi36005/MKS-Hackathon
- **Forecast file:** `outputs/submission.csv` (also at the top level of the submission ZIP)

## Results at a glance

Held-out backtest: forecast made from March 2025, scored on April 2025 – October 2026, the same 19-month horizon as the competition.

| Metric | Value |
|---|---:|
| WAPE | **26.64%** |
| Signed bias | +2.05% |
| P10–P90 interval coverage | 85.34% |
| Best simple baseline (seasonal naive) | 37.33% WAPE |

Every modelling choice was made on earlier development windows. The holdout is used only by the promotion gate in `training/finalize_training.py`, and any holdout-informed step is disclosed below.

Submission checks: 58,219 rows in the original test order, non-negative integers, no blanks or duplicate keys, no forecasts before launch or after end-of-life.

## How it works

1. **Clean**: `src/cleaning.py` reconciles ERP revisions, prices, units and stockouts into one monthly requested-demand target (details below).
2. **Forecast**: a direct 19-month ensemble of 5 LightGBM models (`src/advanced_model.py`, `src/ensemble_forecast.py`) trained with recency weighting, organizer macro and EV-adoption paths and lifecycle features.
3. **Adjust**: macro adjustment (`src/macro_adjustment.py`) → order cadence (`src/cadence_model.py`) → order-probability filter (`src/order_filter.py`) → EV-adoption adjustment (`src/ev_adjustment.py`) → level-neutral shape members → calendar events (`src/event_adjustment.py`).
4. **Guard**: `src/guardrails.py` applies hard limits and out-of-distribution flags before a build is published.
5. **Explain**: `src/dashboard.py` and `src/figures.py` export the build to the static dashboard in `dashboard/`.

Benchmarks scored on the same holdout: recent mean, seasonal naive, Croston SBA, TSB, the cadence model and pooled ridge (`src/forecasting.py`).

## Project layout

```
run.py                 one command: clean → train → forecast → guardrails → publish → dashboard
requirements.txt       pinned dependencies
selected_model.json    exact settings of the selected model
src/                   pipeline
  cleaning.py            data repair and target construction
  forecasting.py         baselines (recent mean, seasonal naive, Croston SBA, TSB) and backtest
  advanced_model.py      direct 19-month LightGBM members
  structural_features.py, macro_features.py, lifecycle_features.py   feature blocks
  ensemble_forecast.py   ensemble and post-model pipeline
  macro_adjustment.py, cadence_model.py, order_filter.py,
  ev_adjustment.py, event_adjustment.py                              adjustment steps
  econometric_model.py, neural_model.py   other model families from the search
  guardrails.py          hard limits and review flags
  dashboard.py, figures.py   export to the static dashboard and analysis charts
training/              model search on development windows and the holdout promotion gate
  train_session.py, select_models.py, train_*.py, finalize_training.py,
  training_report.py, submission_packet.py
tests/                 verify.py, verify_training.py, check_dashboard.py (+ browser UI script)
dashboard/             static planner dashboard (index.html, app.js, model.js, style.css)
data/                  original organizer dataset archive (read directly by run.py)
docs/                  training results, problem statement, submission form text
outputs/               link to the published build (forecast, scores, manifest)
```

## Run locally

The project was verified with Python 3.12 on macOS, including a clean rebuild from the submission ZIP in a fresh virtual environment that reproduced `submission.csv` byte for byte. A full `run.py` takes about 45–50 minutes on a laptop CPU. From the project directory, install dependencies in a virtual environment if needed.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Linux, LightGBM needs the OpenMP runtime. Desktop distributions usually have it; minimal images and containers may not:

```sh
sudo apt-get install libgomp1        # Debian/Ubuntu; Fedora/RHEL: sudo dnf install libgomp
```

On Windows (PowerShell or Command Prompt) create and activate the environment with:

```bat
py -3.12 -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
```

All other commands are the same. Where symbolic links are not permitted (Windows without Developer Mode), `run.py` publishes `outputs` as a copied folder instead of a link.

The original organizer archive `student_data*.zip` lives in `data/`. One command rebuilds the full set of artifacts from the seven original CSVs.

```sh
python run.py
```

Validate the published build and its dashboard, then open the dashboard.

```sh
python tests/verify.py            # data, submission and metric checks
python tests/verify_training.py   # no-leakage checks after the forecast origin
python tests/check_dashboard.py   # dashboard export and browser checks
open dashboard/index.html        # or double-click it; Linux: xdg-open, Windows: start
```

A successful run updates the `outputs` link atomically and refreshes the dashboard data. Each build has its own directory under `runs`. The source ZIP stays untouched. All model fitting runs locally, and the dashboard is a static page that works offline with no server. To refresh only the dashboard after a build, run `python src/dashboard.py`.

## Files for the reviewer

| File in outputs | Contents |
|---|---|
| submission.csv | Official four-column forecast in original test order |
| forecast.parquet | Point forecasts, marginal P10/P50/P90, candidate model forecasts and estimated revenue |
| history.parquet | Historical requested and shipped units, reconciled revenue, ERP ID and raw unit string |
| anomalies.parquet | Row-level issue, reason, action and calendar event IDs where scope and month match |
| quality.csv, profile.csv, quarantine_keys.csv | Issue counts, column profiles and records with unresolvable keys |
| scores.csv, holdout.parquet | Model comparisons and individual held-out predictions for recalculating metrics |
| drivers.csv, series.csv | Family-level macro correlations and recent ordering-pattern classifications |
| master.csv, macro.csv | Cleaned product and indicator references |
| manifest.json | Input checksum, row counts, selected model, held-out accuracy and interval coverage |
| guardrails.csv, guardrails.json | Hard-limit results, out-of-distribution review flags and their holdout validation |

The submission bundle also carries the CSV at the top level. Its project directory contains the code, inputs, tests, and instructions for reproducing the dashboard.

## Cleaning and target construction

The extract has 248,248 ERP lines. Retaining the latest load for a repeated Record_ID removes 3,682 superseded or repeated lines. Date parsing uses explicit month formats and preserves the literal North America alias `NA`. The pipeline quarantines 767 lines with unresolved keys, including out-of-window dates. It admits 41 stockout observations whose ERP line could not be matched. The result has **243,840 unique monthly keys**, of which **242,968 have a usable target**.

List prices use votes from actual regional quotes and integer-quantity invoice amounts, within the same SKU and price regime through the observation month. The temporary 2022 surcharge has its own regime. A tied consensus leaves the quote unresolved for repair purposes. Quantity recovery requires invoice support for an integer when the ERP quantity is missing or shows a supported scale inflation. Negative or ambiguous quantities stay unknown. Positive historical observations in conflict with lifecycle dates remain visible and flagged. The master business unit uses the modal unit of its family.

The stockout ledger supplies the requested target in all 5,830 documented cases. Where the following month has no ledger entry, the pipeline subtracts the prior documented backorder from shipments. A negative residual stays unknown. Each ledger-only row keeps unknown account and channel labels. The ledger is known to be incomplete. Inside the calendar's 2021-03 to 2022-09 semiconductor allocation for Electrical Assemblies, 1,626 positive shipments have no ledger entry yet run at the same fraction of normal volume as documented allocations. The pipeline scales each by the documented requested-to-shipped ratio for that family and month and flags it as a probable undocumented stockout. Unrecorded constraints outside calendar events can still depress the training target. Internal gaps between a series’ first and last observations stay missing. Genuine zero orders are included in training and scoring.

The macro cleaning rules consolidate the conflicting duplicate month by median, forward-fill missing readings, treat the 2019 auto growth segment as fractional percentages, and correct an apparent tenfold PMI scale error. The scale repairs are analyst assumptions. These indicators support exploratory driver analysis. Historical unrevised forecast vintages were unavailable.

## Forecast and validation design

The model search uses two earlier 19-month development windows. The fixed evaluation origin is March 2025. Only completed delivery months enter the history prefix. The comparison uses finalized ERP revisions and the supplied lifecycle and regional holiday schedules. The full search design and results are in docs/TRAINING_RESULTS.md.

| Holdout method | WAPE | Signed bias |
|---|---:|---:|
| Recent mean | 51.00% | +4.43% |
| Seasonal naive | 37.33% | +4.52% |
| Croston SBA | 49.74% | -5.33% |
| TSB | 50.06% | -0.90% |
| Cadence model | 34.26% | +1.86% |
| Pooled ridge | 31.06% | +4.58% |
| Direct ensemble | 26.64% | +2.05% |
| P50 | 26.64% | +2.05% |

Croston SBA (Syntetos–Boylan bias correction) and TSB (Teunter–Syntetos–Babai) are the standard intermittent-demand methods, with smoothing 0.1 and missing months skipped. Both forecast a flat mean rate for every month. On these lumpy series WAPE rewards the median month, which is often zero or a full order, so a flat rate scores close to the recent mean. The cadence model and the direct ensemble instead predict when each order falls.

The direct ensemble blends 5 LightGBM models. A LightGBM order-probability classifier then sets a row to zero when it gives less than a 50% chance of any order, because WAPE rewards the median outcome and such a month's median is zero. On the development windows this moved mean WAPE from 29.91% to 29.63%.

A level-neutral cadence-rate member (monthly order rate times the months each predicted order covers, rescaled to the ensemble's series totals) is blended in at 50% weight before that filter. On the development windows it moved mean WAPE from 29.63% to 29.42%.

Training rows in every main member decay with a 8-month half-life, so the models adapt faster after a break such as the 2025 EV plateau (the standard remedy for recent structural change). It was checked on four development windows (origins September 2022, August 2023, February 2024 and August 2024, all ending before the holdout): mean WAPE 27.78% to 27.72%, and 26.49% to 26.30% on the two 2024 windows.

Every main member also sees the organizer EV_Adoption_Index path over the forecast window, relative to its level before the origin, so EV-part demand follows adoption instead of past growth. EV parts were the largest remaining holdout weak spot, found by diagnostics. On the four development windows the mean WAPE was unchanged (27.72% to 27.70%); on the two 2024 windows it went from 26.30% to 26.23%. The path is given to EV and ICE parts only. Given to every series, it raised the holdout bias of Universal parts from +0.3% to +1.9%, because their demand read the index as a general trend; this was found by holdout diagnostics. EV parts alone did worse on the development windows.

A second set of the same members also sees SKU-wide momentum pooled across regions, lifecycle age and the order-calendar template that best matches the last 24 months. It is used for shape only: each series keeps the main ensemble's 19-month total and takes its monthly profile from the second set. On the development windows this moved mean WAPE from 29.15% to 29.06%. Used directly, the same features had raised the holdout level and been rejected, which is why they are level-neutral here.

EV parts are then moved 50% of the way towards a class level that follows the supplied EV adoption index (sensitivity of log demand to the index estimated within mature EV series before each cutoff; the same factor also moves EV series launched at least 6 months earlier). The direct models only see trailing growth, so they under-forecast EV parts while the index climbed and over-forecast them after it flattened in 2025. On the development windows this moved mean WAPE from 29.43% to 29.15%; the strength was chosen there. The EV error was found by reviewing holdout errors, so the March 2025 holdout is not fully blind for this step.

The final method is **Direct ensemble**. The final forecast uses all available history through October 2026. The empirical P10–P90 range covered 85.34% of held-out observations. WAPE sums absolute row errors and divides by total observed demand. Signed bias sums forecast minus observed demand over the same denominator. Positive bias indicates overforecasting. Point plans sum across the hierarchy. Intervals describe individual SKU-region rows. These scores estimate historical performance. The organizer's hidden-period score is unknown.

## Planner findings

- **Review North American retooling with the account owner.** The P50 plan assigns 1,059 units to Orion Driveline in North America across July and August 2027. Event EV-062 identifies a planned shutdown but supplies no reduction percentage, so the plan applies the drop seen in a completed analog disruption. The lifecycle & events view lists the units in the event's scope for review.
- **Separate lost orders from deferred deliveries.** The historical ledger records 81,827 lost units. Semiconductor allocation accounts for 55,137 of them. A planner using shipments alone would miss that demand and could count subsequent backorder shipments as new orders.
- **Prioritize regional forecast review.** Middle East & Africa has the largest held-out regional WAPE at 32.78%, compared with 26.64% overall. The forecast view supports drilling into individual horizons, customers and SKUs before committing inventory.
- **Review capacity for Brake & Safety Systems.** Its 499,344 units make it the largest family in the plan. The exceptions view ranks individual SKU-region months by P90 minus P50 for capacity discussions. Order quantities would also require inventory position, lead time and service-level inputs.

## Dashboard and safeguards

The dashboard is one static HTML page (`dashboard/index.html`) in a black-and-white theme. `src/dashboard.py` exports the published pipeline outputs into `dashboard/data.js`; every number on the page is computed from that file in the browser, and none is typed in by hand. The page has two parts that share five filters (family, SKU, region, channel and customer), and the filters are kept in the page address, so a filtered view can be bookmarked. The training-data part uses the cleaned 2019-01 → 2026-10 history, with stockout months restored to requested units; the prediction part uses the 2026-11 → 2028-05 plan with P10/P50/P90 ranges. Wherever both appear, history and forecast share one timeline, with the forecast window shaded and the forecast line dashed.

The five required views are the executive overview (units and revenue trend into the forecast, mix by family, region and channel, the headline 19-month plan and findings computed for the current selection), data health (issues by file and type, rows affected, before and after cleaning), the demand explorer (a clickable family → SKU → region → customer drill-down with seasonality, zero months, ordering patterns and lifecycle), the anomaly monitor (flags on the time series with type, reason and action) and forecast & accuracy (forecast against history and backtest WAPE and bias by family, region, channel and horizon). Seven optional views cover macro lead/lag correlations with the powertrain mix, stockouts and lost sales, a macro what-if (for example PMI −3), a P90 procurement plan, lifecycle and calendar events, planner exceptions and CSV downloads. Every chart also has a table view. An analysis page adds eleven statistical charts drawn with matplotlib and seaborn (`src/figures.py`), each with a takeaway computed from the same outputs: history into forecast by family, EV-part demand against the EV adoption index, backtest error by family and horizon, forecast against actual by series, P10–P90 calibration by horizon, seasonality by year and month, Syntetos–Boylan demand patterns, lost units by family and quarter, demand restored from stockouts, order size by family, and the anomaly register by type and year. These charts cover all series and are not filtered.

For one SKU–region the forecast band is the model's own P10–P90. Row-level quantiles do not add up, so for aggregates the band scales the P50 by the 10th and 90th percentiles of monthly actual ÷ forecast in the backtest for the same selection.

`tests/check_dashboard.py` regenerates the dashboard data and checks the export against the pipeline files and manifest. It runs the page's own calculations in Node and compares them with pandas for several filter selections, including the published WAPE, bias, coverage and method scores. It opens every view in headless Chrome, including filtered and no-history selections, and uses `tests/check_dashboard_ui.js` to click through filters, drill-down, toggles, sliders and CSV downloads. Any browser console error fails the check. The browser checks are skipped with a message when Node.js or Chrome is not installed.

Run-time checks reject ambiguous tied ERP revisions, duplicate reference keys, unbalanced stockout accounting, malformed horizons, nonfinite predictions, invalid lifecycle outputs, inconsistent quantiles, and submission-key drift. Independent tests reread the original organizer files, verify ledger and carryover accounting, check a known price-unit regression, and recompute the reported validation metrics. `tests/verify_training.py` overwrites demand after a forecast origin and confirms that the features, training labels, macro adjustment and order-probability filter do not change. Dashboard tests exercise each view, shared filters, a single-series forecast, and a planned launch with no history.

Forecast revenue assumes the last available SKU price plus the announced 2027 and 2028 increases. New items use predecessor or family prices when necessary. The calendar’s qualitative events and statistically unusual orders are review evidence. Coincidence alone does not establish a demand effect.

## Guardrails

`src/guardrails.py` runs inside `run.py` after the forecast is built and before the new build is published, so a failing forecast never replaces the current outputs. It has two layers.

Hard limits stop the build. No forecast row may exceed five times its series' highest observed month (series with at least 12 months of history). The 19-month total must stay between 70% and 130% of the preceding 19 months of demand, and every product family between 50% and 150% of its own. Forecast-window macro indicators may leave their historical range by at most half that range. `tests/verify.py` shows that each limit rejects a deliberately broken forecast and that a failed limit stops the build before any guardrail file is written.

Out-of-distribution flags never change the forecast. They mark positive forecast rows whose model inputs fall outside the 0.5–99.5 percentile range of the training rows (review at 6 inputs, severe at 11), forecast rows above 1.5 times the series' highest month, series with under 12 months of history, series whose mean forecast is more than twice or under half their last 12 months (planned end-of-life drops excepted), series with recent orders but an all-zero forecast, and forecast-window macro values outside their history. Flags are listed in `guardrails.csv` and in the dashboard's exceptions view. `guardrails.json` recomputes every flag at the March 2025 holdout origin, using only data available then, and reports the error of the flagged rows against all rows, so a planner can see how much each flag matters.
