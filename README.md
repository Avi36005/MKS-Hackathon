# Celeris demand planning control tower

The forecast covers 58,219 combinations of delivery month, SKU and region from November 2026 through May 2028. The submitted point plan totals **2,629,328 units**. Each row predicts unconstrained customer demand under the competition’s supply assumption.

## Run locally

The project was verified with Python 3.12 on macOS. The build uses a local filesystem that supports symbolic links. From the project directory, install dependencies in a virtual environment if needed.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Keep the original organizer archive named `student_data*.zip` next to `run.py`. One command rebuilds the full set of artifacts from the seven original CSVs.

```sh
python run.py
```

Validate the published build and launch the local dashboard.

```sh
python verify.py
python check_dashboard.py
python -m streamlit run app.py
```

A successful run updates the `outputs` link atomically. Each build has its own directory under `runs`. The dashboard resolves that link once per page execution. The source ZIP stays untouched. All model fitting and dashboard queries run locally.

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

The submission bundle also carries the CSV at the top level. Its project directory contains the code, inputs, tests, and instructions for reproducing the dashboard.

## Cleaning and target construction

The extract has 248,248 ERP lines. Retaining the latest load for a repeated Record_ID removes 3,682 superseded or repeated lines. Date parsing uses explicit month formats and preserves the literal North America alias `NA`. The pipeline quarantines 767 lines with unresolved keys, including out-of-window dates. It admits 41 stockout observations whose ERP line could not be matched. The result has **243,840 unique monthly keys**, of which **242,968 have a usable target**.

List prices use votes from actual regional quotes and integer-quantity invoice amounts, within the same SKU and price regime through the observation month. The temporary 2022 surcharge has its own regime. A tied consensus leaves the quote unresolved for repair purposes. Quantity recovery requires invoice support for an integer when the ERP quantity is missing or shows a supported scale inflation. Negative or ambiguous quantities stay unknown. Positive historical observations in conflict with lifecycle dates remain visible and flagged. The master business unit uses the modal unit of its family.

The stockout ledger supplies the requested target in all 5,830 documented cases. Where the following month has no ledger entry, the pipeline subtracts the prior documented backorder from shipments. A negative residual stays unknown. Each ledger-only row keeps unknown account and channel labels. The ledger is known to be incomplete. Inside the calendar's 2021-03 to 2022-09 semiconductor allocation for Electrical Assemblies, 1,626 positive shipments have no ledger entry yet run at the same fraction of normal volume as documented allocations. The pipeline scales each by the documented requested-to-shipped ratio for that family and month and flags it as a probable undocumented stockout. Unrecorded constraints outside calendar events can still depress the training target. Internal gaps between a series’ first and last observations stay missing. Genuine zero orders are included in training and scoring.

The macro cleaning rules consolidate the conflicting duplicate month by median, forward-fill missing readings, treat the 2019 auto growth segment as fractional percentages, and correct an apparent tenfold PMI scale error. The scale repairs are analyst assumptions. These indicators support exploratory driver analysis. Historical unrevised forecast vintages were unavailable.

## Forecast and validation design

The model search uses two earlier 19-month development windows. The fixed evaluation origin is March 2025. Only completed delivery months enter the history prefix. The comparison uses finalized ERP revisions and the supplied lifecycle and regional holiday schedules. The full search design and results are in TRAINING_RESULTS.md.

| Holdout method | WAPE | Signed bias |
|---|---:|---:|
| Recent mean | 51.00% | +4.43% |
| Seasonal naive | 37.33% | +4.52% |
| Cadence model | 34.26% | +1.86% |
| Pooled ridge | 31.06% | +4.58% |
| Direct ensemble | 29.03% | +3.35% |
| P50 | 29.03% | +3.35% |

The final method is **Direct ensemble**. The final forecast uses all available history through October 2026. The empirical P10–P90 range covered 82.49% of held-out observations. WAPE sums absolute row errors and divides by total observed demand. Signed bias sums forecast minus observed demand over the same denominator. Positive bias indicates overforecasting. Point plans sum across the hierarchy. Intervals describe individual SKU-region rows. These scores estimate historical performance. The organizer's hidden-period score is unknown.

## Planner findings

- **Review North American retooling with the account owner.** The P50 plan assigns 1,080 units to Orion Driveline in North America across July and August 2027. Event EV-062 identifies a planned shutdown but supplies no reduction percentage. The lifecycle view lets a planner enter one and see the units exposed.
- **Separate lost orders from deferred deliveries.** The historical ledger records 81,827 lost units. Semiconductor allocation accounts for 55,137 of them. A planner using shipments alone would miss that demand and could count subsequent backorder shipments as new orders.
- **Prioritize regional forecast review.** Middle East & Africa has the largest held-out regional WAPE at 35.60%, compared with 29.03% overall. The forecast view supports drilling into individual horizons, customers and SKUs before committing inventory.
- **Review capacity for Brake & Safety Systems.** Its 502,272 units make it the largest family in the plan. The exceptions view ranks individual SKU-region months by P90 minus P50 for capacity discussions. Order quantities would also require inventory position, lead time and service-level inputs.

## Dashboard and safeguards

The app has two parts that share five filters (family, SKU, region, channel and customer). Training-data views use the cleaned history and prediction views use the plan; each view is labelled with its part. The five required views cover the executive overview, data health, demand explorer with a family → SKU → region → customer drill-down, anomaly monitor, and forecast accuracy. Six optional views cover the macro lead/lag heatmap and EV mix, stockouts and lost sales, an indicator what-if (for example PMI −3), a procurement plan from P90 forecasts, lifecycle and event scenarios, and planner exceptions. Downloads are available for the anomaly register, forecasts, procurement plan and exceptions. Charts and tables read the published pipeline artifacts. Five shared filters connect history and forecast. File-level audits and macro correlations identify their aggregation level.

Run-time checks reject ambiguous tied ERP revisions, duplicate reference keys, unbalanced stockout accounting, malformed horizons, nonfinite predictions, invalid lifecycle outputs, inconsistent quantiles, and submission-key drift. Independent tests reread the original organizer files, verify ledger and carryover accounting, check a known price-unit regression, and recompute the reported validation metrics. Dashboard tests exercise each view, shared filters, a single-series forecast, and a planned launch with no history.

Forecast revenue assumes the last available SKU price plus the announced 2027 and 2028 increases. New items use predecessor or family prices when necessary. The calendar’s qualitative events and statistically unusual orders are review evidence. Coincidence alone does not establish a demand effect.
