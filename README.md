# Celeris demand planning control tower

19-month demand forecast for 58,219 SKU × region × month rows (November 2026 – May 2028). The submitted point plan totals **2,629,072 units** of unconstrained customer demand.

- **Live dashboard:** https://avi36005.github.io/MKS-Hackathon/ (static page, no server needed)
- **Forecast file:** `outputs/submission.csv` (also at the top level of the submission ZIP)
- **Setup and run:** [Run locally](#run-locally)

## Results

| Metric (held-out backtest) | Value |
|---|---:|
| WAPE | **26.64%** |
| Signed bias | +2.05% |
| P10–P90 interval coverage | 85.34% |
| Seasonal naive baseline | 37.33% WAPE |

- Every modelling choice was made on earlier development windows. The holdout is used only by the promotion gate (`training/finalize_training.py`). Holdout-informed steps are disclosed below.
- Submission checks: original test order, non-negative integers, no blanks or duplicate keys, no forecasts before launch or after end-of-life.

## Architecture

```mermaid
flowchart LR
    A[("data/<br>organizer ZIP<br>7 CSVs")] --> B["Clean<br>src/cleaning.py"]
    B --> C["Features<br>lags · macro · EV path<br>lifecycle · calendar"]
    C --> D["5 LightGBM members<br>direct 19-month<br>recency weighted"]
    D --> E["Adjust<br>macro → cadence →<br>order filter → EV →<br>shape → events"]
    E --> F{"Guardrails<br>src/guardrails.py"}
    F -- pass --> G[("outputs/<br>submission.csv<br>scores · manifest")]
    F -- fail --> X["build stopped"]
    G --> H["Dashboard<br>src/dashboard.py<br>dashboard/index.html"]
    T["training/<br>dev-window search<br>promotion gate"] -. "selected_model.json" .-> D
```

- **Clean:** de-duplicates ERP revisions, repairs prices and units, restores demand lost to stockouts, keeps missing months separate from true zeros.
- **Forecast:** a direct 19-month ensemble of 5 LightGBM models with organizer macro and EV-adoption paths and lifecycle features.
- **Adjust:** macro adjustment, order cadence, order-probability filter, EV adjustment, level-neutral shape members, calendar events.
- **Guard:** hard limits stop a bad build before it is published. Review flags mark unusual rows.
- **Explain:** the static dashboard reads only the published outputs.

## Project layout

```
run.py                one command: clean → train → forecast → guardrails → publish → dashboard
requirements.txt      pinned dependencies
selected_model.json   exact settings of the selected model
src/                  pipeline: cleaning, features, models, adjustments, guardrails, dashboard export
training/             model search on development windows, promotion gate, ZIP packaging
tests/                verify.py, verify_training.py, check_dashboard.py
dashboard/            static planner dashboard (index.html, app.js, model.js, style.css)
data/                 original organizer dataset archive
docs/                 training results, problem statement, submission form text
outputs/              published build (created by run.py)
```

## Run locally

Requires Python 3.12. Tested on macOS, Linux and Windows. On Windows, `run.py` copies the build into `outputs/` where symbolic links are not allowed. A full run takes about 45–50 minutes on a laptop CPU.

```sh
python3 -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
python run.py                        # rebuilds everything from data/
```

- **Minimal Linux images:** LightGBM needs the OpenMP runtime: `sudo apt-get install libgomp1` (Fedora: `sudo dnf install libgomp`).
- **Windows:** create the environment with `py -3.12 -m venv .venv`. Clone or unzip into a short path such as `C:\celeris` (or run `git config --global core.longpaths true`), because Windows limits path length. Tested on Windows 11 (Intel x64, Python 3.12.1).

Checks and dashboard:

```sh
python tests/verify.py               # data, submission and metric checks
python tests/verify_training.py      # no-leakage checks after the forecast origin
python tests/check_dashboard.py      # dashboard export and browser checks
open dashboard/index.html            # Linux: xdg-open · Windows: start
```

- Each build gets its own folder under `runs/`. `outputs/` switches to it only after validation passes.
- To refresh only the dashboard: `python src/dashboard.py`.
- A clean rebuild from the submission ZIP in a fresh environment reproduced `submission.csv` byte for byte.

## Output files

| File in `outputs/` | Contents |
|---|---|
| `submission.csv` | Official forecast in original test order |
| `forecast.parquet` | Point forecast, P10/P50/P90, candidate models, revenue |
| `history.parquet` | Cleaned history: requested and shipped units, revenue |
| `anomalies.parquet` | Row-level issue, reason, action, linked calendar events |
| `quality.csv`, `profile.csv`, `quarantine_keys.csv` | Issue counts, column profiles, unresolvable records |
| `scores.csv`, `holdout.parquet` | Method comparison and row-level holdout predictions |
| `drivers.csv`, `series.csv` | Macro correlations and ordering-pattern classes |
| `master.csv`, `macro.csv` | Cleaned product and indicator references |
| `manifest.json` | Input checksum, row counts, selected model, accuracy |
| `guardrails.csv`, `guardrails.json` | Hard-limit results and review flags |

## Data cleaning

- **ERP lines:** 248,248 lines. Keeping the latest load per Record_ID removes 3,682 repeats. 767 lines with unresolvable keys are quarantined.
- **Result:** 243,840 monthly keys, of which 242,968 have a usable target.
- **Prices and units:** list prices come from votes across regional quotes and invoices. The 2022 surcharge is its own price regime. A quantity is repaired only when an invoice supports an integer. Negative or ambiguous quantities stay unknown.
- **Stockouts:** the ledger supplies requested demand for all 5,830 documented cases. 1,626 undocumented shipments during the 2021–22 semiconductor allocation are scaled up and flagged.
- **Zeros vs missing:** internal gaps stay missing. Genuine zero orders are kept for training and scoring.
- **Macro:** the duplicate month is merged by median, gaps are forward-filled, and a tenfold PMI scale error is corrected (an analyst assumption).

## Forecast and validation design

**Holdout:** forecast from March 2025, scored April 2025 – October 2026. Choices were made on earlier development windows (origins Sep 2022, Aug 2023, Feb 2024, Aug 2024); full results in docs/TRAINING_RESULTS.md.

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

Each step and its effect on mean development-window WAPE:

- **Order-probability filter:** a LightGBM classifier zeroes months with under 50% chance of an order (WAPE rewards the median month). 29.91% → 29.63%.
- **Cadence member (50%):** order rate × months each order covers, rescaled to the ensemble's series totals. 29.63% → 29.42%.
- **Recency weighting:** 8-month half-life, adapts after breaks such as the 2025 EV plateau. 27.78% → 27.72%.
- **EV-adoption path:** organizer EV index over the forecast window, for EV and ICE parts only. 27.72% → 27.70%. Scope chosen after holdout diagnostics showed Universal parts reading it as a trend (disclosed).
- **Shape members:** SKU momentum, lifecycle age and order-calendar template set each series' monthly profile; the 19-month total is kept. 29.15% → 29.06%.
- **EV adjustment (50%):** moves EV parts toward a level that follows the EV index. 29.43% → 29.15%. Found by reviewing holdout errors, so the holdout is not fully blind for this step (disclosed).

**Metrics:** WAPE = sum of absolute row errors ÷ total demand. Bias = (forecast − actual) ÷ total demand; positive means over-forecast. P10–P90 covered 85.34% of held-out rows. The organizer's hidden-period score is unknown.

## Planner findings

- **Review North American retooling with the account owner.** The P50 plan assigns 1,059 units to Orion Driveline in North America across July and August 2027. Event EV-062 has no reduction percentage, so the drop from a completed analog disruption is applied.
- **Separate lost orders from deferred deliveries.** The ledger records 81,827 lost units. Semiconductor allocation accounts for 55,137 of them.
- **Prioritize regional forecast review.** Middle East & Africa has the largest held-out regional WAPE at 32.78%, compared with 26.64% overall.
- **Review capacity for Brake & Safety Systems.** Its 499,344 units make it the largest family in the plan. The exceptions view ranks rows by P90 − P50.

## Dashboard

- **Format:** one static HTML page (`dashboard/index.html`), black and white, works offline. Every number comes from the pipeline outputs; none is typed in by hand.
- **Shared filters:** family, SKU, region, channel and customer, kept in the page address so views can be bookmarked.
- **Timeline:** history (2019-01 → 2026-10, stockouts restored) and forecast (2026-11 → 2028-05, P10/P50/P90) share one timeline. The forecast window is shaded and the forecast line is dashed.
- **Required views:** executive overview · data health · demand explorer (family → SKU → region → customer) · anomaly monitor · forecast & accuracy (WAPE and bias by family, region, channel and horizon).
- **Optional views:** macro drivers · stockouts and lost sales · macro what-if (e.g. PMI −3) · P90 procurement plan · lifecycle and events · exceptions · CSV downloads.
- **Analysis page:** 11 matplotlib/seaborn charts (`src/figures.py`), each with a computed takeaway.
- **Bands:** a single series uses the model's own P10–P90. Aggregates scale the P50 by the backtest spread of actual ÷ forecast.

## Guardrails and tests

- **Hard limits** (stop the build): no row above 5× its series' highest month. The 19-month total must be within 70–130% of the previous 19 months, and each family within 50–150%. Macro inputs may go at most half their historical range outside it.
- **Review flags** (never change the forecast): out-of-range model inputs, short history, large jumps or drops versus the last 12 months, all-zero forecasts for active series. They are listed in `guardrails.csv` and the exceptions view, and validated at the 2025 holdout origin.
- **`tests/verify.py`:** rereads the organizer files, checks ledger accounting and submission format, recomputes metrics, and proves each hard limit rejects a broken forecast.
- **`tests/verify_training.py`:** changes demand after a forecast origin and confirms the features, labels and adjustments do not change (no leakage).
- **`tests/check_dashboard.py`:** compares the page's calculations with pandas, opens every view in headless Chrome and clicks through filters, drill-downs and downloads. Browser checks are skipped when Node.js or Chrome is missing.
