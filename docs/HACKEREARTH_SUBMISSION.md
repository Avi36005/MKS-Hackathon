# HackerEarth submission

## Title

Celeris Demand Forecasting & Planning Control Tower

## Description

This planning control tower forecasts unconstrained monthly demand for 58,219 SKU–region–month combinations from November 2026 through May 2028. It reconciles duplicate ERP loads and stockout records, restores demand hidden by undocumented semiconductor allocations, distinguishes missing observations from zero orders, and preserves a row-level anomaly register. Planners can move from the portfolio forecast to a single SKU, inspect backtest errors, test a known customer shutdown or a macro shock such as PMI −3, and size a P90 procurement plan.

On the April 2025–October 2026 historical holdout, the Direct ensemble method achieved 26.64% weighted absolute percentage error against 37.33% for seasonal naive, with +2.05% signed bias. The P10–P90 interval covered 85.34% of observed outcomes. The pipeline validates every forecast key, non-negative integer quantity, and launch or end-of-life boundary.

## Theme

Demand Forecasting & Planning Control Tower

## Demo link

https://avi36005.github.io/MKS-Hackathon/

## Repository URL

https://github.com/Avi36005/MKS-Hackathon

## Source code

Celeris_Planning_Submission.zip

## Instructions to run

Extract the submission ZIP, then open its project directory (macOS, Linux or Windows). Create a Python 3.12 virtual environment and activate it (Windows: .venv\Scripts\activate); on minimal Linux images first install the OpenMP runtime with sudo apt-get install libgomp1). Install dependencies and run the following commands.

```sh
python -m pip install -r requirements.txt
python run.py
python tests/verify.py
python tests/check_dashboard.py
```

Then open project/dashboard/index.html in a web browser. It is a static page that works offline with no server; it already contains the data for the submitted build, and run.py or src/dashboard.py regenerates it. The original dataset archive is included in the project directory. The top-level submission.csv is the forecast file. The results directory contains the precomputed analysis.
