"""Write the HackerEarth form text and a size-checked source bundle for the current build."""
import sys as _sys
from pathlib import Path as _Path
_sys.path[:0]=[str(_Path(__file__).resolve().parents[1]/_d) for _d in ('src','training')]
import json
import os
from pathlib import Path
import tempfile
import zipfile

import pandas as pd

from dashboard import SITE, export

ROOT=Path(__file__).resolve().parents[1]
SOURCE=['README.md','requirements.txt','run.py','src/forecasting.py','src/cleaning.py','tests/verify.py','tests/check_dashboard.py','tests/check_dashboard_ui.js','tests/verify_training.py','src/dashboard.py','src/figures.py','dashboard/index.html','dashboard/app.js','dashboard/model.js','dashboard/style.css','src/advanced_model.py','src/structural_features.py','training/finalize_training.py','training/training_report.py','src/ensemble_forecast.py','src/econometric_model.py','training/train_econometric.py','src/neural_model.py','training/train_neural.py','training/select_models.py','training/train_session.py','training/submission_packet.py','training/train_ridge_baseline.py','src/macro_adjustment.py','src/macro_features.py','training/train_macro.py','src/event_adjustment.py','src/order_filter.py','training/train_count.py','training/train_extra.py','src/guardrails.py','src/cadence_model.py','src/ev_adjustment.py','src/lifecycle_features.py']


def package():
    build=(ROOT/'outputs').resolve()
    result=json.loads((build/'manifest.json').read_text(encoding='utf-8'))
    # Ship the dashboard ready to open: its data file is regenerated from this exact build.
    export(build)
    title='Celeris Demand Forecasting & Planning Control Tower'
    theme='Demand Forecasting & Planning Control Tower'
    wape=result['holdout']['WAPE']
    bias=result['holdout']['Bias']
    coverage=result['coverage_80']
    rows=result['input_rows']['test']
    baseline=pd.read_csv(build/'scores.csv').query("Origin=='2025-03' and Model=='Seasonal naive'").iloc[0].WAPE
    description=(
        f'This planning control tower forecasts unconstrained monthly demand for {rows:,} SKU–region–month combinations '
        'from November 2026 through May 2028. It reconciles duplicate ERP loads and stockout records, restores demand hidden by undocumented semiconductor allocations, distinguishes missing '
        'observations from zero orders, and preserves a row-level anomaly register. Planners can move from the portfolio '
        'forecast to a single SKU, inspect backtest errors, test a known customer shutdown or a macro shock such as PMI −3, and size a P90 procurement plan.\n\n'
        f'On the April 2025–October 2026 historical holdout, the {result["selected_model"]} method achieved '
        f'{wape:.2%} weighted absolute percentage error against {baseline:.2%} for seasonal naive, with '
        f'{bias:+.2%} signed bias. The P10–P90 interval covered {coverage:.2%} of observed outcomes. '
        'The pipeline validates every forecast key, non-negative integer quantity, and launch or end-of-life boundary.')
    run = ('Extract the submission ZIP, then open its project directory (macOS, Linux or Windows). Create a Python 3.12 '
           'virtual environment and activate it (Windows: .venv\\Scripts\\activate); on minimal Linux images first install the OpenMP runtime with sudo apt-get install libgomp1). Install dependencies and run the following commands.\n\n'
           '```sh\npython -m pip install -r requirements.txt\npython run.py\npython tests/verify.py\npython tests/check_dashboard.py\n```\n\n'
           'Then open project/dashboard/index.html in a web browser. It is a static page that works offline with no server; '
           'it already contains the data for the submitted build, and run.py or src/dashboard.py regenerates it. '
           'The original dataset archive is included in the project directory. '
           'The top-level submission.csv is the forecast file. The results directory contains the precomputed analysis.')
    form=(f'# HackerEarth submission\n\n## Title\n\n{title}\n\n## Description\n\n{description}'
          f'\n\n## Theme\n\n{theme}\n\n## Demo link\n\nhttps://avi36005.github.io/MKS-Hackathon/'
          f'\n\n## Repository URL\n\nhttps://github.com/Avi36005/MKS-Hackathon'
          f'\n\n## Source code\n\nCeleris_Planning_Submission.zip\n\n## Instructions to run\n\n{run}\n')
    files=SOURCE + [p for p in ['selected_model.json','docs/TRAINING_RESULTS.md','training/requirements-research.txt'] if (ROOT/p).exists()]
    archive=next(ROOT.glob('data/student_data*.zip'))
    with tempfile.NamedTemporaryFile(dir=ROOT,suffix='.zip') as tmp:
        with zipfile.ZipFile(tmp.name,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as bundle:
            bundle.write(build/'submission.csv','submission.csv')
            bundle.write(ROOT/'README.md','README.md')
            for file in files:
                bundle.write(ROOT/file,'project/'+file)
            for generated in ['data.js','plotly.min.js']+sorted('figures/'+p.name for p in (SITE/'figures').glob('*.svg')):
                bundle.write(SITE/generated,'project/dashboard/'+generated)
            bundle.write(archive,'project/data/'+archive.name)
            for artifact in sorted(build.iterdir()):
                if artifact.is_file() and artifact.name!='submission.csv':
                    bundle.write(artifact,'results/'+artifact.name)
        with zipfile.ZipFile(tmp.name) as check:
            assert check.testzip() is None
            assert check.read('submission.csv')==(build/'submission.csv').read_bytes()
        size=os.path.getsize(tmp.name)
        if size>50_000_000:
            raise ValueError(f'Source bundle exceeds 50 MB: {size} bytes')
        target=ROOT/'Celeris_Planning_Submission.zip'
        # Hard-link the completed temporary file so its context can clean up safely.
        staging=Path(tmp.name+'.ready')
        os.link(tmp.name,staging)
        os.replace(staging,target)
    (ROOT/'docs'/'HACKEREARTH_SUBMISSION.md').write_text(form,encoding='utf-8')
    print(f'{rows:,} forecasts; source ZIP {size:,} bytes',flush=True)


if __name__=='__main__':
    package()
