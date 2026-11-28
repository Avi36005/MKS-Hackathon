"""Write the HackerEarth form text and a size-checked source bundle for the current build."""
import json
import os
from pathlib import Path
import tempfile
import zipfile

import pandas as pd

from dashboard import SITE, export

ROOT=Path(__file__).resolve().parent
SOURCE=['README.md','requirements.txt','run.py','forecasting.py','cleaning.py','verify.py',
        'check_dashboard.py','check_dashboard_ui.js','verify_training.py','dashboard.py','figures.py','dashboard/index.html','dashboard/app.js',
        'dashboard/model.js','dashboard/style.css','advanced_model.py','structural_features.py',
        'finalize_training.py','training_report.py','ensemble_forecast.py','econometric_model.py','train_econometric.py','neural_model.py','train_neural.py','select_models.py','train_session.py','submission_packet.py','train_ridge_baseline.py','macro_adjustment.py','macro_features.py','train_macro.py','event_adjustment.py','order_filter.py','train_count.py','train_extra.py','guardrails.py','cadence_model.py','ev_adjustment.py','lifecycle_features.py']


def package():
    build=(ROOT/'outputs').resolve()
    result=json.loads((build/'manifest.json').read_text())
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
    run = ('Extract the submission ZIP, then open its project directory on macOS or Linux. Create a Python 3.12 '
           'virtual environment and activate it. Install dependencies and run the following commands.\n\n'
           '```sh\npython -m pip install -r requirements.txt\npython run.py\npython verify.py\npython check_dashboard.py\n```\n\n'
           'Then open project/dashboard/index.html in a web browser. It is a static page that works offline with no server; '
           'it already contains the data for the submitted build, and run.py or dashboard.py regenerates it. '
           'The original dataset archive is included in the project directory. '
           'The top-level submission.csv is the forecast file. The results directory contains the precomputed analysis.')
    form=(f'# HackerEarth submission\n\n## Title\n\n{title}\n\n## Description\n\n{description}'
          f'\n\n## Theme\n\n{theme}\n\n## Demo link\n\nhttps://avi36005.github.io/MKS-Hackathon/'
          f'\n\n## Repository URL\n\nhttps://github.com/Avi36005/MKS-Hackathon'
          f'\n\n## Source code\n\nCeleris_Planning_Submission.zip\n\n## Instructions to run\n\n{run}\n')
    files=SOURCE + [p for p in ['selected_model.json','docs/TRAINING_RESULTS.md','requirements-research.txt'] if (ROOT/p).exists()]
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
    (ROOT/'docs'/'HACKEREARTH_SUBMISSION.md').write_text(form)
    print(f'{rows:,} forecasts; source ZIP {size:,} bytes',flush=True)


if __name__=='__main__':
    package()
