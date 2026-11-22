"""Freeze a completed local search and validate the prospective build before switching outputs."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile

import pandas as pd

from select_models import select
from submission_packet import SOURCE, package
from train_session import ROOT, SESSION
from training_report import fixed_origin_12m, summarize


def run_script(directory, name, interpreter=sys.executable):
    subprocess.run([interpreter,name],cwd=directory,check=True)


def main(wait=False):
    elapsed=json.loads((SESSION/'session.json').read_text())
    while time.time()<elapsed['end_epoch']:
        if not wait:
            raise RuntimeError('The requested three-hour training window is still active.')
        time.sleep(min(30.,elapsed['end_epoch']-time.time()))
    if wait:
        # Let the fits already in progress finish. Re-enter a fresh interpreter
        # so that the evaluation uses the same source as the packaged rebuild.
        folders=[SESSION,SESSION/'structural',SESSION/'econometric',SESSION/'neural']
        while time.time()<elapsed['end_epoch']+900:
            done=[]
            for folder in folders:
                path=folder/'trials.jsonl'
                if path.exists():
                    last=json.loads(path.read_text().splitlines()[-1])
                    stamp=pd.Timestamp(last['completed_utc']).timestamp()
                    done.append(stamp>=elapsed['end_epoch']-2)
            if len(done)==len(folders) and all(done):
                break
            time.sleep(10)
        os.execv(sys.executable,[sys.executable,str(Path(__file__).resolve())])
    # Each journal contains fully committed trials only.
    settings_path=SESSION/'frozen_selection.json'
    if settings_path.exists():
        settings=json.loads(settings_path.read_text())
    else:
        settings=select()
        settings_path.write_text(json.dumps(settings,indent=2))
    print('Frozen model selection',settings,flush=True)
    staging=SESSION/'candidate-project'
    staging.mkdir(exist_ok=True)
    for name in set(SOURCE+['verify_training.py','training_report.py']):
        shutil.copy2(ROOT/name,staging/name)
    (staging/'selected_model.json').write_text(json.dumps(settings,indent=2))
    archive=next(ROOT.glob('student_data*.zip'))
    if not (staging/archive.name).exists():
        os.link(archive,staging/archive.name)
    # No public network action is performed anywhere in this workflow.
    run_script(staging,'run.py')
    for script in ['verify.py','verify_training.py']:
        run_script(staging,script)
    ui_python=shutil.which('python3')
    try:
        import streamlit
        ui_python=sys.executable
    except ImportError:
        pass
    run_script(staging,'check_dashboard.py',ui_python)
    newbuild=(staging/'outputs').resolve()
    original=(ROOT/(SESSION/'original-build.txt').read_text().strip()).resolve()
    before=pd.read_parquet(original/'holdout.parquet')
    after=pd.read_parquet(newbuild/'holdout.parquet')
    keys=['Date','SKU_ID','Region','Demand']
    pd.testing.assert_frame_equal(before[keys].reset_index(drop=True),after[keys].reset_index(drop=True),check_dtype=False)
    audit=fixed_origin_12m(newbuild,settings)
    (newbuild/'additional_12m_audit.json').write_text(json.dumps(audit,indent=2))
    readme,report=summarize(newbuild,settings,audit)
    (staging/'README.md').write_text(readme)
    (staging/'TRAINING_RESULTS.md').write_text(report)
    required=['numpy==2.3.3','pandas==2.3.3','pyarrow==19.0.1','scipy==1.16.2',
              'plotly==6.7.0','streamlit==1.50.0']
    engines={m['config']['engine'] for m in settings['members']}
    deps={'catboost':'catboost==1.2.10','lightgbm':'lightgbm==4.5.0','neural':'torch==2.15.0'}
    required.extend(deps[e] for e in sorted(engines) if e in deps)
    (staging/'requirements.txt').write_text('\n'.join(required)+'\n')
    # Keep a separate evaluation record if a challenger fails the promotion gate.
    outcome=json.loads((newbuild/'manifest.json').read_text())
    # A challenger must also beat the build that is currently published, not only the
    # benchmark method inside its own build.
    published=json.loads(((ROOT/'outputs').resolve()/'manifest.json').read_text())
    if outcome['holdout']['WAPE']>=published['holdout']['WAPE']:
        outcome['promoted']=False
        outcome['published_holdout']=published['holdout']
    if not outcome.get('promoted'):
        (SESSION/'TRAINING_RESULTS.rejected.md').write_text(report)
        print('Original submission retained',outcome,flush=True)
        return
    # Package and verify inside staging first. Run dashboard tests against this same build.
    run_script(staging,'submission_packet.py')
    for name in ['selected_model.json','requirements.txt','README.md','TRAINING_RESULTS.md',
                 'HACKEREARTH_SUBMISSION.md','Celeris_Planning_Submission.zip']:
        temp=ROOT/('.training-ready-'+name)
        shutil.copy2(staging/name,temp)
        os.replace(temp,ROOT/name)
    dest=ROOT/'runs'/('trained-'+newbuild.name)
    # Copy rather than move so the verified staging snapshot remains runnable.
    if not dest.exists():
        shutil.copytree(newbuild,dest,copy_function=os.link)
    with tempfile.TemporaryDirectory(dir=ROOT/'runs') as folder:
        link=Path(folder)/'next'
        link.symlink_to(dest.relative_to(ROOT))
        os.replace(link,ROOT/'outputs')
    with zipfile.ZipFile(ROOT/'Celeris_Planning_Submission.zip') as bundle:
        assert bundle.read('submission.csv')==(ROOT/'outputs/submission.csv').read_bytes()
    print('Verified local build',json.dumps(outcome,indent=2),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--wait',action='store_true')
    main(parser.parse_args().wait)
