"""Freeze a completed local search and validate the prospective build before switching outputs."""
import sys as _sys
from pathlib import Path as _Path
_sys.path[:0]=[str(_Path(__file__).resolve().parents[1]/_d) for _d in ('src','training')]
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


def event_only_change(newbuild):
    """True when a challenger reproduces the published holdout exactly and differs from the
    published test forecast only on rows covered by a calendar disruption event.

    Such a change cannot be scored on the holdout (no disruption falls inside it), so an
    exact holdout tie is the strongest evidence available that nothing else moved.
    """
    from event_adjustment import disruptions, steps
    current=(ROOT/'outputs').resolve()
    keys=['Date','SKU_ID','Region']
    old_hold=pd.read_parquet(current/'holdout.parquet')[keys+['Forecast']]
    new_hold=pd.read_parquet(newbuild/'holdout.parquet')[keys+['Forecast']]
    if not old_hold.reset_index(drop=True).equals(new_hold.reset_index(drop=True)):
        return False
    old=pd.read_csv(current/'submission.csv')
    new=pd.read_csv(newbuild/'submission.csv')
    if not old[keys].equals(new[keys]):
        return False
    changed=old.Units_Sold_Forecast.ne(new.Units_Sold_Forecast)
    if not changed.any():
        return False
    final=pd.read_parquet(newbuild/'forecast.parquet')
    covered=pd.Series(False,index=final.index)
    events=pd.read_csv(newbuild/'events_calendar.csv',keep_default_na=False)
    for customer,region,months,_ in disruptions(events):
        covered|=final.Customer_Name.eq(customer)&final.Region.eq(region)&final.Date.isin(months)
    # A permanent capacity step that began before the final origin covers every row of its customer-region.
    for customer,region,start,_ in steps(events):
        covered|=final.Customer_Name.eq(customer)&final.Region.eq(region)
    return bool(covered[changed.to_numpy()].all())


def reporting_only_change(newbuild):
    """True when a rebuild reproduces the published holdout predictions and the submission exactly.
    Only reported material (for example extra benchmark methods in scores.csv) can then differ,
    so the published forecast is unchanged and the rebuild may replace it."""
    current=(ROOT/'outputs').resolve()
    keys=['Date','SKU_ID','Region']
    old_hold=pd.read_parquet(current/'holdout.parquet')[keys+['Forecast','P10','P90']].reset_index(drop=True)
    new_hold=pd.read_parquet(newbuild/'holdout.parquet')[keys+['Forecast','P10','P90']].reset_index(drop=True)
    old=pd.read_parquet(current/'forecast.parquet')[keys+['P10','P50','P90']].reset_index(drop=True)
    new=pd.read_parquet(newbuild/'forecast.parquet')[keys+['P10','P50','P90']].reset_index(drop=True)
    return bool(old_hold.equals(new_hold) and old.equals(new) and
                (current/'submission.csv').read_bytes()==(newbuild/'submission.csv').read_bytes())


def main(wait=False, resume=False):
    elapsed=json.loads((SESSION/'session.json').read_text(encoding='utf-8'))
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
                    last=json.loads(path.read_text(encoding='utf-8').splitlines()[-1])
                    stamp=pd.Timestamp(last['completed_utc']).timestamp()
                    done.append(stamp>=elapsed['end_epoch']-2)
            if len(done)==len(folders) and all(done):
                break
            time.sleep(10)
        os.execv(sys.executable,[sys.executable,str(Path(__file__).resolve())])
    # Each journal contains fully committed trials only.
    settings_path=SESSION/'frozen_selection.json'
    if settings_path.exists():
        settings=json.loads(settings_path.read_text(encoding='utf-8'))
    else:
        settings=select()
        settings_path.write_text(json.dumps(settings,indent=2),encoding='utf-8')
    print('Frozen model selection',settings,flush=True)
    staging=SESSION/'candidate-project'
    staging.mkdir(exist_ok=True)
    if resume:
        # Reuse a staged build whose run and tests already passed; only the remaining checks repeat.
        same=json.loads((staging/'selected_model.json').read_text(encoding='utf-8'))==settings
        same&=all((staging/n).read_bytes()==(ROOT/n).read_bytes() for n in set(SOURCE)
                  if n not in ('tests/check_dashboard.py','training/finalize_training.py'))
        if not same or not (staging/'outputs'/'manifest.json').exists():
            raise RuntimeError('Staged build does not match the frozen selection and sources; run without --resume.')
        for n in ('tests/check_dashboard.py','training/finalize_training.py'):
            shutil.copy2(ROOT/n,staging/n)
    else:
        for name in set(SOURCE):
            (staging/name).parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(ROOT/name,staging/name)
        (staging/'selected_model.json').write_text(json.dumps(settings,indent=2),encoding='utf-8')
        archive=next(ROOT.glob('data/student_data*.zip'))
        (staging/'data').mkdir(exist_ok=True)
        if not (staging/'data'/archive.name).exists():
            os.link(archive,staging/'data'/archive.name)
        # No public network action is performed anywhere in this workflow.
        run_script(staging,'run.py')
        for script in ['tests/verify.py','tests/verify_training.py']:
            run_script(staging,script)
    run_script(staging,'tests/check_dashboard.py')
    newbuild=(staging/'outputs').resolve()
    original=(ROOT/(SESSION/'original-build.txt').read_text(encoding='utf-8').strip()).resolve()
    before=pd.read_parquet(original/'holdout.parquet')
    after=pd.read_parquet(newbuild/'holdout.parquet')
    keys=['Date','SKU_ID','Region','Demand']
    pd.testing.assert_frame_equal(before[keys].reset_index(drop=True),after[keys].reset_index(drop=True),check_dtype=False)
    audit=fixed_origin_12m(newbuild,settings)
    (newbuild/'additional_12m_audit.json').write_text(json.dumps(audit,indent=2),encoding='utf-8')
    readme,report=summarize(newbuild,settings,audit)
    (staging/'README.md').write_text(readme,encoding='utf-8')
    (staging/'docs').mkdir(exist_ok=True)
    (staging/'docs'/'TRAINING_RESULTS.md').write_text(report,encoding='utf-8')
    required=['numpy==2.3.3','pandas==2.3.3','pyarrow==19.0.1','scipy==1.16.2','plotly==6.7.0',
              'matplotlib==3.11.2','seaborn==0.13.2']
    engines={m['config']['engine'] for m in settings['members']}
    deps={'catboost':'catboost==1.2.10','lightgbm':'lightgbm==4.5.0','neural':'torch==2.15.0'}
    required.extend(deps[e] for e in sorted(engines) if e in deps)
    (staging/'requirements.txt').write_text('\n'.join(required)+'\n',encoding='utf-8')
    # Keep a separate evaluation record if a challenger fails the promotion gate.
    outcome=json.loads((newbuild/'manifest.json').read_text(encoding='utf-8'))
    # A challenger must also beat the build that is currently published, not only the
    # benchmark method inside its own build.
    published=json.loads(((ROOT/'outputs').resolve()/'manifest.json').read_text(encoding='utf-8'))
    if outcome['holdout']['WAPE']>=published['holdout']['WAPE'] and not event_only_change(newbuild) and not reporting_only_change(newbuild):
        outcome['promoted']=False
        outcome['published_holdout']=published['holdout']
    if not outcome.get('promoted'):
        (SESSION/'TRAINING_RESULTS.rejected.md').write_text(report,encoding='utf-8')
        print('Original submission retained',outcome,flush=True)
        return
    # Package and verify inside staging first. Run dashboard tests against this same build.
    run_script(staging,'training/submission_packet.py')
    for name in ['selected_model.json','requirements.txt','README.md','docs/TRAINING_RESULTS.md',
                 'docs/HACKEREARTH_SUBMISSION.md','Celeris_Planning_Submission.zip']:
        temp=ROOT/('.training-ready-'+Path(name).name)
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
    parser.add_argument('--resume',action='store_true',help='reuse the verified staged build after a failed late check')
    args=parser.parse_args()
    main(args.wait,args.resume)
