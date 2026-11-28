"""Time-boxed model search using only two pre-April-2025 development windows."""
import sys as _sys
from pathlib import Path as _Path
_sys.path[:0]=[str(_Path(__file__).resolve().parents[1]/_d) for _d in ('src','training')]
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time
import zipfile

import numpy as np
import pandas as pd

from advanced_model import DemandPanel, fitted_predict, model_features

ROOT = Path(__file__).resolve().parents[1]
SESSION = ROOT/'runs'/'training-session'
DEV = [45, 56]


def load_test():
    with zipfile.ZipFile(next(ROOT.glob('data/student_data*.zip'))) as archive:
        return pd.read_csv(archive.open('student_data/test.csv'), keep_default_na=False)


def utc():
    return datetime.now(timezone.utc).isoformat()


def new_config(trial):
    rng = np.random.default_rng(4310 + trial)
    def choice(values):
        return rng.choice(values).item()
    cat = trial%4 == 2
    return dict(engine='catboost' if cat else 'lightgbm',
                loss=choice(['MAE','RMSE']) if cat else choice(['regression_l1','regression','huber']),
                iterations=choice([350,600,850,1100]), depth=choice([5,6,7]),
                leaves=choice([15,31,47,63]), min_leaf=choice([60,120,240,400]),
                rate=choice([.025,.045,.065]), reg=choice([2,8,20]),
                colsample=choice([.7,.85,1.0]), volume_weight=choice([.3,.55,.8,1.0]),
                half_life=choice([18,36,72,150]), rows_per_origin=choice([9000,15000,22000]),
                stride=choice([2,3]), seed=4310+trial)


def run(hours, structural=False):
    SESSION.mkdir(parents=True,exist_ok=True)
    pointer=SESSION/'original-build.txt'
    if not pointer.exists():
        pointer.write_text(str((ROOT/'outputs').resolve().relative_to(ROOT)),encoding='utf-8')
    summary_file=SESSION/'session.json'
    if summary_file.exists():
        session=json.loads(summary_file.read_text(encoding='utf-8'))
    else:
        session={'started_utc':utc(), 'end_epoch':time.time()+hours*3600, 'development_origins':DEV}
        summary_file.write_text(json.dumps(session, indent=2),encoding='utf-8')
    folder=SESSION/'structural' if structural else SESSION
    folder.mkdir(exist_ok=True)
    cache=folder/'features'
    cache.mkdir(exist_ok=True)
    history=pd.read_parquet(ROOT/'outputs/history.parquet')
    master=pd.read_csv(ROOT/'outputs/master.csv',keep_default_na=False).set_index('SKU_ID')
    panel=DemandPanel(history,load_test(),master,pd.read_csv(ROOT/'outputs/events_calendar.csv',keep_default_na=False))
    for origin in range(18,max(DEV)+1):
        path=cache/f'x-{origin}.npy'
        if not path.exists():
            x=model_features(panel,origin,{'structural':structural})
            tmp=cache/f'writing-{origin}.npy'
            np.save(tmp,x)
            tmp.replace(path)
    journal=folder/'trials.jsonl'
    records=[json.loads(s) for s in journal.read_text(encoding='utf-8').splitlines()] if journal.exists() else []
    trial=len(records)
    while time.time() < session['end_epoch'] or not records:
        start=time.monotonic()
        config=new_config(trial + (10000 if structural else 0))
        if structural:
            config.update(structural=True, anchor=(trial%3), threads=3)
        print(utc(), 'training trial', trial, config,flush=True)
        scores=[]; forecasts=[]
        for cutoff in DEV:
            pred=fitted_predict(panel,cutoff,config,cache)
            y=panel.y[cutoff:cutoff+19]; p=np.rint(pred)
            scores.append({'WAPE':float(np.nansum(abs(p-y))/np.nansum(y)),
                           'bias':float(np.nansum(p-y)/np.nansum(y))})
            forecasts.append(pred.astype('float32'))
        record={'trial':trial,'config':config,'scores':scores,
                'selection_wape':float(np.mean([s['WAPE'] for s in scores])),
                'seconds':round(time.monotonic()-start,2),'completed_utc':utc()}
        np.savez_compressed(folder/f'pred-{trial:04d}.npz',*forecasts)
        with journal.open('a',encoding='utf-8') as f:
            f.write(json.dumps(record,allow_nan=False)+'\n')
        records.append(record)
        best=min(records,key=lambda r:r['selection_wape'])
        tmp=folder/'best.tmp'
        tmp.write_text(json.dumps(best,indent=2),encoding='utf-8');tmp.replace(folder/'best.json')
        print(utc(), record['scores'], 'best', best['trial'],flush=True)
        trial+=1
    session['finished_utc']=utc(); session['completed_trials']=len(records)
    (folder/'completed.json').write_text(json.dumps(session, indent=2),encoding='utf-8')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--hours',type=float,default=3.)
    parser.add_argument('--structural', action='store_true')
    args=parser.parse_args()
    run(args.hours,args.structural)
