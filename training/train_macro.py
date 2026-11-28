"""Overnight search: direct tree models that also see the supplied macro path for each forecast month.

Trials reuse the development windows, the original build's history and the journal format of
train_session.py, so select_models.py ranks them with every other candidate.
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path[:0]=[str(_Path(__file__).resolve().parents[1]/_d) for _d in ('src','training')]
import argparse
from datetime import datetime, timezone
import json
import os
import time

import numpy as np
import pandas as pd

from advanced_model import DemandPanel, fitted_predict
from macro_features import future_macro_features
from train_session import load_test, new_config, ROOT, SESSION, DEV, utc

BASE_WIDTH = 58
SOURCES = {'plain':SESSION/'features','structural':SESSION/'structural'/'features',
           'peers':SESSION/'econometric'/'peer_features'}


def variant(config):
    return 'peers' if config.get('peers') else 'structural' if config.get('structural') else 'plain'


def build_cache(panel, name):
    """Insert the macro block after the base columns of an existing feature cache."""
    target=SESSION/f'macro-cache-{name}'
    target.mkdir(exist_ok=True)
    for origin in range(18,max(DEV)+1):
        path=target/f'x-{origin}.npy'
        if path.exists():
            continue
        x=np.load(SOURCES[name]/f'x-{origin}.npy')
        assert x.shape[-1]>=BASE_WIDTH
        merged=np.concatenate([x[:,:,:BASE_WIDTH],future_macro_features(panel,origin),x[:,:,BASE_WIDTH:]],axis=-1)
        tmp=target/f'writing-{os.getpid()}-{origin}.npy'
        np.save(tmp,merged)
        tmp.replace(path)
    return target


def main(worker, hours, threads):
    data=(ROOT/(SESSION/'original-build.txt').read_text(encoding='utf-8').strip()).resolve()
    panel=DemandPanel(pd.read_parquet(data/'history.parquet'),load_test(),
                      pd.read_csv(data/'master.csv',keep_default_na=False).set_index('SKU_ID'),
                      pd.read_csv(data/'events_calendar.csv',keep_default_na=False),
                      pd.read_csv(data/'macro.csv').set_index('Date'))
    deadline_file=SESSION/'macro_session.json'
    if not deadline_file.exists():
        deadline_file.write_text(json.dumps({'started_utc':utc(),'end_epoch':time.time()+hours*3600},indent=2),encoding='utf-8')
    deadline=json.loads(deadline_file.read_text(encoding='utf-8'))['end_epoch']
    caches={name:build_cache(panel,name) for name in SOURCES}
    folder=SESSION/f'macro{worker}'
    folder.mkdir(exist_ok=True)
    journal=folder/'trials.jsonl'
    history=[json.loads(l) for l in journal.read_text(encoding='utf-8').splitlines()] if journal.exists() else []
    while time.time()<deadline:
        trial=len(history)
        rng=np.random.default_rng(90000+1000*worker+trial)
        candidates=[]
        logs=[SESSION/'trials.jsonl',SESSION/'structural'/'trials.jsonl',SESSION/'econometric'/'trials.jsonl']
        logs+=sorted(SESSION.glob('macro*/trials.jsonl'))
        for log in logs:
            for line in log.read_text(encoding='utf-8').splitlines():
                r=json.loads(line)
                if r['config']['engine'] in ['catboost','lightgbm']:
                    candidates.append(r)
        candidates.sort(key=lambda r:r['selection_wape']+.08*np.mean([abs(s['bias']) for s in r['scores']]))
        fresh=new_config(trial+30000+1000*worker)
        if trial%4==3:
            c=fresh.copy()
            kind=['plain','structural','peers'][int(rng.integers(3))]
            c.update(structural=kind=='structural',peers=kind=='peers',anchor=int(rng.integers(3)) if kind=='structural' else 0)
        else:
            c=dict(candidates[int(rng.integers(min(12,len(candidates))))]['config'])
            for key in ['leaves','depth','min_leaf','rate','reg','volume_weight','half_life','colsample','iterations']:
                if rng.random()<.25:
                    c[key]=fresh[key]
        c.update(future_macro=True,threads=threads,seed=int(90000+1000*worker+trial))
        c.pop('macro',None)
        started=time.monotonic()
        print(utc(),'worker',worker,'macro trial',trial,c,flush=True)
        predictions=[]; scores=[]
        for origin in DEV:
            pred=fitted_predict(panel,origin,c,caches[variant(c)])
            y=panel.y[origin:origin+19]; e=np.rint(pred)-y
            predictions.append(pred.astype('float32'))
            scores.append({'WAPE':float(np.nansum(abs(e))/np.nansum(y)),'bias':float(np.nansum(e)/np.nansum(y))})
        r=dict(trial=trial,config=c,scores=scores,selection_wape=float(np.mean([s['WAPE'] for s in scores])),
               seconds=round(time.monotonic()-started,2),completed_utc=utc())
        np.savez_compressed(folder/f'pred-{trial:04d}.npz',*predictions)
        with journal.open('a',encoding='utf-8') as f:
            f.write(json.dumps(r,allow_nan=False)+'\n')
        history.append(r)
        (folder/'best.json').write_text(json.dumps(min(history,key=lambda r:r['selection_wape']),indent=2),encoding='utf-8')
        print(utc(),'worker',worker,trial,scores,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--worker',type=int,default=0)
    parser.add_argument('--hours',type=float,default=6.)
    parser.add_argument('--threads',type=int,default=3)
    args=parser.parse_args()
    main(args.worker,args.hours,args.threads)
