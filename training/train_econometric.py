"""Run the independent partially pooled order-size and occurrence challenger."""
import sys as _sys
from pathlib import Path as _Path
_sys.path[:0]=[str(_Path(__file__).resolve().parents[1]/_d) for _d in ('src','training')]
import json
import time
import numpy as np
import pandas as pd
from advanced_model import DemandPanel, fitted_predict
from train_session import load_test, ROOT, SESSION, DEV, utc


def main():
    folder=SESSION/'econometric'
    folder.mkdir(exist_ok=True)
    data=(ROOT/(SESSION/'original-build.txt').read_text(encoding='utf-8').strip()).resolve()
    deadline=json.loads((SESSION/'session.json').read_text(encoding='utf-8'))['end_epoch']
    panel=DemandPanel(pd.read_parquet(data/'history.parquet'),load_test(),
                      pd.read_csv(data/'master.csv',keep_default_na=False).set_index('SKU_ID'),
                      pd.read_csv(data/'events_calendar.csv',keep_default_na=False),
                      pd.read_csv(data/'macro.csv').set_index('Date'))
    journal=folder/'trials.jsonl'
    records=[json.loads(l) for l in journal.read_text(encoding='utf-8').splitlines()] if journal.exists() else []
    # A finite, repeatable set of structural candidates supplements the timed boosting search.
    for trial in range(len(records),160):
        if time.time()>=deadline:
            break
        start=time.monotonic()
        rng=np.random.default_rng(8941+trial)
        choose=lambda values:rng.choice(values).item()
        config=dict(engine='panel_ridge',macro=trial%3!=0,lag=choose([1,2,3,4]),
                    half_life=choose([10,16,24,36,54]),penalty=choose([.3,.7,1.4,3]),
                    momentum=choose([0,.5,1.]),macro_ridge=choose([3,8,16,36]),
                    damping=choose([10,20,40]),cycle_half_life=choose([6,10,16,24]),
                    quantile=choose([.49,.51,.53,.55]),mean_mix=choose([0,.1,.25]))
        forecasts=[]; scores=[]
        for origin in DEV:
            p=fitted_predict(panel,origin,config)
            y=panel.y[origin:origin+19]
            e=np.rint(p)-y
            scores.append({'WAPE':float(np.nansum(abs(e))/np.nansum(y)),
                           'bias':float(np.nansum(e)/np.nansum(y))})
            forecasts.append(p.astype('float32'))
        rec=dict(trial=trial,config=config,scores=scores,selection_wape=float(np.mean([s['WAPE'] for s in scores])),
                 seconds=round(time.monotonic()-start,2),completed_utc=utc())
        np.savez_compressed(folder/f'pred-{trial:04d}.npz',*forecasts)
        with journal.open('a',encoding='utf-8') as f:
            f.write(json.dumps(rec,allow_nan=False)+'\n')
        records.append(rec)
        (folder/'best.json').write_text(json.dumps(min(records,key=lambda r:r['selection_wape']),indent=2),encoding='utf-8')
        print(utc(),trial,scores,flush=True)


def train_peer_challengers():
    from advanced_model import model_features
    from train_session import new_config
    # This second phase continues the same journal after the 160 pooled-regression fits.
    folder=SESSION/'econometric'
    cache=folder/'peer_features'
    cache.mkdir(exist_ok=True)
    data=(ROOT/(SESSION/'original-build.txt').read_text(encoding='utf-8').strip()).resolve()
    panel=DemandPanel(pd.read_parquet(data/'history.parquet'),load_test(),
                      pd.read_csv(data/'master.csv',keep_default_na=False).set_index('SKU_ID'),
                      pd.read_csv(data/'events_calendar.csv',keep_default_na=False),
                      pd.read_csv(data/'macro.csv').set_index('Date'))
    deadline=json.loads((SESSION/'session.json').read_text(encoding='utf-8'))['end_epoch']
    for origin in range(18,max(DEV)+1):
        path=cache/f'x-{origin}.npy'
        if not path.exists():
            np.save(path,model_features(panel,origin,{'peers':True}))
    journal=folder/'trials.jsonl'
    history=[json.loads(l) for l in journal.read_text(encoding='utf-8').splitlines()]
    if len(history)<160:
        raise RuntimeError('Finish the pooled-regression search before the peer-model phase')
    while time.time()<deadline:
        trial=len(history)
        rng=np.random.default_rng(6111+trial)
        candidates=[]
        for log in [SESSION/'trials.jsonl', SESSION/'structural'/'trials.jsonl',journal]:
            for line in log.read_text(encoding='utf-8').splitlines():
                r=json.loads(line)
                if r['config']['engine'] in ['catboost','lightgbm']:
                    candidates.append(r)
        candidates.sort(key=lambda r:r['selection_wape']+.08*np.mean([abs(s['bias']) for s in r['scores']]))
        parent=candidates[int(rng.integers(min(8,len(candidates))))]['config']
        fresh=new_config(trial+20000)
        if trial%4:
            c=parent.copy()
            for key in ['leaves','depth','min_leaf','rate','reg','volume_weight','half_life','colsample']:
                if rng.random()<.28:
                    c[key]=fresh[key]
        else:
            c=fresh.copy()
        c.update(peers=True,structural=False,anchor=0,threads=2,seed=6111+trial,
                 rows_per_origin=int(rng.choice([14000,25000,36000])),stride=int(rng.choice([2,3])))
        started=time.monotonic()
        print(utc(),'training peer-feature trial',trial,c,flush=True)
        predictions=[]; scores=[]
        for origin in DEV:
            pred=fitted_predict(panel,origin,c,cache)
            y=panel.y[origin:origin+19]; e=np.rint(pred)-y
            predictions.append(pred.astype('float32'))
            scores.append({'WAPE':float(np.nansum(abs(e))/np.nansum(y)),
                           'bias':float(np.nansum(e)/np.nansum(y))})
        r=dict(trial=trial,config=c,scores=scores,selection_wape=float(np.mean([s['WAPE'] for s in scores])),
               seconds=round(time.monotonic()-started,2),completed_utc=utc())
        np.savez_compressed(folder/f'pred-{trial:04d}.npz',*predictions)
        with journal.open('a',encoding='utf-8') as f:
            f.write(json.dumps(r,allow_nan=False)+'\n')
        history.append(r)
        (folder/'best.json').write_text(json.dumps(min(history,key=lambda r:r['selection_wape']),indent=2),encoding='utf-8')
        print(utc(),trial,scores,flush=True)


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--peers',action='store_true')
    if parser.parse_args().peers:
        train_peer_challengers()
    else:
        main()
