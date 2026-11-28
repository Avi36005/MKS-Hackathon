"""Train multi-horizon neural challengers until the shared experiment deadline."""
import sys as _sys
from pathlib import Path as _Path
_sys.path[:0]=[str(_Path(__file__).resolve().parents[1]/_d) for _d in ('src','training')]
import json
import time
import numpy as np
import pandas as pd
from advanced_model import DemandPanel
from neural_model import forecast
from train_session import load_test, ROOT, SESSION, DEV, utc


def main():
    folder=SESSION/'neural'
    folder.mkdir(exist_ok=True)
    data=(ROOT/(SESSION/'original-build.txt').read_text(encoding='utf-8').strip()).resolve()
    deadline=json.loads((SESSION/'session.json').read_text(encoding='utf-8'))['end_epoch']
    panel=DemandPanel(pd.read_parquet(data/'history.parquet'),load_test(),
                      pd.read_csv(data/'master.csv',keep_default_na=False).set_index('SKU_ID'),
                      pd.read_csv(data/'events_calendar.csv',keep_default_na=False))
    journal=folder/'trials.jsonl'
    records=[json.loads(line) for line in journal.read_text(encoding='utf-8').splitlines()] if journal.exists() else []
    trial=len(records)
    while time.time()<deadline:
        rng=np.random.default_rng(7250+trial)
        choose=lambda vals:rng.choice(vals).item()
        c=dict(engine='neural',width=choose([32,48,64,80]),dropout=choose([.03,.08,.13]),
               lookback=choose([24,36,48]),stride=choose([1,2]),samples=choose([800,1200,1800]),
               epochs=choose([8,14,20,26]),rate=choose([.001,.0018,.0025]),
               half_life=choose([24,48,90]),volume_weight=choose([.5,.75,1.]),
               huber=choose([.10,.25,.40]),bias_penalty=choose([.1,.5,1.]),
               structural=trial%2==1,seed=7250+trial,threads=2)
        started=time.monotonic()
        print(utc(),'training neural trial',trial,c,flush=True)
        forecasts=[]; scores=[]
        for origin in DEV:
            pred=forecast(panel,origin,c)
            forecasts.append(pred.astype('float32'))
            y=panel.y[origin:origin+19]; e=np.rint(pred)-y
            scores.append({'WAPE':float(np.nansum(abs(e))/np.nansum(y)),
                           'bias':float(np.nansum(e)/np.nansum(y))})
        r=dict(trial=trial,config=c,scores=scores,selection_wape=float(np.mean([s['WAPE'] for s in scores])),
               seconds=round(time.monotonic()-started,2),completed_utc=utc())
        np.savez_compressed(folder/f'pred-{trial:04d}.npz',*forecasts)
        with journal.open('a',encoding='utf-8') as f:
            f.write(json.dumps(r,allow_nan=False)+'\n')
        records.append(r)
        (folder/'best.json').write_text(json.dumps(min(records,key=lambda r:r['selection_wape']),indent=2),encoding='utf-8')
        print(utc(),trial,scores,flush=True)
        trial+=1


if __name__=='__main__':
    main()
