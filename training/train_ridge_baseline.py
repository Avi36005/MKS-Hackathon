"""Score the original pooled ridge on the development windows so the ensemble search can blend it."""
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
    folder=SESSION/'ridge'
    folder.mkdir(parents=True,exist_ok=True)
    data=(ROOT/(SESSION/'original-build.txt').read_text(encoding='utf-8').strip()).resolve()
    panel=DemandPanel(pd.read_parquet(data/'history.parquet'),load_test(),
                      pd.read_csv(data/'master.csv',keep_default_na=False).set_index('SKU_ID'),
                      pd.read_csv(data/'events_calendar.csv',keep_default_na=False))
    config={'engine':'ridge_baseline'}
    started=time.monotonic()
    predictions=[]; scores=[]
    for origin in DEV:
        pred=fitted_predict(panel,origin,config)
        y=panel.y[origin:origin+19]; e=np.rint(pred)-y
        predictions.append(pred.astype('float32'))
        scores.append({'WAPE':float(np.nansum(abs(e))/np.nansum(y)),
                       'bias':float(np.nansum(e)/np.nansum(y))})
    record=dict(trial=0,config=config,scores=scores,
                selection_wape=float(np.mean([s['WAPE'] for s in scores])),
                seconds=round(time.monotonic()-started,2),completed_utc=utc())
    np.savez_compressed(folder/'pred-0000.npz',*predictions)
    (folder/'trials.jsonl').write_text(json.dumps(record,allow_nan=False)+'\n',encoding='utf-8')
    (folder/'best.json').write_text(json.dumps(record,indent=2),encoding='utf-8')
    print(json.dumps(record,indent=2))


if __name__=='__main__':
    main()
