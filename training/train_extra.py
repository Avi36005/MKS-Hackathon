"""Development-only search: LightGBM options not covered by the earlier searches.

Each trial copies one of the twelve best regression or huber macro configurations from train_macro.py and
switches on one or two options: linear trees (leaf-wise linear models that can follow a trend), row bagging,
extremely randomized splits, path smoothing, training rows from every origin instead of every second one,
or a slower learning rate with more trees. Trials reuse the macro feature caches and the journal format of
train_macro.py, so select_models.py ranks them with every other candidate.
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path[:0]=[str(_Path(__file__).resolve().parents[1]/_d) for _d in ('src','training')]
import argparse
import json
import time

import numpy as np
import pandas as pd

from advanced_model import DemandPanel, fitted_predict
from train_macro import SOURCES, build_cache, variant
from train_session import DEV, ROOT, SESSION, load_test, utc


def option(name, rng, config):
    if name == 'linear':
        return {'params': {'linear_tree': True, 'linear_lambda': float(rng.choice([.1, 1., 10.]))}}
    if name == 'bagging':
        return {'params': {'bagging_fraction': float(rng.choice([.7, .85])), 'bagging_freq': 1}}
    if name == 'extra':
        return {'params': {'extra_trees': True}, 'iterations': int(config['iterations']*1.5)}
    if name == 'smooth':
        return {'params': {'path_smooth': float(rng.choice([5., 20., 50.]))}}
    if name == 'dense':
        return {'stride': 1}
    return {'rate': .015, 'iterations': int(config['iterations']*1.6)}


def main(worker, minutes, threads):
    data = (ROOT/(SESSION/'original-build.txt').read_text(encoding='utf-8').strip()).resolve()
    panel = DemandPanel(pd.read_parquet(data/'history.parquet'), load_test(),
                        pd.read_csv(data/'master.csv', keep_default_na=False).set_index('SKU_ID'),
                        pd.read_csv(data/'events_calendar.csv', keep_default_na=False),
                        pd.read_csv(data/'macro.csv').set_index('Date'))
    caches = {name: build_cache(panel, name) for name in SOURCES}
    pool = []
    for log in sorted(SESSION.glob('macro[0-2]/trials.jsonl')):
        pool += [json.loads(line) for line in log.read_text(encoding='utf-8').splitlines()]
    top = [r['config'] for r in sorted(pool, key=lambda r: r['selection_wape'])[:12]]
    folder = SESSION/f'macro{worker}'
    folder.mkdir(exist_ok=True)
    journal = folder/'trials.jsonl'
    history = [json.loads(line) for line in journal.read_text(encoding='utf-8').splitlines()] if journal.exists() else []
    names = ['linear', 'bagging', 'extra', 'smooth', 'dense', 'slow']
    end = time.time()+minutes*60
    while time.time() < end:
        trial = len(history)
        rng = np.random.default_rng(50000+1000*worker+trial)
        c = dict(top[int(rng.integers(len(top)))])
        chosen = [names[(trial+worker) % len(names)]]
        if rng.random() < .35:
            chosen.append(names[int(rng.integers(len(names)))])
        params = {}
        for name in dict.fromkeys(chosen):
            change = option(name, rng, c)
            params.update(change.pop('params', {}))
            c.update(change)
        if params:
            c['params'] = params
        c.update(threads=threads, seed=int(50000+1000*worker+trial), future_macro=True)
        started = time.monotonic()
        predictions, scores = [], []
        for origin in DEV:
            pred = fitted_predict(panel, origin, c, caches[variant(c)])
            y = panel.y[origin:origin+19]
            e = np.rint(pred)-y
            predictions.append(pred.astype('float32'))
            scores.append({'WAPE': float(np.nansum(abs(e))/np.nansum(y)), 'bias': float(np.nansum(e)/np.nansum(y))})
        r = dict(trial=trial, config=c, scores=scores, selection_wape=float(np.mean([s['WAPE'] for s in scores])),
                 seconds=round(time.monotonic()-started, 2), completed_utc=utc())
        np.savez_compressed(folder/f'pred-{trial:04d}.npz', *predictions)
        with journal.open('a',encoding='utf-8') as f:
            f.write(json.dumps(r, allow_nan=False)+'\n')
        history.append(r)
        print(utc(), worker, trial, list(dict.fromkeys(chosen)), round(r['selection_wape'], 4),
              [round(s['bias'], 3) for s in scores], round(r['seconds']), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--worker', type=int, required=True, help='5 and 6 were used for the published search')
    parser.add_argument('--minutes', type=float, default=60.)
    parser.add_argument('--threads', type=int, default=4)
    args = parser.parse_args()
    main(args.worker, args.minutes, args.threads)
