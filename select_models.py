"""Choose a small direct-model ensemble from development-period predictions only."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from advanced_model import DemandPanel
from train_session import load_test, DEV, ROOT, SESSION

SCENARIOS = (.9, 1., 1.1)


def select(session=SESSION):
    data = (ROOT / (session / 'original-build.txt').read_text().strip()).resolve()
    master = pd.read_csv(data/'master.csv', keep_default_na=False).set_index('SKU_ID')
    panel = DemandPanel(pd.read_parquet(data/'history.parquet'),
                        load_test(), master,
                        pd.read_csv(data/'events_calendar.csv', keep_default_na=False))
    actuals = [panel.y[c:c+19] for c in DEV]
    mask = [np.isfinite(y) for y in actuals]
    true = [y[m].astype('float64') for y, m in zip(actuals, mask)]
    totals = [a.sum() for a in true]

    def scenario_wape(rounded, y):
        # Average WAPE when realised demand lands 10% below, on, or 10% above the observed
        # path. This rewards forecasts that degrade gracefully under a level shock.
        return float(np.mean([np.abs(rounded-g*y).sum()/(g*y).sum() for g in SCENARIOS]))

    def evaluate(prediction):
        folds=[]
        for y,p,total in zip(true,prediction,totals):
            rounded = np.rint(p)
            error = rounded-y
            folds.append([np.abs(error).sum()/total, error.sum()/total, scenario_wape(rounded, y)])
        wape, bias, robust = np.array(folds).T
        # Scenario-robust objective: mean scenario WAPE plus half the worst development
        # window, so one lucky window cannot carry a blend. Bias contributes only beyond
        # a two percent band.
        score = float(np.mean(robust) + .5*np.max(robust) + .12*np.mean(np.maximum(0,abs(bias)-.02)))
        return score, [row[:2] for row in folds]

    pool = []
    for folder in [session,session/'structural',session/'econometric',session/'neural',session/'ridge',*sorted(session.glob('macro[0-9]*'))]:
        path=folder/'trials.jsonl'
        if not path.exists():
            continue
        for line in path.read_text().splitlines():
            record=json.loads(line)
            # Torch and LightGBM load different OpenMP runtimes. Refitting both in the
            # build process deadlocks, so neural trials stay out of the deployable blend.
            if record['config']['engine']=='neural':
                continue
            file=folder/f"pred-{record['trial']:04d}.npz"
            with np.load(file) as bundle:
                predictions=[bundle[f'arr_{i}'][m] for i,m in enumerate(mask)]
            base_score,_=evaluate(predictions)
            pool.append((base_score, record['config'], predictions,
                         f"{folder.name}/{record['trial']}"))
    if not pool:
        raise RuntimeError('No completed experiments')
    # Limit the final fit to five distinct members. Keep one representative per
    # engine/feature/target family as well as the strongest individual candidates.
    ranked=sorted(pool,key=lambda x:x[0])
    shortlist=ranked[:16]
    families=set()
    for entry in ranked:
        c=entry[1]
        family=(c['engine'], c.get('loss','structural'), bool(c.get('structural')), c.get('anchor',0))
        if family not in families:
            families.add(family)
            if all(entry[3]!=e[3] for e in shortlist):
                shortlist.append(entry)
    best=shortlist[0]
    forecast=best[2]
    chosen=[{'trial':best[3], 'config':best[1], 'weight':1.}]
    for _ in range(4):
        current=evaluate(forecast)[0]
        best_mix=None
        for entry in shortlist:
            if any(entry[3]==v['trial'] for v in chosen):
                continue
            for weight in [.1,.2,.3,.4,.5]:
                blend=[(1-weight)*a+weight*b for a,b in zip(forecast, entry[2])]
                value=evaluate(blend)[0]
                if value < current-.0001:
                    current=value
                    best_mix=(entry,weight,blend)
        if best_mix is None:
            break
        entry,weight,forecast=best_mix
        for member in chosen:
            member['weight']*=1-weight
        chosen.append({'trial':entry[3],'config':entry[1],'weight':weight})
    # A small global correction is fitted on development only and is frozen for evaluation.
    # It uses the same scenario-robust objective over a grid wide enough that the choice
    # is not pinned to an edge.
    candidates=[]
    for v in np.round(np.arange(.90,1.045,.01),2):
        score,fold_scores=evaluate([a*v for a in forecast])
        candidates.append((score,float(v),fold_scores))
    _,multiplier,folds=min(candidates,key=lambda c:c[0])
    # The organizer supplies macro indicators for the forecast window. Choose a shrunken
    # indicator adjustment on the same development windows; history after each origin is unused.
    from macro_adjustment import choose
    macro=pd.read_csv(data/'macro.csv').set_index('Date')
    def full_prediction(trial):
        name,number=trial.split('/')
        folder=session if name==session.name else session/name
        with np.load(folder/f'pred-{int(number):04d}.npz') as bundle:
            return [bundle[f'arr_{i}'].astype('float64') for i in range(len(DEV))]
    ensemble=[sum(m['weight']*full_prediction(m['trial'])[i] for m in chosen)*multiplier for i in range(len(DEV))]
    adjustment,before,after=choose(panel,macro,ensemble,DEV,SCENARIOS)
    result={'members':chosen,'multiplier':multiplier,'development_origins':DEV,
            'development_scores':[{'WAPE':float(row[0]),'bias':float(row[1])} for row in folds],
            'macro_adjustment':adjustment,
            'macro_adjustment_development_wape':{'before':before,'after':after},
            'selection_objective':'mean scenario WAPE (demand x0.9/1.0/1.1) + 0.5 x worst development window + bias penalty beyond 2%',
            'completed_trials':len(pool)}
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    settings=select()
    args.output.write_text(json.dumps(settings,indent=2))
    print(json.dumps(settings,indent=2))
