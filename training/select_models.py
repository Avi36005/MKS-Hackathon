"""Choose a small direct-model ensemble from development-period predictions only."""
import sys as _sys
from pathlib import Path as _Path
_sys.path[:0]=[str(_Path(__file__).resolve().parents[1]/_d) for _d in ('src','training')]
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from advanced_model import DemandPanel
from train_session import load_test, DEV, ROOT, SESSION


def select(session=SESSION):
    data = (ROOT / (session / 'original-build.txt').read_text(encoding='utf-8').strip()).resolve()
    master = pd.read_csv(data/'master.csv', keep_default_na=False).set_index('SKU_ID')
    # Macro indicators are attached so that development feature caches can be rebuilt if missing.
    panel = DemandPanel(pd.read_parquet(data/'history.parquet'),
                        load_test(), master,
                        pd.read_csv(data/'events_calendar.csv', keep_default_na=False),
                        pd.read_csv(data/'macro.csv').set_index('Date'))
    actuals = [panel.y[c:c+19] for c in DEV]
    mask = [np.isfinite(y) for y in actuals]
    true = [y[m].astype('float64') for y, m in zip(actuals, mask)]
    totals = [a.sum() for a in true]

    def evaluate(prediction):
        folds=[]
        for y,p,total in zip(true,prediction,totals):
            error = np.rint(p)-y
            folds.append([np.abs(error).sum()/total, error.sum()/total])
        wape, bias = np.array(folds).T
        # Bias contributes only beyond a two percent band. WAPE stays the primary objective.
        score = float(np.mean(wape + .12*np.maximum(0,abs(bias)-.02)))
        return score, folds

    pool = []
    for folder in [session,session/'structural',session/'econometric',session/'neural',session/'ridge',*sorted(session.glob('macro[0-9]*'))]:
        path=folder/'trials.jsonl'
        if not path.exists():
            continue
        for line in path.read_text(encoding='utf-8').splitlines():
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
    # It minimizes mean development WAPE, the competition metric, without the bias penalty.
    def plain_wape(prediction):
        folds=evaluate(prediction)[1]
        return float(np.mean([row[0] for row in folds])), folds
    candidates=[]
    for v in [.98,.99,1.,1.01,1.02,1.03,1.04]:
        score,fold_scores=plain_wape([a*v for a in forecast])
        candidates.append((score,v,fold_scores))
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
    adjustment,before,after=choose(panel,macro,ensemble,DEV)
    result={'members':chosen,'multiplier':multiplier,'development_origins':DEV,
            'development_scores':[{'WAPE':float(row[0]),'bias':float(row[1])} for row in folds],
            'macro_adjustment':adjustment,
            'macro_adjustment_development_wape':{'before':before,'after':after},
            'completed_trials':len(pool)}
    if adjustment:
        from macro_adjustment import factors
        ensemble=[p*factors(panel,c,macro,adjustment) for p,c in zip(ensemble,DEV)]
    order=order_filter_settings(panel,chosen[0]['config'],ensemble)
    if order:
        result['order_filter']=order
        cadence=cadence_settings(panel,chosen[0]['config'],ensemble,order)
        if cadence:
            result['cadence']=cadence
    return result


def cadence_settings(panel, lead, ensemble, order):
    """Score the cadence-rate member (cadence_model.py) on the development windows.

    The member reuses the lead member's settings and seed. Its blend weight comes from a fixed
    grid and it is kept only if it lowers WAPE in both windows after the order filter.
    """
    from cadence_model import forecast, level_neutral
    from order_filter import probability
    from train_macro import SOURCES, build_cache, variant
    cache=build_cache(panel,variant(lead)) if lead.get('future_macro') else SOURCES[variant(lead)]
    probabilities=[probability(panel,c,order,cache) for c in DEV]
    members=[forecast(panel,c,lead,p,order['threshold'],cache) for c,p in zip(DEV,probabilities)]
    def folds(weight):
        result=[]
        for c,p,e,m in zip(DEV,probabilities,ensemble,members):
            y=panel.y[c:c+19]
            keep=np.isfinite(y)
            m=level_neutral(m,np.where(p<order['threshold'],0,e))
            f=np.where(p<order['threshold'],0,(1-weight)*e+weight*m)
            result.append(float(np.abs(np.rint(f[keep])-y[keep]).sum()/y[keep].sum()))
        return result
    before=folds(0.)
    scan={f'{w:.1f}':folds(w) for w in [.1,.2,.3,.4,.5]}
    weight,after=min(scan.items(),key=lambda kv:(np.mean(kv[1]),kv[0]))
    if not all(a<b for a,b in zip(after,before)):
        return None
    return {'config':lead,'weight':float(weight),
            'development_wape':{'before':float(np.mean(before)),'after':float(np.mean(after)),
                                'folds_before':before,'folds_after':after},
            'weight_scan':{k:float(np.mean(v)) for k,v in scan.items()}}


def order_filter_settings(panel, lead, ensemble):
    """Score the order-probability filter (order_filter.py) on the development windows.

    The threshold is fixed at the median rule's 50%; nearby thresholds are recorded for the report.
    The filter is kept only if it lowers WAPE in both windows.
    """
    from order_filter import probability
    from train_macro import SOURCES, build_cache, variant
    settings={'threshold':.5,'rate':.05,'leaves':63,'min_leaf':120,'reg':8,'colsample':.85,
              'seed':7,'iterations':500,'features':lead}
    cache=build_cache(panel,variant(lead)) if lead.get('future_macro') else SOURCES[variant(lead)]
    probabilities=[probability(panel,c,settings,cache) for c in DEV]
    def folds(prediction):
        result=[]
        for p,c in zip(prediction,DEV):
            y=panel.y[c:c+19]
            m=np.isfinite(y)
            result.append(float(np.abs(np.rint(p[m])-y[m]).sum()/y[m].sum()))
        return result
    def filtered(threshold):
        return [np.where(p<threshold,0,e) for p,e in zip(probabilities,ensemble)]
    before=folds(ensemble)
    after=folds(filtered(settings['threshold']))
    if not all(a<b for a,b in zip(after,before)):
        return None
    settings['development_wape']={'before':float(np.mean(before)),'after':float(np.mean(after)),
                                  'folds_before':before,'folds_after':after}
    settings['threshold_scan']={f'{t:.2f}':float(np.mean(folds(filtered(t)))) for t in [.1,.2,.3,.4,.5,.55]}
    return settings


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    settings=select()
    args.output.write_text(json.dumps(settings,indent=2),encoding='utf-8')
    print(json.dumps(settings,indent=2))
