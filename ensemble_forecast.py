"""Refit the selected ensemble at each historical cutoff and on final history."""
import numpy as np
import pandas as pd

from advanced_model import DemandPanel, fitted_predict
from cleaning import require


def pipeline(panel, cutoff, macro, settings, members):
    """Weighted members, macro adjustment, cadence finish and EV step for one cutoff."""
    y=np.zeros((19,len(panel.series)))
    for m in members:
        y+=m['weight']*fitted_predict(panel,cutoff,m['config'])
    if settings.get('macro_adjustment'):
        from macro_adjustment import factors
        y=y*factors(panel,cutoff,macro,settings['macro_adjustment'])
    # Multiplier, cadence-rate blend and order filter (cadence_model.finish).
    from cadence_model import finish
    y=finish(panel,cutoff,y,settings)
    if settings.get('ev_adjustment'):
        # EV parts follow the supplied EV adoption path (sensitivity estimated before the cutoff).
        from ev_adjustment import adjust
        y=adjust(panel,cutoff,y,macro,settings['ev_adjustment'])
    return y


def evaluate_candidate(history, test, master, events, macro, folds, final, settings):
    panel=DemandPanel(history,test,master,events,macro)
    weights=[m['weight'] for m in settings['members']]
    require(0<len(weights)<=5 and min(weights)>0 and np.isclose(sum(weights),1),
            'Invalid ensemble weights')
    for frame,cutoff in zip([*folds,final],[56,75,94]):
        y=pipeline(panel,cutoff,macro,settings,settings['members'])
        if settings.get('shape_members'):
            # Level-neutral shape: each series keeps this ensemble's 19-month total and takes its monthly
            # profile from members that also see lifecycle, calendar and SKU-momentum features.
            import copy
            shape=pipeline(panel,cutoff,macro,copy.deepcopy(settings),settings['shape_members'])
            total=shape.sum(axis=0)
            y=np.where(total>0,shape*y.sum(axis=0)/np.where(total>0,total,1),y)
        h=frame.Horizon.to_numpy()-1
        j=panel.series.get_indexer(pd.MultiIndex.from_frame(frame[['SKU_ID','Region']]))
        require((j>=0).all(),'Unknown evaluation series')
        frame['Direct ensemble']=np.rint(y[h,j]).astype(int)
        from event_adjustment import apply as apply_events
        origin=str(pd.Period('2019-01',freq='M')+cutoff-1)
        settings.setdefault('event_adjustments',{})[origin]=apply_events(frame,'Direct ensemble',history,events,origin)
        require(frame.loc[frame.Inactive,'Direct ensemble'].eq(0).all(),'Ensemble lifecycle check failed')
    # Calibrate interval widths on the 19-month window ending before the holdout starts.
    dev, hold=folds
    for frame in (dev,hold,final):
        frame['volume_bin']=pd.cut(frame['Direct ensemble'],[-1,0,5,15,35,70,150,350,np.inf],labels=False)
        frame['horizon_bin']=(frame.Horizon-1)//6
    bins=['volume_bin','horizon_bin']
    residual=(dev.Demand-dev['Direct ensemble'])/np.sqrt(1+dev['Direct ensemble'])
    global_q=residual.quantile([.1,.9])
    grouped=residual.groupby([dev[c] for c in bins])
    counts=grouped.size()
    quantiles=grouped.quantile([.1,.9]).unstack().loc[lambda q:counts.ge(80)]
    for frame in (hold,final):
        p=frame['Direct ensemble']
        index=pd.MultiIndex.from_frame(frame[bins])
        for name,q,operation in [('Direct P10',.1,np.minimum),('Direct P90',.9,np.maximum)]:
            offset=quantiles[q].reindex(index).fillna(global_q.loc[q]).to_numpy()
            frame[name]=np.where(frame.Inactive,0,np.maximum(0,
                np.rint(p+operation(offset,0)*np.sqrt(1+p)))).astype(int)
    for frame in (dev,hold,final):
        frame.drop(columns=bins,inplace=True)
