"""Partially pooled regressions for order size and calendar-phase order probability."""
import numpy as np
import pandas as pd
from scipy.special import ndtri

from advanced_model import summary
from forecasting import H
from cleaning import require


def macro_design(panel, origin, lag, momentum):
    """A historical origin sees only indicator observations through its cutoff."""
    history=panel.macro[:origin].copy()
    require(len(history)==origin and np.isfinite(history).all(),'Incomplete historical macro series')
    recent=np.mean(history[-3:],axis=0)
    previous=np.mean(history[-9:-6],axis=0)
    change=(recent-previous)/6
    std=np.maximum(np.std(history,axis=0),1.)
    change=np.clip(change,-.12*std,.12*std)
    steps=np.arange(1,H+1)[:,None]
    projected=recent + momentum*change*8*(1-np.exp(-steps/8))
    # Slow reversion towards recent economic conditions. Use the same vintage
    # proxy for production and development to keep the experiment comparable.
    center=np.mean(history[-18:],axis=0)
    projected=center+(projected-center)*np.exp(-steps/42)
    path=np.concatenate([history,projected],axis=0)
    smooth=pd.DataFrame(path).rolling(3,min_periods=1).mean().to_numpy()
    return ((smooth[np.maximum(0,np.arange(len(path))-lag)]-recent)/std).clip(-4,4)


def occurrence(past, length, half_life):
    t=np.arange(length)
    weight=np.exp2((t-length)/half_life)[:,None]
    known=np.isfinite(past)
    on=past>0
    n=(weight*known).sum(axis=0)
    hits=(weight*on).sum(axis=0)
    prior=(hits+1.5)/(n+2)
    # Choose periodicity based on penalized Bernoulli likelihood rather than
    # raw on-phase volume, which would reward increasingly long periods.
    best=np.full(len(n),-np.inf)
    prob=np.ones((H,len(n)))
    for period in [1,2,3,4,6,12]:
        obs=np.array([(weight*known)[t%period==k].sum(axis=0) for k in range(period)])
        pos=np.array([(weight*on)[t%period==k].sum(axis=0) for k in range(period)])
        p=(pos+.65*prior+.02)/(obs+.69)
        score=(pos*np.log(p)+(obs-pos)*np.log1p(-p)).sum(axis=0)-.45*(period-1)*np.log(1+n)
        update=score>best
        best=np.maximum(best,score)
        prob[:,update]=p[(length+np.arange(H))%period][:,update]
    return prob


def forecast(panel, origin, config):
    past=panel.y[:origin].copy()
    n=past.shape[1]
    empty=~np.isfinite(past).any(axis=0)
    inherits=empty & (panel.predecessor>=0)
    past[:,inherits]=past[:,panel.predecessor[inherits]]
    scale=panel.features(origin)[1]
    valid=past>0
    y=np.where(valid,np.log(np.maximum(np.nan_to_num(past),1)/scale),0.)
    t=np.arange(origin+H)
    angle=2*np.pi*t/12
    trend=(t-origin)/12
    trend[origin:]=(1-np.exp(-(t[origin:]-origin)/config['damping']))*config['damping']/12
    columns=[np.ones_like(t),trend,np.sin(angle),np.cos(angle),np.sin(2*angle),np.cos(2*angle),
             (t%12==11).astype(float),(t%12==0).astype(float),
             (-1.)**t,np.sin(2*np.pi*t/3),np.cos(2*np.pi*t/3)]
    regularizer=[.18,8,3,3,5,5,3,3,8,8,8]
    if config['macro']:
        matrix=macro_design(panel,origin,config['lag'],config['momentum'])
        columns.extend(matrix.T)
        regularizer.extend([config['macro_ridge']]*matrix.shape[1])
    shared=np.stack(columns,axis=-1)
    base=np.broadcast_to(shared[:,None,:],(origin+H,n,len(columns)))
    design=np.concatenate([base,panel.holidays[:origin+H,:,None]],axis=2)
    regularizer.append(5)
    reg=np.array(regularizer)*config['penalty']
    w=valid*np.exp2((t[:origin,None]-origin)/config['half_life'])
    weights=w
    train=design[:origin]
    d=len(reg)
    diag=np.arange(d)
    groups=panel.application*100+panel.family
    # Pool moments across related products, keeping each series' own volatility
    # and order scale. The event and trend coefficients remain estimable for short histories.
    for iteration in range(2):
        gram=np.einsum('tnk,tnl,tn->nkl',train,train,weights)
        rhs=np.einsum('tnk,tn->nk',train,weights*y)
        priors=np.zeros_like(rhs)
        for group in np.unique(groups):
            mask=groups==group
            g=gram[mask].mean(axis=0)
            g[diag,diag]+=reg*.15
            priors[mask]=np.linalg.solve(g,rhs[mask].mean(axis=0))
        gram[:,diag,diag]+=reg
        coef=np.linalg.solve(gram,(rhs+reg*priors)[:,:,None])[:,:,0]
        residual=y-np.einsum('tnk,nk->tn',train,coef)
        if iteration==0:
            weights=w*np.minimum(1,.35/np.maximum(.001,abs(residual)))
    coef[:,1]=np.clip(coef[:,1],-.55,.85)
    result=np.einsum('tnk,nk->tn',design[origin:],coef)
    positive=scale*np.exp(result.clip(-3,2.2))
    sigma=1.4826*summary(np.where(valid,np.abs(residual),np.nan),'median')
    sigma=np.nan_to_num(sigma,nan=.3).clip(.08,.8)
    probability=occurrence(past,origin,config['cycle_half_life'])
    # Quantile of a zero-inflated lognormal distribution for intermittent orders.
    tau=config['quantile']
    q_positive=(tau-(1-probability))/np.maximum(probability,.00001)
    point=np.where(q_positive>0,positive*np.exp(sigma*ndtri(q_positive.clip(.005,.995))),0)
    mix=config['mean_mix']
    point=(1-mix)*point+mix*positive*probability
    return np.where(panel.active[origin:origin+H],point,0)
