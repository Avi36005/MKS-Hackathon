"""Estimate positive order size with pooled growth rates and robust seasonal regressions."""
import numpy as np
import pandas as pd

from advanced_model import summary
from forecasting import H


def robust_order_size(panel, past, origin, scale, half_life):
    n = len(scale)
    t = np.arange(origin)
    future = np.arange(origin, origin+H)
    valid = np.isfinite(past) & (past>0)
    positive = np.where(valid, np.maximum(past,1), np.nan)
    response = np.log(positive / scale)
    # Like-for-like annual ratios use only completed months and comparable order phases.
    diff = response[12:] - response[:-12]
    slope = summary(diff[-24:], 'median')
    sku_prior = pd.Series(slope).groupby(panel.sku).transform('median').to_numpy()
    group_prior = pd.Series(slope).groupby([panel.family,panel.application]).transform('median').to_numpy()
    app_prior = pd.Series(slope).groupby(panel.application).transform('median').to_numpy()
    app_prior = np.nan_to_num(app_prior)
    group_prior = np.where(np.isfinite(group_prior),group_prior,app_prior)
    prior_growth = np.where(np.isfinite(sku_prior),.45*sku_prior+.55*group_prior,group_prior).clip(-.45,.85)
    def design(months):
        angle = 2*np.pi*months/12
        base = np.stack([np.ones_like(angle),(months-origin)/12,np.sin(angle),np.cos(angle),
                         np.sin(2*angle),np.cos(2*angle),
                         months%12==11,months%12==0],axis=1)
        calendar = np.broadcast_to(base[:,None,:],(len(months),n,base.shape[-1]))
        return np.concatenate([calendar, panel.holidays[months,:,None]],axis=2)
    x = design(t)
    y = np.nan_to_num(response,nan=0)
    weight = valid * np.exp2((t[:,None]-origin)/half_life)
    variance = np.array([.25,10,5,5,6,6,3,3,4])
    prior = np.zeros((n,len(variance)))
    prior[:,1] = prior_growth
    prior[:,8] = -.15
    weight_now = weight
    for step in range(2):
        gram = np.einsum('tnk,tnl,tn->nkl',x,x,weight_now)
        gram[:,np.arange(len(variance)),np.arange(len(variance))] += variance
        rhs = np.einsum('tnk,tn->nk',x,weight_now*y) + variance*prior
        # A singleton final dimension is unambiguous for both NumPy 1.x and 2.x.
        coef = np.linalg.solve(gram,rhs[:,:,None])[:,:,0]
        if step==0:
            resid = np.abs(y-np.einsum('tnk,nk->tn',x,coef))
            weight_now = weight*np.minimum(1,.32/np.maximum(.0001,resid))
    future_x = design(future)
    # The secular component is damped beyond a year and bounded for sparse launches.
    future_x[:,:,1] = (1-np.exp(-(future-origin)/25))[:,None]*25/12
    coef[:,1] = coef[:,1].clip(-.55,.95)
    growth = np.einsum('tnk,nk->tn',future_x,coef)
    level = np.exp(growth.clip(-3,2.3))
    detrended = np.where(valid, response-(t[:,None]-origin)*coef[:,1]/12, np.nan)
    # Estimate peer and individual month effects after removing estimated trend.
    profile = np.array([summary(detrended[(t%12==m)&(t>=origin-36)],'median') for m in range(12)])
    peer = pd.DataFrame(profile.T).groupby([panel.family,panel.region]).transform('median').to_numpy().T
    peer = np.nan_to_num(peer)
    sku = pd.DataFrame(profile.T).groupby(panel.sku).transform('median').to_numpy().T
    sku = np.where(np.isfinite(sku), sku, peer)
    return [level,coef[:,1],prior_growth,coef[:,8],np.exp(sku[future%12].clip(-2,2)),
            np.exp(peer[future%12].clip(-2,2)),coef[:,0]]


def extra_features(panel, origin, base):
    past = panel.y[:origin].copy()
    empty = ~np.isfinite(past).any(axis=0)
    inherit = empty & (panel.predecessor>=0)
    past[:,inherit] = past[:,panel.predecessor[inherit]]
    scale = base[0,:,0]
    size = base.shape[:2]
    cells = []
    def add(x):
        cells.append(np.broadcast_to(x,size).astype('float32',copy=False))
    for life in [12,30]:
        for feature in robust_order_size(panel,past,origin,scale,life):
            add(feature)
    # Detect exact active phases and recent departures from a historical ordering pattern.
    months = np.arange(origin)
    lead = origin+np.arange(H)
    known = np.isfinite(past)
    obs = np.where(known,past>0,np.nan)
    for window in [15,30]:
        recency = np.exp2((months-origin)/window)[:,None]
        for p in [2,3,4,6,12]:
            denom = np.array([np.sum(known[months%p==j]*recency[months%p==j],axis=0) for j in range(p)])
            positive = np.array([np.nansum(obs[months%p==j]*recency[months%p==j],axis=0) for j in range(p)])
            prior = np.nan_to_num(summary(obs[-24:]),nan=.75)
            prob = (positive+.7*prior)/(denom+.7)
            add(prob[lead%p])
    launch = pd.PeriodIndex(panel.meta.Launch_Date,freq='M').asi8
    add(panel.dates.asi8[lead,None]-launch[None,:])
    add(empty)
    add(inherit)
    return np.stack(cells,axis=-1)


def pooled(values, groups, statistic='median'):
    """Pool series columns, returning a time-by-series matrix in original order."""
    return pd.DataFrame(values.T).groupby(groups,sort=False).transform(statistic).to_numpy().T


def peer_features(panel,origin,base):
    from econometric_model import macro_design
    t=np.arange(origin)
    lead=origin+np.arange(H)
    past=panel.y[:origin].copy()
    empty=~np.isfinite(past).any(axis=0)
    previous=empty & (panel.predecessor>=0)
    past[:,previous]=past[:,panel.predecessor[previous]]
    scale=base[0,:,0]
    positive=np.where(past>0,past,np.nan)
    # Centered rolling normalization within the historical prefix removes slow
    # portfolio growth without mixing later demand into a forecast origin.
    local=pd.DataFrame(positive).rolling(13,min_periods=3,center=True).median().to_numpy()
    normalized=(positive/np.where(np.isfinite(local),local,scale)).clip(.25,3)
    rate=np.where(np.isfinite(past),(past>0).astype(float),np.nan)
    # Track historical account identity at the forecast origin, including genuine switches.
    account=panel.customers[origin-1]
    channel=panel.channels[origin-1]
    n=len(scale)
    output=[]
    def add(x):
        output.append(np.broadcast_to(x,(H,n)).astype('float32',copy=False))
    add(account)
    add(channel)
    add(panel.size_class)
    add(panel.description_group)
    season=np.array([summary(normalized[(t%12==m)&(t>=origin-42)],'median') for m in range(12)])
    size_month=np.array([summary(np.clip(positive[(t%12==m)&(t>=origin-30)]/scale,0,4),'median') for m in range(12)])
    annual_rate=summary(np.minimum(past[-12:],scale*4))
    smoothed=np.where(np.isfinite(annual_rate),annual_rate,summary(past))
    six=summary(np.clip(positive[-6:]/scale,0,4),'median')
    year=summary(np.clip(positive[-18:-6]/scale,0,4),'median')
    change=(six/np.maximum(.15,year)).clip(.5,2)
    phase=np.array([summary(rate[(t%12==m)&(t>=origin-36)]) for m in range(12)])
    for grp in [panel.sku,[account,panel.region],[channel,panel.family,panel.region],
                [panel.family,panel.region,panel.application]]:
        add(pooled(season,grp)[lead%12])
        add(pooled(size_month,grp)[lead%12])
        add(pooled(phase,grp)[lead%12])
        add(pooled(change[None,:],grp)[0])
        add(pooled(smoothed[None,:],grp)[0]/scale)
    for grp in [[panel.size_class,panel.family,panel.region],[panel.description_group,panel.region]]:
        add(pooled(smoothed[None,:],grp)[0]/scale)
    # Record recent within-account shifts while conditioning on comparable SKU demand.
    last12=rate[-12:]
    add(summary(last12)-summary(rate[-24:-12]))
    add(np.isfinite(last12).sum(axis=0))
    # Exogenous relationships are estimated using measured history. Forecast
    # inputs beyond the cutoff use the same damped macro proxy in every fold.
    if panel.macro is not None:
        macro=macro_design(panel,origin,2,.5)
        for k in [0,1,2,4,7]:
            indicator=macro[:origin,k]
            available=np.isfinite(normalized)
            centered=normalized-summary(normalized)
            x=indicator[:,None]-summary(np.where(available,indicator[:,None],np.nan))
            elasticity=np.nansum(x*centered,axis=0)/(8+np.nansum(np.where(available,x*x,0),axis=0))
            forward=macro[origin:origin+H,k,None]
            add(elasticity*forward)
    return np.stack(output,axis=-1)
