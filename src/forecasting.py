"""Monthly panel forecasts. Each origin receives only its historical panel prefix."""
import warnings
import numpy as np
import pandas as pd
from cleaning import KEY, DIMS, require

H = 19
MODELS = ['Recent mean','Seasonal naive','Croston SBA','TSB','Cadence model','Pooled ridge']


def mean(x, axis=0):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        return np.nanmean(x,axis=axis)


def features(past, end, metadata, series, holidays):
    """Features have shape (horizon, series, feature). end is the month index of the first forecast."""
    require(len(past)==end, 'Origin contains future observations')
    steps=end+np.arange(H)
    family=metadata.Product_Family.to_numpy()
    region=series.get_level_values('Region')
    recent=mean(past[-12:])
    older=mean(past[-24:-12])
    recent=np.where(np.isfinite(recent),recent,mean(past))
    # Estimate the level of unseen items from their predecessors, then family-region peers.
    source=series.get_indexer(pd.MultiIndex.from_arrays([metadata.Replaces_SKU,region]))
    inherited=np.where(source>=0,recent[source.clip(min=0)],np.nan)
    level=np.where(np.isfinite(recent),recent,inherited)
    frame=pd.Series(level)
    peer=frame.groupby([family,region]).transform('median').to_numpy()
    level=np.where(np.isfinite(level),level,np.where(np.isfinite(peer),peer,np.nanmedian(level)))
    last=past[end-12+(np.arange(H)%12)]
    last=np.where(np.isfinite(last),last,level)
    hist=past[-36:]
    positive=np.where(hist>0,1.,np.where(hist==0,0.,np.nan))
    rate=mean(positive)
    # Pool seasonal indices across SKU-region histories, downweighting outlier orders.
    norm=(past[-36:]/np.maximum(level,1)).clip(0,3)
    months=np.arange(end-len(norm),end)
    seasonal=[]
    for m in range(12):
        ratio=pd.Series(mean(norm[months%12==m]))
        seasonal.append(ratio.groupby([family,region]).transform('median').fillna(1).clip(.55,1.5).to_numpy())
    season=np.array(seasonal)[steps%12]
    # Identify active phases of intermittent series, including every 2nd, 3rd or 6th month.
    phase=np.ones((H,len(series)))
    confidence=np.zeros(len(series))
    for period in (2,3,4,6,12):
        prob=np.array([mean(positive[months%period==j]) for j in range(period)])
        prob=np.where(np.isfinite(prob),prob,.5)
        score=np.std(prob,axis=0) * np.minimum(1,np.isfinite(hist).sum(axis=0)/(period*4)) - period*.003
        use=(score>confidence+.015) & (score>.19)
        confidence=np.where(use,score,confidence)
        ratio=(prob[steps%period]+.015)/(np.nan_to_num(rate,nan=.5)+.015)
        phase[:,use]=ratio[:,use].clip(0,8)
    drift=(level-np.where(np.isfinite(older),older,level)).clip(-.2*level,.2*level)
    trend=np.maximum(0,level+np.minimum(1.5,(np.arange(H)[:,None]+6)/12)*drift*.65)
    active=mean(past[-6:])
    dormant=(active==0) & (np.isfinite(past[-6:]).sum(axis=0)>=5)
    cadence=trend*phase*season
    cadence[:,dormant]=0
    phase_mean=level*phase
    historical=np.array([mean(hist[months%12==m]) for m in steps%12])
    historical=np.where(np.isfinite(historical),historical,level)
    recent_grid=np.broadcast_to(level,last.shape)
    cols=[recent_grid,last,cadence,phase_mean,trend*season,historical,
          np.broadcast_to(np.where(np.isfinite(active),active,level),last.shape)]
    # Regional holiday timing is published in the supplied planning calendar.
    # The pooled fit estimates its coefficient from completed historical horizons.
    cols.append(phase_mean * holidays[end:end+H])
    x=np.stack(cols,axis=-1)
    return x


def intermittent(past, fallback, alpha=.1, beta=.1):
    """Croston with the Syntetos-Boylan bias correction, and Teunter-Syntetos-Babai (TSB).
    Both smooth non-zero order sizes; SBA also smooths the interval between orders, TSB the
    probability of an order in each month, so TSB decays towards zero after an account goes quiet.
    Missing months are skipped (a missing row is not a zero). Series with no order use the fallback level."""
    n=past.shape[1]
    size=np.full(n,np.nan); interval=np.full(n,np.nan); prob=np.full(n,np.nan); gap=np.ones(n)
    for y in past:
        seen=np.isfinite(y); order=seen&(y>0); first=order&np.isnan(size)
        size=np.where(first,y,np.where(order,size+alpha*(y-size),size))
        interval=np.where(first,gap,np.where(order,interval+alpha*(gap-interval),interval))
        prob=np.where(seen&np.isnan(prob),order.astype(float),np.where(seen,prob+beta*(order-prob),prob))
        gap=np.where(order,1,gap+seen)
    sba=np.where(np.isfinite(size),(1-alpha/2)*size/np.maximum(interval,1),fallback)
    tsb=np.where(np.isfinite(size),prob*size,fallback)
    return sba,tsb


def predict(past, metadata, series, holidays):
    end=len(past)
    x=features(past,end,metadata,series,holidays)
    # Train global linear demand weights on earlier origins with fully observed 19-month horizons.
    gram=np.eye(x.shape[-1])*15
    rhs=np.zeros(x.shape[-1])
    for i in range(24,end-H+1,8):
        f=features(past[:i],i,metadata,series,holidays)
        target=past[i:i+H]
        valid=np.isfinite(target)
        scale=(5+f[:,:,0])**.7
        X=(f/scale[:,:,None])[valid]
        y=(target/scale)[valid]
        gram+=np.einsum('ni,nj->ij',X,X)
        rhs+=np.einsum('ni,n->i',X,y)
    require(np.isfinite(gram).all() and np.isfinite(rhs).all(),'Invalid regression inputs')
    coef=np.linalg.solve(gram,rhs)
    learned=np.einsum('hsf,f->hs',x,coef).clip(0)
    sba,tsb=(np.broadcast_to(np.nan_to_num(v),x.shape[:2]) for v in intermittent(past,x[0,:,0]))
    pred=np.stack([x[:,:,0],x[:,:,1],sba,tsb,x[:,:,2],learned],axis=-1)
    require(np.isfinite(pred).all() and (pred>=0).all(),'Nonfinite or negative forecast before integer conversion')
    return pred


def metric(df,pred):
    err=df[pred]-df.Demand
    total=df.Demand.sum()
    return {'Rows':len(df),'WAPE':err.abs().sum()/total if total else None,'Bias':err.sum()/total if total else None}


def forecast(history, test, master, macro, events, out, settings=None):
    dates=pd.period_range('2019-01','2028-05',freq='M').astype(str)
    series=pd.MultiIndex.from_frame(pd.concat([history[['SKU_ID','Region']],test[['SKU_ID','Region']]]).drop_duplicates())
    meta=master.reindex(series.get_level_values('SKU_ID'))
    dense=history.pivot(index='Date',columns=['SKU_ID','Region'],values='Demand').reindex(index=dates[:94],columns=series).to_numpy()
    holidays=np.zeros((len(dates),len(series)))
    for event in events[events.Event_Type.eq('Holiday') & events.Scope_Type.eq('Region')].itertuples():
        first=pd.Timestamp(event.Start_Date)
        last=pd.Timestamp(event.End_Date)
        if len(event.End_Date)==7:
            last=last+pd.offsets.MonthEnd(0)
        for period in pd.period_range(first,last,freq='M'):
            if str(period) in dates:
                start=max(first,period.start_time)
                stop=min(last,period.end_time.normalize())
                holidays[dates.get_loc(str(period)),series.get_level_values('Region')==event.Scope_Value]=((stop-start).days+1)/period.days_in_month
    def eval_rows(rows,origin):
        prefix=dense[:origin].copy()
        pred=predict(prefix,meta,series,holidays[:origin+H])
        rows=rows.copy()
        h=dates.get_indexer(rows.Date)-origin
        require(((h>=0)&(h<H)).all(),'Unexpected horizon')
        j=series.get_indexer(pd.MultiIndex.from_frame(rows[['SKU_ID','Region']]))
        require((j>=0).all(),'Unmapped series')
        inactive=(rows.Date.to_numpy()<meta.Launch_Date.to_numpy()[j]) | ((meta.EOL_Date.to_numpy()[j]!='') & (rows.Date.to_numpy()>meta.EOL_Date.to_numpy()[j]))
        for k,name in enumerate(MODELS):
            rows[name]=np.where(inactive,0,np.rint(pred[h,j,k])).astype(int)
        rows['Horizon']=h+1
        rows['Inactive']=inactive
        rows['Origin']=dates[origin-1]
        return rows
    folds=[]
    for origin in [56,75]:
        rows=history.loc[history.Date.isin(dates[origin:origin+H]) & history.Demand.notna(),list(dict.fromkeys(KEY+DIMS+['Demand']))]
        folds.append(eval_rows(rows,origin))
    dev,hold=folds
    winner=min(MODELS,key=lambda name:metric(dev,name)['WAPE'])
    final=eval_rows(test,94)
    # Calibrate empirical quantiles by predicted volume on the earlier, disjoint validation window.
    def bucket(frame):
        return pd.cut(frame[winner],[-1,0,5,15,35,70,150,350,np.inf],labels=False)
    residual=(dev.Demand-dev[winner])/np.sqrt(1+dev[winner])
    q=residual.groupby(bucket(dev)).quantile([.1,.5,.9]).unstack()
    for frame in [hold,final]:
        for i,p in enumerate(['P10','P50','P90']):
            delta=bucket(frame).map(q.iloc[:,i]).fillna(residual.quantile([.1,.5,.9][i]))
            frame[p]=np.where(frame.Inactive,0,np.maximum(0,np.rint(frame[winner]+delta*np.sqrt(1+frame[winner])))).astype(int)
    candidates=list(MODELS)
    challenger={}
    if settings is not None:
        from ensemble_forecast import evaluate_candidate
        evaluate_candidate(history,test,master,events,macro,folds,final,settings)
        candidates.append('Direct ensemble')
        old=metric(hold,'P50')
        new=metric(hold,'Direct ensemble')
        promote=new['WAPE']<old['WAPE'] and metric(dev,'Direct ensemble')['WAPE']<metric(dev,winner)['WAPE']
        challenger={'benchmark_holdout':old,'challenger_holdout':new,'promoted':bool(promote)}
        if promote:
            winner='Direct ensemble'
            for frame in [hold,final]:
                frame['P10']=frame['Direct P10']
                frame['P50']=frame['Direct ensemble']
                frame['P90']=frame['Direct P90']
    report=[]
    for frame in folds:
        for model in candidates+(['P50'] if 'P50' in frame else []):
            report.append({'Origin':frame.Origin.iloc[0],'Model':model,**metric(frame,model)})
    pd.DataFrame(report).to_csv(out/'scores.csv',index=False)
    hold['Forecast']=hold.P50
    hold['Error']=hold.Forecast-hold.Demand
    hold['Absolute_Error']=hold.Error.abs()
    hold.to_parquet(out/'holdout.parquet',index=False)
    sub=final[KEY+['P50']].rename(columns={'P50':'Units_Sold_Forecast'})
    require(sub[KEY].equals(test[KEY]) and len(sub)==len(test),'Submission key/order mismatch')
    require(sub.iloc[:,-1].ge(0).all() and pd.api.types.is_integer_dtype(sub.iloc[:,-1]),'Invalid submission values')
    require((final.P10<=final.P50).all() and (final.P50<=final.P90).all(),'Invalid intervals')
    require(final.loc[final.Inactive,'P90'].eq(0).all(),'Lifecycle violation')
    sub.to_csv(out/'submission.csv',index=False,lineterminator='\n')
    prices=history.loc[history.Unit_Price_USD.gt(0)].groupby(['SKU_ID','Date']).Unit_Price_USD.median().reset_index().sort_values('Date').groupby('SKU_ID').tail(1).set_index('SKU_ID').Unit_Price_USD
    family_price=prices.groupby(master.Product_Family).median()
    final['Planning_Price']=final.SKU_ID.map(prices).fillna(final.SKU_ID.map(master.Replaces_SKU).map(prices)).fillna(final.Product_Family.map(family_price))
    for e in events.itertuples():
        if e.Start_Date>'2026-10' and e.Event_Type=='Price Change':
            import re
            pct=float(re.search(r'([\d.]+)%',e.Description).group(1))
            final.loc[final.Date>=e.Start_Date,'Planning_Price']*=1+pct/100
    require(np.isfinite(final.Planning_Price).all() and final.Planning_Price.gt(0).all(),'Invalid planning price')
    final['Planning_Revenue']=final.P50*final.Planning_Price
    final.to_parquet(out/'forecast.parquet',index=False)
    return {**challenger,'selected_model':winner,'holdout':metric(hold,'Forecast'),'coverage_80':float(hold.Demand.between(hold.P10,hold.P90).mean()),'forecast_units':int(final.P50.sum())}
