from pathlib import Path
import json
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title='Celeris | Demand planning',layout='wide')
ROOT=Path(__file__).resolve().parent
BUILD=(ROOT/'outputs').resolve()
if not (BUILD/'manifest.json').exists():
    st.error('Build the planning data with python3 run.py.')
    st.stop()


@st.cache_data(show_spinner=False)
def read(build, name):
    path=build/name
    return pd.read_parquet(path) if path.suffix=='.parquet' else pd.read_csv(path,keep_default_na=False)


def data(name):
    return read(BUILD,name)


@st.cache_data(show_spinner=False)
def sensitivity(build, indicator):
    """Family demand sensitivity to an indicator level, estimated on a fixed 2023+ assortment."""
    full=read(build,'history.parquet')
    macro=read(build,'macro.csv').set_index('Date')[indicator]
    panel=full.pivot_table(index='Date',columns=['SKU_ID','Region'],values='Demand',aggfunc='sum').loc['2023-01':]
    fixed=panel.columns[panel.notna().mean()>.9]
    family=full.drop_duplicates('SKU_ID').set_index('SKU_ID').Product_Family.reindex(fixed.get_level_values(0)).to_numpy()
    totals=panel[fixed].T.groupby(family).sum().T
    rows=[]
    for fam in totals:
        y=np.log(totals[fam].rolling(3).mean().where(lambda v:v>0))
        best=None
        for lag in range(7):
            x=macro.reindex(totals.index).shift(lag)
            ok=(x.notna()&y.notna()).to_numpy()
            if ok.sum()<24 or x[ok].std()==0:
                continue
            t=np.arange(ok.sum())
            yr=y[ok]-np.polyval(np.polyfit(t,y[ok],1),t)
            xr=x[ok]-np.polyval(np.polyfit(t,x[ok],1),t)
            r=float(np.corrcoef(xr,yr)[0,1])
            if best is None or abs(r)>abs(best[1]):
                best=(lag,r,float(np.polyfit(xr,yr,1)[0]))
        if best:
            rows.append({'Product_Family':fam,'Lag (months)':best[0],'Correlation':round(best[1],2),
                         'Effect per point (%)':round(100*best[2],2)})
    effects=pd.DataFrame(rows,columns=['Product_Family','Lag (months)','Correlation','Effect per point (%)']).set_index('Product_Family')
    effects['Applied']=effects.Correlation.abs().ge(.3)
    return effects


def timeline(h, f, hist_col='Demand', future_col='P50', units='Units', bands=False):
    a=h.groupby('Date')[hist_col].sum(min_count=1).reindex(pd.period_range('2019-01','2026-10',freq='M').astype(str))
    b=f.groupby('Date')[future_col].sum(min_count=1)
    fig=go.Figure()
    if bands and len(f[['SKU_ID','Region']].drop_duplicates())==1:
        ordered=f.sort_values('Date')
        fig.add_scatter(x=ordered.Date,y=ordered.P10,mode='lines',line_width=0,showlegend=False)
        fig.add_scatter(x=ordered.Date,y=ordered.P90,mode='lines',line_width=0,fill='tonexty',fillcolor='rgba(210,122,43,.20)',name='P10–P90')
    fig.add_scatter(x=a.index,y=a,mode='lines',name='History',line_color='#326681')
    fig.add_scatter(x=b.index,y=b,mode='lines',name='Plan',line=dict(color='#b66515',dash='dash'))
    fig.add_shape(type='line',x0='2026-11-01',x1='2026-11-01',y0=0,y1=1,yref='paper',line=dict(color='#888',dash='dot',width=1))
    fig.update_layout(xaxis_type='date',yaxis_title=units,hovermode='x unified',height=340,margin=dict(l=5,r=8,t=12,b=8),legend_orientation='h')
    st.plotly_chart(fig,use_container_width=True)


manifest=json.loads((BUILD/'manifest.json').read_text())
history=data('history.parquet')
future=data('forecast.parquet')
hold=data('holdout.parquet')
filters={}
st.sidebar.title('Celeris Automobili')
PARTS={'Executive overview':'Both','Data health':'Training data','Demand explorer':'Training data',
       'Anomaly monitor':'Training data','Drivers':'Training data','Stockouts':'Training data',
       'Forecast & accuracy':'Prediction','What-if scenario':'Prediction','Procurement plan':'Prediction',
       'Lifecycle & events':'Prediction','Planner exceptions':'Prediction'}
view=st.sidebar.radio('Workspace',list(PARTS),captions=[PARTS[v] for v in PARTS])
st.sidebar.caption('Training-data views use the cleaned 2019-01 → 2026-10 history. Prediction views use the 2026-11 → 2028-05 plan. All views share the filters below.')
labels={'Product_Family':'Family','SKU_ID':'SKU','Region':'Region','Sales_Channel':'Channel','Customer_Name':'Customer'}
for col,label in labels.items():
    options=sorted(set(history[col].dropna())|set(future[col].dropna()))
    values=st.sidebar.multiselect(label,options)
    if values:
        filters[col]=values
        history=history.loc[history[col].isin(values)]
        future=future.loc[future[col].isin(values)]
        hold=hold.loc[hold[col].isin(values)]

st.title(view)
if history.empty and view in {'Demand explorer','Anomaly monitor','Drivers','Stockouts'}:
    st.info('No historical observations match these filters. Planned launches can be reviewed in Forecast & accuracy or Lifecycle & events.')
    st.stop()
if view=='Executive overview':
    c1,c2,c3=st.columns(3)
    c1.metric('19-month demand plan',f'{future.P50.sum():,.0f} units')
    c2.metric('Estimated plan revenue',f'${future.Planning_Revenue.sum()/1e6:,.1f}M')
    c3.metric('SKU–region plans',f"{len(future[['SKU_ID','Region']].drop_duplicates()):,}")
    choice=st.radio('Measure',['Requested units','Revenue (USD)'],horizontal=True)
    if choice=='Requested units':
        timeline(history,future)
    else:
        timeline(history,future,'Revenue_USD','Planning_Revenue','USD')
        st.caption('History uses reconciled shipment revenue. Plan revenue uses forecast units and estimated list prices including announced annual increases.')
    dim=st.selectbox('Forecast mix', ['Product_Family','Region','Sales_Channel'],format_func=lambda x:labels[x])
    mix=future.groupby(dim).P50.sum().sort_values()
    st.bar_chart(mix,horizontal=True,color='#326681')
    if len(mix) and mix.sum():
        st.write(f'{mix.index[-1]} accounts for {mix.iloc[-1]/mix.sum():.1%} of planned units in this selection.')
elif view=='Data health':
    st.caption('File-level audit across the complete dataset. Issue counts can overlap.')
    c1,c2,c3=st.columns(3)
    c1.metric('Raw ERP lines',f"{manifest['input_rows']['train']:,}")
    c2.metric('Clean monthly rows',f"{manifest['clean_rows']:,}")
    c3.metric('Rows with usable demand',f"{manifest['scorable_history']:,}")
    st.dataframe(data('quality.csv'),hide_index=True)
    with st.expander('Input column profiles'):
        st.dataframe(data('profile.csv'),hide_index=True)
    st.subheader('Reconciled history in selection')
    st.dataframe(history[['Date','SKU_ID','Region','Raw_Units','Units_Sold','Demand']].tail(500),hide_index=True)
elif view=='Demand explorer':
    a=history.groupby('Date')[['Units_Sold','Demand']].sum(min_count=1)
    st.line_chart(a,x_label='Requested delivery month',y_label='Units')
    st.subheader('Average observed demand by calendar month')
    st.bar_chart(history.groupby('Month').Demand.mean(),y_label='Units per observed series')
    st.metric('Recorded zero-demand months',f'{history.Demand.eq(0).sum():,}')
    st.subheader('Drill-down')
    path=['Product_Family','SKU_ID','Region','Customer_Name']
    level=st.radio('Drill level',path,horizontal=True,format_func=lambda x:labels[x])
    by=path[:path.index(level)+1]
    drill=history.assign(Zero=history.Demand.eq(0),Constrained=history.Demand.gt(history.Units_Sold)).groupby(by).agg(
        Demand=('Demand','sum'),Shipped=('Units_Sold','sum'),Months=('Date','nunique'),
        Zero_months=('Zero','sum'),Stockout_corrected_months=('Constrained','sum')).sort_values('Demand',ascending=False)
    st.dataframe(drill.head(500))
    st.caption('Narrow the sidebar filters to move down the hierarchy: family, then SKU, region and customer. Demand above shipments marks months corrected for stockouts.')
    keys=history[['SKU_ID','Region']].drop_duplicates()
    st.subheader('Ordering patterns and product lifecycle')
    detail=keys.merge(data('series.csv'),on=['SKU_ID','Region']).merge(data('master.csv')[['SKU_ID','Lifecycle_Status','Launch_Date','EOL_Date']],on='SKU_ID')
    st.caption('Ordering patterns use the last 24 historical months. ADI is the average interval between positive orders. CV squared measures variability in positive order size.')
    st.dataframe(detail,hide_index=True)
elif view=='Anomaly monitor':
    flags=data('anomalies.parquet')
    # Include raw-key errors when unfiltered; use normalized record identities where available.
    if filters:
        flags=flags[flags.Record_ID.isin(history.Record_ID.dropna())]
    kind=st.selectbox('Issue type',sorted(flags.Type.unique()),index=list(sorted(flags.Type.unique())).index('Unusual order') if 'Unusual order' in flags.Type.values else 0)
    subset=flags[flags.Type==kind]
    flagged=history.merge(subset[['Record_ID']].dropna().drop_duplicates(),on='Record_ID')
    amounts=history.groupby('Date').Demand.sum(min_count=1)
    months=flagged.groupby('Date').size()
    fig=go.Figure(go.Scatter(x=amounts.index,y=amounts,name='Historical demand',mode='lines'))
    fig.add_scatter(x=months.index,y=amounts.reindex(months.index),mode='markers',name='Month with flags',customdata=months,hovertemplate='%{x} · %{customdata} flagged rows')
    fig.update_layout(yaxis_title='Selected demand (units)',height=330)
    st.plotly_chart(fig,use_container_width=True)
    st.caption(f'{len(subset):,} register entries. Markers show months with a matching cleaned record.')
    st.dataframe(subset.head(1000),hide_index=True)
    st.download_button('Download selected register',subset.to_csv(index=False),'anomalies.csv')
elif view=='Forecast & accuracy':
    timeline(history,future,bands=True)
    st.caption('Select one SKU and region to see its empirical P10–P90 range. Aggregate plans sum the submitted point forecasts.')
    st.subheader('Held-out forecast performance')
    total=hold.Demand.sum()
    c1,c2,c3=st.columns(3)
    c1.metric('WAPE',f'{hold.Absolute_Error.sum()/total:.1%}' if total else '—')
    c2.metric('Signed bias',f'{hold.Error.sum()/total:+.1%}' if total else '—')
    c3.metric('P10–P90 coverage',f'{hold.Demand.between(hold.P10,hold.P90).mean():.1%}' if len(hold) else '—')
    dim=st.radio('Breakdown',['Product_Family','Region','Horizon'],horizontal=True)
    scores=hold.groupby(dim)[['Demand','Forecast','Absolute_Error','Error']].sum()
    scores['WAPE (%)']=100*scores.Absolute_Error/scores.Demand.where(scores.Demand>0)
    scores['Bias (%)']=100*scores.Error/scores.Demand.where(scores.Demand>0)
    st.dataframe(scores[['Demand','Forecast','WAPE (%)','Bias (%)']].round(2))
    with st.expander('Model comparison across all series'):
        st.dataframe(data('scores.csv'),hide_index=True)
    st.download_button('Download filtered forecast',future[['Date','SKU_ID','Region','P10','P50','P90']].to_csv(index=False),'forecast.csv')
elif view=='Drivers':
    st.caption('Family-level correlations between monthly changes in average observed demand and earlier indicator changes. Coverage and assortment can move these estimates. Correlation alone cannot establish causality.')
    drivers=data('drivers.csv')
    fam=st.selectbox('Demand family',sorted(history.Product_Family.unique()))
    window=st.radio('History window',['Early','Recent'],horizontal=True)
    table=drivers[(drivers.Product_Family==fam)&(drivers.Period==window)].pivot(index='Indicator',columns='Lag',values='Correlation')
    fig=go.Figure(go.Heatmap(z=table.to_numpy(),x=table.columns,y=table.index,zmin=-1,zmax=1,colorscale='RdBu',reversescale=True))
    fig.update_layout(xaxis_title='Indicator lead (months)',margin=dict(l=10,t=10))
    st.plotly_chart(fig,use_container_width=True)
    st.subheader('Observed demand by powertrain application')
    applications=data('master.csv')[['SKU_ID','Powertrain_Application']]
    mix=history.merge(applications,on='SKU_ID',validate='m:1').groupby(['Date','Powertrain_Application']).Demand.sum().unstack()
    st.line_chart(mix,y_label='Observed demand (units)')
elif view=='Lifecycle & events':
    master=data('master.csv')
    ids=set(history.SKU_ID)|set(future.SKU_ID)
    st.dataframe(master[master.SKU_ID.isin(ids)&master.Lifecycle_Status.ne('Active')],hide_index=True)
    st.subheader('Scheduled events in the forecast window')
    cal=data('events_calendar.csv')
    active=cal[(cal.Start_Date.str[:7]<='2028-05') & ((cal.End_Date=='')|(cal.End_Date.str[:7]>='2026-11'))]
    scope={'Region':'Region','Product_Family':'Product_Family','Channel':'Sales_Channel'}
    def applies(e):
        if e.Scope_Type=='Global':
            return True
        if e.Scope_Type=='Customer':
            customer,region=e.Scope_Value.split(' | ')
            return ((future.Customer_Name==customer)&(future.Region==region)).any()
        return e.Scope_Type in scope and e.Scope_Value in set(future[scope[e.Scope_Type]])
    st.dataframe(active.loc[[applies(e) for e in active.itertuples()]],hide_index=True)
    st.caption('Use scheduled customer events when reviewing capacity. Their size is unspecified in the event calendar.')
    for e in active[active.Event_Type.eq('Customer Event') & active.Start_Date.gt('2026-10')].itertuples():
        customer,region=e.Scope_Value.split(' | ')
        affected=future[(future.Customer_Name==customer)&(future.Region==region)&future.Date.between(e.Start_Date,e.End_Date or '9999-12')]
        if len(affected):
            st.subheader(f'{customer} retooling scenario')
            reduction=st.slider('Assumed reduction in orders (%)',0,100,0)
            units=int(affected.P50.sum())
            st.write(f'{units:,} planned units fall in the event scope. A {reduction}% reduction would lower the plan by {round(units*reduction/100):,} units.')
            st.caption('Scenario assumptions apply to this view only.')
elif view=='Stockouts':
    stock=data('inventory_stockouts.csv').merge(history[['Date','SKU_ID','Region']].drop_duplicates(),on=['Date','SKU_ID','Region'])
    a,b,c=st.columns(3)
    a.metric('Documented stockout months',f'{len(stock):,}')
    b.metric('Lost units',f'{stock.Lost_Units.sum():,}')
    c.metric('Deferred units',f'{stock.Backordered_Units.sum():,}')
    st.line_chart(stock.groupby('Date')[['Requested_Units','Shipped_Units','Lost_Units']].sum(),y_label='Units')
    st.dataframe(stock.groupby('Reason')[['Requested_Units','Lost_Units','Backordered_Units']].sum().sort_values('Lost_Units',ascending=False))
elif view=='What-if scenario':
    if future.empty:
        st.info('No forecast rows match these filters.')
        st.stop()
    macro=data('macro.csv').set_index('Date')
    indicators=list(macro.columns)
    indicator=st.selectbox('Indicator',indicators,index=indicators.index('ISM_Manufacturing_PMI') if 'ISM_Manufacturing_PMI' in indicators else 0)
    shock=st.slider('Change in indicator level (points)',-10.0,10.0,-3.0,0.5)
    months=sorted(future.Date.unique())
    start=st.select_slider('Shock begins',options=months,value=months[0])
    effects=sensitivity(BUILD,indicator)
    elapsed=pd.PeriodIndex(future.Date,freq='M').asi8-pd.Period(start,freq='M').ordinal
    lag=future.Product_Family.map(effects['Lag (months)']).fillna(99).to_numpy()
    pct=future.Product_Family.map(effects['Effect per point (%)'].where(effects.Applied,0)).fillna(0).to_numpy()
    multiplier=np.where(elapsed>=lag,np.exp(pct/100*shock),1)
    scenario=future.assign(Scenario=np.rint(future.P50*multiplier),Scenario_Revenue=future.Planning_Revenue*multiplier)
    c1,c2,c3=st.columns(3)
    c1.metric('Baseline plan',f'{future.P50.sum():,.0f} units')
    c2.metric('Scenario plan',f'{scenario.Scenario.sum():,.0f} units',f'{scenario.Scenario.sum()-future.P50.sum():+,.0f}')
    c3.metric('Revenue change',f'${(scenario.Scenario_Revenue.sum()-future.Planning_Revenue.sum())/1e6:+,.2f}M')
    monthly=scenario.groupby('Date')[['P50','Scenario']].sum()
    fig=go.Figure()
    fig.add_scatter(x=monthly.index,y=monthly.P50,name='Baseline P50',line_color='#326681')
    fig.add_scatter(x=monthly.index,y=monthly.Scenario,name='Scenario',line=dict(color='#b66515',dash='dash'))
    fig.update_layout(xaxis_type='date',yaxis_title='Units',hovermode='x unified',height=340,margin=dict(l=5,r=8,t=12,b=8),legend_orientation='h')
    st.plotly_chart(fig,use_container_width=True)
    st.dataframe(effects)
    st.caption('Sensitivities use SKU-region series active in at least 90% of months since January 2023, so assortment changes do not drive them. '
               'For each family, detrended log demand (3-month average) is regressed on the detrended indicator level at the 0–6 month lag with the strongest correlation. '
               'Families with absolute correlation below 0.3 are left unchanged. A level shift moves demand from its lag onward. '
               'Correlation does not establish causality, and P10/P90 ranges are not recomputed. This view does not change the submission.')
elif view=='Procurement plan':
    if future.empty:
        st.info('No forecast rows match these filters.')
        st.stop()
    months=sorted(future.Date.unique())
    horizon=st.select_slider('Procurement horizon (months)',options=[3,6,12,19],value=6)
    window=future[future.Date.isin(months[:horizon])].assign(Buffer=lambda f:f.P90-f.P50,P90_value=lambda f:f.P90*f.Planning_Price)
    c1,c2,c3=st.columns(3)
    c1.metric('Expected demand (P50)',f'{window.P50.sum():,.0f} units')
    c2.metric('Cover to P90',f'{window.P90.sum():,.0f} units',f'{window.Buffer.sum():+,.0f} buffer')
    c3.metric('P90 purchase value',f'${window.P90_value.sum()/1e6:,.1f}M')
    level=st.radio('Plan level',['Product_Family','SKU_ID','Region'],horizontal=True,format_func=lambda x:labels[x])
    plan=window.groupby(level)[['P50','P90','Buffer','P90_value']].sum().sort_values('P90',ascending=False)
    st.dataframe(plan.round(0))
    st.bar_chart(window.groupby('Date')[['P50','Buffer']].sum(),y_label='Units',color=['#326681','#b66515'])
    st.caption('Quantities cover each SKU-region month at its P90. Summing row-level P90 values is conservative: the P90 of a total is lower because individual series rarely peak together.')
    st.download_button('Download procurement plan',window[['Date','SKU_ID','Region','P50','P90','Buffer','Planning_Price','P90_value']].to_csv(index=False),'procurement_plan.csv')
else:
    st.caption('Rank plans by upside exposure. The gap is a per-series planning scenario in units.')
    ranked=future.assign(Upside=future.P90-future.P50).sort_values('Upside',ascending=False)
    st.dataframe(ranked[['Date','SKU_ID','Region','Customer_Name','P50','P90','Upside']].head(250),hide_index=True)
    st.download_button('Download exceptions',ranked[['Date','SKU_ID','Region','P50','P90','Upside']].to_csv(index=False),'exceptions.csv')
