"""Normalize the supplied ERP extract and keep evidence for each cleaning decision."""
from datetime import datetime
from collections import Counter
from difflib import get_close_matches
import re
import numpy as np
import pandas as pd

KEY = ['Date', 'SKU_ID', 'Region']
DIMS = ['Product_Family', 'SKU_ID', 'Region', 'Sales_Channel', 'Customer_Name']


def require(ok, message):
    if not ok:
        raise ValueError(message)


def month(value):
    for fmt in ('%Y-%m', '%Y/%m', '%Y-%m-%d', '%m/%Y', '%m-%Y', '%b %Y', '%b-%Y'):
        try:
            return datetime.strptime(value, fmt).strftime('%Y-%m')
        except ValueError:
            pass
    return None


def clean(files, out):
    d, test, master, stock = [files[k].copy() for k in ('train', 'test', 'sku_master', 'inventory_stockouts')]
    profile = []
    issues = []
    events = []
    for name, frame in files.items():
        for col in frame:
            profile.append((name, col, len(frame), int(frame[col].eq('').sum()), frame[col].nunique()))
    pd.DataFrame(profile, columns=['File','Column','Rows','Blank','Distinct']).to_csv(out/'profile.csv', index=False)

    def count(file, rule, n, action):
        issues.append((file, rule, int(n), action))

    def flag(mask, rule, reason, action):
        rows = d.loc[mask, [c for c in ['Record_ID']+KEY+DIMS[:1]+DIMS[3:] if c in d]].copy()
        rows['Type'], rows['Reason'], rows['Action'] = rule, reason, action
        events.append(rows)
        count('train',rule,len(rows),action)

    require(not master.SKU_ID.duplicated().any(), 'Duplicate master SKU')
    require(not test.duplicated(KEY).any() and not test[KEY].eq('').any().any(), 'Invalid test keys')
    require(set(test.SKU_ID)<=set(master.SKU_ID), 'Unknown test SKU')
    require(not stock.duplicated(KEY).any(), 'Duplicate stockout keys')
    require((stock.Requested_Units+stock.Carried_In_Units-stock.Shipped_Units-stock.Backordered_Units==stock.Lost_Units).all(), 'Stockout ledger fails balance')
    master = master.set_index('SKU_ID')
    bu = master.groupby('Product_Family').Business_Unit.transform(lambda x:x.mode().iat[0])
    count('sku_master','BU conflicts with family majority', master.Business_Unit.ne(bu).sum(),'Use modal family BU')
    master.Business_Unit = bu
    master.to_csv(out/'master.csv')
    d = d.sort_values('Load_Timestamp', kind='stable')
    ties = d.drop_duplicates().duplicated(['Record_ID','Load_Timestamp'],keep=False)
    require(not ties.any(), 'Conflicting ERP versions with tied timestamp')
    old = d.duplicated('Record_ID',keep='last')
    flag(old,'Repeated ERP load','Repeated Record_ID','Retain latest load')
    d = d.loc[~old].copy()
    raw_date = d.Date.copy()
    d.Date = raw_date.map({v:month(v) for v in raw_date.unique()})
    parts = d.SKU_ID.str.strip().str.upper().str.extract(r'^([A-Z]+)[_\-]?(\d+)$')
    sku = parts[0]+'-'+parts[1].str.zfill(3)
    flag(d.SKU_ID.ne(sku),'SKU format','ERP format variant','Normalize SKU key')
    d.SKU_ID = sku
    def token(s):
        return re.sub('[^a-z0-9]', '', str(s).lower())
    for col, aliases in [('Region',{'apac':'Asia Pacific','eu':'Europe','latam':'Latin America','na':'North America','namerica':'North America','mea':'Middle East & Africa','middleeastandafrica':'Middle East & Africa'}),
                         ('Sales_Channel',{'t1distributor':'Tier-1 Distributor','oemdirect':'Direct OEM'})]:
        table = {token(v):v for v in test[col].unique()}
        table.update(aliases)
        fixed = d[col].map({v:table.get(token(v)) for v in d[col].unique()})
        flag(d[col].ne(fixed) & fixed.notna(),col+' format','Known label alias','Normalize label')
        d[col] = fixed
    vocab = {token(v):v for v in test.Customer_Name.unique()}
    mapping = {}
    for value in d.Customer_Name.unique():
        name = token(re.sub(r'\s+inc\.?$', '', value, flags=re.I))
        near = get_close_matches(name, vocab, n=2, cutoff=.89)
        mapping[value] = vocab[name] if name in vocab else vocab[near[0]] if len(near)==1 else value
    fixed = d.Customer_Name.map(mapping)
    flag(fixed.ne(d.Customer_Name),'Customer spelling','Unique close customer alias','Normalize label')
    d.Customer_Name = fixed
    invalid = ~d.Date.between('2019-01','2026-10') | d.Region.isna() | ~d.SKU_ID.isin(master.index)
    flag(invalid,'Unresolved key','Invalid period, SKU or region','Quarantine')
    d.loc[invalid].to_csv(out/'quarantine_keys.csv',index=False)
    d = d.loc[~invalid].copy()
    flag(d.Date.ne(raw_date.reindex(d.index)),'Date format','Alternate month representation','Normalize date')
    flag(d.Date.ne(d.Year.astype(str)+'-'+d.Month.astype(str).str.zfill(2)),'Calendar conflict','Year or Month disagrees','Use Date')
    d['Year'] = d.Date.str[:4].astype(int)
    d['Month'] = d.Date.str[5:].astype(int)
    for col in ['Product_Family','Business_Unit','SKU_Description']:
        fixed = d.SKU_ID.map(master[col])
        flag(fixed.ne(d[col]),col+' mismatch','SKU master disagrees','Use reconciled master')
        d[col] = fixed
    collision = d.duplicated(KEY,keep=False)
    flag(collision,'Conflicting monthly key','Distinct records on one monthly key','Quarantine all conflicting lines')
    d = d.loc[~collision].sort_values(KEY).copy()
    d['Raw_Units'] = d.Units_Sold
    u = pd.to_numeric(d.Units_Sold.astype(str).str.replace(',','',regex=False),errors='coerce')
    price = pd.to_numeric(d.Unit_Price_USD,errors='coerce')
    rev = pd.to_numeric(d.Revenue_USD,errors='coerce')
    # Vote on actual cent-denominated quotes and invoice-implied quotes.
    # Include only the current and preceding months of the same price regime.
    regime = d.Date.str[:4] + np.where(d.Date.between('2022-07','2022-12'),'-surcharge','')
    quotes = pd.DataFrame({'sku':d.SKU_ID,'regime':regime,'date':d.Date,'p':price.where(price>0).round(2)})
    invoice = quotes.assign(p=rev.where(rev>0).div(u.where(u>0)).round(2))
    keys = ['sku','regime','date']
    votes = pd.concat([quotes,invoice]).dropna().groupby(keys+['p']).size()
    levels = {}
    for (sku,segment),group in votes.groupby(level=[0,1],sort=False):
        counts = Counter()
        for date,rows in group.groupby(level='date',sort=True):
            counts.update(dict(zip(rows.index.get_level_values('p'),rows)))
            # A tied vote leaves the reference unresolved until there is more evidence.
            best = counts.most_common(2)
            if len(best)==1 or best[0][1]>best[1][1]:
                levels[(sku,segment,date)] = best[0][0]
    reference = pd.Series(pd.MultiIndex.from_frame(quotes[keys]).map(levels),index=d.index,dtype=float)
    bad_price = reference.gt(0) & ~np.isclose(price,reference,rtol=.003)
    flag(bad_price,'Price discrepancy','SKU price differs from available regime consensus','Use consensus quote')
    price = price.mask(bad_price,reference)
    implied = rev.div(price.where(price>0))
    exact = implied.ge(0) & implied.sub(implied.round()).abs().lt(.005)
    scaled = (u/implied).round(3).isin([10,100,1000])
    repair = exact & (u.isna() | scaled)
    flag(repair,'Quantity recovered','Invoice supports integer quantity','Use revenue / reference price')
    u = u.mask(repair,implied.round())
    ambiguous = u.lt(0) | u.isna()
    flag(ambiguous,'Unresolved quantity','Missing or negative quantity','Exclude target unless ledger supplies it')
    u = u.mask(ambiguous)
    flag(u.notna() & ~np.isclose(rev,u*price,atol=.02),'Revenue mismatch','Value differs from units times verified price','Recompute revenue')
    d['Units_Sold'],d['Unit_Price_USD'] = u,price
    d = d.merge(stock[KEY+['Requested_Units','Shipped_Units','Lost_Units','Reason']],on=KEY,how='left',validate='1:1')
    carry = stock.loc[stock.Backordered_Units.gt(0),KEY+['Backordered_Units']].copy()
    carry.Date = (pd.PeriodIndex(carry.Date,freq='M')+1).astype(str)
    d = d.merge(carry,on=KEY,how='left',validate='1:1')
    observed = d.Requested_Units.notna()
    flag(observed,'Documented stockout','Inventory ledger records customer requests','Use requested units')
    d.Units_Sold = d.Shipped_Units.combine_first(d.Units_Sold)
    d['Revenue_USD'] = (d.Units_Sold*d.Unit_Price_USD).round(2)
    residual = d.Units_Sold-d.Backordered_Units.fillna(0)
    flag(~observed & d.Backordered_Units.gt(0),'Backorder carry-in','Prior ledger lists deferred units','Subtract from next shipments; quarantine negative residual')
    d['Demand'] = d.Requested_Units.combine_first(residual.where(residual>=0))
    # The stockout ledger is incomplete. Inside a calendar supply constraint, undocumented
    # positive shipments are scaled by the documented requested/shipped ratio for that
    # family-month, so history reflects unconstrained demand rather than allocations.
    constrained = pd.Series(False, index=d.index)
    for e in files['events_calendar'].itertuples():
        if e.Event_Type=='Supply Constraint' and e.Scope_Type=='Product_Family':
            constrained |= d.Product_Family.eq(e.Scope_Value) & d.Date.between(e.Start_Date[:7], e.End_Date[:7] or '9999-12')
    documented = constrained & observed & d.Shipped_Units.gt(0)
    shipped = d.Shipped_Units.where(documented).groupby([d.Product_Family,d.Date]).sum()
    requested = d.Requested_Units.where(documented).groupby([d.Product_Family,d.Date]).sum()
    ratio = (requested/shipped.where(shipped>0)).dropna()
    overall = d.Requested_Units[documented].sum()/max(d.Shipped_Units[documented].sum(),1)
    factor = pd.Series(pd.MultiIndex.from_arrays([d.Product_Family,d.Date]).map(ratio),index=d.index,dtype=float).fillna(overall).clip(1,3)
    estimate = constrained & ~observed & d.Backordered_Units.fillna(0).eq(0) & d.Demand.gt(0)
    flag(estimate,'Probable undocumented stockout','Shipment inside a supply-constraint event without a ledger entry',
         'Scale by documented requested/shipped ratio for the family-month')
    d['Undocumented_Stockout_Factor'] = factor.where(estimate)
    d.loc[estimate,'Demand'] = (d.Demand*factor).round()[estimate]
    count('inventory_stockouts','No matching cleaned ERP key',len(stock)-observed.sum(),'Ledger-only observation retained separately')
    # Ledger requests remain direct observations even when the ERP row is missing.
    orphan = stock.merge(d[KEY],on=KEY,how='left',indicator=True).query('_merge=="left_only"').copy()
    if len(orphan):
        orphan['Demand'],orphan['Units_Sold'] = orphan.Requested_Units,orphan.Shipped_Units
        orphan['Product_Family'] = orphan.SKU_ID.map(master.Product_Family)
        orphan['Customer_Name'],orphan['Sales_Channel'] = 'Unknown','Unknown'
        d = pd.concat([d,orphan[d.columns.intersection(orphan.columns)]],ignore_index=True)
    d = d.sort_values(KEY).reset_index(drop=True)
    d['Year'] = d.Date.str[:4].astype(int)
    d['Month'] = d.Date.str[5:].astype(int)
    launch = d.SKU_ID.map(master.Launch_Date)
    end = d.SKU_ID.map(master.EOL_Date)
    conflict = ((d.Date<launch) | (end.ne('') & d.Date.gt(end))) & d.Demand.gt(0)
    flag(conflict,'Lifecycle conflict','Observed positive units outside master dates','Retain history for review')
    groups = d.groupby(['SKU_ID','Region'])
    last_customer = groups.Customer_Name.shift()
    flag(last_customer.notna() & last_customer.ne('Unknown') & d.Customer_Name.ne('Unknown') & last_customer.ne(d.Customer_Name),'Customer change','Account differs from prior observation','Retain account history')
    pos = d.Demand.where(d.Demand>0)
    median = pos.groupby([d.SKU_ID,d.Region]).transform(lambda x:x.shift().rolling(24,min_periods=5).median())
    outlier = d.Demand.gt(4*median)
    flag(outlier,'Unusual order','Above four times prior rolling positive median','Retain; inspect business context')
    count('train','Internal missing months',int((groups.Date.transform('max').groupby([d.SKU_ID,d.Region]).first().map(pd.Period).map(lambda x:x.ordinal) - groups.Date.min().map(pd.Period).map(lambda x:x.ordinal)+1-groups.size()).sum()),'Missing observations stay unknown')
    # The announcement explicitly precedes a large January increase. Flag a plausible
    # pre-buy only if the observed December order exceeds the series' recent norm.
    announced_price = d.Date.eq('2022-12') & d.Demand.gt(1.5*median)
    flag(announced_price,'Possible early buying','December demand above 150% of prior positive median after November price announcement','Retain; check January orders')
    macro = files['macro_indicators'].copy()
    indicators = list(macro.columns[3:])
    for col in indicators:
        macro[col]=pd.to_numeric(macro[col],errors='coerce')
    count('macro_indicators','Duplicate month',macro.Date.duplicated().sum(),'Median of conflicting observations')
    macro=macro.groupby('Date')[indicators].median().sort_index()
    scale=macro.ISM_Manufacturing_PMI.lt(10)
    macro.loc[scale,'ISM_Manufacturing_PMI']*=10
    count('macro_indicators','PMI decimal shift',scale.sum(),'Rescale by 10')
    scale=(macro.index<'2020-01') & macro.Auto_Production_YoY_Pct.abs().lt(.1)
    macro.loc[scale,'Auto_Production_YoY_Pct']*=100
    count('macro_indicators','2019 growth scale',scale.sum(),'Treat 2019 fractional series as percent')
    count('macro_indicators','Rows with missing indicators',macro.isna().any(axis=1).sum(),'Forward-fill from earlier months')
    macro=macro.ffill()
    macro.to_csv(out/'macro.csv')
    # Detect changes between two contiguous one-year windows for planning review.
    panel=d.pivot(index='Date',columns=['SKU_ID','Region'],values='Demand')
    annual=panel.rolling(12,min_periods=10).mean()
    share=panel.gt(0).where(panel.notna()).rolling(12,min_periods=10).mean()
    lookups=pd.MultiIndex.from_frame(d[KEY])
    def align(matrix):
        values=matrix.stack(['SKU_ID','Region'],future_stack=True)
        return pd.Series(values.reindex(lookups).to_numpy(),index=d.index)
    candidates=[
        ('Potential account loss',annual.eq(0) & annual.shift(12).gt(5),'No observed orders in recent window after prior activity'),
        ('Order frequency change',(share-share.shift(12)).abs().ge(.40),'Positive-order frequency changed by at least 40 percentage points'),
        ('Run-rate change',(annual>1.75*annual.shift(12)) & annual.shift(12).gt(5),'Recent average exceeds 175% of previous annual average')]
    for rule,mask,why in candidates:
        flag(align(mask & ~mask.shift(1,fill_value=False)).fillna(False).astype(bool),rule,why,'Review first crossing; retain observations')
    a=pd.concat(events,ignore_index=True)
    # Attach canonical dimensions to the register whenever the line survived cleaning.
    canon=d.dropna(subset=['Record_ID']).set_index('Record_ID')
    for col in set(KEY+DIMS):
        a[col]=a.Record_ID.map(canon[col]).combine_first(a[col])
    a['Calendar_events']=''
    for event in files['events_calendar'].itertuples():
        period=a.Date.fillna('').between(event.Start_Date[:7],event.End_Date[:7] or '9999-12')
        scope={'Region':'Region','Product_Family':'Product_Family','Channel':'Sales_Channel'}
        if event.Scope_Type in scope:
            period &= a[scope[event.Scope_Type]].eq(event.Scope_Value)
        elif event.Scope_Type=='Customer':
            customer,region=event.Scope_Value.split(' | ')
            period &= a.Customer_Name.eq(customer) & a.Region.eq(region)
        a.loc[period,'Calendar_events']+=event.Event_ID+' '
    a.loc[a.Type.eq('Possible early buying'),'Calendar_events'] += 'EV-030 EV-031'
    a.to_parquet(out/'anomalies.parquet',index=False)
    pd.DataFrame(issues,columns=['File','Issue','Affected','Action']).to_csv(out/'quality.csv',index=False)
    require(not d.duplicated(KEY).any() and d.Demand.dropna().ge(0).all(),'Invalid cleaned history')
    # Account changes and intermittent demand need calendar-aligned windows.
    panel=d.pivot(index='Date',columns=['SKU_ID','Region'],values='Demand')
    recent=panel.tail(24)
    pos=recent.where(recent>0)
    adi=recent.count().div(pos.count().replace(0,np.nan))
    cv2=(pos.std()/pos.mean())**2
    kind=np.select([pos.count()==0,pos.count()<2,(adi>=1.32)&(cv2>=.49),adi>=1.32,cv2>=.49],
                   ['No recent orders','Limited history','Lumpy','Intermittent','Erratic'],default='Smooth')
    features=pd.DataFrame({'Observed_24m':recent.count(),'Zero_months_24m':recent.eq(0).sum(),'ADI':adi,'CV_squared':cv2,'Demand_class':kind})
    features.to_csv(out/'series.csv')
    d.to_parquet(out/'history.parquet',index=False)
    return d,master,macro
