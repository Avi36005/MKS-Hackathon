"""Customer disruption events from events_calendar.csv applied to direct-model forecasts.

A known customer shutdown or strike inside the forecast window is something the
tree models cannot learn from one past instance. The size of the effect is estimated
from disruption events that ended before the forecast origin: demand in the event months
for that customer and region relative to the median of the six months before the event.
Without a completed analog the forecast is left unchanged.
"""
import numpy as np
import pandas as pd

DISRUPTION = r'shutdown|strike|retool|closure|outage'


def _months(event):
    first = pd.Period(str(event.Start_Date)[:7], freq='M')
    last = pd.Period(str(event.End_Date)[:7], freq='M') if isinstance(event.End_Date, str) and event.End_Date else first
    return [str(p) for p in pd.period_range(first, last, freq='M')]


def disruptions(events):
    e = events[events.Scope_Type.eq('Customer') & events.Description.str.contains(DISRUPTION, case=False, regex=True)]
    out = []
    for row in e.itertuples():
        customer, region = [part.strip() for part in row.Scope_Value.split('|')]
        out.append((customer, region, _months(row), row.Event_ID))
    return out


def analog_ratio(history, events, origin):
    """Mean event-month demand ratio over disruptions completed by origin (YYYY-MM)."""
    ratios = []
    for customer, region, months, _ in disruptions(events):
        if months[-1] > origin:
            continue
        cr = history[history.Customer_Name.eq(customer) & history.Region.eq(region)].groupby('Date').Demand.sum()
        before = [str(p) for p in pd.period_range(end=pd.Period(months[0], freq='M')-1, periods=6, freq='M')]
        base = cr.reindex(before).median()
        during = cr.reindex(months).mean()
        if np.isfinite(base) and base > 0 and np.isfinite(during):
            ratios.append(float(np.clip(during/base, 0, 1)))
    return float(np.mean(ratios)) if ratios else None


STEP = r'permanent|capacity increase'


def steps(events):
    """Open-ended customer capacity events: (customer, region, start month, event id)."""
    e = events[events.Scope_Type.eq('Customer') & events.End_Date.eq('')
               & events.Description.str.contains(STEP, case=False, regex=True)]
    return [(*[part.strip() for part in row.Scope_Value.split('|')], str(row.Start_Date)[:7], row.Event_ID)
            for row in e.itertuples()]


def apply_steps(frame, column, history, events, origin, min_months=6, cap=1.5):
    """Lift a customer-region's forecast to the level it has run at since a permanent capacity step.

    Trailing-median features mix months before and after the step, so the models understate the new
    level. The comparison uses whole years where possible (the last twelve post-step months against
    the first twelve forecast months), so seasonality cancels. The start month itself is skipped as
    partial, and the factor only raises forecasts, as the event describes an increase.
    """
    applied = []
    for customer, region, start, event_id in steps(events):
        if start > origin:
            continue
        post = [str(p) for p in pd.period_range(pd.Period(start, freq='M')+1, pd.Period(origin, freq='M'), freq='M')][-12:]
        if len(post) < min_months:
            continue
        hit = frame.Customer_Name.eq(customer) & frame.Region.eq(region)
        if not hit.any():
            continue
        keys = frame.loc[hit, ['SKU_ID', 'Region']].drop_duplicates()
        past = history.merge(keys, on=['SKU_ID', 'Region'])
        actual = past.loc[past.Date.isin(post), 'Demand'].sum()/len(post)
        first = sorted(frame.loc[hit, 'Date'].unique())[:len(post)]
        planned = frame.loc[hit & frame.Date.isin(first), column].sum()/len(first)
        if not (planned > 0 and actual > planned):
            continue
        factor = float(min(actual/planned, cap))
        frame.loc[hit, column] = np.rint(frame.loc[hit, column]*factor).astype(int)
        applied.append({'event': event_id, 'customer': customer, 'region': region, 'kind': 'step',
                        'post_months': len(post), 'factor': factor, 'rows': int(hit.sum())})
    return applied


def apply(frame, column, history, events, origin):
    """Cap forecasts in future disruption months at ratio x the series' pre-event level,
    then lift customer-regions running above their forecast after a permanent capacity step."""
    applied = apply_steps(frame, column, history, events, origin)
    ratio = analog_ratio(history, events, origin)
    if ratio is None:
        return applied
    for customer, region, months, event_id in disruptions(events):
        if months[0] <= origin:
            continue
        hit = frame.Customer_Name.eq(customer) & frame.Region.eq(region) & frame.Date.isin(months)
        if not hit.any():
            continue
        for _, rows in frame[hit].groupby(['SKU_ID', 'Region']):
            series = frame.SKU_ID.eq(rows.SKU_ID.iloc[0]) & frame.Region.eq(region)
            prior = frame.loc[series & frame.Date.lt(months[0]), ['Date', column]].sort_values('Date').tail(6)[column]
            base = prior.median() if len(prior) else rows[column].median()
            frame.loc[rows.index, column] = np.minimum(rows[column], np.rint(ratio*base)).astype(int)
        applied.append({'event': event_id, 'customer': customer, 'region': region,
                        'months': months, 'ratio': ratio, 'rows': int(hit.sum())})
    return applied
