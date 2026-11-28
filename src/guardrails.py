"""Guardrails for the published forecast.

Two layers protect the plan.

1. Hard limits stop a build whose forecast is implausible. run.py calls them before the new build is
   published, so a failing forecast never replaces the current outputs.
2. Out-of-distribution flags mark forecast rows and series that rest on conditions the models rarely or
   never saw in training. They never change the forecast; they are written to guardrails.csv and shown in
   the dashboard's exceptions view for planner review.

Every flag is also computed at the March 2025 holdout origin, using only data available then, so
guardrails.json reports whether flagged rows really carried higher error.
"""
import json
from pathlib import Path
import warnings

import numpy as np
import pandas as pd

from cleaning import require

# Hard limits.
ROW_MULTIPLE_LIMIT = 5.0     # forecast row against the series' highest observed month (12+ months of history)
TOTAL_RANGE = (0.7, 1.3)     # 19-month portfolio total against the preceding 19 months of demand
FAMILY_RANGE = (0.5, 1.5)    # the same comparison for each product family
MACRO_MARGIN = 0.5           # an indicator may leave its historical range by at most half that range
# Review thresholds.
ABOVE_HISTORY = 1.5          # forecast row above 1.5 times the series' highest observed month
LEVEL_UP, LEVEL_DOWN = 2.0, 0.5   # series mean forecast against its mean over the last 12 months
SHORT_HISTORY = 12           # months of history below which a series is treated as new
DRIFT_REVIEW, DRIFT_SEVERE = 6, 11   # model inputs outside the training 0.5-99.5 percentile range

KEY = ['SKU_ID', 'Region']
CHECKS = {
    'inputs': 'Model inputs outside training range',
    'above': 'Forecast above series history',
    'new': 'New or short history',
    'jump_up': 'Level jump up',
    'jump_down': 'Level drop',
    'silenced': 'Recent orders, zero forecast',
    'macro': 'Macro indicator outside history',
}


def input_drift(panel, config, cutoff):
    """Count, for each forecast row, the model inputs outside the 0.5-99.5 percentile range of training rows."""
    from advanced_model import model_features, train_rows
    sample = dict(config, rows_per_origin=3000, stride=4)
    X, _, _ = train_rows(panel, cutoff, sample)
    future = model_features(panel, cutoff, config)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        low, high = np.nanpercentile(X, .5, axis=0), np.nanpercentile(X, 99.5, axis=0)
    with np.errstate(invalid='ignore'):
        return (((future < low) | (future > high)) & np.isfinite(future)).sum(-1), future.shape[-1]


def macro_flags(macro, origin, months):
    """Indicator-months in the forecast window outside the range observed through the origin."""
    past = macro.loc[:origin]
    rows = []
    for column in macro.columns:
        low, high = past[column].min(), past[column].max()
        for month in months:
            value = macro.at[month, column]
            if value < low or value > high:
                rows.append({'Date': month, 'SKU_ID': '', 'Region': '', 'Check': 'macro', 'Severity': 'review',
                             'Value': round(float(value), 2),
                             'Detail': f'{column} {value:.1f} outside its {low:.1f} to {high:.1f} history'})
    return pd.DataFrame(rows)


def forecast_flags(frame, history, master, origin, drift, inputs):
    """Row- and series-level flags for one forecast frame (P50 column) made at `origin`."""
    past = history[history.Date <= origin]
    recent = past[past.Date > str(pd.Period(origin, freq='M')-12)]
    stats = past.groupby(KEY).Demand.agg(months='count', peak='max').join(
        recent.groupby(KEY).Demand.agg(recent_mean='mean', recent_orders=lambda s: int((s > 0).sum())))
    f = frame[['Date', *KEY, 'P50', 'Inactive']].join(stats, on=KEY)
    f['drift'] = drift
    rows = []

    def add(mask, check, severity, value, detail, level='row'):
        part = f[mask]
        if level == 'series':
            part = part.drop_duplicates(KEY)
        for r, v, d in zip(part.itertuples(), value(part), detail(part)):
            rows.append({'Date': r.Date if level == 'row' else '', 'SKU_ID': r.SKU_ID, 'Region': r.Region,
                         'Check': check, 'Severity': severity, 'Value': v, 'Detail': d})

    active = ~f.Inactive
    for severity, mask in [('severe', f.drift >= DRIFT_SEVERE), ('review', (f.drift >= DRIFT_REVIEW) & (f.drift < DRIFT_SEVERE))]:
        # Only positive forecasts commit inventory; zero forecasts on dormant series are covered by 'silenced'.
        add(active & f.P50.gt(0) & mask, 'inputs', severity, lambda p: p.drift.astype(int),
            lambda p: [f'{n} of {inputs} model inputs outside the training range' for n in p.drift])
    above = active & f.months.ge(SHORT_HISTORY) & (f.P50 > ABOVE_HISTORY*f.peak)
    add(above, 'above', 'review', lambda p: p.P50.astype(int),
        lambda p: [f'forecast {a:,.0f} against a highest month of {b:,.0f}' for a, b in zip(p.P50, p.peak)])
    series = f[active].groupby(KEY).agg(mean=('P50', 'mean'), top=('P50', 'max'))
    f = f.join(series, on=KEY)
    new = active & f.months.fillna(0).lt(SHORT_HISTORY)
    add(new, 'new', 'review', lambda p: p.months.fillna(0).astype(int),
        lambda p: [f'{int(m)} months of history; the forecast leans on predecessor and peer series' for m in p.months.fillna(0)],
        'series')
    ratio = f['mean']/f.recent_mean
    eol = f.SKU_ID.map(master.EOL_Date).fillna('')
    ends = (eol != '') & (eol >= frame.Date.min()) & (eol <= frame.Date.max())
    add(active & ~new & f.recent_mean.gt(0) & ratio.gt(LEVEL_UP), 'jump_up', 'review', lambda p: (p['mean']/p.recent_mean).round(2),
        lambda p: [f'mean forecast {a:,.1f} against {b:,.1f} over the last 12 months' for a, b in zip(p['mean'], p.recent_mean)], 'series')
    add(active & ~new & f.recent_mean.ge(5) & ratio.lt(LEVEL_DOWN) & ~ends & f.top.gt(0), 'jump_down', 'review', lambda p: (p['mean']/p.recent_mean).round(2),
        lambda p: [f'mean forecast {a:,.1f} against {b:,.1f} over the last 12 months' for a, b in zip(p['mean'], p.recent_mean)], 'series')
    add(active & f.recent_orders.gt(0) & f.top.eq(0), 'silenced', 'review', lambda p: p.recent_orders.astype(int),
        lambda p: [f'{int(n)} orders in the last 12 months; every forecast month is zero' for n in p.recent_orders], 'series')
    return pd.DataFrame(rows, columns=['Date', *KEY, 'Check', 'Severity', 'Value', 'Detail']), f


def hard_limits(final, history, macro, origin):
    """Evaluate the hard limits. Returns one record per limit with the measured value."""
    window = pd.period_range(end=pd.Period(origin, freq='M'), periods=19, freq='M').astype(str)
    previous = history[history.Date.isin(window)]
    past = history[history.Date <= origin]
    stats = past.groupby(KEY).Demand.agg(months='count', peak='max')
    rows = final.join(stats, on=KEY)
    eligible = rows.months.ge(SHORT_HISTORY) & rows.peak.gt(0)
    multiple = float((rows.P50[eligible]/rows.peak[eligible]).max())
    total = float(final.P50.sum()/previous.Demand.sum())
    family = (final.groupby('Product_Family').P50.sum()/previous.groupby('Product_Family').Demand.sum())
    span = macro.loc[:origin].max()-macro.loc[:origin].min()
    future = macro.loc[final.Date.min():final.Date.max()]
    excess = float(((future-macro.loc[:origin].max()).clip(lower=0)+(macro.loc[:origin].min()-future).clip(lower=0)).div(span).max().max())
    return [
        {'limit': f'No forecast row above {ROW_MULTIPLE_LIMIT:g}x its series\' highest month (series with {SHORT_HISTORY}+ months)',
         'measured': round(multiple, 3), 'shown': f'{multiple:.2f}x', 'passed': multiple <= ROW_MULTIPLE_LIMIT},
        {'limit': f'19-month total between {TOTAL_RANGE[0]:.0%} and {TOTAL_RANGE[1]:.0%} of the preceding 19 months',
         'measured': round(total, 4), 'shown': f'{total:.1%}', 'passed': TOTAL_RANGE[0] <= total <= TOTAL_RANGE[1]},
        {'limit': f'Every family between {FAMILY_RANGE[0]:.0%} and {FAMILY_RANGE[1]:.0%} of its preceding 19 months',
         'measured': [round(float(family.min()), 4), round(float(family.max()), 4)],
         'shown': f'{family.min():.1%} to {family.max():.1%}',
         'passed': bool(family.between(*FAMILY_RANGE).all())},
        {'limit': f'Macro indicators within their history plus {MACRO_MARGIN:.0%} of its range',
         'measured': round(excess, 4), 'shown': f'{excess:.1%} of range', 'passed': excess <= MACRO_MARGIN},
    ]


def holdout_validation(hold, history, master, macro, drift, inputs):
    """Score each flag family on the March 2025 holdout, using only data available at that origin."""
    frame = hold.assign(P50=hold.Forecast)
    flags, _ = forecast_flags(frame, history, master, '2025-03', drift, inputs)
    months = sorted(hold.Date.unique())
    flags = pd.concat([flags, macro_flags(macro, '2025-03', months)], ignore_index=True)
    def score(rows):
        demand = rows.Demand.sum()
        return {'rows': int(len(rows)), 'demand_share': round(float(demand/hold.Demand.sum()), 4),
                'wape': round(float((rows.Forecast-rows.Demand).abs().sum()/demand), 4) if demand else None,
                'bias': round(float((rows.Forecast-rows.Demand).sum()/demand), 4) if demand else None}
    result = {'all rows': score(hold)}
    for check, label in CHECKS.items():
        part = flags[flags.Check == check]
        if part.empty:
            result[label] = score(hold.iloc[:0])
            continue
        if check == 'macro':
            mask = hold.Date.isin(part.Date)
        elif part.Date.eq('').all():
            mask = pd.MultiIndex.from_frame(hold[KEY]).isin(pd.MultiIndex.from_frame(part[KEY]))
        else:
            mask = pd.MultiIndex.from_frame(hold[['Date', *KEY]]).isin(pd.MultiIndex.from_frame(part[['Date', *KEY]]))
        result[label] = score(hold[mask])
    return result


def evaluate(out, settings):
    """Run every guardrail on the build in `out`. Raises when a hard limit fails."""
    from advanced_model import DemandPanel
    from train_session import load_test
    out = Path(out)
    history = pd.read_parquet(out/'history.parquet')
    final = pd.read_parquet(out/'forecast.parquet')
    hold = pd.read_parquet(out/'holdout.parquet')
    master = pd.read_csv(out/'master.csv', keep_default_na=False).set_index('SKU_ID')
    macro = pd.read_csv(out/'macro.csv').set_index('Date')
    events = pd.read_csv(out/'events_calendar.csv', keep_default_na=False)
    origin = history.Date.max()
    limits = hard_limits(final, history, macro, origin)
    failed = [l['limit'] for l in limits if not l['passed']]
    require(not failed, 'Guardrail failed: ' + '; '.join(failed))
    flags = []
    validation = None
    if settings and settings.get('members'):
        panel = DemandPanel(history, load_test(), master, events, macro)
        config = settings['members'][0]['config']
        def drift_for(frame, cutoff):
            counts, inputs = input_drift(panel, config, cutoff)
            h = panel.dates.get_indexer(frame.Date)-cutoff
            j = panel.series.get_indexer(pd.MultiIndex.from_frame(frame[KEY]))
            require(((h >= 0) & (h < counts.shape[0])).all() and (j >= 0).all(), 'Guardrail rows outside the forecast window')
            return counts[h, j], inputs
        drift, inputs = drift_for(final, len(panel.dates[panel.dates.astype(str) <= origin]))
        hold_drift, _ = drift_for(hold, panel.dates.astype(str).get_loc('2025-03')+1)
        validation = holdout_validation(hold, history, master, macro, hold_drift, inputs)
    else:
        drift, inputs = np.zeros(len(final), dtype=int), 0
    rows, _ = forecast_flags(final, history, master, origin, drift, inputs)
    flags = pd.concat([rows, macro_flags(macro, origin, sorted(final.Date.unique()))], ignore_index=True)
    flags['Check'] = flags.Check.map(CHECKS)
    flags.to_csv(out/'guardrails.csv', index=False)
    counts = flags.groupby(['Check', 'Severity']).size()
    summary = {'hard_limits': limits,
               'flags': {f'{c} ({s})': int(n) for (c, s), n in counts.items()},
               'thresholds': {'above_history': ABOVE_HISTORY, 'level_up': LEVEL_UP, 'level_down': LEVEL_DOWN,
                              'short_history_months': SHORT_HISTORY, 'inputs_review': DRIFT_REVIEW,
                              'inputs_severe': DRIFT_SEVERE, 'model_inputs': int(inputs)},
               'holdout_validation': validation}
    (out/'guardrails.json').write_text(json.dumps(summary, indent=2, allow_nan=False),encoding='utf-8')
    return {'hard_limits_passed': True, 'flag_count': int(len(flags))}


if __name__ == '__main__':
    import sys
    root = Path(__file__).resolve().parents[1]
    build = Path(sys.argv[1] if len(sys.argv) > 1 else root/'outputs').resolve()
    settings_file = root/'selected_model.json'
    settings = json.loads(settings_file.read_text(encoding='utf-8')) if settings_file.exists() else None
    print(json.dumps(evaluate(build, settings), indent=2))
    print((build/'guardrails.json').read_text(encoding='utf-8'))
