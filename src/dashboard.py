"""Export the published pipeline outputs into the static HTML dashboard.

Run after run.py:  python dashboard.py   then open dashboard/index.html in a browser.
Every number on the page is computed from the files in outputs/; nothing is typed in by hand.
"""
from datetime import datetime, timezone
from pathlib import Path
import json
import os
import re
import tempfile

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT / 'dashboard'
KEY4 = ['SKU_ID', 'Region', 'Sales_Channel', 'Customer_Name']
DIMS = [('family', 'Product_Family'), ('sku', 'SKU_ID'), ('region', 'Region'),
        ('channel', 'Sales_Channel'), ('customer', 'Customer_Name')]


def num(value, digits=0):
    """JSON-friendly number: None for missing, int when integral."""
    if isinstance(value, str):
        value = pd.to_numeric(value, errors='coerce') if value.strip() else None
    if value is None or pd.isna(value):
        return None
    value = round(float(value), digits)
    return int(value) if value.is_integer() else value


def months(first, last):
    return pd.period_range(first, last, freq='M').astype(str).tolist()


def sensitivity(history, macro, indicator):
    """Family demand sensitivity to an indicator level, estimated on a fixed 2023+ assortment."""
    panel = history.pivot_table(index='Date', columns=['SKU_ID', 'Region'], values='Demand', aggfunc='sum').loc['2023-01':]
    fixed = panel.columns[panel.notna().mean() > .9]
    family = history.drop_duplicates('SKU_ID').set_index('SKU_ID').Product_Family.reindex(fixed.get_level_values(0)).to_numpy()
    totals = panel[fixed].T.groupby(family).sum().T
    series = macro.set_index('Date')[indicator]
    out = {}
    for fam in totals:
        y = np.log(totals[fam].rolling(3).mean().where(lambda v: v > 0))
        best = None
        for lag in range(7):
            x = series.reindex(totals.index).shift(lag)
            ok = (x.notna() & y.notna()).to_numpy()
            if ok.sum() < 24 or x[ok].std() == 0:
                continue
            t = np.arange(ok.sum())
            yr = y[ok] - np.polyval(np.polyfit(t, y[ok], 1), t)
            xr = x[ok] - np.polyval(np.polyfit(t, x[ok], 1), t)
            r = float(np.corrcoef(xr, yr)[0, 1])
            if best is None or abs(r) > abs(best[1]):
                best = (lag, r, float(np.polyfit(xr, yr, 1)[0]))
        if best:
            out[fam] = {'lag': best[0], 'r': round(best[1], 3), 'effect': round(100 * best[2], 3),
                        'applied': abs(best[1]) >= .3}
    return out


def plotly_js():
    try:
        from plotly.offline import get_plotlyjs
    except ImportError as error:
        raise SystemExit('The dashboard needs the plotly package for its chart library: pip install -r requirements.txt') from error
    return get_plotlyjs()


def write_atomic(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile('w', dir=path.parent, delete=False, suffix='.tmp', encoding='utf-8') as tmp:
        tmp.write(text)
    os.replace(tmp.name, path)


def build_data(build):
    def read(name):
        path = build / name
        return pd.read_parquet(path) if path.suffix == '.parquet' else pd.read_csv(path, keep_default_na=False)

    manifest = json.loads((build / 'manifest.json').read_text(encoding='utf-8'))
    history, future, hold = read('history.parquet'), read('forecast.parquet'), read('holdout.parquet')
    future = future.assign(P90_Value=future.P90 * future.Planning_Price)
    flags, master, quality = read('anomalies.parquet'), read('master.csv'), read('quality.csv')
    ledger, calendar, macro = read('inventory_stockouts.csv'), read('events_calendar.csv'), read('macro.csv')

    hist_months = months(history.Date.min(), history.Date.max())
    fc_months = months(future.Date.min(), future.Date.max())
    ho_months = months(hold.Date.min(), hold.Date.max())
    origins = hold.Origin.unique()
    if len(origins) != 1:
        raise ValueError('The dashboard expects one fixed backtest origin')
    if not (hold.Horizon == hold.Date.map({m: i + 1 for i, m in enumerate(ho_months)})).all():
        raise ValueError('Backtest horizon does not follow the delivery month')

    # Dimension dictionaries and the series index (one series = SKU, region, channel and customer).
    family_of = master.set_index('SKU_ID').Product_Family
    for frame in (history, future, hold):
        family_of = pd.concat([family_of, frame.drop_duplicates('SKU_ID').set_index('SKU_ID').Product_Family])
    family_of = family_of[~family_of.index.duplicated()]
    series = pd.concat([f[KEY4] for f in (history, future, hold)]).drop_duplicates()
    series = series.assign(Product_Family=series.SKU_ID.map(family_of)).sort_values(['Product_Family'] + KEY4)
    dims = {name: sorted(series[col].unique()) for name, col in DIMS}
    code = {name: {v: i for i, v in enumerate(dims[name])} for name, _ in DIMS}
    series = series.reset_index(drop=True)
    sid = {tuple(r): i for i, r in enumerate(series[KEY4].itertuples(index=False))}
    S = len(series)

    def cells(frame, month_list):
        s = np.array([sid[t] for t in frame[KEY4].itertuples(index=False)])
        t = frame.Date.map({m: i for i, m in enumerate(month_list)}).to_numpy()
        index = s * len(month_list) + t
        if len(np.unique(index)) != len(index):
            raise ValueError('Duplicate series-month cells')
        return index

    def grid(frame, month_list, column, digits=0):
        out = np.full(S * len(month_list), np.nan)
        out[cells(frame, month_list)] = frame[column].to_numpy(dtype=float)
        return [num(v, digits) for v in out]

    hi = cells(history, hist_months)
    shipped = history.Units_Sold.to_numpy(dtype=float)
    demand = history.Demand.to_numpy(dtype=float)
    differs = ~((shipped == demand) | (np.isnan(shipped) & np.isnan(demand)))
    restored = history.Undocumented_Stockout_Factor.notna().to_numpy()

    # Stockout ledger rows sit on the history row with the same delivery month, SKU and region.
    position = history[['Date', 'SKU_ID', 'Region']].assign(cell=hi)
    stock = ledger.merge(position, on=['Date', 'SKU_ID', 'Region'], how='inner', validate='1:1')
    if len(stock) != len(ledger):
        raise ValueError('Every stockout ledger row should match a cleaned history row')
    reasons = sorted(stock.Reason.unique())

    # Anomaly register: link to a series where the cleaned key exists, else keep it file-level (-1).
    keyed = [sid.get(t, -1) for t in flags[KEY4].itertuples(index=False)]
    month_index = {m: i for i, m in enumerate(hist_months)}
    lookups = {c: sorted(flags[c].unique()) for c in ['Type', 'Reason', 'Action', 'Calendar_events']}
    ids = flags.Record_ID.astype(str)
    numeric_ids = ids.str.fullmatch(r'CEL-\d{7}').all()

    methods = [m for m in read('scores.csv').query('Origin == @origins[0]').Model if m in hold.columns and m != 'P50']
    selected = manifest['selected_model']
    if not (hold.Forecast == hold.P50).all():
        raise ValueError('Backtest forecast should equal its P50')

    sku = master.set_index('SKU_ID').reindex(dims['sku'])
    sku['Product_Family'] = sku.index.map(family_of)
    patterns = read('series.csv').set_index(['SKU_ID', 'Region'])
    pattern_rows = patterns.reindex(list(zip(series.SKU_ID, series.Region)))
    classes = sorted(patterns.Demand_class.unique())

    q = quality.set_index(['File', 'Issue']).Affected
    raw = manifest['input_rows']['train']
    steps = [('Raw ERP lines', raw, 'absolute'),
             ('Repeated ERP loads removed', -int(q.get(('train', 'Repeated ERP load'), 0)), 'relative'),
             ('Unresolved keys quarantined', -int(q.get(('train', 'Unresolved key'), 0)), 'relative'),
             ('Ledger-only stockout rows added', int(q.get(('inventory_stockouts', 'No matching cleaned ERP key'), 0)), 'relative')]
    other = manifest['clean_rows'] - sum(v for _, v, _ in steps)
    if other:
        steps.append(('Other key merges', other, 'relative'))
    steps += [('Clean monthly rows', manifest['clean_rows'], 'total'),
              ('Rows without a usable target', manifest['scorable_history'] - manifest['clean_rows'], 'relative'),
              ('Rows with usable demand', manifest['scorable_history'], 'total')]
    profile = read('profile.csv')
    distinct = []
    for col in ['Date', 'SKU_ID', 'Region', 'Sales_Channel', 'Customer_Name', 'Product_Family']:
        before = profile[(profile.File == 'train') & (profile.Column == col)]
        if len(before):
            distinct.append({'column': col, 'before': int(before.Distinct.iloc[0]), 'after': int(history[col].nunique())})

    drivers = read('drivers.csv')
    driver_data = {}
    for (fam, period), part in drivers.groupby(['Product_Family', 'Period']):
        table = part.pivot(index='Indicator', columns='Lag', values='Correlation')
        driver_data.setdefault(fam, {})[period] = {'indicators': list(table.index), 'lags': [int(c) for c in table.columns],
                                                   'r': [[num(v, 3) for v in row] for row in table.to_numpy()]}
    indicators = [c for c in macro.columns if c != 'Date']

    data = {
        'meta': {
            'build': build.name, 'generated': datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC'),
            'hist_months': hist_months, 'fc_months': fc_months, 'ho_months': ho_months, 'origin': origins[0],
            'selected_model': selected, 'methods': methods, 'manifest': manifest,
            'record_prefix': 'CEL-' if numeric_ids else '',
            # Correlation windows used by run.drivers(): Early = through 2022-12, Recent = 2023-01 onward.
            'driver_periods': {'Early': 'to Dec 2022', 'Recent': 'Jan 2023 on'},
            'files': sorted([p.name, p.stat().st_size] for p in build.iterdir() if p.is_file()),
        },
        'dims': dims,
        'skus': {
            'family': [code['family'][f] for f in sku.Product_Family],
            'desc': sku.SKU_Description.fillna('').tolist(), 'status': sku.Lifecycle_Status.fillna('').tolist(),
            'launch': sku.Launch_Date.fillna('').tolist(), 'eol': sku.EOL_Date.fillna('').tolist(),
            'replaces': sku.Replaces_SKU.fillna('').tolist(), 'powertrain': sku.Powertrain_Application.fillna('').tolist(),
        },
        'series': {
            'sku': [code['sku'][v] for v in series.SKU_ID], 'region': [code['region'][v] for v in series.Region],
            'channel': [code['channel'][v] for v in series.Sales_Channel], 'customer': [code['customer'][v] for v in series.Customer_Name],
            'pattern': [classes.index(c) if isinstance(c, str) else -1 for c in pattern_rows.Demand_class],
            'adi': [num(v, 2) for v in pattern_rows.ADI], 'cv2': [num(v, 2) for v in pattern_rows.CV_squared],
        },
        'classes': classes,
        'hist': {
            'd': grid(history, hist_months, 'Demand', 2),
            'r': grid(history, hist_months, 'Revenue_USD', 0),
            'ship': [[int(c), num(v, 2)] for c, v in zip(hi[differs], shipped[differs])],
            'restored': [int(c) for c in hi[restored]],
        },
        'fc': {k: grid(future, fc_months, c, d) for k, c, d in
               [('p10', 'P10', 1), ('p50', 'P50', 1), ('p90', 'P90', 1), ('rev', 'Planning_Revenue', 0),
                ('v90', 'P90_Value', 0)]},
        'ho': {k: grid(hold, ho_months, c, 1) for k, c in [('y', 'Demand'), ('f', 'Forecast'), ('p10', 'P10'), ('p90', 'P90')]},
        'ho_methods': {m: grid(hold, ho_months, m, 1) for m in methods if m != selected},
        'stock': {'cell': stock.cell.tolist(), 'req': stock.Requested_Units.tolist(), 'ship': stock.Shipped_Units.tolist(),
                  'back': stock.Backordered_Units.tolist(), 'lost': stock.Lost_Units.tolist(),
                  'days': stock.Stockout_Days.tolist(), 'reason': [reasons.index(r) for r in stock.Reason]},
        'stock_reasons': reasons,
        'anom': {'s': keyed, 't': [month_index.get(d, -1) for d in flags.Date],
                 'type': flags.Type.map({v: i for i, v in enumerate(lookups['Type'])}).tolist(),
                 'reason': flags.Reason.map({v: i for i, v in enumerate(lookups['Reason'])}).tolist(),
                 'action': flags.Action.map({v: i for i, v in enumerate(lookups['Action'])}).tolist(),
                 'events': flags.Calendar_events.map({v: i for i, v in enumerate(lookups['Calendar_events'])}).tolist(),
                 'id': [int(v[4:]) for v in ids] if numeric_ids else ids.tolist()},
        'anom_lookup': {k.lower(): v for k, v in lookups.items()},
        'quality': quality.to_dict('records'),
        'profile': profile.to_dict('records'),
        'waterfall': [{'label': a, 'value': int(b), 'kind': c} for a, b, c in steps],
        'distinct': distinct,
        'scores': [{k: (num(v, 5) if isinstance(v, float) else v) for k, v in r.items()} for r in read('scores.csv').to_dict('records')],
        'drivers': driver_data,
        'macro': {'months': macro.Date.tolist(), 'indicators': indicators,
                  'values': {c: [num(v, 2) for v in macro[c]] for c in indicators}},
        'sensitivity': {c: sensitivity(history, macro, c) for c in indicators},
        'events': calendar.to_dict('records'),
    }
    data['guardrails'] = guardrail_data(build, future, sid, fc_months)
    return data


def guardrail_data(build, future, sid, fc_months):
    """Hard limits, out-of-distribution flags and their holdout validation from guardrails.py, if present."""
    if not (build / 'guardrails.json').exists():
        return None
    summary = json.loads((build / 'guardrails.json').read_text(encoding='utf-8'))
    flags = pd.read_csv(build / 'guardrails.csv', keep_default_na=False)
    series_of = {(r.SKU_ID, r.Region): sid[(r.SKU_ID, r.Region, r.Sales_Channel, r.Customer_Name)]
                 for r in future[KEY4].drop_duplicates().itertuples(index=False)}
    month_of = {m: i for i, m in enumerate(fc_months)}
    from guardrails import CHECKS
    checks = list(CHECKS.values())
    if not set(flags.Check) <= set(checks):
        raise ValueError('Unknown guardrail check in guardrails.csv')
    missing = [k for k in zip(flags.SKU_ID, flags.Region) if k[0] and k not in series_of]
    if missing:
        raise ValueError(f'Guardrail flags for unknown series: {missing[:3]}')
    return {'limits': summary['hard_limits'], 'validation': summary['holdout_validation'],
            'thresholds': summary['thresholds'], 'checks': checks,
            'flags': {'s': [series_of.get(k, -1) for k in zip(flags.SKU_ID, flags.Region)],
                      't': [month_of.get(d, -1) for d in flags.Date],
                      'c': [checks.index(c) for c in flags.Check],
                      'sev': [int(v == 'severe') for v in flags.Severity],
                      'd': flags.Detail.tolist()}}


def export(build=None, site=SITE):
    build = Path(build or ROOT / 'outputs').resolve()
    if not (build / 'manifest.json').exists():
        raise SystemExit('No published build found. Run python run.py first.')
    data = build_data(build)
    try:
        from figures import draw
    except ImportError as error:
        raise SystemExit('The dashboard charts need matplotlib and seaborn: pip install -r requirements.txt') from error
    data['figures'] = draw(build, site / 'figures')
    text = json.dumps(data, separators=(',', ':'), allow_nan=False)
    write_atomic(site / 'data.js', 'window.CELERIS=' + text + ';\n')
    library = plotly_js()
    target = site / 'plotly.min.js'
    if not target.exists() or target.read_text(encoding='utf-8') != library:
        write_atomic(target, library)
    return data


if __name__ == '__main__':
    result = export()
    size = (SITE / 'data.js').stat().st_size
    print(f"Dashboard data written for {result['meta']['build']} ({size / 1e6:.1f} MB). Open {SITE / 'index.html'}")
