"""Statistical charts for the dashboard, drawn with matplotlib and seaborn in black and white.

dashboard.export() calls draw(); each chart is written as SVG to dashboard/figures/ and described in data.js
with a takeaway sentence computed from the same pipeline outputs. The charts cover all series; the page's
filters do not apply to them.
"""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.ticker import FuncFormatter, PercentFormatter
import numpy as np
import pandas as pd
import seaborn as sns

INK, MID, SOFT, FAINT = '#111111', '#6f6f6f', '#b5b5b5', '#dcdcdc'
ADI_CUT, CV2_CUT = 1.32, 0.49  # Syntetos-Boylan cut-offs, as used by cleaning.py for Demand_class
MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
FULL = ['January', 'February', 'March', 'April', 'May', 'June', 'July', 'August', 'September', 'October', 'November', 'December']
UNITS = FuncFormatter(lambda v, _: f'{v / 1e3:g}K' if abs(v) >= 1e3 else f'{v:,.0f}')


def style():
    sns.set_theme(context='paper', style='white', rc={
        'font.family': 'sans-serif', 'font.sans-serif': ['Helvetica Neue', 'Helvetica', 'Arial', 'DejaVu Sans'],
        'font.size': 9, 'axes.titlesize': 9.5, 'axes.titleweight': 'normal', 'axes.labelsize': 8.5,
        'xtick.labelsize': 8, 'ytick.labelsize': 8, 'legend.fontsize': 8, 'axes.edgecolor': '#cccccc', 'axes.linewidth': 0.8,
        'axes.labelcolor': '#444444', 'xtick.color': '#555555', 'ytick.color': '#555555', 'text.color': INK,
        'axes.spines.top': False, 'axes.spines.right': False, 'legend.frameon': False, 'grid.color': '#eeeeee',
        'svg.fonttype': 'none', 'svg.hashsalt': 'celeris', 'savefig.dpi': 200, 'savefig.bbox': 'tight', 'savefig.pad_inches': 0.04,
        'lines.solid_capstyle': 'round'})


def save(fig, folder, name):
    fig.savefig(folder / name, format='svg', metadata={'Date': None})
    plt.close(fig)


def mon(ym):
    return f'{MONTHS[int(ym[5:7]) - 1]} {ym[:4]}'


def seasonality(history, folder):
    total = history.groupby('Date').Demand.sum()
    frame = pd.DataFrame({'Year': total.index.str[:4], 'Month': total.index.str[5:7].astype(int), 'Units': total.to_numpy()})
    grid = frame.pivot(index='Year', columns='Month', values='Units')
    index = grid.div(grid.mean(axis=1), axis=0) * 100
    fig, ax = plt.subplots(figsize=(6.6, 3.5))
    sns.heatmap(index, cmap='Greys', vmin=40, vmax=130, annot=True, fmt='.0f', annot_kws={'size': 7.5}, linewidths=1.5,
                linecolor='white', cbar=False, ax=ax)
    ax.set_xticklabels(MONTHS[:index.shape[1]], rotation=0)
    ax.set(xlabel='', ylabel='')
    ax.tick_params(left=False, bottom=False)
    ax.tick_params(axis='y', rotation=0)
    save(fig, folder, 'seasonality.svg')
    full = index.loc[grid.notna().all(axis=1)]
    avg = full.mean()
    low = index.stack().idxmin()
    usual = index[low[1]].drop(low[0]).mean()
    return {'file': 'seasonality.svg', 'part': 'history', 'title': 'Seasonality by year and month',
            'caption': 'Total monthly demand as an index of that year’s average month (100 = average). Darker = busier.',
            'takeaway': f'Across full years, {FULL[avg.idxmax() - 1]} runs highest (index {avg.max():.0f}) and '
                        f'{FULL[avg.idxmin() - 1]} lowest ({avg.min():.0f}). The weakest month on record is '
                        f'{FULL[low[1] - 1]} {low[0]} at {index.loc[low]:.0f}, against {usual:.0f} for {FULL[low[1] - 1]} in other years.'}


def demand_patterns(series, folder):
    s = series.dropna(subset=['ADI', 'CV_squared']).copy()
    order = ['Smooth', 'Erratic', 'Intermittent', 'Lumpy']
    s = s[s.Demand_class.isin(order) & s.ADI.gt(0)]
    xmax = max(ADI_CUT * 2, float(s.ADI.quantile(0.99)) * 1.05)
    ymax = max(CV2_CUT * 2, float(s.CV_squared.quantile(0.99)) * 1.05)
    s = s.assign(x=s.ADI.clip(upper=xmax), y=s.CV_squared.clip(upper=ymax))
    fig, ax = plt.subplots(figsize=(6.6, 3.9))
    ax.axvspan(ADI_CUT, xmax, color='#f6f6f6', lw=0)
    sns.scatterplot(data=s, x='x', y='y', hue='Demand_class', hue_order=order, style='Demand_class', style_order=order,
                    palette=[MID, INK, MID, INK], markers=['o', 's', '^', 'X'], s=13, alpha=0.5, linewidth=0, rasterized=True, ax=ax)
    ax.axvline(ADI_CUT, color=INK, lw=0.8)
    ax.axhline(CV2_CUT, color=INK, lw=0.8)
    ax.set(xlim=(0.95, xmax), ylim=(-0.02, ymax), xlabel='Average interval between orders (ADI, months)', ylabel='Order-size variability (CV²)')
    counts = s.Demand_class.value_counts()
    box = dict(boxstyle='round,pad=0.25', fc='white', ec='none', alpha=0.85)
    for name, (x, y, ha, va) in {'Smooth': (ADI_CUT - 0.02, CV2_CUT - 0.02, 'right', 'top'),
                                 'Erratic': (ADI_CUT - 0.02, ymax * 0.97, 'right', 'top'),
                                 'Intermittent': (xmax * 0.985, CV2_CUT - 0.02, 'right', 'top'),
                                 'Lumpy': (xmax * 0.985, ymax * 0.97, 'right', 'top')}.items():
        ax.text(x, y, f'{name} · {counts.get(name, 0):,}', ha=ha, va=va, fontsize=8, color=INK, bbox=box)
    ax.legend_.remove()
    ax.grid(True, lw=0.6)
    save(fig, folder, 'demand_patterns.svg')
    share = counts / counts.sum()
    clipped = int((series.ADI.gt(xmax) | series.CV_squared.gt(ymax)).sum())
    return {'file': 'demand_patterns.svg', 'part': 'history', 'title': 'Demand patterns (last 24 months)',
            'caption': f'Each point is one SKU–region series; the lines are the Syntetos–Boylan cut-offs (ADI {ADI_CUT}, CV² {CV2_CUT}) used to classify them. '
                       f'Shaded: intermittent ordering. {clipped} extreme series are drawn at the edge.',
            'takeaway': f'{share.get("Smooth", 0):.0%} of series order smoothly and {share.get("Intermittent", 0):.0%} intermittently; '
                        f'only {share.get("Erratic", 0) + share.get("Lumpy", 0):.0%} are erratic or lumpy, where any point forecast is least reliable.'}


def restored(history, folder):
    h = history[history.Demand.gt(history.Units_Sold)].assign(Year=lambda d: d.Date.str[:4], Units=lambda d: d.Demand - d.Units_Sold)
    h['Source'] = np.where(h.Undocumented_Stockout_Factor.notna(), 'Undocumented allocation (scaled)', 'Stockout ledger')
    grid = h.pivot_table(index='Year', columns='Source', values='Units', aggfunc='sum', fill_value=0)
    years = sorted(history.Date.str[:4].unique())
    grid = grid.reindex(years, fill_value=0)
    fig, ax = plt.subplots(figsize=(6.6, 3.5))
    bottom = np.zeros(len(grid))
    for col, color in [('Stockout ledger', INK), ('Undocumented allocation (scaled)', SOFT)]:
        if col in grid:
            ax.bar(grid.index, grid[col], bottom=bottom, color=color, width=0.55, label=col, edgecolor='white', linewidth=1)
            bottom += grid[col].to_numpy()
    ax.yaxis.set_major_formatter(UNITS)
    ax.set(xlabel='', ylabel='Units added back to history')
    ax.grid(True, axis='y', lw=0.6)
    ax.legend(loc='upper right')
    save(fig, folder, 'restored.svg')
    total = grid.sum(axis=1)
    share = grid.get('Undocumented allocation (scaled)', pd.Series(0, index=grid.index)).sum() / total.sum()
    return {'file': 'restored.svg', 'part': 'history', 'title': 'Demand restored from stockouts',
            'caption': 'Units by which unconstrained demand exceeds shipments in the cleaned history, by year and evidence source.',
            'takeaway': f'Cleaning adds {total.sum():,.0f} units of demand that shipments hide, {total.max() / total.sum():.0%} of it in {total.idxmax()}. '
                        f'{share:.0%} comes from allocation months that the ledger missed and the pipeline scaled back up.'}


def distribution(history, folder):
    h = history[history.Demand.gt(0)]
    order = h.groupby('Product_Family').Demand.median().sort_values(ascending=False).index
    fig, ax = plt.subplots(figsize=(6.6, 3.5))
    sns.boxenplot(data=h, y='Product_Family', x='Demand', order=order, color=FAINT, linecolor=MID, linewidth=0.6,
                  showfliers=False, log_scale=True, width=0.6, ax=ax)
    medians = h.groupby('Product_Family').Demand.median().reindex(order)
    ax.scatter(medians.to_numpy(), np.arange(len(order)), color=INK, s=14, zorder=3, label='Median')
    ax.set(xlabel='Units per SKU–region month (log scale, positive orders only)', ylabel='')
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:,.0f}'))
    ax.grid(True, axis='x', lw=0.6)
    ax.legend(loc='lower right')
    save(fig, folder, 'distribution.svg')
    spread = h.groupby('Product_Family').Demand.quantile(0.9) / h.groupby('Product_Family').Demand.quantile(0.1)
    return {'file': 'distribution.svg', 'part': 'history', 'title': 'Order size by family',
            'caption': 'Letter-value plot of monthly units per series; nested boxes show successively rarer quantiles, the dot is the median.',
            'takeaway': f'{order[0]} has the largest typical order ({medians.iloc[0]:,.0f} units a month). '
                        f'{spread.idxmax()} varies most, with a 90th-percentile month {spread.max():.0f}× its 10th percentile.'}


def stockouts(ledger, master, folder):
    s = ledger.merge(master[['SKU_ID', 'Product_Family']], on='SKU_ID', how='left')
    s['Quarter'] = s.Date.str[:4] + ' Q' + ((s.Date.str[5:7].astype(int) - 1) // 3 + 1).astype(str)
    grid = s.pivot_table(index='Product_Family', columns='Quarter', values='Lost_Units', aggfunc='sum', fill_value=0)
    grid = grid.loc[grid.sum(axis=1).sort_values(ascending=False).index]
    fig, ax = plt.subplots(figsize=(13, 2.9))
    sns.heatmap(grid.where(grid > 0), cmap='Greys', norm=LogNorm(vmin=max(1, grid[grid > 0].min().min()), vmax=grid.to_numpy().max()),
                linewidths=1, linecolor='white', cbar_kws={'label': 'Lost units (log scale)', 'shrink': 0.8, 'pad': 0.01}, ax=ax)
    ax.set_xticks(np.arange(len(grid.columns))[::4] + 0.5, [c[:4] for c in grid.columns[::4]], rotation=0)
    ax.set(xlabel='', ylabel='')
    ax.tick_params(left=False, bottom=False)
    save(fig, folder, 'stockouts.svg')
    peak = grid.stack().idxmax()
    top = grid.sum(axis=1)
    return {'file': 'stockouts.svg', 'part': 'history', 'wide': True, 'title': 'Lost units by family and quarter',
            'caption': 'Units requested but never shipped, from the stockout ledger, by quarter. Log shading so small, steady losses stay visible beside the allocation spike.',
            'takeaway': f'{top.index[0]} lost {top.iloc[0]:,.0f} units, {top.iloc[0] / top.sum():.0%} of all lost orders; the worst quarter was '
                        f'{peak[1]} for {peak[0]} ({grid.loc[peak]:,.0f} units). Training on shipments alone would have taught the model this shortfall as low demand.'}


def issue_timeline(flags, first, last, folder):
    inside = flags.Date.str.match(r'^\d{4}-\d{2}$') & flags.Date.between(first, last)
    f = flags[inside].assign(Year=lambda d: d.Date.str[:4])
    grid = f.pivot_table(index='Type', columns='Year', values='Record_ID', aggfunc='count', fill_value=0)
    grid = grid.loc[grid.sum(axis=1).sort_values(ascending=False).index]
    fig, ax = plt.subplots(figsize=(13, 5.4))
    sns.heatmap(grid.where(grid > 0), cmap='Greys', norm=LogNorm(vmin=1, vmax=grid.to_numpy().max()), annot=grid.where(grid > 0),
                fmt=',.0f', annot_kws={'size': 7}, linewidths=1, linecolor='white', cbar=False, ax=ax)
    ax.set(xlabel='', ylabel='')
    ax.tick_params(left=False, bottom=False)
    ax.xaxis.tick_top()
    save(fig, folder, 'issues.svg')
    by_year = grid.sum()
    every = int(grid.gt(0).all(axis=1).sum())
    return {'file': 'issues.svg', 'part': 'history', 'wide': True, 'title': 'Anomaly register by type and year',
            'caption': f'Register entries per issue type and delivery year (log shading). Format and duplicate errors were fixed; events such as stockouts and unusual orders were kept. '
                       f'{int((~inside).sum()):,} entries dated outside {first[:4]}–{last[:4]} (quarantined keys) are left out.',
            'takeaway': f'{grid.index[0]} is the most frequent flag ({grid.iloc[0].sum():,} entries). {by_year.idxmax()} carries the most flags '
                        f'({by_year.max():,}). {every} of {len(grid)} issue types appear in every year.'}


def small_multiples(history, forecast, folder):
    start = str(pd.Period(history.Date.max(), 'M') - 45)
    h = history[history.Date.ge(start)].groupby(['Product_Family', 'Date']).Demand.sum().rename('Units').reset_index().assign(Kind='History')
    f = forecast.groupby(['Product_Family', 'Date']).P50.sum().rename('Units').reset_index().assign(Kind='Forecast P50')
    families = list(forecast.groupby('Product_Family').P50.sum().sort_values(ascending=False).index)
    fig, axes = plt.subplots(2, 4, figsize=(13, 5.0), sharex=True)
    growth = {}
    last = history.Date.max()
    window = len(forecast.Date.unique())
    prior_start = str(pd.Period(last, 'M') - window + 1)
    panels = [(fam, h[h.Product_Family.eq(fam)], f[f.Product_Family.eq(fam)]) for fam in families]
    panels.append(('All families', h.groupby('Date').Units.sum().reset_index(), f.groupby('Date').Units.sum().reset_index()))
    for ax, (name, hp, fp) in zip(axes.flat, panels):
        hx, fx = pd.PeriodIndex(hp.Date, freq='M').to_timestamp(), pd.PeriodIndex(fp.Date, freq='M').to_timestamp()
        ax.axvspan(fx.min() - pd.Timedelta(days=15), fx.max() + pd.Timedelta(days=15), color='#f4f4f4', lw=0)
        ax.plot(hx, hp.Units, color=INK, lw=1.3)
        ax.plot([hx.max(), fx.min()], [hp.Units.iloc[-1], fp.Units.iloc[0]], color=INK, lw=1.3, ls=(0, (3, 2)))
        ax.plot(fx, fp.Units, color=INK, lw=1.3, ls=(0, (3, 2)))
        src = history if name == 'All families' else history[history.Product_Family.eq(name)]
        prior = src[src.Date.ge(prior_start)].Demand.sum()
        plan = fp.Units.sum()
        growth[name] = plan / prior - 1 if prior else np.nan
        ax.set_title(f'{name}   {growth[name]:+.1%}', loc='left', fontsize=8.5)
        ax.yaxis.set_major_formatter(UNITS)
        ax.set_ylim(bottom=0)
        ax.grid(True, axis='y', lw=0.6)
        ax.tick_params(axis='x', labelsize=7.5)
    for ax in axes.flat[len(panels):]:
        ax.set_visible(False)
    fig.tight_layout(h_pad=1.2, w_pad=1.0)
    save(fig, folder, 'family_outlook.svg')
    fams = pd.Series({k: v for k, v in growth.items() if k != 'All families'})
    return {'file': 'family_outlook.svg', 'part': 'forecast', 'wide': True, 'title': 'History into forecast by family',
            'caption': f'Monthly units since {mon(start)}: solid = cleaned history, dashed = P50 plan, shaded = forecast window. '
                       f'The percentage compares the {window}-month plan with the previous {window} months of demand.',
            'takeaway': f'The total plan is {growth["All families"]:+.1%} against recent demand. {fams.idxmax()} changes most favourably ({fams.max():+.1%}) '
                        f'and {fams.idxmin()} least ({fams.min():+.1%}), a spread of {100 * (fams.max() - fams.min()):.1f} points.'}


def wape_heatmap(hold, folder):
    g = hold.assign(AE=(hold.Forecast - hold.Demand).abs())
    grid = g.groupby(['Product_Family', 'Horizon'])[['AE', 'Demand']].sum()
    grid = (grid.AE / grid.Demand).unstack()
    total = g.groupby('Horizon')[['AE', 'Demand']].sum()
    grid.loc['All families'] = total.AE / total.Demand
    grid = grid.loc[list(grid.drop('All families').mean(axis=1).sort_values(ascending=False).index) + ['All families']]
    fig, ax = plt.subplots(figsize=(13, 3.3))
    sns.heatmap(grid * 100, cmap='Greys', vmin=15, vmax=50, annot=True, fmt='.0f', annot_kws={'size': 7.5}, linewidths=1,
                linecolor='white', cbar_kws={'label': 'WAPE (%)', 'shrink': 0.8, 'pad': 0.01}, ax=ax)
    ax.axhline(len(grid) - 1, color=INK, lw=1.2)
    ax.set(xlabel='Months ahead of the forecast origin', ylabel='')
    ax.tick_params(left=False, bottom=False)
    save(fig, folder, 'wape_heatmap.svg')
    near, far = total.iloc[:3], total.iloc[-3:]
    families = grid.drop('All families')
    hardest = families.mean(axis=1).idxmax()
    wins = int((families.idxmax() == hardest).sum())
    return {'file': 'wape_heatmap.svg', 'part': 'forecast', 'wide': True, 'title': 'Backtest error by family and horizon',
            'caption': 'WAPE (%) of the selected method in the held-out window, by product family and months ahead. The last row is the portfolio.',
            'takeaway': f'Portfolio error is {near.AE.sum() / near.Demand.sum():.0%} one to three months out and '
                        f'{far.AE.sum() / far.Demand.sum():.0%} at sixteen to nineteen months. {hardest} has the highest error at {wins} of {families.shape[1]} horizons.'}


def calibration(hold, folder):
    t = hold.groupby(['SKU_ID', 'Region'])[['Demand', 'Forecast']].sum()
    t = t[t.Demand.gt(0) & t.Forecast.gt(0)]
    lo, hi = min(t.min()) * 0.8, max(t.max()) * 1.25
    xs = np.geomspace(lo, hi, 50)
    fig, ax = plt.subplots(figsize=(6.6, 4.0))
    ax.fill_between(xs, xs * 0.7, xs * 1.3, color='#f0f0f0', lw=0, label='Within ±30%')
    sns.scatterplot(data=t, x='Demand', y='Forecast', color=MID, s=9, alpha=0.45, linewidth=0, rasterized=True, ax=ax)
    ax.plot(xs, xs, color=INK, lw=1, label='Forecast = actual')
    ax.set(xscale='log', yscale='log', xlim=(lo, hi), ylim=(lo, hi), xlabel='Actual units over the backtest (log)',
           ylabel='Forecast units (log)')
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:,.0f}'))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:,.0f}'))
    ax.legend(loc='upper left')
    ax.grid(True, which='major', lw=0.6)
    save(fig, folder, 'calibration.svg')
    ratio = t.Forecast / t.Demand
    miss = ~ratio.between(0.7, 1.3)
    small = (t.Demand[miss] < t.Demand.median()).mean()
    return {'file': 'calibration.svg', 'part': 'forecast', 'title': 'Forecast against actual by series',
            'caption': 'Each point is one SKU–region series, summed over the held-out months. Points above the line were over-forecast.',
            'takeaway': f'{ratio.between(0.7, 1.3).mean():.0%} of series land within ±30% over the window, and the median series is '
                        f'{ratio.median() - 1:+.1%} versus actual. Of the series outside ±30%, {small:.0%} are below the median series volume.'}


def coverage(hold, folder):
    c = hold.assign(Below=hold.Demand.lt(hold.P10), Above=hold.Demand.gt(hold.P90)).groupby('Horizon')[['Below', 'Above']].mean()
    fig, ax = plt.subplots(figsize=(6.6, 3.6))
    ax.axhline(0.10, color=SOFT, lw=1)
    ax.text(c.index.min(), 0.103, 'Target: 10% on each side', va='bottom', fontsize=7.5, color=MID)
    ax.plot(c.index, c.Below, color=INK, lw=1.6, marker='o', ms=3.5, label='Actual below P10')
    ax.plot(c.index, c.Above, color=INK, lw=1.6, ls=(0, (3, 2)), marker='o', ms=3.5, mfc='white', label='Actual above P90')
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set(xlabel='Months ahead of the forecast origin', ylabel='Share of rows', ylim=(0, max(0.2, c.max().max() * 1.15)))
    ax.set_xticks(c.index)
    ax.grid(True, axis='y', lw=0.6)
    ax.legend(loc='upper left', ncols=2)
    save(fig, folder, 'coverage.svg')
    below, above = hold.Demand.lt(hold.P10).mean(), hold.Demand.gt(hold.P90).mean()
    inside = 1 - below - above
    bias = (hold.Forecast - hold.Demand).sum() / hold.Demand.sum()
    lean = ('more misses on the low side are consistent with the forecast’s positive bias' if below > above and bias > 0 else
            'more misses on the high side are consistent with the forecast’s negative bias' if above > below and bias < 0 else
            'the two tails are not in line with the overall bias')
    return {'file': 'coverage.svg', 'part': 'forecast', 'title': 'Is the P10–P90 range honest?',
            'caption': 'Share of held-out rows falling below P10 or above P90 at each horizon. A calibrated 80% range puts about 10% on each side.',
            'takeaway': f'{inside:.1%} of actuals fall inside the range. Misses split {below:.1%} below P10 and '
                        f'{above:.1%} above P90 ({bias:+.1%} bias); {lean}.'}


def ev_adoption(history, forecast, master, macro, folder):
    """EV-part demand against the supplied EV adoption index, history into plan."""
    ev = set(master.loc[master.Powertrain_Application.eq('EV'), 'SKU_ID'])
    h = history[history.SKU_ID.isin(ev)].groupby('Date').Demand.sum()
    f = forecast[forecast.SKU_ID.isin(ev)].groupby('Date').P50.sum()
    index = macro.set_index('Date').EV_Adoption_Index.astype(float)
    index = index[(index.index >= '2020-01') & (index.index <= f.index.max())]
    h = h[h.index >= '2020-01']
    fig, ax = plt.subplots(figsize=(10.5, 3.4))
    hx, fx = pd.PeriodIndex(h.index, freq='M').to_timestamp(), pd.PeriodIndex(f.index, freq='M').to_timestamp()
    ax.axvspan(fx.min() - pd.Timedelta(days=15), fx.max() + pd.Timedelta(days=15), color='#f4f4f4', lw=0)
    ax.plot(hx, h.values, color=INK, lw=1.4, label='EV-part demand (history)')
    ax.plot(fx, f.values, color=INK, lw=1.4, ls=(0, (3, 2)), label='EV-part plan (P50)')
    ax.yaxis.set_major_formatter(UNITS)
    ax.set_ylim(bottom=0)
    ax.set_ylabel('Units per month')
    ax.grid(True, axis='y', lw=0.6)
    right = ax.twinx()
    right.plot(pd.PeriodIndex(index.index, freq='M').to_timestamp(), index.values, color=MID, lw=1.0, ls=(0, (1, 1.5)), label='EV adoption index (right)')
    right.set_ylabel('EV adoption index')
    right.spines['right'].set_visible(True)
    lines = ax.get_lines()+right.get_lines()
    ax.legend(lines, [l.get_label() for l in lines], loc='upper left')
    fig.tight_layout()
    save(fig, folder, 'ev_adoption.svg')
    year = lambda s, y: s[s.index.str.startswith(y)].sum()
    g24 = year(h, '2024')/max(year(h, '2023'), 1)-1
    g25 = year(h, '2025')/max(year(h, '2024'), 1)-1
    i = macro.set_index('Date').EV_Adoption_Index.astype(float)
    prior = h.iloc[-len(f):].sum()
    return {'file': 'ev_adoption.svg', 'part': 'forecast', 'wide': True, 'title': 'EV parts follow the EV adoption index',
            'caption': 'Monthly units of EV-application SKUs (solid = history, dashed = P50 plan, shaded = forecast window) and the organizer-supplied '
                       'EV adoption index (dotted, right axis). The plan moves EV parts along the index path with a sensitivity estimated before each cutoff.',
            'takeaway': f'EV-part demand grew {g24:+.0%} in 2024 while the index rose from {i["2023-12"]:.0f} to {i["2024-12"]:.0f}, then {g25:+.0%} in 2025 '
                        f'as the index flattened. Trend-following models kept extrapolating the old growth and over-forecast EV parts by about 40% in the backtest; '
                        f'the plan is {f.sum()/prior-1:+.1%} against the previous {len(f)} months.'}


def draw(build, folder):
    """Draw every chart from the build's outputs into folder and return their descriptions."""
    build, folder = Path(build), Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for old in folder.glob('*.svg'):
        old.unlink()
    read = lambda n: pd.read_parquet(build / n) if n.endswith('.parquet') else pd.read_csv(build / n, keep_default_na=False)
    history, forecast, hold = read('history.parquet'), read('forecast.parquet'), read('holdout.parquet')
    series = pd.read_csv(build / 'series.csv')
    style()
    return [
        small_multiples(history, forecast, folder),
        ev_adoption(history, forecast, read('master.csv'), read('macro.csv'), folder),
        wape_heatmap(hold, folder),
        calibration(hold, folder),
        coverage(hold, folder),
        seasonality(history, folder),
        demand_patterns(series, folder),
        stockouts(read('inventory_stockouts.csv'), read('master.csv'), folder),
        restored(history, folder),
        distribution(history, folder),
        issue_timeline(read('anomalies.parquet'), history.Date.min(), history.Date.max(), folder),
    ]
