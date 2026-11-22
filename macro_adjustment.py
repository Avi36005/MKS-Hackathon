"""Scale direct-model forecasts with the organizer-supplied macro path for the forecast window.

Sensitivities use demand history before each origin only. The indicator path after the
origin is supplied in macro_indicators.csv for the whole forecast window, as in the brief.
"""
import itertools

import numpy as np

H = 19
GRID = dict(indicator=['ISM_Manufacturing_PMI','New_Vehicle_Orders_Index'], window=[36,48],
            strength=[.25,.5,.75,1.], reference=[3,6,12], min_corr=[.3,.5])


def indicator_path(panel, macro, name):
    return macro[name].reindex(panel.dates.astype(str)).to_numpy(dtype=float)


def sensitivities(panel, cutoff, x_all, window):
    """Per family: (lag, correlation, slope) of detrended log demand on the detrended indicator."""
    lo = max(0, cutoff-window)
    history = panel.y[lo:cutoff].astype(float)
    fixed = np.isfinite(history).mean(axis=0) > .9
    result = {}
    for family in np.unique(panel.family):
        columns = fixed & (panel.family == family)
        if columns.sum() < 5:
            continue
        total = np.nansum(history[:, columns], axis=1)
        smooth = np.convolve(total, np.ones(3)/3, mode='full')[:len(total)]
        smooth[:2] = np.nan
        y = np.log(np.where(smooth > 0, smooth, np.nan))
        best = None
        for lag in range(7):
            if lo-lag < 0:
                continue
            x = x_all[lo-lag:cutoff-lag]
            ok = np.isfinite(y) & np.isfinite(x)
            if ok.sum() < 24 or np.std(x[ok]) == 0:
                continue
            t = np.arange(ok.sum())
            yr = y[ok]-np.polyval(np.polyfit(t, y[ok], 1), t)
            xr = x[ok]-np.polyval(np.polyfit(t, x[ok], 1), t)
            r = float(np.corrcoef(xr, yr)[0, 1])
            if best is None or abs(r) > abs(best[1]):
                best = (lag, r, float(np.polyfit(xr, yr, 1)[0]))
        if best:
            result[int(family)] = best
    return result


def factors(panel, cutoff, macro, config):
    """Multiplicative (horizon, series) factors for a forecast made at cutoff."""
    x_all = indicator_path(panel, macro, config['indicator'])
    out = np.ones((H, len(panel.series)))
    for family, (lag, r, slope) in sensitivities(panel, cutoff, x_all, config['window']).items():
        if abs(r) < config['min_corr']:
            continue
        reference = x_all[cutoff-lag-config['reference']:cutoff-lag].mean()
        path = x_all[cutoff-lag:cutoff-lag+H]
        out[:, panel.family == family] = np.exp(config['strength']*slope*(path-reference))[:, None]
    return out


def choose(panel, macro, forecasts, cutoffs, scenarios=(1.,)):
    """Pick the configuration with the lowest development WAPE, averaged over demand scenarios."""
    def wape(prediction, cutoff):
        y = panel.y[cutoff:cutoff+H]
        m = np.isfinite(y)
        p = np.rint(prediction[m])
        return float(np.mean([np.abs(p-g*y[m]).sum()/(g*y[m]).sum() for g in scenarios]))
    baseline = float(np.mean([wape(p, c) for p, c in zip(forecasts, cutoffs)]))
    best = (baseline, None)
    for values in itertools.product(*GRID.values()):
        config = dict(zip(GRID, values))
        score = float(np.mean([wape(p*factors(panel, c, macro, config), c) for p, c in zip(forecasts, cutoffs)]))
        if score < best[0]-1e-4:
            best = (score, config)
    return best[1], baseline, best[0]
