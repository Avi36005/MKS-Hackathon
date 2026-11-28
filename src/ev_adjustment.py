"""Move EV parts along the organizer-supplied EV adoption path for the forecast window.

EV demand tracks the EV_Adoption_Index. The direct models only see the trailing growth, so they
keep extrapolating it when the index flattens and lag it while the index climbs. The adjustment
estimates the within-series sensitivity of log demand to the index from mature EV series before
the cutoff, projects the class level along the index path supplied in macro_indicators.csv, and
moves the forecast part of the way (`alpha`) towards that level. Every demand value it reads is
dated before the cutoff.
"""
import numpy as np
import pandas as pd

H = 19


def launch_month(panel):
    launch = pd.PeriodIndex(panel.meta.Launch_Date.astype(str).str[:7], freq='M')
    return np.array([(l-panel.dates[0]).n if l is not pd.NaT else -999 for l in launch])


def mature(panel, cutoff, cls, age=24):
    """Series of one powertrain class launched at least `age` months ago with a mostly complete record."""
    launched = cutoff-launch_month(panel) >= age
    observed = np.isfinite(panel.y[cutoff-age:cutoff]).sum(axis=0) >= .75*age
    return (panel.meta.Powertrain_Application.to_numpy() == cls) & launched & observed & panel.active[cutoff-1]


def sensitivity(panel, cutoff, index, cls, window=36, smooth=6):
    """Pooled within-series slope of log trailing-mean demand on the trailing-mean index."""
    cols = mature(panel, cutoff, cls)
    if cols.sum() < 5:
        return 0., cols
    lo = cutoff-window
    y = pd.DataFrame(panel.y[lo:cutoff, cols].astype(float)).rolling(smooth, min_periods=smooth-2).mean().to_numpy()[smooth-1:]
    x = pd.Series(index[lo:cutoff]).rolling(smooth).mean().to_numpy()[smooth-1:]
    ly = np.log(np.where(y > 0, y, np.nan))
    ok = np.isfinite(ly)
    xs = np.broadcast_to(x[:, None], ly.shape)
    count = ok.sum(axis=0)
    keep = count > 0
    ly, xs, ok = ly[:, keep], xs[:, keep], ok[:, keep]
    yd = ly-np.nanmean(ly, axis=0)
    xd = xs-np.where(ok, xs, 0).sum(axis=0)/ok.sum(axis=0)
    denominator = (xd[ok]**2).sum()
    return (float((xd[ok]*yd[ok]).sum()/denominator) if denominator > 0 else 0.), cols


def adjust(panel, cutoff, y, macro, config):
    """Return y with each mature series of the configured classes moved towards the index-implied class level."""
    index = macro['EV_Adoption_Index'].reindex(panel.dates.astype(str)).to_numpy(dtype=float)
    out = y.copy()
    for cls in config.get('classes', ['EV']):
        beta, cols = sensitivity(panel, cutoff, index, cls)
        if not cols.any() or beta == 0:
            continue
        level = np.nansum(np.nanmean(panel.y[cutoff-12:cutoff, cols], axis=0))
        target = level*np.exp(beta*(index[cutoff:cutoff+H]-index[cutoff-12:cutoff].mean()))
        # A centred five-month mean removes most of the ordering-cycle shape from the class total.
        current = pd.Series(y[:, cols].sum(axis=1)).rolling(5, center=True, min_periods=1).mean().to_numpy()
        move = ((target/np.maximum(current, 1))**config['alpha'])[:, None]
        if 'min_age' in config:
            # The factor estimated on mature series also moves younger series of the class.
            cols = ((panel.meta.Powertrain_Application.to_numpy() == cls) & panel.active[cutoff-1]
                    & (cutoff-launch_month(panel) >= config['min_age']))
        out[:, cols] = y[:, cols]*move
    return out
