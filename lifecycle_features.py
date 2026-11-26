"""Lifecycle, order-calendar and SKU-momentum features.

Every quantity is estimated from demand observed before the forecast origin.
"""
import numpy as np
import pandas as pd


def _templates():
    m = np.arange(12)
    T = {'M': np.ones(12, bool)}
    for k in range(12):
        T[f'A{k}'] = m != k
    for k in range(2):
        T[f'B{k}'] = m % 2 == k
    for k in range(3):
        T[f'Q{k}'] = m % 3 == k
    for k in range(3):
        T[f'T{k}'] = m % 3 != k
    return list(T), np.stack(list(T.values()))


NAMES, ON = _templates()
KIND = {'M': 0, 'A': 1, 'B': 2, 'Q': 3, 'T': 4}


def classify(y, cutoff, window=24):
    """Order-calendar template with the fewest on/off mismatches over the last `window` months."""
    lo = max(0, cutoff-window)
    Y = y[lo:cutoff]
    o = Y > 0
    known = np.isfinite(Y)
    on = ON[:, np.arange(lo, cutoff) % 12]
    mis = np.einsum('kw,ws->ks', ~on, (o & known).astype(float)) + \
        np.einsum('kw,ws->ks', on, (~o & known).astype(float))
    best = mis.argmin(0)
    return best, mis.min(0), known.sum(0)


def spans(best, t0, t1, L=12):
    """Calendar on-flags and months since the previous on-month for t in [t0, t1)."""
    on = ON[best][:, np.arange(t0-L, t1) % 12].T
    sp = np.ones((t1-t0, on.shape[1]))
    for h in range(t1-t0):
        t = L+h
        open_ = np.ones(on.shape[1], bool)
        for j in range(1, L):
            open_ &= ~on[t-j]
            if not open_.any():
                break
            sp[h] += open_
    return on[L:], sp


def calendar_block(panel, origin, H):
    best, mis, n = classify(panel.y[:origin], origin)
    on, sp = spans(best, origin, origin+H)
    kind = np.array([KIND[NAMES[b][0]] for b in best], float)
    fit = np.where(n > 0, mis/np.maximum(n, 1), 1.0)
    cols = [on.astype('float32'), sp.astype('float32'),
            np.broadcast_to(kind, (H, len(kind))), np.broadcast_to(fit, (H, len(fit)))]
    return np.stack(cols, -1).astype('float32')


def launch_index(panel):
    launch = pd.PeriodIndex(panel.meta.Launch_Date.astype(str).str[:7], freq='M')
    return np.array([(l-panel.dates[0]).n if l is not pd.NaT else -999 for l in launch])


def age_block(panel, origin, H):
    if not hasattr(panel, '_launch_idx'):
        panel._launch_idx = launch_index(panel).astype(float)
        eol = panel.meta.EOL_Date.astype(str).str[:7]
        panel._eol_idx = np.array([(pd.Period(e, freq='M')-panel.dates[0]).n
                                   if e not in ('', 'nan', 'None', 'NaT') else 9999 for e in eol], float)
    past = panel.y[:origin]
    first = np.min(np.where(past > 0, np.arange(origin)[:, None], 9999), 0).astype(float)
    t = origin+np.arange(H)[:, None]
    age_l = np.clip(t-panel._launch_idx[None, :], -12, 120)
    age_l = np.where(panel._launch_idx[None, :] < -100, 120, age_l)
    age_f = np.clip(t-first[None, :], -12, 120)
    age_f = np.where(first[None, :] > 9000, -12, age_f)
    to_eol = np.clip(panel._eol_idx[None, :]-t, -12, 60)
    return np.stack([age_l, age_f, np.broadcast_to(to_eol, (H, len(first)))], -1).astype('float32')


def sku_block(panel, origin, H):
    """SKU-wide momentum pooled over regions, and the series' share of its SKU."""
    c = origin
    Y = np.nan_to_num(panel.y[:c])
    T = np.zeros((c, panel.sku.max()+1))
    np.add.at(T.T, panel.sku, Y.T)

    def ratio(a, b):
        return np.log((a+1)/(b+1))
    f = [ratio(T[c-6:c].sum(0), T[c-12:c-6].sum(0)),
         ratio(T[c-12:c].sum(0), T[max(0, c-24):c-12].sum(0)),
         ratio(T[c-3:c].sum(0)*4, T[c-12:c].sum(0)),
         ratio(T[c-3:c].sum(0), T[max(0, c-15):c-12].sum(0))]
    F = np.stack([v[panel.sku] for v in f], -1)
    share = Y[c-12:c].sum(0)/np.maximum(T[c-12:c].sum(0)[panel.sku], 1)
    F = np.concatenate([F, share[:, None]], -1)
    return np.broadcast_to(F[None], (H,)+F.shape).astype('float32')


def extra_blocks(panel, origin, config, H):
    """Blocks inserted directly after the base features, in a fixed order."""
    blocks = []
    if config.get('skumom'):
        blocks.append(sku_block(panel, origin, H))
    if config.get('age'):
        blocks.append(age_block(panel, origin, H))
    if config.get('calendar'):
        blocks.append(calendar_block(panel, origin, H))
    return blocks
