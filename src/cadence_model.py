"""Cadence-rate ensemble member.

Customers order on a cadence, and an order covers the months since the previous one. This
member models

    units(t) = monthly rate(t) x months covered(t) x [t is an order month]

* Order months come from the order-probability classifier (order_filter.py): a month is an
  order month when its probability of any order is at least the filter threshold.
* Months covered is the gap since the previous order month: the last observed order before
  the cutoff for the first predicted order, then the previous predicted order (capped at 12).
* A LightGBM regression learns the monthly rate, units divided by the months since the
  previous order, on past order months. It uses the same history prefix, sampled origins and
  features as the lead ensemble member, plus the months-covered value.

Only demand before the cutoff is used. Before blending, the member is rescaled per series to the
regression ensemble's filtered 19-month total, so it changes only how that total is spread across
months, not the level. It is then blended with the ensemble before the order filter, with a weight
chosen on the development windows (select_models.py).
"""
import numpy as np

from advanced_model import model_features, target_scale
from cleaning import require
from forecasting import H

MAX_GAP = 12


def gaps_before(y):
    """Months since the previous positive month for every (month, series), capped at MAX_GAP."""
    gap = np.full(y.shape, np.nan)
    last = np.full(y.shape[1], -1)
    for t in range(y.shape[0]):
        seen = last >= 0
        gap[t, seen] = t-last[seen]
        last = np.where(np.isfinite(y[t]) & (y[t] > 0), t, last)
    return np.minimum(gap, MAX_GAP)


def months_covered(panel, cutoff, order):
    """Gap since the previous order for each forecast month, from observed then predicted orders."""
    past = panel.y[:cutoff]
    ordered = np.isfinite(past) & (past > 0)
    previous = np.where(ordered.any(0), cutoff-1-np.argmax(ordered[::-1], 0), -1).astype(float)
    covered = np.ones(order.shape)
    for h in range(order.shape[0]):
        t = cutoff+h
        covered[h] = np.clip(np.where(previous >= 0, t-previous, 1), 1, MAX_GAP)
        previous = np.where(order[h], t, previous)
    return covered


def training_rows(panel, cutoff, config, cache=None):
    """Order-month rows before the cutoff: features + months covered, scaled monthly rate, weight."""
    rng = np.random.default_rng(config['seed'])
    visible = np.where(np.arange(panel.y.shape[0])[:, None] < cutoff, panel.y, np.nan)
    gap = gaps_before(visible)
    matrices, targets, weights = [], [], []
    for origin in range(18, cutoff, config.get('stride', 2)):
        length = min(H, cutoff-origin)
        X = model_features(panel, origin, config) if cache is None else np.load(cache/f'x-{origin}.npy', mmap_mode='r')
        scale = target_scale(X, config)
        y = visible[origin:origin+length]
        g = gap[origin:origin+length]
        valid = np.isfinite(y) & (y > 0) & np.isfinite(g) & panel.active[origin:origin+length]
        indices = np.flatnonzero(valid.ravel())
        n = min(len(indices), int(config['rows_per_origin']*length/H))
        pick = rng.choice(indices, n, replace=False)
        h, j = np.unravel_index(pick, y.shape)
        matrices.append(np.column_stack([X[h, j], g[h, j]]))
        targets.append(y[h, j]/g[h, j]/scale[h, j])
        weights.append(np.power(scale[h, j]*g[h, j], config['volume_weight'])*2**(-(cutoff-origin)/config['half_life']))
    return tuple(np.concatenate(a) for a in (matrices, targets, weights))


def forecast(panel, cutoff, config, probability, threshold, cache=None):
    """Cadence-rate forecast for the H months after the cutoff."""
    import lightgbm as lgb
    X, y, w = training_rows(panel, cutoff, config, cache)
    params = dict(objective=config['loss'], learning_rate=config['rate'], num_leaves=config['leaves'],
                  min_data_in_leaf=config['min_leaf'], lambda_l2=config['reg'], feature_fraction=config['colsample'],
                  max_bin=127, num_threads=config.get('threads', 4), seed=config['seed'], verbosity=-1,
                  deterministic=True, force_col_wise=True)
    model = lgb.train(params, lgb.Dataset(X, label=y, weight=w/w.mean()), num_boost_round=config['iterations'])
    order = probability >= threshold
    covered = months_covered(panel, cutoff, order)
    future = model_features(panel, cutoff, config) if cache is None else np.load(cache/f'x-{cutoff}.npy')
    scale = target_scale(future, config)
    query = np.concatenate([future, covered[:, :, None]], axis=-1).reshape(-1, future.shape[-1]+1)
    rate = model.predict(query, num_threads=config.get('threads', 4)).reshape(H, -1)*scale
    pred = np.where(order, np.maximum(rate, 0)*covered, 0)
    require(np.isfinite(pred).all(), 'Invalid cadence-rate prediction')
    return np.where(panel.active[cutoff:cutoff+H], pred, 0)


def level_neutral(member, base):
    """Rescale each series of the member to the base forecast's total over the horizon.

    Series where the member predicts nothing keep the base forecast."""
    target, own = base.sum(0), member.sum(0)
    scale = np.where(own > 0, target/np.where(own > 0, own, 1), 0)
    return np.where(own > 0, member*scale, base)


def finish(panel, cutoff, ensemble, settings):
    """Apply the multiplier, the cadence-rate blend and the order filter to the macro-adjusted ensemble.

    Returns the unrounded forecast. Without a cadence member this equals the earlier order:
    filtering zeros rows by probability only, so it commutes with the multiplier.
    """
    y = ensemble*settings['multiplier']
    order = settings.get('order_filter')
    cadence = settings.get('cadence')
    if order:
        from order_filter import probability
        p = probability(panel, cutoff, order)
        if cadence:
            member = forecast(panel, cutoff, cadence['config'], p, order['threshold'])
            member = level_neutral(member, np.where(p < order['threshold'], 0, y))
            y = (1-cadence['weight'])*y+cadence['weight']*member
        y = np.where(p < order['threshold'], 0, y)
    return y
