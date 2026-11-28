"""Order-probability filter for the direct ensemble.

WAPE is minimized row by row by the median of the outcome. In a month where a series has less
than an even chance of ordering, that median is zero, while a regression model still predicts
a small positive mean. A LightGBM classifier trained on the same history prefix and features as
the ensemble estimates the probability of a positive order for each forecast row. Rows below
the threshold are set to zero. Demand after the cutoff is never used.
"""
import numpy as np

from advanced_model import model_features, train_rows
from cleaning import require
from forecasting import H


def probability(panel, cutoff, settings, cache=None):
    """`cache` optionally points to precomputed development feature matrices (model search only)."""
    import lightgbm as lgb
    config = settings['features']
    X, ratio, weight = train_rows(panel, cutoff, config, cache)
    params = dict(objective='binary', learning_rate=settings['rate'], num_leaves=settings['leaves'],
                  min_data_in_leaf=settings['min_leaf'], lambda_l2=settings['reg'],
                  feature_fraction=settings['colsample'], max_bin=127, num_threads=config.get('threads', 4),
                  seed=settings['seed'], verbosity=-1, deterministic=True, force_col_wise=True)
    model = lgb.train(params, lgb.Dataset(X, label=(ratio > 0).astype(float), weight=weight/weight.mean()),
                      num_boost_round=settings['iterations'])
    future = model_features(panel, cutoff, config) if cache is None else np.load(cache/f'x-{cutoff}.npy')
    p = model.predict(future.reshape(-1, future.shape[-1]), num_threads=config.get('threads', 4)).reshape(H, -1)
    require(np.isfinite(p).all() and (p >= 0).all() and (p <= 1).all(), 'Invalid order probability')
    return p


def apply(panel, cutoff, prediction, settings):
    """Zero forecast rows whose estimated order probability is below the threshold."""
    p = probability(panel, cutoff, settings)
    return np.where(p < settings['threshold'], 0, prediction), p
