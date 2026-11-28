"""Direct multi-horizon demand models. Every feature matrix accepts a history prefix."""
from functools import lru_cache
import re
import warnings

import numpy as np
import pandas as pd

from cleaning import require
from forecasting import H


def summary(a, method='mean', axis=0):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        return getattr(np, 'nan' + method)(a, axis=axis)


class DemandPanel:
    def __init__(self, history, test, master, events, macro=None):
        self.dates = pd.period_range('2019-01', '2028-05', freq='M')
        self.macro = None if macro is None else macro.reindex(self.dates.astype(str)).to_numpy(dtype=float)
        self.macro_names = None if macro is None else list(macro.columns)
        self.series = pd.MultiIndex.from_frame(pd.concat(
            [history[['SKU_ID', 'Region']], test[['SKU_ID', 'Region']]]
        ).drop_duplicates())
        self.meta = master.reindex(self.series.get_level_values('SKU_ID'))
        self.y = history.pivot(index='Date', columns=['SKU_ID', 'Region'], values='Demand').reindex(
            index=self.dates[:94].astype(str), columns=self.series).to_numpy(dtype='float32')
        self.family = pd.factorize(self.meta.Product_Family, sort=True)[0]
        self.region = pd.factorize(self.series.get_level_values('Region'), sort=True)[0]
        self.sku = pd.factorize(self.series.get_level_values('SKU_ID'), sort=True)[0]
        self.application = pd.factorize(self.meta.Powertrain_Application, sort=True)[0]
        self.size_class = pd.factorize(self.meta.Size_Class,sort=True)[0]
        descriptions=self.meta.SKU_Description.map(lambda s:re.sub(r'^.*?\bmm\s+', '',str(s)))
        self.description_group=pd.factorize(descriptions,sort=True)[0]
        historical=history[['Date','SKU_ID','Region','Sales_Channel','Customer_Name']].copy()
        for field,attr in [('Sales_Channel','channels'),('Customer_Name','customers')]:
            labels=sorted(test[field].dropna().unique())
            codes={v:i for i,v in enumerate(labels)}
            historical['code']=historical[field].map(codes)
            matrix=historical.pivot(index='Date',columns=['SKU_ID','Region'],values='code')
            matrix=matrix.reindex(index=self.dates[:94].astype(str),columns=self.series).ffill().fillna(-1)
            setattr(self,attr,matrix.to_numpy(dtype=np.int16))
        self.predecessor = self.series.get_indexer(pd.MultiIndex.from_arrays(
            [self.meta.Replaces_SKU, self.series.get_level_values('Region')]))
        self.holidays = np.zeros((len(self.dates), len(self.series)), dtype='float32')
        for e in events[events.Event_Type.eq('Holiday') & events.Scope_Type.eq('Region')].itertuples():
            start, end = pd.Timestamp(e.Start_Date), pd.Timestamp(e.End_Date)
            if len(e.End_Date) == 7:
                end += pd.offsets.MonthEnd(0)
            for m in pd.period_range(start, end, freq='M'):
                if m in self.dates:
                    n = (min(m.end_time.normalize(), end) - max(start, m.start_time)).days + 1
                    self.holidays[self.dates.get_loc(m), self.series.get_level_values('Region') == e.Scope_Value] = n/m.days_in_month
        launch = self.meta.Launch_Date.to_numpy()
        eol = self.meta.EOL_Date.fillna('').to_numpy()
        months = self.dates.astype(str).to_numpy()[:, None]
        self.active = (months >= launch) & ((eol == '') | (months <= eol))

    @lru_cache(maxsize=2)
    def features(self, origin):
        require(18 <= origin <= len(self.y), 'Origin outside available history')
        return self.prefix_features(self.y[:origin], origin)

    def prefix_features(self, past, origin):
        require(past.shape == (origin, len(self.series)), 'Invalid feature cutoff')
        # Successors inherit a predecessor signal only when their own history is empty.
        empty = ~np.isfinite(past).any(axis=0)
        inherit = empty & (self.predecessor >= 0)
        if inherit.any():
            past = past.copy()
            past[:, inherit] = past[:, self.predecessor[inherit]]
        index = np.arange(origin)
        steps = origin + np.arange(H)
        months = steps % 12
        size = (H, len(self.series))
        columns = []
        def add(values):
            columns.append(np.broadcast_to(values, size).astype('float32', copy=False))
        pos = np.where(past > 0, past, np.nan)
        med = summary(pos[-24:], 'median')
        med = np.where(np.isfinite(med), med, summary(pos, 'median'))
        peers = pd.Series(med).groupby([self.family, self.region]).transform('median').to_numpy()
        scale = np.maximum(2, np.where(np.isfinite(med), med, np.where(np.isfinite(peers), peers, np.nanmedian(med))))
        positive = np.where(np.isfinite(past), past > 0, np.nan)
        y = past / scale
        yp = pos / scale
        add(scale)
        for k in [3, 6, 12, 24, 48]:
            add(summary(np.clip(y[-k:], 0, 3.5)))
            add(summary(yp[-k:], 'median'))
            add(summary(positive[-k:]))
        add(summary(y[-24:], 'std'))
        add(np.isfinite(past).sum(axis=0))
        add(origin - np.max(np.where(past > 0, index[:, None], -10), axis=0))
        for values in [self.family, self.region, self.application, months[:, None],
                       np.sin(months[:, None]*np.pi/6), np.cos(months[:, None]*np.pi/6),
                       np.arange(1, H+1)[:, None], self.holidays[origin:origin+H]]:
            add(values)
        for lag in [12, 24, 36]:
            t = origin - lag + np.arange(H)%12
            add(np.where(t[:, None]>=0, y[t.clip(min=0)], np.nan))
        # Estimate recent cycle phase, including changes to the ordering cycle.
        for period in [2, 3, 4, 6, 12]:
            for window in ([12, 30] if period != 12 else [36, 72]):
                prob, amount = [], []
                for phase in range(period):
                    take = (index >= origin-window) & (index%period == phase)
                    prob.append(summary(positive[take]))
                    amount.append(summary(np.clip(y[take], 0, 4)))
                add(np.array(prob)[steps%period])
                add(np.array(amount)[steps%period])
        # Positive order sizes carry information even when cadence masks seasonal months.
        season = []
        for m in range(12):
            take = (index % 12 == m) & (index >= origin-60)
            season.append(summary(yp[take], 'median'))
        season = np.array(season)
        add(season[months])
        for grouping in [self.sku, self.region*100+self.family, self.application*100+self.family]:
            pooled = pd.DataFrame(season.T).groupby(grouping).transform('median').to_numpy().T
            add(pooled[months])
        # Robust directional trend in like-for-like months.
        delta = np.log(np.maximum(pos[12:], 1)) - np.log(np.maximum(pos[:-12], 1))
        for window in [12, 36]:
            trend = summary(delta[-window:], 'median').clip(-.6, .6)
            add(trend)
            add(pd.Series(trend).groupby([self.application, self.family]).transform('median').to_numpy())
        X = np.stack(columns, axis=-1)
        require(not np.isinf(X).any() and np.isfinite(scale).all(), 'Invalid normalized features')
        return X, scale


def model_features(panel, origin, config):
    base, _ = panel.features(origin)
    blocks = [base]
    if config.get('skumom') or config.get('age') or config.get('calendar'):
        from lifecycle_features import extra_blocks
        blocks.extend(extra_blocks(panel, origin, config, H))
    if config.get('future_macro'):
        # Placed before structural columns because anchor targets index from the end.
        from macro_features import future_macro_features
        blocks.append(future_macro_features(panel, origin))
    if config.get('ev_path'):
        from macro_features import ev_path_features
        blocks.append(ev_path_features(panel, origin, config['ev_path']))
    if config.get('peers'):
        from structural_features import peer_features
        blocks.append(peer_features(panel,origin,base))
    elif config.get('structural'):
        from structural_features import extra_features
        blocks.append(extra_features(panel, origin, base))
    return blocks[0] if len(blocks)==1 else np.concatenate(blocks, axis=-1)


def target_scale(matrix, config):
    scale = matrix[:,:,0]
    if config.get('anchor'):
        # Structural features end with two seven-column fitted order-size blocks,
        # ten phase probabilities and three lifecycle attributes (27 in total).
        size_ratio = matrix[:,:,-27] if config['anchor']==1 else matrix[:,:,-20]
        scale = scale * np.clip(size_ratio,.25,4.)
    return scale


def train_rows(panel, cutoff, config, cache=None):
    """Training labels end before cutoff even for incomplete earlier horizons."""
    rng = np.random.default_rng(config['seed'])
    matrices, targets, weights = [], [], []
    stride = config.get('stride', 2)
    for origin in range(18, cutoff, stride):
        length = min(H, cutoff-origin)
        if cache is None:
            X = model_features(panel,origin,config)
        else:
            X = np.load(cache / f'x-{origin}.npy', mmap_mode='r')
        scale = target_scale(X, config)
        y = panel.y[origin:origin+length]
        valid = np.isfinite(y) & panel.active[origin:origin+length]
        indices = np.flatnonzero(valid.ravel())
        n = min(len(indices), int(config['rows_per_origin'] * length/H))
        pick = rng.choice(indices, n, replace=False)
        h, j = np.unravel_index(pick, y.shape)
        matrices.append(X[h, j])
        targets.append(y[h, j]/scale[h,j])
        weights.append(np.power(scale[h,j], config['volume_weight']) * 2**(-(cutoff-origin)/config['half_life']))
    return tuple(np.concatenate(arrays) for arrays in (matrices, targets, weights))


def fitted_predict(panel, cutoff, config, cache=None):
    if config['engine']=='neural':
        from neural_model import forecast
        return forecast(panel,cutoff,config)
    if config['engine']=='panel_ridge':
        from econometric_model import forecast
        return forecast(panel,cutoff,config)
    if config['engine']=='ridge_baseline':
        # The original pooled ridge, refit on the same history prefix as every other candidate.
        from forecasting import predict
        past=panel.y[:cutoff].astype('float64')
        holidays=panel.holidays[:cutoff+H].astype('float64')
        pred=predict(past,panel.meta,panel.series,holidays)[:,:,3]
        return np.where(panel.active[cutoff:cutoff+H],pred,0)
    X, y, w = train_rows(panel, cutoff, config, cache)
    future = model_features(panel, cutoff, config)
    scale = target_scale(future, config)
    query = future.reshape(-1, future.shape[-1])
    if config['engine'] == 'catboost':
        from catboost import CatBoostRegressor
        model = CatBoostRegressor(
            iterations=config['iterations'], depth=config['depth'], learning_rate=config['rate'],
            l2_leaf_reg=config['reg'], loss_function=config['loss'], thread_count=config.get('threads',4),
            random_seed=config['seed'], verbose=False, allow_writing_files=False)
        model.fit(X, y, sample_weight=w/w.mean())
        response = model.predict(query, thread_count=config.get('threads',4))
    else:
        import lightgbm as lgb
        params = dict(learning_rate=config['rate'],
            num_leaves=config['leaves'], min_data_in_leaf=config['min_leaf'],
            lambda_l2=config['reg'], objective=config['loss'], max_bin=127,
            feature_fraction=config['colsample'], num_threads=config.get('threads',4), seed=config['seed'],
            verbosity=-1, deterministic=True, force_col_wise=True)
        # Optional LightGBM settings explored in later searches (for example linear_tree or bagging).
        params.update(config.get('params', {}))
        dataset = lgb.Dataset(X, label=y, weight=w/w.mean())
        model = lgb.train(params, dataset, num_boost_round=config['iterations'])
        response = model.predict(query, num_threads=config.get('threads',4))
    pred = response.reshape(H, -1)*scale
    require(np.isfinite(pred).all(), 'Invalid direct model prediction')
    return np.where(panel.active[cutoff:cutoff+H], np.maximum(0, pred), 0)
