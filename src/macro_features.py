"""Features from the organizer-supplied macro path for each forecast month.

Values are expressed relative to the indicator level in the three months before the
origin, so a tree learns responses to changes rather than absolute index levels.
"""
import numpy as np

from forecasting import H

INDICATORS = ['ISM_Manufacturing_PMI', 'New_Vehicle_Orders_Index', 'Auto_Production_YoY_Pct',
              'Vehicle_Inventory_Days', 'Industrial_Util_Rate_Pct']
LAGS = [0, 2, 4]


def future_macro_features(panel, origin):
    if panel.macro is None:
        raise ValueError('future_macro features need a panel built with macro indicators')
    steps = origin + np.arange(H)
    columns = []
    for name in INDICATORS:
        x = panel.macro[:, panel.macro_names.index(name)]
        reference = x[origin-3:origin].mean()
        for lag in LAGS:
            columns.append(x[steps-lag]-reference)
        # Momentum observed before the origin.
        columns.append(np.full(H, x[origin-1]-x[max(0, origin-13)]))
    block = np.stack(columns, axis=-1)
    if not np.isfinite(block).all():
        raise ValueError('Missing macro values for a forecast window')
    return np.broadcast_to(block[:, None, :], (H, len(panel.series), block.shape[-1])).astype('float32')


def ev_path_features(panel, origin, scope=True):
    """Organizer EV_Adoption_Index path relative to the three months before the origin, plus
    its momentum before the origin. Lets the trees tie EV-part demand to adoption instead of
    extrapolating past growth. scope 'ev' or 'ev_ice' zeroes the block for other powertrain
    applications, so Universal parts do not read the index as a general trend."""
    x = panel.macro[:, panel.macro_names.index('EV_Adoption_Index')]
    steps = origin + np.arange(H)
    reference = x[origin-3:origin].mean()
    columns = [x[steps]-reference, (x[steps]-reference)/max(reference, 1e-6),
               np.full(H, x[origin-1]-x[max(0, origin-13)]),
               np.full(H, x[steps].mean()-reference)]
    block = np.stack(columns, axis=-1)
    if not np.isfinite(block).all():
        raise ValueError('Missing EV index values for a forecast window')
    out = np.broadcast_to(block[:, None, :], (H, len(panel.series), block.shape[-1])).astype('float32')
    if scope in ('ev', 'ev_ice'):
        keep = {'ev': ['EV'], 'ev_ice': ['EV', 'ICE']}[scope]
        use = panel.meta.Powertrain_Application.isin(keep).to_numpy()
        out = np.where(use[None, :, None], out, 0).astype('float32')
    return out
