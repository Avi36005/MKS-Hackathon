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
