"""Independent checks against the organizer ZIP. Run after python3 run.py."""
import json
from pathlib import Path
import unittest
import zipfile
import numpy as np
import pandas as pd
from cleaning import KEY
from forecasting import features

ROOT = Path(__file__).resolve().parent
OUT = (ROOT / 'outputs').resolve()


class ForecastChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.history = pd.read_parquet(OUT / 'history.parquet')
        cls.forecast = pd.read_parquet(OUT / 'forecast.parquet')
        cls.sub = pd.read_csv(OUT / 'submission.csv')
        with zipfile.ZipFile(next(ROOT.glob('student_data*.zip'))) as archive:
            cls.test = pd.read_csv(archive.open('student_data/test.csv'))
            cls.stock = pd.read_csv(archive.open('student_data/inventory_stockouts.csv'))
            cls.master = pd.read_csv(archive.open('student_data/sku_master.csv')).set_index('SKU_ID')

    def test_exact_submission(self):
        self.assertEqual(list(self.sub), KEY + ['Units_Sold_Forecast'])
        pd.testing.assert_frame_equal(self.sub[KEY], self.test[KEY])
        self.assertFalse(self.sub.duplicated(KEY).any())
        y = self.sub.Units_Sold_Forecast
        self.assertTrue(pd.api.types.is_integer_dtype(y) and y.ge(0).all())
        np.testing.assert_array_equal(y, self.forecast.P50)
        for dimension in ['Product_Family', 'Region', 'Business_Unit']:
            self.assertEqual(self.forecast.groupby(dimension).P50.sum().sum(), y.sum())

    def test_lifecycle_and_intervals(self):
        f = self.forecast
        first = f.SKU_ID.map(self.master.Launch_Date)
        last = f.SKU_ID.map(self.master.EOL_Date).fillna('9999-12')
        inactive = (f.Date < first) | (f.Date > last)
        self.assertTrue(f.loc[inactive, ['P10', 'P50', 'P90']].eq(0).all().all())
        self.assertTrue((f.P10.ge(0) & f.P50.ge(f.P10) & f.P90.ge(f.P50)).all())
        self.assertTrue(np.isfinite(f[['Planning_Price', 'Planning_Revenue']]).all().all())

    def test_ledger_and_carryover(self):
        h = self.history
        self.assertFalse(h.duplicated(KEY).any())
        matched = self.stock.merge(h[KEY+['Demand','Units_Sold']], on=KEY, validate='1:1')
        self.assertEqual(len(matched), len(self.stock))
        np.testing.assert_array_equal(matched.Demand, matched.Requested_Units)
        np.testing.assert_array_equal(matched.Units_Sold, matched.Shipped_Units)
        carried = h[h.Backordered_Units.gt(0) & h.Requested_Units.isna() & h.Demand.notna()]
        np.testing.assert_array_equal(carried.Demand, carried.Units_Sold - carried.Backordered_Units)
        self.assertGreater(h.Demand.isna().sum(), 0)
        self.assertGreater(h.Demand.eq(0).sum(), 0)
        self.assertEqual(h.Date.max(), '2026-10')

    def test_undocumented_constraint_months_are_unconstrained(self):
        h = self.history
        scaled = h[h.Undocumented_Stockout_Factor.notna()]
        self.assertGreater(len(scaled), 0)
        # Only undocumented shipments inside the semiconductor allocation window are scaled.
        self.assertTrue(scaled.Requested_Units.isna().all())
        self.assertTrue(scaled.Product_Family.eq('Electrical Assemblies').all())
        self.assertTrue(scaled.Date.between('2021-03','2022-09').all())
        np.testing.assert_array_equal(scaled.Demand, (scaled.Units_Sold*scaled.Undocumented_Stockout_Factor).round())
        self.assertTrue(scaled.Demand.ge(scaled.Units_Sold).all())

    def test_price_repair_and_months(self):
        h = self.history
        # One quote was in cents; the other regions and invoice agree on the USD price.
        feb = h[(h.SKU_ID=='HYD-019') & (h.Date=='2019-02')]
        self.assertGreater(len(feb), 0)
        self.assertTrue(feb.Unit_Price_USD.eq(1436.43).all())
        self.assertTrue((h.Year.astype(str)+'-'+h.Month.astype(str).str.zfill(2)).eq(h.Date).all())
        np.testing.assert_allclose(h.Revenue_USD,(h.Units_Sold*h.Unit_Price_USD).round(2),equal_nan=True)

    def test_backtest_boundaries_and_reported_scores(self):
        scores = pd.read_csv(OUT / 'scores.csv')
        hold = pd.read_parquet(OUT / 'holdout.parquet')
        origins = pd.PeriodIndex(scores.Origin.unique(),freq='M').sort_values()
        self.assertEqual(len(origins), 2)
        self.assertEqual(origins[0]+19,origins[1])
        horizons = pd.PeriodIndex(hold.Date,freq='M').asi8 - origins[1].ordinal
        np.testing.assert_array_equal(horizons,hold.Horizon)
        self.assertEqual(set(horizons),set(range(1,20)))
        result = json.loads((OUT / 'manifest.json').read_text())
        self.assertAlmostEqual((hold.P50-hold.Demand).abs().sum()/hold.Demand.sum(),result['holdout']['WAPE'])
        self.assertAlmostEqual((hold.P50-hold.Demand).sum()/hold.Demand.sum(),result['holdout']['Bias'])
        self.assertAlmostEqual(hold.Demand.between(hold.P10,hold.P90).mean(),result['coverage_80'])
        with self.assertRaisesRegex(ValueError, 'future observations'):
            features(np.ones((51,2)),50,None,None,None)


if __name__ == '__main__':
    unittest.main(verbosity=2)
