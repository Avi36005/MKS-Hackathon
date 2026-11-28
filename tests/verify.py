"""Independent checks against the organizer ZIP. Run after python3 run.py."""
import sys as _sys
from pathlib import Path as _Path
_sys.path[:0]=[str(_Path(__file__).resolve().parents[1]/_d) for _d in ('src','training')]
import json
from pathlib import Path
import unittest
import zipfile
import numpy as np
import pandas as pd
from cleaning import KEY
from forecasting import features

ROOT = Path(__file__).resolve().parents[1]
OUT = (ROOT / 'outputs').resolve()


class ForecastChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.history = pd.read_parquet(OUT / 'history.parquet')
        cls.forecast = pd.read_parquet(OUT / 'forecast.parquet')
        cls.sub = pd.read_csv(OUT / 'submission.csv')
        with zipfile.ZipFile(next(ROOT.glob('data/student_data*.zip'))) as archive:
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
        result = json.loads((OUT / 'manifest.json').read_text(encoding='utf-8'))
        self.assertAlmostEqual((hold.P50-hold.Demand).abs().sum()/hold.Demand.sum(),result['holdout']['WAPE'])
        self.assertAlmostEqual((hold.P50-hold.Demand).sum()/hold.Demand.sum(),result['holdout']['Bias'])
        self.assertAlmostEqual(hold.Demand.between(hold.P10,hold.P90).mean(),result['coverage_80'])
        with self.assertRaisesRegex(ValueError, 'future observations'):
            features(np.ones((51,2)),50,None,None,None)


class GuardrailChecks(unittest.TestCase):
    """Hard limits block implausible builds; review flags agree with the published files."""
    @classmethod
    def setUpClass(cls):
        cls.history = pd.read_parquet(OUT / 'history.parquet')
        cls.final = pd.read_parquet(OUT / 'forecast.parquet')
        cls.macro = pd.read_csv(OUT / 'macro.csv').set_index('Date')
        cls.origin = cls.history.Date.max()

    def test_published_guardrails_agree_with_files(self):
        summary = json.loads((OUT / 'guardrails.json').read_text(encoding='utf-8'))
        flags = pd.read_csv(OUT / 'guardrails.csv', keep_default_na=False)
        manifest = json.loads((OUT / 'manifest.json').read_text(encoding='utf-8'))
        self.assertTrue(all(limit['passed'] for limit in summary['hard_limits']))
        self.assertEqual(manifest['guardrails'], {'hard_limits_passed': True, 'flag_count': len(flags)})
        counts = flags.groupby(['Check', 'Severity']).size()
        self.assertEqual({f'{c} ({s})': int(n) for (c, s), n in counts.items()}, summary['flags'])
        self.assertEqual(summary['holdout_validation']['all rows']['wape'], round(manifest['holdout']['WAPE'], 4))
        rows = flags[flags.Date.ne('') & flags.SKU_ID.ne('')]
        keys = pd.MultiIndex.from_frame(self.final[['Date', 'SKU_ID', 'Region']])
        self.assertTrue(pd.MultiIndex.from_frame(rows[['Date', 'SKU_ID', 'Region']]).isin(keys).all())

    def test_hard_limits_reject_implausible_forecasts(self):
        from guardrails import ROW_MULTIPLE_LIMIT, hard_limits
        check = lambda final, macro=self.macro: [l['passed'] for l in hard_limits(final, self.history, macro, self.origin)]
        self.assertEqual(check(self.final), [True] * 4)
        stats = self.history.groupby(['SKU_ID', 'Region']).Demand.agg(['count', 'max'])
        row = self.final.join(stats, on=['SKU_ID', 'Region']).query('count >= 24 and max > 10').index[0]
        spike = self.final.copy()
        spike.loc[row, 'P50'] = int(stats.loc[(spike.at[row, 'SKU_ID'], spike.at[row, 'Region']), 'max'] * ROW_MULTIPLE_LIMIT) + 5
        self.assertFalse(check(spike)[0])
        self.assertFalse(check(self.final.assign(P50=self.final.P50 * 2))[1])
        family = self.final.copy()
        family.loc[family.Product_Family.eq(family.Product_Family.iloc[0]), 'P50'] = 0
        self.assertFalse(check(family)[2])
        shocked = self.macro.copy()
        shocked.loc[shocked.index > self.origin, 'ISM_Manufacturing_PMI'] = 200
        self.assertFalse(check(self.final, shocked)[3])

    def test_failed_limit_stops_the_build(self):
        import shutil, tempfile
        from guardrails import evaluate
        with tempfile.TemporaryDirectory() as folder:
            build = Path(folder)
            for name in ['history.parquet', 'holdout.parquet', 'master.csv', 'macro.csv', 'events_calendar.csv']:
                shutil.copy(OUT / name, build / name)
            self.final.assign(P50=self.final.P50 * 3).to_parquet(build / 'forecast.parquet')
            with self.assertRaisesRegex(ValueError, 'Guardrail failed'):
                evaluate(build, None)
            self.assertFalse((build / 'guardrails.csv').exists())

    def test_review_flags_on_constructed_series(self):
        from guardrails import forecast_flags
        months = [str(m) for m in pd.period_range('2024-11', '2026-10', freq='M')]
        history = pd.DataFrame({'Date': months, 'SKU_ID': 'A', 'Region': 'X', 'Demand': [10.0] * 24})
        frame = pd.DataFrame({'Date': ['2026-11', '2026-12'] * 2, 'SKU_ID': ['A', 'A', 'B', 'B'], 'Region': 'X',
                              'P50': [0, 0, 4, 4], 'Inactive': False})
        master = pd.DataFrame({'EOL_Date': ['', '']}, index=['A', 'B'])
        flags, _ = forecast_flags(frame, history, master, '2026-10', np.array([0, 12, 7, 12]), 100)
        found = set(zip(flags.SKU_ID, flags.Date, flags.Check, flags.Severity))
        self.assertIn(('A', '', 'silenced', 'review'), found)
        self.assertIn(('B', '', 'new', 'review'), found)
        self.assertIn(('B', '2026-11', 'inputs', 'review'), found)
        self.assertIn(('B', '2026-12', 'inputs', 'severe'), found)
        # A zero forecast is never flagged for input drift, and a silenced series is not also a level drop.
        self.assertFalse(((flags.SKU_ID == 'A') & flags.Check.isin(['inputs', 'jump_down'])).any())



class PublishChecks(unittest.TestCase):
    def test_publish_without_symlinks(self):
        # Windows without Developer Mode cannot create symbolic links; outputs becomes a copied folder.
        import tempfile
        import sys
        from unittest import mock
        sys.path.insert(0, str(ROOT))
        import run
        saved = run.ROOT
        try:
            with tempfile.TemporaryDirectory() as d:
                run.ROOT = Path(d)
                builds = run.ROOT / 'runs'
                for name in ['build-a', 'build-b', 'build-c']:
                    (builds / name).mkdir(parents=True)
                    (builds / name / 'submission.csv').write_text(name, encoding='utf-8')
                run.publish(builds / 'build-a', builds)
                with mock.patch.object(Path, 'symlink_to', side_effect=OSError('symlinks not permitted')):
                    run.publish(builds / 'build-b', builds)
                    self.assertFalse((run.ROOT / 'outputs').is_symlink())
                    self.assertEqual((run.ROOT / 'outputs' / 'submission.csv').read_text(encoding='utf-8'), 'build-b')
                    run.publish(builds / 'build-c', builds)
                    self.assertEqual((run.ROOT / 'outputs' / 'submission.csv').read_text(encoding='utf-8'), 'build-c')
                self.assertEqual(sorted(p.name for p in builds.iterdir()), ['build-a', 'build-b', 'build-c'])
        finally:
            run.ROOT = saved


if __name__ == '__main__':
    unittest.main(verbosity=2)
