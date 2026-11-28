"""Regression tests for forecast-origin isolation and unseen successor products."""
import sys as _sys
from pathlib import Path as _Path
_sys.path[:0]=[str(_Path(__file__).resolve().parents[1]/_d) for _d in ('src','training')]
from pathlib import Path
import unittest
import numpy as np
import pandas as pd

from advanced_model import DemandPanel, model_features, train_rows
from econometric_model import macro_design
from train_session import load_test

ROOT=Path(__file__).resolve().parents[1]


class TemporalChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        out=ROOT/'outputs'
        cls.panel=DemandPanel(pd.read_parquet(out/'history.parquet'),load_test(),
                              pd.read_csv(out/'master.csv',keep_default_na=False).set_index('SKU_ID'),
                              pd.read_csv(out/'events_calendar.csv',keep_default_na=False),
                              pd.read_csv(out/'macro.csv').set_index('Date'))

    def test_development_labels_do_not_reach_holdout(self):
        self.assertEqual(str(self.panel.dates[56+18]),'2025-03')
        self.assertEqual(str(self.panel.dates[75]),'2025-04')

    def test_future_sales_cannot_change_features_or_training_labels(self):
        p=self.panel
        cutoff=45
        config={'structural':True, 'seed':8, 'stride':6, 'rows_per_origin':300,
                'half_life':36,'volume_weight':.5,'anchor':1}
        x=model_features(p,cutoff,config)
        data=train_rows(p,cutoff,config)
        save=p.y[cutoff:].copy()
        try:
            p.y[cutoff:]=98765
            p.features.cache_clear()
            np.testing.assert_equal(x,model_features(p,cutoff,config))
            for before,after in zip(data,train_rows(p,cutoff,config)):
                np.testing.assert_equal(before,after)
        finally:
            p.y[cutoff:]=save
            p.features.cache_clear()

    def test_macro_proxy_freezes_at_origin(self):
        cutoff=45
        p=self.panel
        baseline=macro_design(p,cutoff,2,.5)
        save=p.macro[cutoff:].copy()
        try:
            p.macro[cutoff:]=999999
            np.testing.assert_array_equal(baseline,macro_design(p,cutoff,2,.5))
        finally:
            p.macro[cutoff:]=save

    def test_macro_adjustment_ignores_future_demand(self):
        from macro_adjustment import factors
        p=self.panel
        macro=pd.read_csv(ROOT/'outputs'/'macro.csv').set_index('Date')
        config={'indicator':'ISM_Manufacturing_PMI','window':36,'strength':.5,'reference':3,'min_corr':.3}
        cutoff=75
        before=factors(p,cutoff,macro,config)
        save=p.y[cutoff:].copy()
        try:
            p.y[cutoff:]=98765
            np.testing.assert_array_equal(before,factors(p,cutoff,macro,config))
        finally:
            p.y[cutoff:]=save
        self.assertTrue(np.isfinite(before).all() and (before>0).all())

    def test_capacity_step_uses_only_history_before_origin(self):
        from event_adjustment import apply_steps
        history=pd.read_parquet(ROOT/'outputs'/'history.parquet')
        events=pd.read_csv(ROOT/'outputs'/'events_calendar.csv',keep_default_na=False)
        frame=pd.read_parquet(ROOT/'outputs'/'forecast.parquet')[['Date','SKU_ID','Region','Customer_Name','P50']].copy()
        origin='2026-03'
        a=frame.copy(); b=frame.copy()
        first=apply_steps(a,'P50',history,events,origin)
        later=history.Date.gt(origin)
        changed=history.copy(); changed.loc[later,'Demand']=98765
        second=apply_steps(b,'P50',changed,events,origin)
        self.assertEqual(first,second)
        pd.testing.assert_frame_equal(a,b)
        # Before the step starts (the March 2025 holdout origin) nothing moves.
        c=frame.copy()
        self.assertEqual(apply_steps(c,'P50',history,events,'2025-03'),[])
        pd.testing.assert_frame_equal(c,frame)

    def test_lifecycle_features_ignore_future_demand(self):
        from lifecycle_features import extra_blocks
        p=self.panel
        config={'skumom':True,'age':True,'calendar':True}
        origin=60
        before=[b.copy() for b in extra_blocks(p,origin,config,19)]
        save=p.y[origin:].copy()
        try:
            p.y[origin:]=98765
            for a,b in zip(before,extra_blocks(p,origin,config,19)):
                np.testing.assert_array_equal(a,b)
        finally:
            p.y[origin:]=save
        self.assertTrue(all(np.isfinite(b).all() for b in before))

    def test_ev_path_features_use_only_the_organizer_macro_path(self):
        from macro_features import ev_path_features
        p=self.panel
        origin=60
        before=ev_path_features(p,origin).copy()
        save=p.y[origin:].copy()
        try:
            p.y[origin:]=98765
            np.testing.assert_array_equal(before,ev_path_features(p,origin))
        finally:
            p.y[origin:]=save
        self.assertTrue(np.isfinite(before).all())
        self.assertEqual(before.shape[:2],(19,len(p.series)))

    def test_ev_adjustment_ignores_future_demand(self):
        from ev_adjustment import adjust
        p=self.panel
        macro=pd.read_csv(ROOT/'outputs'/'macro.csv').set_index('Date')
        cutoff=75
        base=np.ones((19,len(p.series)))*10
        before=adjust(p,cutoff,base,macro,{'alpha':.5})
        save=p.y[cutoff:].copy()
        try:
            p.y[cutoff:]=98765
            np.testing.assert_array_equal(before,adjust(p,cutoff,base,macro,{'alpha':.5}))
        finally:
            p.y[cutoff:]=save
        ev=p.meta.Powertrain_Application.to_numpy()=='EV'
        self.assertTrue(np.isfinite(before).all() and (before>=0).all())
        np.testing.assert_array_equal(before[:,~ev],base[:,~ev])

    def test_order_filter_ignores_future_demand(self):
        from order_filter import apply
        p=self.panel
        cutoff=45
        settings={'threshold':.5,'rate':.1,'leaves':15,'min_leaf':50,'reg':2,'colsample':1.,'seed':3,'iterations':20,
                  'features':{'structural':True,'seed':8,'stride':6,'rows_per_origin':300,
                              'half_life':36,'volume_weight':.5,'anchor':1,'threads':2}}
        base=np.ones((19,len(p.series)))
        before,prob=apply(p,cutoff,base,settings)
        save=p.y[cutoff:].copy()
        try:
            p.y[cutoff:]=98765
            p.features.cache_clear()
            after,_=apply(p,cutoff,base,settings)
            np.testing.assert_array_equal(before,after)
        finally:
            p.y[cutoff:]=save
            p.features.cache_clear()
        self.assertTrue(((prob>=0)&(prob<=1)).all())
        np.testing.assert_array_equal(before,np.where(prob<.5,0,base))

    def test_cadence_member_ignores_future_demand(self):
        from cadence_model import forecast, months_covered
        p=self.panel
        cutoff=45
        config={'structural':True,'seed':8,'stride':6,'rows_per_origin':300,'half_life':36,'volume_weight':.5,
                'anchor':1,'threads':2,'loss':'regression','rate':.1,'leaves':15,'min_leaf':50,'reg':2,
                'colsample':1.,'iterations':20}
        prob=np.random.default_rng(0).random((19,len(p.series)))
        before=forecast(p,cutoff,config,prob,.5)
        save=p.y[cutoff:].copy()
        try:
            p.y[cutoff:]=98765
            p.features.cache_clear()
            np.testing.assert_array_equal(before,forecast(p,cutoff,config,prob,.5))
        finally:
            p.y[cutoff:]=save
            p.features.cache_clear()
        # Zero outside predicted order months; months covered counts from the last order before the cutoff.
        self.assertTrue((before[prob<.5]==0).all())
        covered=months_covered(p,cutoff,prob>=.5)
        self.assertTrue(((covered>=1)&(covered<=12)).all())

    def test_planned_successors_have_finite_feature_scales(self):
        p=self.panel
        missing=~np.isfinite(p.y).any(axis=0)
        successors=missing & (p.predecessor>=0)
        self.assertGreater(successors.sum(),0)
        scale=p.features(94)[1]
        np.testing.assert_equal(scale[successors],scale[p.predecessor[successors]])


if __name__=='__main__':
    unittest.main(verbosity=2)
