"""Checks for the static HTML dashboard.

1. dashboard.py exports exactly what the pipeline published (totals, row counts, scores).
2. The page's own calculations (dashboard/model.js, run in Node) match pandas for several filter selections.
3. Every view renders without error in headless Chrome, including filtered and no-history selections.
4. A click-through (check_dashboard_ui.js) drives filters, drill-down, toggles, sliders and CSV downloads
   and fails on any browser console error.
Steps 2-4 are skipped with a message when Node or Chrome is not installed.
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path[:0]=[str(_Path(__file__).resolve().parents[1]/_d) for _d in ('src','training')]
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import unittest
from urllib.parse import quote

import numpy as np
import pandas as pd

from dashboard import KEY4, SITE, export

ROOT = Path(__file__).resolve().parents[1]
OUT = (ROOT / 'outputs').resolve()
VIEWS = ['overview', 'health', 'explorer', 'anomalies', 'stockouts', 'drivers', 'forecast', 'whatif',
         'procurement', 'lifecycle', 'exceptions', 'analysis', 'downloads']
CASES = [{}, {'family': 'Brake & Safety Systems'}, {'region': 'Middle East & Africa'}, {'channel': 'Export'},
         {'customer': 'Orion Driveline', 'region': 'North America'}, {'sku': 'BSS-001', 'region': 'North America'},
         {'sku': 'PTC-029'}]
COLUMN = {'family': 'Product_Family', 'sku': 'SKU_ID', 'region': 'Region', 'channel': 'Sales_Channel', 'customer': 'Customer_Name'}
NODE = r"""
globalThis.window = globalThis;
require(process.argv[2]);
const Mo = require(process.argv[3]), D = globalThis.CELERIS, M = Mo.prepare(D);
const out = JSON.parse(process.argv[4]).map(c => {
  const f = {family: null, sku: null, region: null, channel: null, customer: null};
  for (const k of Object.keys(c)) f[k] = D.dims[k].indexOf(c[k]);
  const list = Mo.select(M, f), bt = Mo.backtest(M, list), band = Mo.band(M, list), st = Mo.stockouts(M, list);
  let ordered = true;
  for (let t = 0; t < M.F; t++) if (band.p50[t] === band.p50[t] && !(band.lo[t] <= band.p50[t] + 1e-9 && band.p50[t] <= band.hi[t] + 1e-9)) ordered = false;
  const nan = v => (v === v ? v : null);
  return {
    plan: Mo.total(Mo.monthly(M.fc.p50, M.F, list)), p90: Mo.total(Mo.monthly(M.fc.p90, M.F, list)),
    demand: Mo.total(Mo.monthly(M.hd, M.H, list)), shipped: Mo.total(Mo.monthly(M.hs, M.H, list)),
    revenue: Mo.total(Mo.monthly(M.hr, M.H, list)), rows: bt.rows, wape: nan(bt.wape), bias: nan(bt.bias), coverage: nan(bt.coverage),
    anomalies: Mo.anomalies(M, list, Object.keys(c).length > 0).length,
    lost: st.rows.reduce((a, i) => a + D.stock.lost[i], 0), band: band.method, ordered,
    methods: Object.fromEntries(Mo.methodScores(M, list).map(m => [m.method, nan(m.wape)])),
  };
});
console.log(JSON.stringify(out));
"""


def chrome():
    for candidate in ['/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
                      '/Applications/Chromium.app/Contents/MacOS/Chromium']:
        if Path(candidate).exists():
            return candidate
    return next((shutil.which(n) for n in ['google-chrome', 'google-chrome-stable', 'chromium', 'chromium-browser'] if shutil.which(n)), None)


class DashboardChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        export(OUT)
        text = (SITE / 'data.js').read_text(encoding='utf-8')
        cls.data = json.loads(text[text.index('=') + 1:text.rindex(';')])
        cls.manifest = json.loads((OUT / 'manifest.json').read_text(encoding='utf-8'))
        cls.history = pd.read_parquet(OUT / 'history.parquet')
        cls.forecast = pd.read_parquet(OUT / 'forecast.parquet')
        cls.hold = pd.read_parquet(OUT / 'holdout.parquet')
        cls.flags = pd.read_parquet(OUT / 'anomalies.parquet')
        cls.ledger = pd.read_csv(OUT / 'inventory_stockouts.csv')

    def test_page_files_present(self):
        html = (SITE / 'index.html').read_text(encoding='utf-8')
        for name in ['plotly.min.js', 'data.js', 'model.js', 'app.js', 'style.css']:
            self.assertIn(name, html)
            self.assertTrue((SITE / name).exists(), name)

    def test_guardrails_exported(self):
        g = self.data['guardrails']
        flags = pd.read_csv(OUT / 'guardrails.csv', keep_default_na=False)
        self.assertEqual(len(g['flags']['c']), len(flags))
        self.assertEqual(len(flags), self.manifest['guardrails']['flag_count'])
        self.assertTrue(all(limit['passed'] for limit in g['limits']))
        self.assertEqual([g['checks'][c] for c in g['flags']['c']], flags.Check.tolist())
        sku = [self.data['dims']['sku'][self.data['series']['sku'][s]] if s >= 0 else '' for s in g['flags']['s']]
        self.assertEqual(sku, flags.SKU_ID.tolist())
        self.assertEqual(set(g['validation']) - {'all rows'}, set(json.loads((OUT / 'guardrails.json').read_text(encoding='utf-8'))['holdout_validation']) - {'all rows'})

    def test_export_matches_published_build(self):
        d, m = self.data, self.manifest
        self.assertEqual(d['meta']['build'], OUT.name)
        self.assertEqual(d['meta']['hist_months'][0], '2019-01')
        self.assertEqual(d['meta']['hist_months'][-1], self.history.Date.max())
        self.assertEqual(d['meta']['fc_months'], sorted(self.forecast.Date.unique()))
        p50 = [v for v in d['fc']['p50'] if v is not None]
        self.assertEqual(len(p50), len(self.forecast))
        self.assertEqual(round(sum(p50)), m['forecast_units'])
        self.assertEqual(round(sum(p50)), pd.read_csv(OUT / 'submission.csv').Units_Sold_Forecast.sum())
        demand = [v for v in d['hist']['d'] if v is not None]
        self.assertEqual(len(demand), self.history.Demand.notna().sum())
        self.assertAlmostEqual(sum(demand), self.history.Demand.sum(), delta=0.01 * len(demand))
        self.assertEqual(sum(v is not None for v in d['ho']['y']), len(self.hold))
        self.assertEqual(len(d['anom']['type']), len(self.flags))
        self.assertEqual(len(d['stock']['cell']), len(self.ledger))
        for name, column in COLUMN.items():
            seen = set(self.history[column]) | set(self.forecast[column]) | set(self.hold[column])
            self.assertEqual(set(d['dims'][name]), seen)
        steps = d['waterfall']
        self.assertEqual(steps[0]['value'], m['input_rows']['train'])
        self.assertEqual(steps[-1]['value'], m['scorable_history'])
        running = 0
        for step in steps:
            running = step['value'] if step['kind'] != 'relative' else running + step['value']
            if step['kind'] == 'total':
                self.assertEqual(running, step['value'], step['label'])

    def test_analysis_charts_drawn(self):
        figures = self.data['figures']
        self.assertGreaterEqual(len(figures), 10)
        self.assertEqual(len({f['file'] for f in figures}), len(figures))
        drawn = {p.name for p in (SITE / 'figures').glob('*.svg')}
        self.assertEqual(drawn, {f['file'] for f in figures}, 'Stale or missing chart files')
        for f in figures:
            with self.subTest(chart=f['file']):
                text = (SITE / 'figures' / f['file']).read_text(encoding='utf-8')
                self.assertIn('<svg', text[:2000])
                self.assertTrue(5_000 < len(text) < 1_000_000, len(text))
                self.assertIn(f['part'], {'history', 'forecast'})
                self.assertTrue(f['title'] and f['caption'] and f['takeaway'])
                self.assertNotIn('nan', f['takeaway'].lower())
        coverage = next(f for f in figures if f['file'] == 'coverage.svg')
        self.assertIn(f"{100 * self.manifest['coverage_80']:.1f}%", coverage['takeaway'])

    def test_no_results_typed_into_page(self):
        code = (SITE / 'app.js').read_text(encoding='utf-8') + (SITE / 'index.html').read_text(encoding='utf-8') + (SITE / 'model.js').read_text(encoding='utf-8')
        m = self.manifest
        for value in [m['forecast_units'], m['clean_rows'], m['scorable_history'], m['input_rows']['train']]:
            self.assertNotIn(str(value), code)
            self.assertNotIn(f'{value:,}', code)
        self.assertNotIn(f"{100 * m['holdout']['WAPE']:.2f}", code)
        self.assertIsNone(re.search(r'\b(?:BSS|PTC|CSS|EEA)-\d{3}\b', code), 'Page code should not name specific SKUs')

    def test_page_calculations_match_pandas(self):
        node = shutil.which('node')
        if not node:
            self.skipTest('Node.js is not installed; calculation cross-check skipped')
        with tempfile.NamedTemporaryFile('w', suffix='.js', delete=False, encoding='utf-8') as script:
            script.write(NODE)
        try:
            result = subprocess.run([node, script.name, str(SITE / 'data.js'), str(SITE / 'model.js'), json.dumps(CASES)],
                                    capture_output=True, text=True, timeout=180, check=True)
        finally:
            os.unlink(script.name)
        got = json.loads(result.stdout)
        series = pd.concat([f[KEY4] for f in (self.history, self.forecast, self.hold)]).drop_duplicates()
        scores = pd.read_csv(OUT / 'scores.csv')
        origin = self.hold.Origin.iloc[0]
        for case, js in zip(CASES, got):
            with self.subTest(case=case):
                pick = lambda f: f.loc[np.logical_and.reduce([f[COLUMN[k]].eq(v) for k, v in case.items()])] if case else f
                h, f, b = pick(self.history), pick(self.forecast), pick(self.hold)
                self.assertAlmostEqual(js['plan'], f.P50.sum(), delta=1e-6)
                self.assertAlmostEqual(js['p90'], f.P90.sum(), delta=0.05 * max(len(f), 1))
                self.assertAlmostEqual(js['demand'], h.Demand.sum(), delta=0.01 * max(len(h), 1))
                self.assertAlmostEqual(js['shipped'], h.Units_Sold.sum(), delta=0.01 * max(len(h), 1))
                self.assertAlmostEqual(js['revenue'], h.Revenue_USD.sum(), delta=0.5 * max(len(h), 1))
                self.assertEqual(js['rows'], len(b))
                if len(b):
                    self.assertAlmostEqual(js['wape'], (b.Forecast - b.Demand).abs().sum() / b.Demand.sum(), places=6)
                    self.assertAlmostEqual(js['bias'], (b.Forecast - b.Demand).sum() / b.Demand.sum(), places=6)
                    self.assertAlmostEqual(js['coverage'], b.Demand.between(b.P10, b.P90).mean(), places=3)
                keyed = self.flags.merge(series, on=KEY4) if case else self.flags
                self.assertEqual(js['anomalies'], len(pick(keyed)))
                stock = self.ledger.merge(h[['Date', 'SKU_ID', 'Region']], on=['Date', 'SKU_ID', 'Region'])
                self.assertEqual(js['lost'], stock.Lost_Units.sum())
                self.assertTrue(js['ordered'], 'Forecast range must contain the P50')
                live = f.groupby(['SKU_ID', 'Region']).ngroups
                self.assertEqual(js['band'] == 'series', live <= 1)
        overall = got[0]
        self.assertAlmostEqual(overall['wape'], self.manifest['holdout']['WAPE'], places=6)
        self.assertAlmostEqual(overall['bias'], self.manifest['holdout']['Bias'], places=6)
        self.assertAlmostEqual(overall['coverage'], self.manifest['coverage_80'], places=3)
        published = scores[scores.Origin == origin].set_index('Model').WAPE
        for method, wape in overall['methods'].items():
            self.assertAlmostEqual(wape, published[method], places=3, msg=method)

    def test_every_view_renders_in_a_browser(self):
        binary = chrome()
        if not binary:
            self.skipTest('Chrome/Chromium not found; browser render check skipped')
        page = (SITE / 'index.html').resolve().as_uri()
        targets = [f'{page}#{v}' for v in VIEWS]
        for case in CASES[1:]:
            query = '&'.join(f'{k}={quote(v)}' for k, v in case.items())
            targets += [f'{page}#{v}?{query}' for v in ['overview', 'explorer', 'anomalies', 'forecast', 'lifecycle']]

        def load(url):
            # A busy machine can stall a headless start; retry a timed-out launch, never a rendered failure.
            for attempt in range(3):
                with tempfile.TemporaryDirectory() as profile:
                    try:
                        run = subprocess.run([binary, '--headless=new', '--disable-gpu', '--no-first-run', '--no-default-browser-check',
                                              f'--user-data-dir={profile}', '--virtual-time-budget=20000', '--dump-dom', url],
                                             capture_output=True, text=True, timeout=180)
                    except subprocess.TimeoutExpired:
                        continue
                body = re.search(r'<body[^>]*>', run.stdout)
                if body or attempt == 2:
                    return url, body.group(0) if body else run.stdout[-500:] + run.stderr[-500:]
            return url, 'browser launch timed out three times'

        with ThreadPoolExecutor(2) as pool:
            for url, body in pool.map(load, targets):
                with self.subTest(url=url.split('#', 1)[1]):
                    self.assertIn('data-status="ok"', body, body)

    def test_click_through_in_a_browser(self):
        binary, node = chrome(), shutil.which('node')
        if not (binary and node):
            self.skipTest('Chrome and Node.js are needed for the click-through; skipped')
        run = subprocess.run([node, str(ROOT / 'tests' / 'check_dashboard_ui.js'), binary, (SITE / 'index.html').resolve().as_uri()],
                             capture_output=True, text=True, timeout=300)
        result = json.loads(run.stdout.strip().splitlines()[-1])
        self.assertEqual(result['errors'], [])
        self.assertGreater(len(result['steps']), 30)
        for step in result['steps']:
            self.assertEqual(step.get('status'), 'ok', step)
        steps = {s['name']: s for s in result['steps']}
        self.assertEqual(steps['celeris_forecast.csv']['lines'], int(self.forecast.Product_Family.eq('Electrical Assemblies').sum()))
        self.assertEqual(steps['celeris_procurement_p90.csv']['lines'], len(self.forecast))
        guard = pd.read_csv(OUT / 'guardrails.csv', keep_default_na=False)
        self.assertEqual(steps['celeris_guardrail_flags.csv']['lines'], len(guard))
        self.assertEqual(steps['guardrails section']['cards'], 3)
        self.assertEqual(steps['guardrails section']['limits'], len(json.loads((OUT / 'guardrails.json').read_text(encoding='utf-8'))['hard_limits']))
        chip = steps['anomaly chip']['active']
        self.assertEqual(steps[f"celeris_anomalies_{chip.lower().replace(' ', '_')}.csv"]['lines'], int(self.flags.Type.eq(chip).sum()))
        self.assertNotEqual(steps['family filter']['count'], steps['load overview']['count'])
        self.assertEqual(steps['breadcrumb back to all']['family'], '')
        charts = steps['analysis charts load']
        self.assertEqual(charts['loaded'], charts['images'])
        self.assertEqual(charts['images'], len(self.data['figures']))


if __name__ == '__main__':
    unittest.main(verbosity=2)
