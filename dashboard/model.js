/* Calculations for the Celeris dashboard. No DOM access, so the same code runs in Node tests. */
(function (root) {
  'use strict';
  const DIMS = ['family', 'sku', 'region', 'channel', 'customer'];

  function floats(list) {
    const out = new Float64Array(list.length);
    for (let i = 0; i < list.length; i++) out[i] = list[i] === null ? NaN : list[i];
    return out;
  }

  function prepare(D) {
    const S = D.series.sku.length;
    const H = D.meta.hist_months.length, F = D.meta.fc_months.length, B = D.meta.ho_months.length;
    const dim = {
      family: Int32Array.from(D.series.sku, k => D.skus.family[k]),
      sku: Int32Array.from(D.series.sku),
      region: Int32Array.from(D.series.region),
      channel: Int32Array.from(D.series.channel),
      customer: Int32Array.from(D.series.customer),
    };
    const hd = floats(D.hist.d), hs = hd.slice(), hr = floats(D.hist.r);
    for (const [cell, value] of D.hist.ship) hs[cell] = value === null ? NaN : value;
    const restored = new Uint8Array(S * H);
    for (const cell of D.hist.restored) restored[cell] = 1;
    const fc = {}, ho = {}, methods = {};
    for (const k of Object.keys(D.fc)) fc[k] = floats(D.fc[k]);
    for (const k of Object.keys(D.ho)) ho[k] = floats(D.ho[k]);
    for (const k of Object.keys(D.ho_methods)) methods[k] = floats(D.ho_methods[k]);
    methods[D.meta.selected_model] = ho.f;
    return { D, S, H, F, B, dim, hd, hs, hr, restored, fc, ho, methods };
  }

  /* Series that match every filter (optionally ignoring one dimension, for cascading options). */
  function select(M, filters, except) {
    const out = [];
    outer: for (let s = 0; s < M.S; s++) {
      for (const d of DIMS) {
        const v = filters[d];
        if (d !== except && v !== null && v !== undefined && M.dim[d][s] !== v) continue outer;
      }
      out.push(s);
    }
    return out;
  }

  function options(M, filters, d) {
    const seen = new Set();
    for (const s of select(M, filters, d)) seen.add(M.dim[d][s]);
    return [...seen].sort((a, b) => a - b);
  }

  function mask(M, list) {
    const m = new Uint8Array(M.S);
    for (const s of list) m[s] = 1;
    return m;
  }

  /* Monthly totals over the selected series; NaN where no series has an observation. */
  function monthly(flat, T, list) {
    const sum = new Float64Array(T), n = new Int32Array(T);
    for (const s of list) {
      const base = s * T;
      for (let t = 0; t < T; t++) {
        const v = flat[base + t];
        if (v === v) { sum[t] += v; n[t]++; }
      }
    }
    for (let t = 0; t < T; t++) if (!n[t]) sum[t] = NaN;
    return sum;
  }

  function total(arr, from, to) {
    let x = 0;
    for (let i = from || 0; i < (to === undefined ? arr.length : to); i++) if (arr[i] === arr[i]) x += arr[i];
    return x;
  }

  /* Totals per dimension value over a month window. */
  function groupTotals(M, flat, T, list, d, from, to) {
    const out = new Map();
    from = from || 0; to = to === undefined ? T : to;
    for (const s of list) {
      let x = 0, any = false;
      for (let t = from; t < to; t++) {
        const v = flat[s * T + t];
        if (v === v) { x += v; any = true; }
      }
      if (any) { const k = M.dim[d][s]; out.set(k, (out.get(k) || 0) + x); }
    }
    return out;
  }

  function quantile(sorted, q) {
    if (!sorted.length) return NaN;
    const pos = (sorted.length - 1) * q, lo = Math.floor(pos), hi = Math.ceil(pos);
    return sorted[lo] + (sorted[hi] - sorted[lo]) * (pos - lo);
  }

  function forecastSeries(M, list) {
    return list.filter(s => {
      for (let t = 0; t < M.F; t++) if (M.fc.p50[s * M.F + t] === M.fc.p50[s * M.F + t]) return true;
      return false;
    });
  }

  /* Forecast range for the selection.
     One series: the model's own P10/P90.
     Several series: row quantiles do not add up, so the range comes from the backtest. The 10th and 90th
     percentiles of monthly actual / forecast for this same selection scale the P50 (the range always contains it).
     Without enough backtest months the summed row quantiles are used and labelled as such. */
  function band(M, list) {
    const p50 = monthly(M.fc.p50, M.F, list);
    const live = forecastSeries(M, list);
    if (live.length <= 1) {
      return { p50, lo: monthly(M.fc.p10, M.F, list), hi: monthly(M.fc.p90, M.F, list), method: 'series' };
    }
    const y = monthly(M.ho.y, M.B, list), f = monthly(M.ho.f, M.B, list);
    const ratios = [];
    for (let t = 0; t < M.B; t++) if (f[t] > 0 && y[t] === y[t]) ratios.push(y[t] / f[t]);
    ratios.sort((a, b) => a - b);
    if (ratios.length < 12) {
      return { p50, lo: monthly(M.fc.p10, M.F, list), hi: monthly(M.fc.p90, M.F, list), method: 'summed' };
    }
    const qlo = Math.min(quantile(ratios, 0.1), 1), qhi = Math.max(quantile(ratios, 0.9), 1);
    return { p50, lo: p50.map(v => v * qlo), hi: p50.map(v => v * qhi), method: 'backtest', qlo, qhi, months: ratios.length };
  }

  /* Backtest accuracy for the selection: WAPE = sum |F - A| / sum A, bias = sum (F - A) / sum A. */
  function backtest(M, list, forecast) {
    const T = M.B, y = M.ho.y, f = forecast || M.ho.f, p10 = M.ho.p10, p90 = M.ho.p90;
    let Y = 0, AE = 0, E = 0, rows = 0, covered = 0;
    const my = new Float64Array(T), mf = new Float64Array(T), mae = new Float64Array(T), me = new Float64Array(T);
    for (const s of list) {
      for (let t = 0; t < T; t++) {
        const i = s * T + t, a = y[i];
        if (a !== a) continue;
        const b = f[i];
        Y += a; AE += Math.abs(b - a); E += b - a; rows++;
        if (a >= p10[i] && a <= p90[i]) covered++;
        my[t] += a; mf[t] += b; mae[t] += Math.abs(b - a); me[t] += b - a;
      }
    }
    return {
      rows, demand: Y, wape: Y > 0 ? AE / Y : NaN, bias: Y > 0 ? E / Y : NaN, coverage: rows ? covered / rows : NaN,
      month: { y: my, f: mf, ae: mae, e: me },
    };
  }

  function backtestBy(M, list, d) {
    const T = M.B, y = M.ho.y, f = M.ho.f, out = new Map();
    for (const s of list) {
      for (let t = 0; t < T; t++) {
        const i = s * T + t, a = y[i];
        if (a !== a) continue;
        const k = d === 'horizon' ? t + 1 : M.dim[d][s];
        const g = out.get(k) || { y: 0, f: 0, ae: 0, e: 0, rows: 0 };
        g.y += a; g.f += f[i]; g.ae += Math.abs(f[i] - a); g.e += f[i] - a; g.rows++;
        out.set(k, g);
      }
    }
    for (const g of out.values()) { g.wape = g.y > 0 ? g.ae / g.y : NaN; g.bias = g.y > 0 ? g.e / g.y : NaN; }
    return out;
  }

  function methodScores(M, list) {
    return M.D.meta.methods.filter(m => M.methods[m]).map(m => {
      const r = backtest(M, list, M.methods[m]);
      return { method: m, wape: r.wape, bias: r.bias, rows: r.rows };
    });
  }

  /* Average demand by calendar month across years, as an index (100 = average month). */
  function seasonality(M, list) {
    const months = M.D.meta.hist_months, series = monthly(M.hd, M.H, list);
    const sum = new Float64Array(12), n = new Int32Array(12);
    for (let t = 0; t < M.H; t++) {
      if (series[t] !== series[t]) continue;
      const m = +months[t].slice(5, 7) - 1;
      sum[m] += series[t]; n[m]++;
    }
    const avg = Array.from(sum, (v, m) => (n[m] ? v / n[m] : NaN));
    const valid = avg.filter(v => v === v);
    const mean = valid.reduce((a, b) => a + b, 0) / (valid.length || 1);
    return { avg, index: avg.map(v => (mean > 0 ? (100 * v) / mean : NaN)) };
  }

  /* Zero-demand months as a share of observed series-months, per calendar year. */
  function zeroMonths(M, list) {
    const months = M.D.meta.hist_months, years = new Map();
    let zeros = 0, observed = 0;
    for (const s of list) {
      for (let t = 0; t < M.H; t++) {
        const v = M.hd[s * M.H + t];
        if (v !== v) continue;
        const year = months[t].slice(0, 4), g = years.get(year) || { zero: 0, observed: 0 };
        g.observed++; observed++;
        if (v === 0) { g.zero++; zeros++; }
        years.set(year, g);
      }
    }
    return { zeros, observed, years };
  }

  function stockouts(M, list) {
    const st = M.D.stock, sel = mask(M, list), rows = [];
    for (let i = 0; i < st.cell.length; i++) {
      const s = Math.floor(st.cell[i] / M.H);
      if (sel[s]) rows.push(i);
    }
    let restoredCells = 0, restoredUnits = 0;
    for (const s of list) {
      for (let t = 0; t < M.H; t++) {
        const c = s * M.H + t;
        if (M.restored[c]) { restoredCells++; restoredUnits += (M.hd[c] || 0) - (M.hs[c] || 0); }
      }
    }
    return { rows, restoredCells, restoredUnits };
  }

  /* Anomaly register entries for the selection. With no filter, file-level entries without a clean key are kept. */
  function anomalies(M, list, filtered) {
    const a = M.D.anom, sel = mask(M, list), rows = [];
    for (let i = 0; i < a.s.length; i++) {
      if (a.s[i] >= 0 ? sel[a.s[i]] : !filtered) rows.push(i);
    }
    return rows;
  }

  /* Macro what-if: a level shift in one indicator moves each family's plan by its estimated
     effect per point, from the family's lag onward. Families with |r| < 0.3 are left unchanged. */
  function scenario(M, list, effects, shock, start) {
    const base = new Float64Array(M.F), scen = new Float64Array(M.F);
    let baseRev = 0, scenRev = 0;
    const families = M.D.dims.family;
    for (const s of list) {
      const e = effects[families[M.dim.family[s]]];
      for (let t = 0; t < M.F; t++) {
        const i = s * M.F + t, v = M.fc.p50[i];
        if (v !== v) continue;
        const on = e && e.applied && t - start >= e.lag;
        const k = on ? Math.exp((e.effect / 100) * shock) : 1;
        base[t] += v; scen[t] += Math.round(v * k);
        const r = M.fc.rev[i];
        if (r === r) { baseRev += r; scenRev += r * k; }
      }
    }
    return { base, scen, baseRev, scenRev };
  }

  const api = { DIMS, prepare, select, options, mask, monthly, total, groupTotals, quantile, forecastSeries, band,
    backtest, backtestBy, methodScores, seasonality, zeroMonths, stockouts, anomalies, scenario };
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
  else root.CelerisModel = api;
})(typeof globalThis !== 'undefined' ? globalThis : this);
