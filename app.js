/* Celeris demand planning dashboard.
   Reads window.CELERIS, written by dashboard.py from the published pipeline outputs. No number on the page is typed in by hand. */
(function () {
  'use strict';
  const D = window.CELERIS, Mo = window.CelerisModel;
  const view = document.getElementById('view');
  if (!D || !Mo || !window.Plotly) {
    view.innerHTML = '<div class="empty">Dashboard data not found. From the project folder run <code>python run.py</code> and then ' +
      '<code>python src/dashboard.py</code>, then reload this page.</div>';
    document.body.dataset.status = 'nodata';
    return;
  }

  const M = Mo.prepare(D);
  const HM = D.meta.hist_months, FM = D.meta.fc_months, BM = D.meta.ho_months;
  const H = M.H, F = M.F, B = M.B, SEL = D.meta.selected_model;
  const DIMS = [['family', 'Family', 'families'], ['sku', 'SKU', 'SKUs'], ['region', 'Region', 'regions'],
    ['channel', 'Channel', 'channels'], ['customer', 'Customer', 'customers']];
  const LABEL = Object.fromEntries(DIMS.map(([d, l]) => [d, l]));

  /* Black-and-white palette: identity comes from line style and position, never hue. */
  const INK = '#111111', MID = '#6f6f6f', SOFT = '#b5b5b5', FAINT = '#dcdcdc';
  const WASH = 'rgba(17,17,17,0.09)', ZONE = 'rgba(17,17,17,0.035)', GRID = '#efefef', AXIS = '#cccccc';
  const FONT = getComputedStyle(document.body).fontFamily;

  /* ---------- formatting ---------- */
  const nf = new Intl.NumberFormat('en-US', { maximumFractionDigits: 0 });
  const ok = v => v !== null && v !== undefined && v === v;
  const fmt = v => (ok(v) ? nf.format(Math.round(v)) : '—');
  const compact = v => {
    if (!ok(v)) return '—';
    const a = Math.abs(v);
    if (a >= 1e9) return (v / 1e9).toFixed(2) + 'B';
    if (a >= 1e6) return (v / 1e6).toFixed(a >= 1e8 ? 0 : 1) + 'M';
    if (a >= 1e4) return (v / 1e3).toFixed(0) + 'K';
    return fmt(v);
  };
  const money = v => (ok(v) ? (v < 0 ? '−$' : '$') + compact(Math.abs(v)) : '—');
  const pct = (v, d = 1) => (ok(v) ? (100 * v).toFixed(d) + '%' : '—');
  const spct = (v, d = 1) => (ok(v) ? (v >= 0 ? '+' : '−') + Math.abs(100 * v).toFixed(d) + '%' : '—');
  const sfmt = v => (ok(v) ? (v >= 0 ? '+' : '−') + nf.format(Math.abs(Math.round(v))) : '—');
  const MON = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];
  const mon = ym => (ym ? MON[+ym.slice(5, 7) - 1] + ' ' + ym.slice(0, 4) : '');
  const esc = s => String(s === null || s === undefined ? '' : s).replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  const pretty = s => s.replace(/_Pct$/, ' (%)').replace(/_/g, ' ');
  const sum = it => { let x = 0; for (const v of it) if (ok(v)) x += v; return x; };
  const name = (d, s) => D.dims[d][M.dim[d][s]];
  const recordId = i => (D.meta.record_prefix ? D.meta.record_prefix + String(D.anom.id[i]).padStart(7, '0') : D.anom.id[i]);
  const fmtBy = (f, v) => (f === 'pct' ? pct(v) : f === 'money' ? money(v) : f === 'dec' ? (ok(v) ? (+v).toFixed(2) : '—') : f === 'text' ? esc(v) : fmt(v));
  const windowLabel = (a, b) => `${mon(a)} – ${mon(b)}`;

  /* ---------- state, URL hash and filters ---------- */
  const state = {
    view: 'overview',
    f: { family: null, sku: null, region: null, channel: null, customer: null },
    ui: { measure: 'units', anomType: null, accDim: 'family', drvFamily: null, drvPeriod: 'Recent', indicator: null,
      shock: -3, start: 0, horizon: 6, level: 'family', rank: 'upside' },
  };

  function readHash() {
    const [v, q] = location.hash.slice(1).split('?');
    if (BYID[v]) state.view = v;
    const p = new URLSearchParams(q || '');
    for (const [d] of DIMS) {
      const i = p.has(d) ? D.dims[d].indexOf(p.get(d)) : -1;
      state.f[d] = i >= 0 ? i : null;
    }
  }

  function writeHash() {
    const p = new URLSearchParams();
    for (const [d] of DIMS) if (state.f[d] !== null) p.set(d, D.dims[d][state.f[d]]);
    const q = p.toString(), h = '#' + state.view + (q ? '?' + q : '');
    if (location.hash !== h) { try { history.replaceState(null, '', h); } catch (e) { /* file:// in some browsers */ } }
  }

  function reconcile(changed) {
    for (let pass = 0; pass < 3; pass++) {
      for (const [d] of DIMS) {
        if (d === changed || state.f[d] === null) continue;
        if (!Mo.options(M, state.f, d).includes(state.f[d])) state.f[d] = null;
      }
    }
  }

  const filterEl = document.getElementById('filters'), tabsEl = document.getElementById('tabs');

  function optionLabel(d, k) {
    if (d !== 'sku') return D.dims[d][k];
    const desc = D.skus.desc[k] || '';
    return D.dims.sku[k] + (desc ? ' · ' + (desc.length > 34 ? desc.slice(0, 33) + '…' : desc) : '');
  }

  function skuRegions(list) {
    const seen = new Set();
    for (const s of list) seen.add(M.dim.sku[s] * 16 + M.dim.region[s]);
    return seen.size;
  }

  function renderFilters(list) {
    let html = '';
    for (const [d, label, plural] of DIMS) {
      const cur = state.f[d];
      html += `<label>${label}<select data-dim="${d}" class="${cur !== null ? 'on' : ''}"><option value="">All ${plural}</option>`;
      for (const k of Mo.options(M, state.f, d)) html += `<option value="${k}"${k === cur ? ' selected' : ''}>${esc(optionLabel(d, k))}</option>`;
      html += '</select></label>';
    }
    const active = DIMS.some(([d]) => state.f[d] !== null);
    html += `<button type="button" class="reset"${active ? '' : ' disabled'}>Clear filters</button>`;
    html += `<span class="count">${fmt(skuRegions(list))} SKU–region series in view</span>`;
    filterEl.innerHTML = html;
  }

  filterEl.addEventListener('change', e => {
    const d = e.target.dataset.dim;
    if (!d) return;
    state.f[d] = e.target.value === '' ? null : +e.target.value;
    reconcile(d);
    go();
  });
  filterEl.addEventListener('click', e => {
    if (!e.target.classList.contains('reset')) return;
    for (const [d] of DIMS) state.f[d] = null;
    go();
  });

  /* ---------- charts ---------- */
  const charts = new Map();
  let seq = 0;

  function merge(a, b) {
    for (const k of Object.keys(b)) {
      if (b[k] && typeof b[k] === 'object' && !Array.isArray(b[k]) && a[k] && typeof a[k] === 'object' && !Array.isArray(a[k])) merge(a[k], b[k]);
      else a[k] = b[k];
    }
    return a;
  }

  function baseLayout(extra) {
    return merge({
      font: { family: FONT, size: 12, color: '#333' },
      paper_bgcolor: '#fff', plot_bgcolor: '#fff',
      // Fixed margins: automatic margins trigger async redraws that race with view changes.
      margin: { l: 54, r: 18, t: 34, b: 34 },
      xaxis: { showgrid: false, linecolor: AXIS, ticks: 'outside', tickcolor: AXIS, ticklen: 4, zeroline: false, fixedrange: true },
      yaxis: { gridcolor: GRID, zeroline: false, showline: false, fixedrange: true, rangemode: 'tozero', tickformat: '~s' },
      hovermode: 'x unified',
      hoverlabel: { bgcolor: '#fff', bordercolor: '#111', font: { family: FONT, size: 12, color: '#111' } },
      legend: { orientation: 'h', x: 0, xanchor: 'left', y: 1, yanchor: 'bottom', traceorder: 'normal', font: { size: 12, color: '#444' } },
      bargap: 0.38, bargroupgap: 0.1,
    }, extra || {});
  }

  /* Left margin wide enough for category labels on horizontal bar charts. */
  const labelWidth = names => 16 + Math.ceil(6.7 * Math.max(4, ...names.map(n => String(n).length)));

  function card(title, sub, opts) {
    opts = opts || {};
    const id = 'c' + (++seq);
    const tools = (opts.tools || '') + (opts.table === false ? '' : `<button type="button" class="tbtn" data-table="${id}">Table</button>`);
    return {
      id,
      html: `<section class="card${opts.cls ? ' ' + opts.cls : ''}" id="${id}-card"><div class="ch"><div><h3>${title}</h3>` +
        `${sub ? `<p class="cs">${sub}</p>` : ''}</div><div class="tools">${tools}</div></div>` +
        `<div class="chart ${opts.size || ''}" id="${id}" role="img" aria-label="${esc(title)}"></div><div class="tablebox" id="${id}-table"></div>` +
        `<p class="note" id="${id}-note">${opts.note || ''}</p></section>`,
    };
  }

  function plot(id, traces, layout) {
    const el = document.getElementById(id);
    charts.set(id, traces);
    Plotly.newPlot(el, traces, baseLayout(layout), { displayModeBar: false, responsive: true });
  }

  function setNote(id, html) { const el = document.getElementById(id + '-note'); if (el) el.innerHTML = html; }

  function showKey(k) { return /^\d{4}-\d{2}-01$/.test(k) ? mon(k.slice(0, 7)) : k; }

  function traceTable(id) {
    const traces = (charts.get(id) || []).filter(t => t.name && !(t.meta && t.meta.skip));
    if (!traces.length) return '<p class="note">No data in this selection.</p>';
    const horiz = traces[0].orientation === 'h', keys = [], seen = new Set();
    const maps = traces.map(t => {
      const m = new Map(), ks = (horiz ? t.y : t.x) || [], vs = (horiz ? t.x : t.y) || [];
      ks.forEach((k, i) => { m.set(String(k), vs[i]); if (!seen.has(String(k))) { seen.add(String(k)); keys.push(String(k)); } });
      return m;
    });
    if (horiz) keys.reverse();
    const key = (traces[0].meta && traces[0].meta.key) || '';
    let html = `<table class="t"><thead><tr><th>${esc(key)}</th>${traces.map(t => `<th class="n">${esc((t.meta && t.meta.col) || t.name)}</th>`).join('')}</tr></thead><tbody>`;
    for (const k of keys) {
      html += `<tr><td>${esc(showKey(k))}</td>${traces.map((t, j) => `<td class="n">${fmtBy(t.meta && t.meta.fmt, maps[j].get(k))}</td>`).join('')}</tr>`;
    }
    return html + '</tbody></table>';
  }

  /* Old charts are detached with the view and purged a moment later: purging at once breaks Plotly
     redraws that are still pending when views change quickly. Purging frees their resize listeners. */
  function purge() {
    const old = [...charts.keys()].map(id => document.getElementById(id)).filter(Boolean);
    charts.clear();
    if (old.length) setTimeout(() => old.forEach(el => Plotly.purge(el)), 1500);
  }

  const lastValid = a => { for (let i = a.length - 1; i >= 0; i--) if (ok(a[i])) return i; return -1; };
  const X = ym => ym + '-01';
  const cut = () => HM[H - 1] + '-16';

  function zoneShapes(end) {
    return {
      shapes: [
        { type: 'rect', xref: 'x', yref: 'paper', x0: cut(), x1: end, y0: 0, y1: 1, fillcolor: ZONE, line: { width: 0 }, layer: 'below' },
        { type: 'line', xref: 'x', yref: 'paper', x0: cut(), x1: cut(), y0: 0, y1: 1, line: { color: SOFT, width: 1 } },
      ],
      annotations: [
        { xref: 'x', yref: 'paper', x: cut(), y: 0.99, xanchor: 'left', yanchor: 'top', xshift: 6, showarrow: false, text: 'FORECAST', font: { size: 10, color: MID } },
        { xref: 'x', yref: 'paper', x: cut(), y: 0.99, xanchor: 'right', yanchor: 'top', xshift: -6, showarrow: false, text: 'HISTORY', font: { size: 10, color: MID } },
      ],
    };
  }

  /* History and forecast on one continuous timeline, forecast shaded and dashed. */
  function timeline(id, list, measure) {
    const revenue = measure === 'revenue', traces = [];
    const hx = HM.map(X), fx = FM.map(X);
    const hist = Mo.monthly(revenue ? M.hr : M.hd, H, list);
    const band = revenue ? null : Mo.band(M, list);
    const fut = revenue ? Mo.monthly(M.fc.rev, F, list) : band.p50;
    const vt = revenue ? '$%{y:,.0f}' : '%{y:,.0f}', f = revenue ? 'money' : 'int';
    if (band) {
      traces.push({ x: fx, y: Array.from(band.lo), type: 'scatter', mode: 'lines', line: { width: 0 }, hoverinfo: 'skip', showlegend: false, name: 'P10', meta: { fmt: f, col: 'P10' } });
      traces.push({ x: fx, y: Array.from(band.hi), customdata: Array.from(band.lo), type: 'scatter', mode: 'lines', line: { width: 0 }, fill: 'tonexty',
        fillcolor: WASH, name: 'P10–P90 range', hovertemplate: 'P10–P90 %{customdata:,.0f} – %{y:,.0f}<extra></extra>', meta: { fmt: f, col: 'P90' } });
      const ship = Mo.monthly(M.hs, H, list);
      traces.push({ x: hx, y: Array.from(ship), type: 'scatter', mode: 'lines', name: 'Shipped', line: { color: SOFT, width: 1.5 },
        hovertemplate: 'Shipped ' + vt + '<extra></extra>', meta: { fmt: f } });
    }
    traces.push({ x: hx, y: Array.from(hist), type: 'scatter', mode: 'lines', name: revenue ? 'Revenue (shipped)' : 'Demand (unconstrained)',
      line: { color: INK, width: 2 }, hovertemplate: (revenue ? 'Revenue ' : 'Demand ') + vt + '<extra></extra>', meta: { fmt: f, key: 'Month' } });
    const last = lastValid(hist);
    if (last >= 0 && ok(fut[0])) {
      traces.push({ x: [hx[last], fx[0]], y: [hist[last], fut[0]], type: 'scatter', mode: 'lines', line: { color: INK, width: 2, dash: 'dash' },
        hoverinfo: 'skip', showlegend: false, name: '', meta: { skip: true } });
    }
    traces.push({ x: fx, y: Array.from(fut), type: 'scatter', mode: 'lines', name: revenue ? 'Plan revenue' : 'Forecast P50',
      line: { color: INK, width: 2, dash: 'dash' }, hovertemplate: (revenue ? 'Plan ' : 'Forecast ') + vt + '<extra></extra>', meta: { fmt: f } });
    // Legend and table order: demand, shipped, forecast, range.
    const rank = t => (t.meta && t.meta.key ? 0 : t.name === 'Shipped' ? 1 : t.line && t.line.dash ? 2 : 3);
    traces.sort((a, b) => rank(a) - rank(b));
    const end = FM[F - 1] + '-20';
    plot(id, traces, merge({
      legend: { traceorder: 'normal' },
      xaxis: { type: 'date', range: [HM[0].slice(0, 4) + '-01-01', end], dtick: 'M12', tickformat: '%Y', tick0: HM[0] + '-01' },
      yaxis: { tickprefix: revenue ? '$' : '' },
    }, zoneShapes(end)));
    if (!band) return 'History revenue is reconciled shipment revenue. Plan revenue is forecast units × planning price, including announced annual increases.';
    if (band.method === 'series') return 'Band: the model’s own P10–P90 range for this SKU–region series. Grey line: shipments; the gap above it is demand restored from stockout records.';
    if (band.method === 'backtest') {
      return `Band: P10–P90 range for this selection. It applies the spread of monthly actual ÷ forecast in the ${windowLabel(BM[0], BM[B - 1])} backtest ` +
        `(×${band.qlo.toFixed(2)} to ×${band.qhi.toFixed(2)} of P50); row-level P10/P90 values cannot be added across series. ` +
        'Grey line: shipments; the gap above it is demand restored from stockout records.';
    }
    return 'Band: sum of row-level P10 and P90. This overstates the range of a total; too few backtest months exist for this selection to calibrate it.';
  }

  /* Last 19 months of demand vs the 19-month plan, by one dimension. */
  function mixChart(id, list, d) {
    const prior = Mo.groupTotals(M, M.hd, H, list, d, H - F, H), plan = Mo.groupTotals(M, M.fc.p50, F, list, d);
    const keys = [...new Set([...prior.keys(), ...plan.keys()])].sort((a, b) => (plan.get(a) || 0) - (plan.get(b) || 0));
    const total = sum(plan.values()), names = keys.map(k => D.dims[d][k]);
    plot(id, [
      { type: 'bar', orientation: 'h', y: names, x: keys.map(k => prior.get(k) || 0), name: `Last ${F} months (demand)`,
        marker: { color: SOFT, cornerradius: 3 }, hovertemplate: '%{x:,.0f}', meta: { fmt: 'int', key: LABEL[d] } },
      { type: 'bar', orientation: 'h', y: names, x: keys.map(k => plan.get(k) || 0), name: `Next ${F} months (plan)`,
        marker: { color: INK, cornerradius: 3 }, text: keys.map(k => (total ? pct((plan.get(k) || 0) / total, 0) : '')),
        textposition: 'outside', textfont: { size: 11, color: '#444' }, cliponaxis: false, hovertemplate: '%{x:,.0f}', meta: { fmt: 'int' } },
    ], {
      barmode: 'group', hovermode: 'y unified', margin: { r: 44, l: labelWidth(names) },
      xaxis: { showgrid: true, gridcolor: GRID, tickformat: '~s', showline: false, ticks: '' },
      yaxis: { gridcolor: 'rgba(0,0,0,0)', rangemode: 'normal', tickformat: '' },
    });
  }

  /* ---------- small HTML helpers ---------- */
  const tile = (l, v, n, cls) => `<div class="tile ${cls || ''}"><div class="l">${l}</div><div class="v">${v}</div>${n ? `<div class="n">${n}</div>` : ''}</div>`;
  const seg = (key, opts, cur) => `<div class="seg" role="group">${opts.map(([v, l]) => `<button type="button" data-ui="${key}" data-v="${v}" class="${String(v) === String(cur) ? 'on' : ''}" aria-pressed="${String(v) === String(cur)}">${l}</button>`).join('')}</div>`;
  const PART = {
    both: 'History and forecast',
    history: `Training data · cleaned history ${windowLabel(HM[0], HM[H - 1])}`,
    forecast: `Prediction · forecast ${windowLabel(FM[0], FM[F - 1])}`,
  };
  const head = (part, title, text) => `<div class="head"><div class="part">${PART[part]}</div><h2>${title}</h2><p>${text}</p></div>`;
  const empty = text => `<div class="empty">${text}</div>`;
  const bar = (v, max, cls) => `<span class="ibar"><i class="${cls || ''}" style="width:${max > 0 ? Math.max(1, (110 * v) / max) : 1}px"></i>${fmt(v)}</span>`;

  function spark(values) {
    const w = 96, h = 22, pts = values.filter(ok);
    if (pts.length < 2) return '';
    const max = Math.max(...pts), min = Math.min(0, ...pts);
    const xy = values.map((v, i) => (ok(v) ? [(i / (values.length - 1)) * (w - 4) + 2, h - 3 - ((v - min) / (max - min || 1)) * (h - 6)] : null)).filter(Boolean);
    const [lx, ly] = xy[xy.length - 1];
    return `<svg class="spark" width="${w}" height="${h}" aria-hidden="true"><polyline fill="none" stroke="#111" stroke-width="1.25" stroke-linejoin="round" points="${xy.map(p => p.map(v => v.toFixed(1)).join(',')).join(' ')}"/><circle cx="${lx}" cy="${ly}" r="2.2" fill="#111"/></svg>`;
  }

  /* ---------- events ---------- */
  const SCOPE = { Region: 'region', Product_Family: 'family', Channel: 'channel' };

  /* Planned P50 units inside an event's scope and months for the selection; null if it does not touch the forecast. */
  function eventScope(e, list) {
    const start = e.Start_Date.slice(0, 7), end = (e.End_Date || FM[F - 1]).slice(0, 7);
    if (end < FM[0] || start > FM[F - 1]) return null;
    const t0 = start <= FM[0] ? 0 : FM.indexOf(start), t1 = end >= FM[F - 1] ? F - 1 : FM.indexOf(end);
    let match;
    if (e.Scope_Type === 'Global') match = () => true;
    else if (e.Scope_Type === 'Customer') {
      const [c, r] = e.Scope_Value.split(' | '), ci = D.dims.customer.indexOf(c), ri = D.dims.region.indexOf(r);
      match = s => M.dim.customer[s] === ci && M.dim.region[s] === ri;
    } else if (SCOPE[e.Scope_Type]) {
      const d = SCOPE[e.Scope_Type], k = D.dims[d].indexOf(e.Scope_Value);
      match = s => M.dim[d][s] === k;
    } else return null;
    if (t0 < 0 || t1 < 0) return null;
    let units = 0, hit = false;
    for (const s of list) {
      if (!match(s)) continue;
      for (let t = t0; t <= t1; t++) { const v = M.fc.p50[s * F + t]; if (ok(v)) { units += v; hit = true; } }
    }
    return hit ? { units, start, end: e.End_Date ? end : '' } : null;
  }

  function upcomingEvents(list) {
    return D.events.map(e => ({ e, scope: eventScope(e, list) })).filter(x => x.scope);
  }

  /* ---------- views ---------- */
  function overview({ list }) {
    const hist = Mo.monthly(M.hd, H, list), plan = Mo.monthly(M.fc.p50, F, list);
    const prior = Mo.total(hist, H - F, H), planT = Mo.total(plan), rev = Mo.total(Mo.monthly(M.fc.rev, F, list));
    const bt = Mo.backtest(M, list), live = Mo.forecastSeries(M, list);
    const skus = new Set(live.map(s => M.dim.sku[s])).size, regions = new Set(live.map(s => M.dim.region[s])).size;
    const tl = card('Units and revenue, history into forecast', 'Monthly totals for the current filters.',
      { tools: seg('measure', [['units', 'Units'], ['revenue', 'Revenue']], state.ui.measure), size: 'tall' });
    const fam = card('Mix by family', `Last ${F} months of demand against the ${F}-month plan. Labels give each plan share.`);
    const reg = card('Mix by region', 'Same comparison by delivery region.', { size: 'short' });
    const chn = card('Mix by channel', 'Same comparison by sales channel.', { size: 'short' });
    view.innerHTML = head('both', 'Executive overview', 'Where demand has been, where the plan takes it, and how far to trust it.') +
      `<div class="tiles">` +
      tile(`${F}-month demand plan (P50)`, `${fmt(planT)}<small> units</small>`, prior > 0 ? `${spct(planT / prior - 1)} vs the previous ${F} months (${fmt(prior)})` : 'No demand history in the previous 19 months', 'hero') +
      tile('Estimated plan revenue', money(rev), 'Planning prices incl. announced increases') +
      tile('Backtest error (WAPE)', pct(bt.wape), bt.rows ? `${spct(bt.bias)} bias · ${windowLabel(BM[0], BM[B - 1])}` : 'No backtest rows for this selection') +
      tile('Series in plan', fmt(live.length), `${fmt(skus)} SKUs · ${fmt(regions)} regions`) +
      `</div>${tl.html}<div class="grid2 row"><section class="card"><div class="ch"><div><h3>Key findings</h3>` +
      `<p class="cs">Computed from the pipeline outputs for this selection.</p></div></div><ol class="findings">` +
      findings(list).map(x => `<li>${x}</li>`).join('') + `</ol></section>${fam.html}</div><div class="grid2">${reg.html}${chn.html}</div>`;
    setNote(tl.id, timeline(tl.id, list, state.ui.measure));
    mixChart(fam.id, list, 'family');
    mixChart(reg.id, list, 'region');
    mixChart(chn.id, list, 'channel');
  }

  function findings(list) {
    const out = [], hist = Mo.monthly(M.hd, H, list), plan = Mo.monthly(M.fc.p50, F, list);
    const prior = Mo.total(hist, H - F, H), planT = Mo.total(plan);
    if (planT > 0) {
      out.push(prior > 0
        ? `The ${F}-month plan is <b>${fmt(planT)} units</b>, <b>${spct(planT / prior - 1)}</b> against the previous ${F} months of unconstrained demand (${fmt(prior)}).`
        : `The ${F}-month plan is <b>${fmt(planT)} units</b>. This selection has no demand in the previous ${F} months, so it is a launch or a reactivated series.`);
      let hi = 0, lo = 0;
      for (let t = 0; t < F; t++) { if (plan[t] > plan[hi]) hi = t; if (plan[t] < plan[lo]) lo = t; }
      out.push(`Planned volume peaks in <b>${mon(FM[hi])}</b> at ${fmt(plan[hi])} units and is lowest in ${mon(FM[lo])} at ${fmt(plan[lo])}.`);
    } else {
      out.push('No forecast volume falls in this selection.');
    }
    if (state.f.family === null && planT > 0 && prior > 0) {
      const a = Mo.groupTotals(M, M.hd, H, list, 'family', H - F, H), b = Mo.groupTotals(M, M.fc.p50, F, list, 'family');
      let top = null, shift = null;
      for (const k of new Set([...a.keys(), ...b.keys()])) {
        const sa = (a.get(k) || 0) / prior, sb = (b.get(k) || 0) / planT;
        if (!top || sb > top.sb) top = { k, sb };
        if (!shift || Math.abs(sb - sa) > Math.abs(shift.sb - shift.sa)) shift = { k, sa, sb };
      }
      out.push(`<b>${esc(D.dims.family[top.k])}</b> is the largest family in the plan at ${pct(top.sb)} of units. ` +
        `The largest mix shift is ${esc(D.dims.family[shift.k])}: ${pct(shift.sa)} of recent demand, ${pct(shift.sb)} of the plan.`);
    }
    const bt = Mo.backtest(M, list);
    if (bt.rows) {
      const naive = Mo.methodScores(M, list).find(m => m.method === 'Seasonal naive');
      let s = `In the ${windowLabel(BM[0], BM[B - 1])} backtest the ${esc(SEL.toLowerCase())} scored <b>${pct(bt.wape)} WAPE</b> with ${spct(bt.bias)} bias`;
      s += naive && ok(naive.wape) ? `, against ${pct(naive.wape)} for a seasonal-naive baseline.` : '.';
      if (state.f.region === null) {
        const by = Mo.backtestBy(M, list, 'region');
        let worst = null;
        for (const [k, g] of by) if (g.y >= 0.05 * bt.demand && (!worst || g.wape > worst.g.wape)) worst = { k, g };
        if (worst) s += ` The hardest region is ${esc(D.dims.region[worst.k])} at ${pct(worst.g.wape)}.`;
      }
      out.push(s);
    }
    const st = Mo.stockouts(M, list);
    if (st.rows.length) {
      const lost = new Map();
      let total = 0;
      for (const i of st.rows) { total += D.stock.lost[i]; lost.set(D.stock.reason[i], (lost.get(D.stock.reason[i]) || 0) + D.stock.lost[i]); }
      const [rk, rv] = [...lost].sort((a, b) => b[1] - a[1])[0];
      out.push(`Stockouts lost <b>${fmt(total)} units</b> of orders across ${fmt(st.rows.length)} SKU–region months, ${pct(total ? rv / total : NaN, 0)} of them from ${esc(D.stock_reasons[rk].toLowerCase())}. ` +
        `History counts requested units in those months${st.restoredCells ? `, and ${fmt(st.restoredCells)} undocumented allocation months were scaled back up by ${fmt(st.restoredUnits)} units` : ''}.`);
    }
    const ev = upcomingEvents(list);
    if (ev.length) {
      const key = ev.filter(x => x.e.Scope_Type !== 'Global' && !['Holiday', 'Price Change'].includes(x.e.Event_Type))
        .sort((a, b) => (b.scope.start >= FM[0]) - (a.scope.start >= FM[0]) || b.scope.units - a.scope.units)[0];
      out.push(`${ev.length} calendar event${ev.length > 1 ? 's' : ''} overlap the forecast window for this selection.` +
        (key ? ` Most relevant: <b>${esc(key.e.Event_ID)}</b> (${esc(key.e.Event_Type.toLowerCase())}, ${key.scope.start >= FM[0] ? mon(key.scope.start) : 'from ' + mon(key.scope.start)}` +
          `${key.scope.end && key.scope.end !== key.scope.start ? ' – ' + mon(key.scope.end) : ''}): ${esc(key.e.Description)}. ${fmt(key.scope.units)} planned units fall in its scope.` : ''));
    }
    return out;
  }

  function health({ list, filtered }) {
    const man = D.meta.manifest, rows = Mo.anomalies(M, list, filtered);
    const byType = new Map();
    for (const i of rows) { const t = D.anom_lookup.type[D.anom.type[i]]; byType.set(t, (byType.get(t) || 0) + 1); }
    const files = [...new Set(D.quality.map(q => q.File))];
    const maxAffected = Math.max(...D.quality.map(q => q.Affected));
    let issues = `<table class="t"><thead><tr><th>Issue</th><th>Rows affected</th>${filtered ? '<th class="n">In selection</th>' : ''}<th>Action taken</th></tr></thead><tbody>`;
    for (const f of files) {
      const part = D.quality.filter(q => q.File === f).sort((a, b) => b.Affected - a.Affected);
      issues += `<tr class="sub"><td colspan="${filtered ? 4 : 3}">${esc(f)}.csv · ${fmt(man.input_rows[f])} input rows</td></tr>`;
      for (const q of part) {
        issues += `<tr><td>${esc(q.Issue)}</td><td>${bar(q.Affected, maxAffected)}</td>` +
          (filtered ? `<td class="n">${byType.has(q.Issue) ? fmt(byType.get(q.Issue)) : '<span class="muted">—</span>'}</td>` : '') +
          `<td class="muted">${esc(q.Action)}</td></tr>`;
      }
    }
    issues += '</tbody></table>';
    const steps = D.waterfall.map(s => `<div class="${s.kind === 'relative' ? 'minus' : 'total'}">${esc(s.label)}</div>` +
      `<div class="n ${s.kind === 'relative' ? 'minus' : 'total'}">${s.kind === 'relative' ? sfmt(s.value) : fmt(s.value)}</div>`).join('');
    const maxDistinct = Math.max(...D.distinct.map(d => d.before));
    const distinct = `<table class="t"><thead><tr><th>Column</th><th>Distinct raw values</th><th>After cleaning</th></tr></thead><tbody>` +
      D.distinct.map(d => `<tr><td>${esc(pretty(d.column))}</td><td>${bar(d.before, maxDistinct, 'g')}</td><td>${bar(d.after, maxDistinct)}</td></tr>`).join('') + '</tbody></table>';
    let profile = '<table class="t"><thead><tr><th>File</th><th>Column</th><th class="n">Rows</th><th class="n">Blank</th><th class="n">Distinct</th></tr></thead><tbody>';
    for (const p of D.profile) profile += `<tr><td>${esc(p.File)}</td><td>${esc(p.Column)}</td><td class="n">${fmt(p.Rows)}</td><td class="n">${fmt(p.Blank)}</td><td class="n">${fmt(p.Distinct)}</td></tr>`;
    profile += '</tbody></table>';
    view.innerHTML = head('history', 'Data health', 'What was wrong in the supplied files, what the pipeline did about it, and what the cleaned history looks like afterwards.') +
      `<div class="tiles">${tile('Raw ERP lines', fmt(man.input_rows.train), 'train.csv as supplied')}` +
      tile('Clean monthly rows', fmt(man.clean_rows), 'One row per month, SKU and region') +
      tile('Rows with usable demand', fmt(man.scorable_history), pct(man.scorable_history / man.clean_rows) + ' of clean rows') +
      tile('Anomaly register entries', fmt(rows.length), filtered ? 'Matching the filters' : 'All files') + '</div>' +
      `<div class="grid2 row"><section class="card"><div class="ch"><div><h3>Before and after cleaning</h3><p class="cs">How raw ERP lines become the training table.</p></div></div><div class="steps">${steps}</div></section>` +
      `<section class="card"><div class="ch"><div><h3>Label consolidation</h3><p class="cs">Distinct values in the raw extract against the cleaned history.</p></div></div>${distinct}</section></div>` +
      `<section class="card"><div class="ch"><div><h3>Issues by file and type</h3><p class="cs">File-level audit across the complete dataset. One row can carry several issues.` +
      `${filtered ? ' “In selection” counts register entries that match the filters.' : ''}</p></div></div>${issues}</section>` +
      `<section class="card"><details><summary><b>Input column profiles</b> <span class="muted">· rows, blanks and distinct values per supplied column</span></summary><div class="scroll" style="margin-top:10px">${profile}</div></details></section>`;
  }

  function explorer({ list }) {
    const path = ['family', 'sku', 'region', 'customer'], level = path.find(d => state.f[d] === null);
    let crumbs = '<a data-crumb="0">All families</a>';
    path.forEach((d, i) => { if (state.f[d] !== null) crumbs += `<span class="sep">›</span><a data-crumb="${i + 1}">${esc(D.dims[d][state.f[d]])}</a>`; });
    const groups = new Map();
    for (const s of list) {
      const k = level ? M.dim[level][s] : -1;
      const g = groups.get(k) || { d: 0, ship: 0, obs: 0, zero: 0, corr: 0, last: 0, prev: 0, q: new Array(Math.floor(H / 3)).fill(0), any: false };
      for (let t = 0; t < H; t++) {
        const c = s * H + t, v = M.hd[c], w = M.hs[c];
        if (ok(w)) g.ship += w;
        if (!ok(v)) continue;
        g.any = true; g.d += v; g.obs++;
        if (t < g.q.length * 3) g.q[Math.floor(t / 3)] += v;
        if (v === 0) g.zero++;
        if (ok(w) && v > w) g.corr++;
        if (t >= H - 12) g.last += v; else if (t >= H - 24) g.prev += v;
      }
      groups.set(k, g);
    }
    const total = sum([...groups.values()].map(g => g.d));
    let drill = '';
    if (level) {
      const rows = [...groups].filter(([, g]) => g.any).sort((a, b) => b[1].d - a[1].d).slice(0, 300);
      drill = `<table class="t"><thead><tr><th>${LABEL[level]}</th><th class="n">Demand ${HM[0].slice(0, 4)}–${HM[H - 1].slice(0, 4)}</th><th class="n">Share</th>` +
        '<th class="n">Last 12 mo</th><th class="n">vs prior 12</th><th class="n">Stockout-corrected months</th><th class="n">Zero months</th><th class="n">Observed months</th><th>Quarterly trend</th><th></th></tr></thead><tbody>' +
        rows.map(([k, g]) => `<tr class="click" tabindex="0" data-set="${level}:${k}"><td>${esc(D.dims[level][k])}${level === 'sku' ? `<div class="muted">${esc(D.skus.desc[k])}</div>` : ''}</td>` +
          `<td class="n">${fmt(g.d)}</td><td class="n">${pct(total ? g.d / total : NaN)}</td><td class="n">${fmt(g.last)}</td><td class="n">${g.prev > 0 ? spct(g.last / g.prev - 1) : '—'}</td>` +
          `<td class="n">${fmt(g.corr)}</td><td class="n">${fmt(g.zero)}</td><td class="n">${fmt(g.obs)}</td><td>${spark(g.q)}</td><td class="go">›</td></tr>`).join('') + '</tbody></table>';
    }
    const trend = card('Unconstrained demand and shipments', 'Black: demand with stockout months restored to requested units. Grey: units shipped.');
    const season = card('Seasonality', 'Average demand by calendar month, indexed to 100 = an average month.', { size: 'short' });
    const zeros = card('Zero-demand months', 'Months with a recorded zero order, as a share of observed series-months.', { size: 'short' });
    const pattern = card('Ordering patterns (last 24 months)', 'Series by demand class. ADI = average interval between orders; CV² = variability of order size.', { size: 'short' });
    const series = [...list].map(s => ({ s, d: Mo.total(M.hd.subarray(s * H, s * H + H)), z: (() => { let z = 0; for (let t = H - 24; t < H; t++) if (M.hd[s * H + t] === 0) z++; return z; })() }))
      .sort((a, b) => b.d - a.d).slice(0, 200);
    const life = `<table class="t"><thead><tr><th>SKU</th><th>Region</th><th>Customer</th><th>Lifecycle</th><th>Launch</th><th>EOL</th><th>Replaces</th>` +
      '<th>Ordering pattern</th><th class="n">ADI</th><th class="n">CV²</th><th class="n">Zero months (24)</th><th class="n">Demand</th></tr></thead><tbody>' +
      series.map(({ s, d, z }) => {
        const k = M.dim.sku[s], p = D.series.pattern[s];
        return `<tr><td title="${esc(D.skus.desc[k])}">${esc(D.dims.sku[k])}</td><td>${esc(name('region', s))}</td><td>${esc(name('customer', s))}</td>` +
          `<td>${esc(D.skus.status[k])}</td><td>${esc(D.skus.launch[k])}</td><td>${esc(D.skus.eol[k]) || '<span class="muted">—</span>'}</td><td>${esc(D.skus.replaces[k]) || '<span class="muted">—</span>'}</td>` +
          `<td>${p >= 0 ? esc(D.classes[p]) : '<span class="muted">—</span>'}</td><td class="n">${fmtBy('dec', D.series.adi[s])}</td><td class="n">${fmtBy('dec', D.series.cv2[s])}</td>` +
          `<td class="n">${fmt(z)}</td><td class="n">${fmt(d)}</td></tr>`;
      }).join('') + '</tbody></table>';
    const hasHistory = total > 0 || [...groups.values()].some(g => g.any);
    view.innerHTML = head('history', 'Demand explorer', 'Drill from family to SKU, region and customer. Clicking a row applies it as a filter everywhere.') +
      `<div class="crumbs">${crumbs}</div>` +
      (!hasHistory ? empty('No demand history matches these filters. Planned launches have a forecast only: see Forecast &amp; accuracy or Lifecycle &amp; events.') :
        (level ? `<section class="card"><div class="ch"><div><h3>By ${level === 'sku' ? 'SKU' : LABEL[level].toLowerCase()}</h3><p class="cs">Click a row to drill down. Trend shows demand per complete quarter.</p></div></div><div class="scroll">${drill}</div></section>` : '') +
        trend.html + `<div class="grid3 row">${season.html}${zeros.html}${pattern.html}</div>` +
        `<section class="card"><div class="ch"><div><h3>Lifecycle and ordering pattern by series</h3><p class="cs">Largest ${series.length} series in the selection by historical demand.</p></div></div><div class="scroll">${life}</div></section>`);
    if (!hasHistory) return;
    const hx = HM.map(X);
    plot(trend.id, [
      { x: hx, y: Array.from(Mo.monthly(M.hs, H, list)), type: 'scatter', mode: 'lines', name: 'Shipped', line: { color: SOFT, width: 1.5 }, hovertemplate: 'Shipped %{y:,.0f}<extra></extra>', meta: { fmt: 'int', key: 'Month' } },
      { x: hx, y: Array.from(Mo.monthly(M.hd, H, list)), type: 'scatter', mode: 'lines', name: 'Demand (unconstrained)', fill: 'tonexty', fillcolor: WASH, line: { color: INK, width: 2 }, hovertemplate: 'Demand %{y:,.0f}<extra></extra>', meta: { fmt: 'int' } },
    ], { xaxis: { type: 'date', dtick: 'M12', tickformat: '%Y' } });
    const sz = Mo.seasonality(M, list);
    plot(season.id, [{ type: 'bar', x: MON, y: sz.index, name: 'Index (100 = average month)', marker: { color: INK, cornerradius: 3 },
      customdata: sz.avg, hovertemplate: 'Index %{y:.0f} · avg %{customdata:,.0f} units<extra></extra>', meta: { fmt: 'int', key: 'Month' } }],
    { showlegend: false, hovermode: 'closest', yaxis: { tickformat: '' }, shapes: [{ type: 'line', xref: 'paper', x0: 0, x1: 1, y0: 100, y1: 100, line: { color: MID, width: 1 } }] });
    const zm = Mo.zeroMonths(M, list), years = [...zm.years.keys()].sort();
    plot(zeros.id, [{ type: 'bar', x: years, y: years.map(y => zm.years.get(y).zero / zm.years.get(y).observed), name: 'Zero-demand share',
      customdata: years.map(y => zm.years.get(y).zero), marker: { color: INK, cornerradius: 3 }, hovertemplate: '%{y:.1%} · %{customdata:,} zero months<extra></extra>', meta: { fmt: 'pct', key: 'Year' } }],
    { showlegend: false, hovermode: 'closest', yaxis: { tickformat: '.0%' }, xaxis: { type: 'category' } });
    setNote(zeros.id, `${fmt(zm.zeros)} zero months out of ${fmt(zm.observed)} observed. Gaps inside a series stay missing; they are not counted as zero.`);
    const counts = new Map();
    for (const s of list) { const p = D.series.pattern[s]; if (p >= 0) counts.set(p, (counts.get(p) || 0) + 1); }
    const cls = [...counts].sort((a, b) => a[1] - b[1]);
    plot(pattern.id, [{ type: 'bar', orientation: 'h', y: cls.map(([p]) => D.classes[p]), x: cls.map(([, n]) => n), name: 'Series',
      marker: { color: INK, cornerradius: 3 }, text: cls.map(([, n]) => fmt(n)), textposition: 'outside', cliponaxis: false, textfont: { size: 11, color: '#444' },
      hovertemplate: '%{x:,} series<extra></extra>', meta: { fmt: 'int', key: 'Pattern' } }],
    { showlegend: false, hovermode: 'closest', margin: { r: 40, l: labelWidth(cls.map(([p]) => D.classes[p])) }, xaxis: { showgrid: true, gridcolor: GRID, showline: false, ticks: '' }, yaxis: { gridcolor: 'rgba(0,0,0,0)', rangemode: 'normal', tickformat: '' } });
  }

  function anomaliesView({ list, filtered }) {
    const rows = Mo.anomalies(M, list, filtered), A = D.anom, L = D.anom_lookup;
    if (!rows.length) { view.innerHTML = head('history', 'Anomaly monitor', '') + empty('No anomaly register entries match these filters.'); return; }
    const counts = new Map();
    for (const i of rows) counts.set(A.type[i], (counts.get(A.type[i]) || 0) + 1);
    const types = [...counts].sort((a, b) => b[1] - a[1]);
    let type = L.type.indexOf(state.ui.anomType);
    if (!counts.has(type)) type = counts.has(L.type.indexOf('Unusual order')) ? L.type.indexOf('Unusual order') : types[0][0];
    state.ui.anomType = L.type[type];
    const hit = rows.filter(i => A.type[i] === type).sort((a, b) => A.t[a] - A.t[b] || (A.id[a] > A.id[b] ? 1 : -1));
    const byMonth = new Map();
    let outside = 0;
    for (const i of hit) {
      if (A.t[i] < 0) { outside++; continue; }
      const g = byMonth.get(A.t[i]) || { n: 0, reasons: new Map(), actions: new Map() };
      g.n++; g.reasons.set(A.reason[i], (g.reasons.get(A.reason[i]) || 0) + 1); g.actions.set(A.action[i], (g.actions.get(A.action[i]) || 0) + 1);
      byMonth.set(A.t[i], g);
    }
    const top = m => [...m].sort((a, b) => b[1] - a[1])[0][0];
    const chart = card(`${esc(L.type[type])} on the demand series`, 'Black line: monthly demand for the selection. Rings: months with flagged rows. Hover a ring for count, reason and action.', { size: 'tall' });
    const shown = hit.slice(0, 250);
    const table = `<table class="t"><thead><tr><th>Record</th><th>Month</th><th>SKU</th><th>Region</th><th>Customer</th><th>Reason</th><th>Action</th><th>Calendar events</th></tr></thead><tbody>` +
      shown.map(i => {
        const s = A.s[i];
        return `<tr><td>${esc(recordId(i))}</td><td>${A.t[i] >= 0 ? HM[A.t[i]] : '<span class="muted">outside window</span>'}</td>` +
          (s >= 0 ? `<td>${esc(name('sku', s))}</td><td>${esc(name('region', s))}</td><td>${esc(name('customer', s))}</td>` : '<td colspan="3" class="muted">Unresolved key (quarantined)</td>') +
          `<td>${esc(L.reason[A.reason[i]])}</td><td class="muted">${esc(L.action[A.action[i]])}</td><td class="muted">${esc(L.calendar_events[A.events[i]])}</td></tr>`;
      }).join('') + '</tbody></table>';
    view.innerHTML = head('history', 'Anomaly monitor', 'Every flag the pipeline raised, placed on the time series with its type, reason and the action taken. Errors were fixed; real events were kept and modelled or reviewed.') +
      `<div class="chips" role="group" aria-label="Issue type">${types.map(([k, n]) => `<button type="button" data-ui="anomType" data-v="${esc(L.type[k])}" class="${k === type ? 'on' : ''}">${esc(L.type[k])}<span>${fmt(n)}</span></button>`).join('')}</div>` +
      chart.html +
      `<section class="card"><div class="ch"><div><h3>Register entries · ${esc(L.type[type])}</h3><p class="cs">${fmt(hit.length)} entries${outside ? `, ${fmt(outside)} dated outside the history window` : ''}. Showing the first ${fmt(shown.length)}.</p></div>` +
      `<div class="tools"><button type="button" class="btn" data-dl="anomType">Download these ${fmt(hit.length)}</button><button type="button" class="btn" data-dl="anomalies">Download full register for selection</button></div></div><div class="scroll">${table}</div></section>`;
    const demand = Mo.monthly(M.hd, H, list), ts = [...byMonth.keys()].sort((a, b) => a - b);
    plot(chart.id, [
      { x: HM.map(X), y: Array.from(demand), type: 'scatter', mode: 'lines', name: 'Demand', line: { color: INK, width: 1.75 }, hovertemplate: 'Demand %{y:,.0f}<extra></extra>', meta: { fmt: 'int', key: 'Month' } },
      { x: ts.map(t => X(HM[t])), y: ts.map(t => (ok(demand[t]) ? demand[t] : 0)), type: 'scatter', mode: 'markers', name: 'Flagged rows',
        marker: { size: 10, color: '#fff', line: { color: INK, width: 2 } },
        customdata: ts.map(t => { const g = byMonth.get(t); return [g.n, L.reason[top(g.reasons)], L.action[top(g.actions)]]; }),
        hovertemplate: '<b>%{customdata[0]} flagged</b> · %{customdata[1]}<br>Action: %{customdata[2]}<extra></extra>', meta: { fmt: 'int', col: 'Demand in flagged month' } },
    ], { xaxis: { type: 'date', dtick: 'M12', tickformat: '%Y' } });
  }

  function stockoutsView({ list }) {
    const st = Mo.stockouts(M, list), S = D.stock;
    if (!st.rows.length && !st.restoredCells) { view.innerHTML = head('history', 'Stockouts and lost sales', '') + empty('No stockouts are recorded for this selection.'); return; }
    const req = new Float64Array(H), ship = new Float64Array(H), lostM = new Float64Array(H), reasons = new Map();
    let R = 0, SH = 0, LO = 0, BA = 0;
    for (const i of st.rows) {
      const t = S.cell[i] % H;
      req[t] += S.req[i]; ship[t] += S.ship[i]; lostM[t] += S.lost[i];
      R += S.req[i]; SH += S.ship[i]; LO += S.lost[i]; BA += S.back[i];
      const g = reasons.get(S.reason[i]) || { lost: 0, back: 0, rows: 0 };
      g.lost += S.lost[i]; g.back += S.back[i]; g.rows++;
      reasons.set(S.reason[i], g);
    }
    const flow = card('Requested against shipped in documented stockout months', 'The shaded gap is demand that a shipments-only history would miss.', { size: 'tall' });
    const why = card('Lost units by cause', 'Orders that never shipped, by ledger reason.', { size: 'short' });
    view.innerHTML = head('history', 'Stockouts and lost sales', 'Months where supply, not demand, limited shipments. The training history uses requested units here, so the forecast learns unconstrained demand.') +
      `<div class="tiles">${tile('Documented stockout months', fmt(st.rows.length), 'SKU–region months in the ledger')}` +
      tile('Lost units', fmt(LO), `${pct(R ? LO / R : NaN)} of requested units in those months`) +
      tile('Deferred units', fmt(BA), 'Backordered into a later month') +
      tile('Undocumented months restored', fmt(st.restoredCells), st.restoredCells ? `+${fmt(st.restoredUnits)} units from the allocation pattern` : 'None in this selection') + '</div>' +
      flow.html + `<div class="grid2">${why.html}<section class="card"><div class="ch"><div><h3>By cause</h3><p class="cs">Ledger totals for the selection.</p></div></div>` +
      `<table class="t"><thead><tr><th>Reason</th><th class="n">Months</th><th class="n">Lost</th><th class="n">Deferred</th></tr></thead><tbody>` +
      [...reasons].sort((a, b) => b[1].lost - a[1].lost).map(([k, g]) => `<tr><td>${esc(D.stock_reasons[k])}</td><td class="n">${fmt(g.rows)}</td><td class="n">${fmt(g.lost)}</td><td class="n">${fmt(g.back)}</td></tr>`).join('') +
      '</tbody></table><p class="note">Deferred units ship in a later month. The pipeline subtracts them from that month so they are not counted as new demand twice.</p></section></div>';
    const hx = HM.map(X);
    plot(flow.id, [
      { x: hx, y: Array.from(ship), type: 'scatter', mode: 'lines', name: 'Shipped', line: { color: SOFT, width: 1.5 }, hovertemplate: 'Shipped %{y:,.0f}<extra></extra>', meta: { fmt: 'int', key: 'Month' } },
      { x: hx, y: Array.from(req), type: 'scatter', mode: 'lines', name: 'Requested', fill: 'tonexty', fillcolor: WASH, line: { color: INK, width: 2 }, hovertemplate: 'Requested %{y:,.0f}<extra></extra>', meta: { fmt: 'int' } },
      { x: hx, y: Array.from(lostM), type: 'scatter', mode: 'lines', name: 'Lost', line: { color: INK, width: 1, dash: 'dot' }, hovertemplate: 'Lost %{y:,.0f}<extra></extra>', meta: { fmt: 'int' } },
    ], { xaxis: { type: 'date', dtick: 'M12', tickformat: '%Y' } });
    const rs = [...reasons].sort((a, b) => a[1].lost - b[1].lost);
    plot(why.id, [{ type: 'bar', orientation: 'h', y: rs.map(([k]) => D.stock_reasons[k]), x: rs.map(([, g]) => g.lost), name: 'Lost units',
      marker: { color: INK, cornerradius: 3 }, text: rs.map(([, g]) => fmt(g.lost)), textposition: 'outside', cliponaxis: false, textfont: { size: 11, color: '#444' },
      hovertemplate: '%{x:,.0f} lost<extra></extra>', meta: { fmt: 'int', key: 'Reason' } }],
    { showlegend: false, hovermode: 'closest', margin: { r: 56, l: labelWidth(rs.map(([k]) => D.stock_reasons[k])) }, xaxis: { showgrid: true, gridcolor: GRID, showline: false, ticks: '' }, yaxis: { gridcolor: 'rgba(0,0,0,0)', rangemode: 'normal', tickformat: '' } });
  }

  function drivers({ list }) {
    const fams = Object.keys(D.drivers).sort();
    let fam = state.ui.drvFamily || (state.f.family !== null ? D.dims.family[state.f.family] : fams[0]);
    if (!D.drivers[fam]) fam = fams[0];
    const period = D.drivers[fam][state.ui.drvPeriod] ? state.ui.drvPeriod : Object.keys(D.drivers[fam])[0];
    const tab = D.drivers[fam][period];
    let best = [0, 0], bv = 0;
    tab.r.forEach((row, i) => row.forEach((v, j) => { if (ok(v) && Math.abs(v) > bv) { bv = Math.abs(v); best = [i, j]; } }));
    const heat = `<table class="t heat"><thead><tr><th>Indicator</th>${tab.lags.map(l => `<th class="n" style="text-align:center">${l === 0 ? 'Same month' : l + ' mo lead'}</th>`).join('')}</tr></thead><tbody>` +
      tab.indicators.map((ind, i) => `<tr><td>${esc(pretty(ind))}</td>${tab.r[i].map((v, j) => {
        const a = ok(v) ? Math.min(1, Math.abs(v)) : 0, light = 100 - a * 82;
        return `<td class="c${i === best[0] && j === best[1] ? ' best' : ''}" style="background:hsl(0 0% ${light}%);color:${light < 55 ? '#fff' : '#111'}">${ok(v) ? (v >= 0 ? '+' : '−') + Math.abs(v).toFixed(2) : '—'}</td>`;
      }).join('')}</tr>`).join('') + '</tbody></table>';
    const mix = card('Powertrain mix, history into plan', 'Share of units by powertrain application. The last two bars are the forecast.', { size: 'short' });
    const pts = [...new Set(D.skus.powertrain)].filter(Boolean).sort((a, b) => (a === 'EV' ? -1 : b === 'EV' ? 1 : a.localeCompare(b)));
    view.innerHTML = head('history', 'Macro drivers', 'Which indicator leads which product family, and by how many months. Correlation is evidence for review; it does not prove cause.') +
      `<div class="controls"><label>Family<select data-ui="drvFamily">${fams.map(f => `<option${f === fam ? ' selected' : ''}>${esc(f)}</option>`).join('')}</select></label>` +
      `<label>History window${seg('drvPeriod', Object.keys(D.drivers[fam]).sort().map(p => [p, `${p} · ${esc(D.meta.driver_periods[p] || '')}`]), period)}</label></div>` +
      `<section class="card"><div class="ch"><div><h3>Lead/lag correlation · ${esc(fam)}</h3><p class="cs">Correlation between monthly changes in average demand and earlier changes in each indicator. Darker = stronger; the outlined cell is the strongest link.</p></div></div>${heat}` +
      `<p class="note">Strongest link: ${esc(pretty(tab.indicators[best[0]]))} leading by ${tab.lags[best[1]]} month${tab.lags[best[1]] === 1 ? '' : 's'} (r = ${ok(tab.r[best[0]][best[1]]) ? tab.r[best[0]][best[1]].toFixed(2) : '—'}). ` +
      'Comparing the early and recent windows shows whether the lag structure is stable over time.</p></section>' + mix.html;
    // Powertrain share: calendar years of history, then the first 12 and the remaining months of the plan.
    const pt = s => D.skus.powertrain[M.dim.sku[s]];
    const buckets = [];
    for (const y of [...new Set(HM.map(m => m.slice(0, 4)))]) buckets.push({ label: y + (HM.filter(m => m.startsWith(y)).length < 12 ? ' (to ' + MON[+HM[H - 1].slice(5) - 1] + ')' : ''), src: 'h', ts: HM.map((m, t) => (m.startsWith(y) ? t : -1)).filter(t => t >= 0) });
    buckets.push({ label: 'Plan · first 12 mo', src: 'f', ts: [...Array(Math.min(12, F)).keys()] });
    if (F > 12) buckets.push({ label: `Plan · last ${F - 12} mo`, src: 'f', ts: [...Array(F - 12).keys()].map(t => t + 12) });
    const share = buckets.map(b => {
      const by = new Map();
      for (const s of list) {
        let x = 0;
        for (const t of b.ts) { const v = b.src === 'h' ? M.hd[s * H + t] : M.fc.p50[s * F + t]; if (ok(v)) x += v; }
        by.set(pt(s), (by.get(pt(s)) || 0) + x);
      }
      const tot = sum(by.values());
      return pts.map(p => (tot ? (by.get(p) || 0) / tot : NaN));
    });
    const shade = { EV: INK, ICE: SOFT };
    const firstPlan = buckets.findIndex(b => b.src === 'f');
    plot(mix.id, pts.map((p, j) => ({ type: 'bar', x: buckets.map(b => b.label), y: share.map(r => r[j]), name: p,
      marker: { color: shade[p] || FAINT, line: { color: '#fff', width: 1.5 } }, hovertemplate: `${p} %{y:.1%}<extra></extra>`, meta: { fmt: 'pct', key: 'Period' } })),
    { barmode: 'stack', bargap: 0.3, yaxis: { tickformat: '.0%', range: [0, 1] }, xaxis: { type: 'category' },
      shapes: firstPlan > 0 ? [{ type: 'rect', xref: 'x', yref: 'paper', x0: firstPlan - 0.5, x1: buckets.length - 0.5, y0: 0, y1: 1, fillcolor: ZONE, line: { width: 0 }, layer: 'below' }] : [] });
  }

  function forecastView({ list }) {
    const bt = Mo.backtest(M, list), ms = Mo.methodScores(M, list).filter(m => m.rows);
    const naive = ms.find(m => m.method === 'Seasonal naive');
    const tl = card('Forecast against history', 'Monthly units. Solid: cleaned history. Dashed: P50 forecast. Band: P10–P90.', { size: 'tall' });
    const back = card(`Backtest · ${windowLabel(BM[0], BM[B - 1])}`, `Forecast made from data through ${mon(D.meta.origin)} against what actually happened.`);
    const dim = state.ui.accDim;
    const acc = card('Backtest error by ' + (dim === 'horizon' ? 'horizon' : LABEL[dim].toLowerCase()), 'WAPE (black) and signed bias (grey). Positive bias means the forecast was too high.',
      { tools: seg('accDim', [['family', 'Family'], ['region', 'Region'], ['channel', 'Channel'], ['horizon', 'Horizon']], dim), size: dim === 'horizon' ? '' : 'tall' });
    const models = card('Method comparison', 'WAPE on the same backtest rows for this selection.', { size: 'short' });
    view.innerHTML = head('forecast', 'Forecast &amp; accuracy', `The ${F}-month forecast in context, and how the same method performed on a held-out period it never saw.`) +
      `<div class="tiles">${tile('Backtest WAPE', pct(bt.wape), naive && ok(naive.wape) ? `Seasonal naive: ${pct(naive.wape)}` : `${fmt(bt.rows)} scored rows`)}` +
      tile('Signed bias', spct(bt.bias), 'Forecast − actual, over actual demand') +
      tile('P10–P90 coverage', pct(bt.coverage), 'Share of actual rows inside the range (target 80%)') +
      tile('Scored rows', fmt(bt.rows), `SKU–region months · origin ${mon(D.meta.origin)}`) + '</div>' +
      tl.html + (bt.rows ? `<div class="grid2 row">${back.html}${models.html}</div>${acc.html}<section class="card"><div class="scroll" id="acc-table"></div></section>`
        : empty('No backtest rows for this selection. New launches have no held-out history to score.'));
    setNote(tl.id, timeline(tl.id, list, 'units'));
    if (!bt.rows) return;
    const bx = BM.map(X), traces = [];
    if (Mo.forecastSeries(M, list).length <= 1) {
      traces.push({ x: bx, y: Array.from(Mo.monthly(M.ho.p10, B, list)), type: 'scatter', mode: 'lines', line: { width: 0 }, hoverinfo: 'skip', showlegend: false, name: 'P10', meta: { fmt: 'int' } });
      traces.push({ x: bx, y: Array.from(Mo.monthly(M.ho.p90, B, list)), type: 'scatter', mode: 'lines', line: { width: 0 }, fill: 'tonexty', fillcolor: WASH, name: 'P10–P90', hoverinfo: 'skip', meta: { fmt: 'int', col: 'P90' } });
    }
    traces.unshift({ x: bx, y: Array.from(bt.month.y), type: 'scatter', mode: 'lines+markers', name: 'Actual', line: { color: INK, width: 2 }, marker: { size: 5, color: INK }, hovertemplate: 'Actual %{y:,.0f}<extra></extra>', meta: { fmt: 'int', key: 'Month' } });
    traces.push({ x: bx, y: Array.from(bt.month.f), type: 'scatter', mode: 'lines', name: 'Forecast', line: { color: INK, width: 2, dash: 'dash' }, hovertemplate: 'Forecast %{y:,.0f}<extra></extra>', meta: { fmt: 'int' } });
    plot(back.id, traces, { xaxis: { type: 'date', tickformat: '%b %Y', dtick: 'M3' } });
    const by = Mo.backtestBy(M, list, dim);
    let keys = [...by.keys()];
    const label = k => (dim === 'horizon' ? String(k) : D.dims[dim][k]);
    if (dim === 'horizon') {
      keys.sort((a, b) => a - b);
      plot(acc.id, [
        { type: 'bar', x: keys.map(label), y: keys.map(k => by.get(k).wape), name: 'WAPE', marker: { color: INK, cornerradius: 2 }, hovertemplate: 'WAPE %{y:.1%}<extra></extra>', meta: { fmt: 'pct', key: 'Months ahead' } },
        { type: 'bar', x: keys.map(label), y: keys.map(k => by.get(k).bias), name: 'Bias', marker: { color: SOFT, cornerradius: 2 }, hovertemplate: 'Bias %{y:+.1%}<extra></extra>', meta: { fmt: 'pct' } },
      ], { barmode: 'group', margin: { b: 52 }, yaxis: { tickformat: '.0%', rangemode: 'normal', zeroline: true, zerolinecolor: AXIS }, xaxis: { type: 'category', title: { text: 'Months ahead of the forecast origin', font: { size: 11, color: MID } } } });
    } else {
      keys.sort((a, b) => by.get(a).wape - by.get(b).wape);
      plot(acc.id, [
        { type: 'bar', orientation: 'h', y: keys.map(label), x: keys.map(k => by.get(k).bias), name: 'Bias', marker: { color: SOFT, cornerradius: 2 }, hovertemplate: 'Bias %{x:+.1%}<extra></extra>', meta: { fmt: 'pct', key: LABEL[dim] } },
        { type: 'bar', orientation: 'h', y: keys.map(label), x: keys.map(k => by.get(k).wape), name: 'WAPE', marker: { color: INK, cornerradius: 2 }, hovertemplate: 'WAPE %{x:.1%}<extra></extra>', meta: { fmt: 'pct' } },
      ], { barmode: 'group', hovermode: 'y unified', legend: { traceorder: 'reversed' }, margin: { l: labelWidth(keys.map(label)) }, xaxis: { tickformat: '.0%', showgrid: true, gridcolor: GRID, zeroline: true, zerolinecolor: AXIS, showline: false, ticks: '' }, yaxis: { gridcolor: 'rgba(0,0,0,0)', rangemode: 'normal', tickformat: '' } });
    }
    const ordered = dim === 'horizon' ? keys : [...keys].reverse();
    document.getElementById('acc-table').innerHTML = `<table class="t"><thead><tr><th>${dim === 'horizon' ? 'Months ahead' : LABEL[dim]}</th><th class="n">Rows</th><th class="n">Actual units</th><th class="n">Forecast units</th><th class="n">WAPE</th><th class="n">Bias</th></tr></thead><tbody>` +
      ordered.map(k => { const g = by.get(k); return `<tr><td>${esc(label(k))}</td><td class="n">${fmt(g.rows)}</td><td class="n">${fmt(g.y)}</td><td class="n">${fmt(g.f)}</td><td class="n">${pct(g.wape)}</td><td class="n">${spct(g.bias)}</td></tr>`; }).join('') +
      `<tr><td><b>All</b></td><td class="n"><b>${fmt(bt.rows)}</b></td><td class="n"><b>${fmt(bt.demand)}</b></td><td class="n"><b>${fmt(sum(bt.month.f))}</b></td><td class="n"><b>${pct(bt.wape)}</b></td><td class="n"><b>${spct(bt.bias)}</b></td></tr></tbody></table>`;
    const sorted = [...ms].sort((a, b) => b.wape - a.wape);
    plot(models.id, [{ type: 'bar', orientation: 'h', y: sorted.map(m => m.method), x: sorted.map(m => m.wape), name: 'WAPE',
      marker: { color: sorted.map(m => (m.method === SEL ? INK : SOFT)), cornerradius: 3 }, text: sorted.map(m => pct(m.wape)), textposition: 'outside', cliponaxis: false,
      textfont: { size: 11, color: '#444' }, customdata: sorted.map(m => spct(m.bias)), hovertemplate: 'WAPE %{x:.1%} · bias %{customdata}<extra></extra>', meta: { fmt: 'pct', key: 'Method' } }],
    { showlegend: false, hovermode: 'closest', margin: { r: 48, l: labelWidth(sorted.map(m => m.method)) }, xaxis: { tickformat: '.0%', showgrid: true, gridcolor: GRID, showline: false, ticks: '' }, yaxis: { gridcolor: 'rgba(0,0,0,0)', rangemode: 'normal', tickformat: '' } });
    setNote(models.id, `Black: the selected method (${esc(SEL)}). Baselines and candidates were scored on the same rows.`);
  }

  function whatif({ list }) {
    const inds = D.macro.indicators;
    const ind = inds.includes(state.ui.indicator) ? state.ui.indicator : (inds.includes('ISM_Manufacturing_PMI') ? 'ISM_Manufacturing_PMI' : inds[0]);
    state.ui.indicator = ind;
    const eff = D.sensitivity[ind] || {}, r = Mo.scenario(M, list, eff, state.ui.shock, state.ui.start);
    const base = sum(r.base), scen = sum(r.scen), values = D.macro.values[ind];
    const observed = D.macro.months.map((m, i) => (m <= HM[H - 1] && ok(values[i]) ? i : -1)).filter(i => i >= 0);
    const last = observed.length ? observed[observed.length - 1] : -1, tail = lastValid(values);
    const chart = card('Plan under the scenario', `Monthly P50 units. Solid: base plan. Dashed: ${pretty(ind)} ${state.ui.shock >= 0 ? '+' : '−'}${Math.abs(state.ui.shock)} points from ${mon(FM[state.ui.start])}.`);
    const fams = Object.keys(eff).sort();
    view.innerHTML = head('forecast', 'What-if: macro shock', 'Shift one indicator and see how the plan would move, using each family’s estimated sensitivity and lead time. This view does not change the submitted forecast.') +
      `<div class="controls"><label>Indicator<select data-ui="indicator">${inds.map(i => `<option value="${esc(i)}"${i === ind ? ' selected' : ''}>${esc(pretty(i))}</option>`).join('')}</select></label>` +
      `<label>Change in level <span class="val" id="shock-val">${state.ui.shock >= 0 ? '+' : '−'}${Math.abs(state.ui.shock).toFixed(1)} points</span><input type="range" min="-10" max="10" step="0.5" value="${state.ui.shock}" data-ui="shock"></label>` +
      `<label>Shock begins<select data-ui="start">${FM.map((m, i) => `<option value="${i}"${i === state.ui.start ? ' selected' : ''}>${mon(m)}</option>`).join('')}</select></label>` +
      `<span class="note" style="margin:0 0 6px">${esc(pretty(ind))} was ${last >= 0 ? values[last] : '—'} in ${mon(D.macro.months[last])}` +
      `${tail > last ? `; the supplied outlook reaches ${values[tail]} by ${mon(D.macro.months[tail])}` : ''}. The shock is added on top of that path.</span></div>` +
      `<div class="tiles">${tile('Base plan', fmt(base), 'P50 units, current filters')}${tile('Scenario plan', fmt(scen), `${sfmt(scen - base)} units (${spct(base ? scen / base - 1 : NaN)})`)}` +
      tile('Revenue change', money(r.scenRev - r.baseRev), 'At planning prices') + tile('Families that respond', `${fams.filter(f => eff[f].applied).length} of ${fams.length}`, '|r| ≥ 0.3 at their best lag') + '</div>' +
      chart.html + `<section class="card"><div class="ch"><div><h3>Estimated sensitivity · ${esc(pretty(ind))}</h3><p class="cs">Per family: lead time and effect of a one-point change in the indicator level.</p></div></div>` +
      `<table class="t"><thead><tr><th>Family</th><th class="n">Lead (months)</th><th class="n">Correlation</th><th class="n">Effect per point</th><th>Used in scenario</th></tr></thead><tbody>` +
      fams.map(f => `<tr><td>${esc(f)}</td><td class="n">${eff[f].lag}</td><td class="n">${eff[f].r.toFixed(2)}</td><td class="n">${spct(eff[f].effect / 100, 2)}</td><td>${eff[f].applied ? 'Yes' : '<span class="muted">No (weak link)</span>'}</td></tr>`).join('') +
      '</tbody></table><p class="note">Sensitivities use SKU–region series active in at least 90% of months since January 2023, so assortment changes do not drive them. For each family, detrended log demand (3-month average) is regressed on the detrended indicator level at the 0–6 month lag with the strongest correlation. P10/P90 ranges are not recomputed.</p></section>';
    const fx = FM.map(X);
    plot(chart.id, [
      { x: fx, y: Array.from(r.base), type: 'scatter', mode: 'lines', name: 'Base plan', line: { color: INK, width: 2 }, hovertemplate: 'Base %{y:,.0f}<extra></extra>', meta: { fmt: 'int', key: 'Month' } },
      { x: fx, y: Array.from(r.scen), type: 'scatter', mode: 'lines', name: 'Scenario', line: { color: INK, width: 2, dash: 'dash' }, hovertemplate: 'Scenario %{y:,.0f}<extra></extra>', meta: { fmt: 'int' } },
    ], { xaxis: { type: 'date', tickformat: '%b %Y', dtick: 'M3' }, yaxis: { rangemode: 'normal' } });
  }

  function procurement({ list }) {
    const hz = state.ui.horizon, lvl = state.ui.level;
    const live = Mo.forecastSeries(M, list);
    if (!live.length) { view.innerHTML = head('forecast', 'Procurement plan (P90)', '') + empty('No forecast rows match these filters.'); return; }
    const p50 = new Float64Array(hz), p90 = new Float64Array(hz), groups = new Map();
    let V = 0;
    for (const s of live) {
      const k = M.dim[lvl][s], g = groups.get(k) || { p50: 0, p90: 0, v: 0 };
      for (let t = 0; t < hz; t++) {
        const i = s * F + t;
        if (!ok(M.fc.p50[i])) continue;
        p50[t] += M.fc.p50[i]; p90[t] += M.fc.p90[i]; g.p50 += M.fc.p50[i]; g.p90 += M.fc.p90[i];
        if (ok(M.fc.v90[i])) { g.v += M.fc.v90[i]; V += M.fc.v90[i]; }
      }
      groups.set(k, g);
    }
    const P50 = sum(p50), P90 = sum(p90);
    const chart = card('Monthly cover', 'Black: expected demand (P50). Grey: extra units to cover each series to its P90.');
    const rows = [...groups].sort((a, b) => b[1].p90 - a[1].p90).slice(0, 200);
    view.innerHTML = head('forecast', 'Procurement plan (P90)', 'How much to buy or build so each SKU–region is covered in nine months out of ten.') +
      `<div class="controls"><label>Horizon${seg('horizon', [3, 6, 12, F].map(n => [n, `${n} months`]), hz)}</label>` +
      `<label>Plan by${seg('level', [['family', 'Family'], ['sku', 'SKU'], ['region', 'Region']], lvl)}</label></div>` +
      `<div class="tiles">${tile('Expected demand (P50)', fmt(P50), `${mon(FM[0])} – ${mon(FM[hz - 1])}`)}${tile('Cover to P90', fmt(P90), `${sfmt(P90 - P50)} buffer units`)}` +
      tile('Buffer over P50', spct(P50 ? P90 / P50 - 1 : NaN), 'Safety stock implied by the range') + tile('P90 purchase value', money(V), 'P90 units × planning price') + '</div>' +
      chart.html + `<section class="card"><div class="ch"><div><h3>Plan by ${lvl === 'sku' ? 'SKU' : LABEL[lvl].toLowerCase()}</h3><p class="cs">Largest ${rows.length} by P90 units.</p></div>` +
      `<div class="tools"><button type="button" class="btn" data-dl="procurement">Download plan rows</button></div></div><div class="scroll"><table class="t"><thead><tr><th>${LABEL[lvl]}</th><th class="n">P50</th><th class="n">P90</th><th class="n">Buffer</th><th class="n">P90 value</th></tr></thead><tbody>` +
      rows.map(([k, g]) => `<tr><td>${esc(D.dims[lvl][k])}${lvl === 'sku' ? ` <span class="muted">${esc(D.skus.desc[k])}</span>` : ''}</td><td class="n">${fmt(g.p50)}</td><td class="n">${fmt(g.p90)}</td><td class="n">${fmt(g.p90 - g.p50)}</td><td class="n">${money(g.v)}</td></tr>`).join('') +
      '</tbody></table></div><p class="note">Covering every row at its P90 is conservative: series rarely peak together, so the P90 of a total is lower than the sum of P90s. Order quantities also need inventory position, lead times and service targets.</p></section>';
    const fx = FM.slice(0, hz).map(mon);
    plot(chart.id, [
      { type: 'bar', x: fx, y: Array.from(p50), name: 'P50 demand', marker: { color: INK, line: { color: '#fff', width: 1 } }, hovertemplate: 'P50 %{y:,.0f}<extra></extra>', meta: { fmt: 'int', key: 'Month' } },
      { type: 'bar', x: fx, y: Array.from(p90).map((v, t) => v - p50[t]), name: 'Buffer to P90', marker: { color: SOFT, line: { color: '#fff', width: 1 }, cornerradius: 3 }, hovertemplate: 'Buffer %{y:,.0f}<extra></extra>', meta: { fmt: 'int' } },
    ], { barmode: 'stack', bargap: Math.max(0.3, 1 - (36 * hz) / 1250), legend: { traceorder: 'normal' }, xaxis: { type: 'category' } });
  }

  function lifecycle({ list }) {
    const skus = new Map();
    for (const s of list) { const k = M.dim.sku[s]; if (!skus.has(k)) skus.set(k, []); skus.get(k).push(s); }
    const rows = [...skus].filter(([k]) => D.skus.status[k] && D.skus.status[k] !== 'Active').map(([k, ss]) => {
      let last = 0, plan = 0, first = '';
      for (const s of ss) {
        for (let t = H - 12; t < H; t++) { const v = M.hd[s * H + t]; if (ok(v)) last += v; }
        for (let t = 0; t < F; t++) { const v = M.fc.p50[s * F + t]; if (ok(v)) { plan += v; if (v > 0 && (!first || FM[t] < first)) first = FM[t]; } }
      }
      return { k, last, plan, first };
    }).sort((a, b) => D.skus.status[a.k].localeCompare(D.skus.status[b.k]) || b.plan - a.plan);
    const ev = upcomingEvents(list).sort((a, b) => a.e.Start_Date.localeCompare(b.e.Start_Date));
    const statuses = [...new Set(rows.map(r => D.skus.status[r.k]))];
    const chart = card('Launches and phase-outs, history into plan', 'Monthly units for SKUs that are not in steady state. Solid: history. Dashed: forecast.');
    view.innerHTML = head('forecast', 'Lifecycle &amp; events', 'Products entering or leaving the range, and calendar events that fall in the forecast window.') +
      (rows.length ? chart.html + `<section class="card"><div class="ch"><div><h3>Products with a lifecycle change</h3><p class="cs">Launch and end-of-life dates from the SKU master. New launches are forecast from the SKU they replace.</p></div></div>` +
        `<div class="scroll"><table class="t"><thead><tr><th>SKU</th><th>Description</th><th>Status</th><th>Launch</th><th>EOL</th><th>Replaces</th><th class="n">Last 12 mo demand</th><th class="n">${F}-month plan</th><th>First planned month</th></tr></thead><tbody>` +
        rows.map(r => `<tr><td>${esc(D.dims.sku[r.k])}</td><td>${esc(D.skus.desc[r.k])}</td><td>${esc(D.skus.status[r.k])}</td><td>${esc(D.skus.launch[r.k])}</td><td>${esc(D.skus.eol[r.k]) || '<span class="muted">—</span>'}</td>` +
          `<td>${esc(D.skus.replaces[r.k]) || '<span class="muted">—</span>'}</td><td class="n">${fmt(r.last)}</td><td class="n">${fmt(r.plan)}</td><td>${r.first ? mon(r.first) : '<span class="muted">none</span>'}</td></tr>`).join('') +
        '</tbody></table></div></section>' : empty('No launches or end-of-life products in this selection.')) +
      `<section class="card"><div class="ch"><div><h3>Calendar events in the forecast window</h3><p class="cs">Events whose scope overlaps this selection, with the planned P50 units that fall inside their scope and months.</p></div></div>` +
      (ev.length ? `<div class="scroll"><table class="t"><thead><tr><th>Event</th><th>Months</th><th>Type</th><th>Scope</th><th>Description</th><th class="n">Planned units in scope</th></tr></thead><tbody>` +
        ev.map(({ e, scope }) => `<tr><td>${esc(e.Event_ID)}</td><td>${mon(scope.start)}${scope.end && scope.end !== scope.start ? ' – ' + mon(scope.end) : scope.end ? '' : ' onward'}</td>` +
          `<td>${esc(e.Event_Type)}</td><td>${esc(e.Scope_Type === 'Global' ? 'All' : e.Scope_Value)}</td><td>${esc(e.Description)}</td><td class="n">${fmt(scope.units)}</td></tr>`).join('') + '</tbody></table></div>'
        : '<p class="note">No calendar events overlap this selection in the forecast window.</p>') +
      '<p class="note">Regional holidays enter the model as a feature (the share of each month on holiday). Announced price increases raise planning prices, so they change revenue, not units. ' +
      'A scheduled customer shutdown is applied to the plan using the drop seen in a completed analog disruption.</p></section>';
    if (!rows.length) return;
    const traces = [], shades = [INK, MID, SOFT], hx = HM.map(X), fx = FM.map(X);
    statuses.forEach((st, j) => {
      const ss = rows.filter(r => D.skus.status[r.k] === st).flatMap(r => skus.get(r.k));
      const hist = Mo.monthly(M.hd, H, ss), fut = Mo.monthly(M.fc.p50, F, ss), color = shades[j % 3];
      traces.push({ x: hx, y: Array.from(hist), type: 'scatter', mode: 'lines', name: st, legendgroup: st, line: { color, width: 2 }, hovertemplate: `${st} %{y:,.0f}<extra></extra>`, meta: { fmt: 'int', key: 'Month', col: st + ' (history)' } });
      traces.push({ x: fx, y: Array.from(fut), type: 'scatter', mode: 'lines', name: st + ' plan', legendgroup: st, showlegend: false, line: { color, width: 2, dash: 'dash' }, hovertemplate: `${st} plan %{y:,.0f}<extra></extra>`, meta: { fmt: 'int', col: st + ' (plan)' } });
      const lh = lastValid(hist);
      if (lh === H - 1 && ok(fut[0])) traces.push({ x: [hx[lh], fx[0]], y: [hist[lh], fut[0]], type: 'scatter', mode: 'lines', legendgroup: st, showlegend: false, hoverinfo: 'skip', name: '', line: { color, width: 2, dash: 'dash' }, meta: { skip: true } });
    });
    const end = FM[F - 1] + '-20';
    plot(chart.id, traces, merge({ xaxis: { type: 'date', dtick: 'M12', tickformat: '%Y', range: ['2021-01-01', end] } }, zoneShapes(end)));
  }

  function exceptionRows(list) {
    const out = [];
    for (const s of list) {
      for (let t = 0; t < F; t++) {
        const i = s * F + t, p = M.fc.p50[i];
        if (!ok(p)) continue;
        const lt = H - 12 + t, ly = lt < H ? M.hd[s * H + lt] : NaN;
        out.push({ s, t, p50: p, p90: M.fc.p90[i], up: M.fc.p90[i] - p, ly, chg: ok(ly) ? p - ly : NaN });
      }
    }
    return out;
  }

  function guardrailIndex(list) {
    const G = D.guardrails, inView = new Set(list), f = G.flags, idx = [];
    for (let i = 0; i < f.c.length; i++) if (f.s[i] < 0 || inView.has(f.s[i])) idx.push(i);
    return idx.sort((a, b) => f.sev[b] - f.sev[a] || f.c[a] - f.c[b] || f.s[a] - f.s[b] || f.t[a] - f.t[b]);
  }

  function guardrailSection(list) {
    const G = D.guardrails;
    if (!G) return '';
    const f = G.flags, idx = guardrailIndex(list), V = G.validation || {}, base = V['all rows'];
    const shown = idx.slice(0, 200);
    const where = i => (f.s[i] < 0 ? ['—', '—', '—'] : [name('sku', f.s[i]), name('region', f.s[i]), name('customer', f.s[i])]);
    return `<section class="card"><div class="ch"><div><h3>Guardrails</h3><p class="cs">Hard limits stop a build before it is published. Flags mark forecast rows and series that rest on conditions the models rarely saw in training; they never change the forecast.</p></div></div>` +
      `<table class="t"><thead><tr><th>Hard limit</th><th class="n">Measured</th><th>Status</th></tr></thead><tbody>` +
      G.limits.map(l => `<tr><td>${esc(l.limit)}</td><td class="n">${esc(l.shown)}</td><td>${l.passed ? 'Passed' : '<b>Failed</b>'}</td></tr>`).join('') + '</tbody></table></section>' +
      `<section class="card"><div class="ch"><div><h3>Flags for review</h3><p class="cs">Counts for the current selection. The backtest columns apply the same rules at the backtest origin, using only data available then${base ? `; all backtest rows scored ${pct(base.wape)} WAPE and ${spct(base.bias)} bias` : ''}.</p></div></div>` +
      `<table class="t"><thead><tr><th>Check</th><th class="n">Flags in view</th><th class="n">Backtest rows flagged</th><th class="n">Backtest WAPE</th><th class="n">Backtest bias</th></tr></thead><tbody>` +
      G.checks.map((c, k) => { const v = V[c] || {}; return `<tr><td>${esc(c)}</td><td class="n">${fmt(idx.filter(i => f.c[i] === k).length)}</td><td class="n">${fmt(v.rows)}</td><td class="n">${pct(v.wape)}</td><td class="n">${spct(v.bias)}</td></tr>`; }).join('') +
      '</tbody></table></section>' +
      `<section class="card"><div class="ch"><div><h3>${shown.length < idx.length ? `First ${fmt(shown.length)} of ${fmt(idx.length)} flags` : `${fmt(idx.length)} flags`} in view</h3><p class="cs">Severe flags first. Series-level flags have no month; macro flags apply to every series.</p></div>` +
      `<div class="tools"><button type="button" class="btn" data-dl="guardrails">Download flags</button></div></div>` +
      (shown.length ? `<div class="scroll"><table class="t"><thead><tr><th>Check</th><th>Severity</th><th>Month</th><th>SKU</th><th>Region</th><th>Customer</th><th>Detail</th></tr></thead><tbody>` +
        shown.map(i => { const [k, r, c] = where(i); return `<tr><td>${esc(G.checks[f.c[i]])}</td><td>${f.sev[i] ? '<b>Severe</b>' : 'Review'}</td><td>${f.t[i] < 0 ? '—' : mon(FM[f.t[i]])}</td><td>${esc(k)}</td><td>${esc(r)}</td><td>${esc(c)}</td><td>${esc(f.d[i])}</td></tr>`; }).join('') +
        '</tbody></table></div>' : empty('No guardrail flags for this selection.')) + '</section>';
  }

  function exceptions({ list }) {
    const rank = state.ui.rank, rows = exceptionRows(list);
    const key = rank === 'upside' ? r => r.up : r => (ok(r.chg) ? Math.abs(r.chg) : -1);
    rows.sort((a, b) => key(b) - key(a));
    const shown = rows.slice(0, 150);
    view.innerHTML = head('forecast', 'Planner exceptions', 'The SKU–region months that most deserve a planner’s attention before inventory is committed.') +
      guardrailSection(list) +
      `<div class="controls"><label>Rank by${seg('rank', [['upside', 'Upside risk (P90 − P50)'], ['change', 'Change vs same month last year']], rank)}</label></div>` +
      `<section class="card"><div class="ch"><div><h3>Top ${shown.length} of ${fmt(rows.length)} plan rows</h3><p class="cs">${rank === 'upside' ? 'Largest gap between P90 and P50: where a capacity buffer matters most.' : `Largest absolute change against the same month a year earlier (available for the first 12 plan months).`}</p></div>` +
      `<div class="tools"><button type="button" class="btn" data-dl="exceptions">Download ranked list</button></div></div><div class="scroll"><table class="t"><thead><tr><th>Month</th><th>SKU</th><th>Region</th><th>Customer</th><th class="n">P50</th><th class="n">P90</th><th class="n">Upside</th><th class="n">Same month last year</th><th class="n">Change</th></tr></thead><tbody>` +
      shown.map(r => `<tr><td>${mon(FM[r.t])}</td><td>${esc(name('sku', r.s))}</td><td>${esc(name('region', r.s))}</td><td>${esc(name('customer', r.s))}</td><td class="n">${fmt(r.p50)}</td><td class="n">${fmt(r.p90)}</td>` +
        `<td class="n">${fmt(r.up)}</td><td class="n">${fmt(r.ly)}</td><td class="n">${sfmt(r.chg)}</td></tr>`).join('') + '</tbody></table></div></section>';
  }

  function downloadsView({ list, filtered }) {
    const items = [
      ['forecast', 'Forecast', 'P10, P50 and P90 units and planning revenue per month, SKU and region.'],
      ['history', 'Cleaned history', 'Unconstrained demand, shipped units and reconciled revenue per month.'],
      ['backtest', 'Backtest', `Actual against forecast for ${windowLabel(BM[0], BM[B - 1])}, with P10/P90.`],
      ['anomalies', 'Anomaly register', 'Type, reason, action and calendar events for every flag.'],
      ['stockouts', 'Stockout ledger', 'Requested, shipped, lost and deferred units with the reason.'],
      ['procurement', 'Procurement plan', `P50, P90, buffer and P90 value for the next ${state.ui.horizon} months.`],
    ];
    view.innerHTML = head('both', 'Downloads', `CSV extracts for the current filters${filtered ? '' : ' (no filters: the full data)'}. Files are built in the browser from the same pipeline outputs the charts use.`) +
      `<section class="card"><div class="dl">${items.map(([k, t, d]) => `<div><b>${t}</b><p>${d}</p></div><button type="button" class="btn" data-dl="${k}">Download CSV</button>`).join('')}</div></section>` +
      `<section class="card"><div class="ch"><div><h3>Pipeline files behind this page</h3><p class="cs">Build <code>${esc(D.meta.build)}</code>, exported ${esc(D.meta.generated)}. These sit in the <code>outputs</code> folder.</p></div></div>` +
      `<table class="t"><thead><tr><th>File</th><th class="n">Size</th></tr></thead><tbody>${D.meta.files.map(([f, n]) => `<tr><td>${esc(f)}</td><td class="n">${(n / 1e6).toFixed(n < 1e5 ? 2 : 1)} MB</td></tr>`).join('')}</tbody></table></section>`;
  }

  function analysis() {
    const figs = D.figures || [];
    if (!figs.length) {
      view.innerHTML = head('both', 'Analysis charts', '') + empty('Charts not generated. Run <code>python src/dashboard.py</code> with matplotlib and seaborn installed.');
      return;
    }
    const block = (part, title) => {
      const items = figs.filter(f => f.part === part);
      return `<h3 class="section">${title}</h3><div class="grid2 row">` + items.map(f =>
        `<section class="card fig${f.wide ? ' wide' : ''}"><div class="ch"><div><h3>${esc(f.title)}</h3><p class="cs">${esc(f.caption)}</p></div></div>` +
        `<img src="figures/${esc(f.file)}" alt="${esc(f.title)}"><p class="take"><b>Takeaway.</b> ${esc(f.takeaway)}</p></section>`).join('') + '</div>';
    };
    view.innerHTML = head('both', 'Analysis charts', 'Statistical charts drawn with matplotlib and seaborn from the same pipeline outputs. They cover all series; the filters above do not apply on this page.') +
      block('forecast', `Prediction · ${windowLabel(FM[0], FM[F - 1])} and the backtest`) + block('history', `Training data · ${windowLabel(HM[0], HM[H - 1])}`);
  }

  /* ---------- CSV downloads ---------- */
  function csv(file, header, rows) {
    const q = v => { const s = v === null || v === undefined || (typeof v === 'number' && v !== v) ? '' : String(v); return /[",\n]/.test(s) ? '"' + s.replace(/"/g, '""') + '"' : s; };
    const text = [header, ...rows].map(r => r.map(q).join(',')).join('\n');
    const a = document.createElement('a');
    a.href = URL.createObjectURL(new Blob([text], { type: 'text/csv' }));
    a.download = file;
    document.body.appendChild(a);
    a.click();
    setTimeout(() => { URL.revokeObjectURL(a.href); a.remove(); }, 1000);
  }
  const keyCols = s => [name('family', s), name('sku', s), name('region', s), name('channel', s), name('customer', s)];
  const KEYH = ['Product_Family', 'SKU_ID', 'Region', 'Sales_Channel', 'Customer_Name'];
  function anomalyRows(idx) {
    const A = D.anom, L = D.anom_lookup;
    return idx.map(i => [recordId(i), A.t[i] >= 0 ? HM[A.t[i]] : '', ...(A.s[i] >= 0 ? keyCols(A.s[i]) : ['', '', '', '', '']), L.type[A.type[i]], L.reason[A.reason[i]], L.action[A.action[i]], L.calendar_events[A.events[i]]]);
  }
  const ANOMH = ['Record_ID', 'Date', ...KEYH, 'Type', 'Reason', 'Action', 'Calendar_events'];
  const DL = {
    forecast(list) {
      const rows = [];
      for (const s of list) for (let t = 0; t < F; t++) { const i = s * F + t; if (ok(M.fc.p50[i])) rows.push([FM[t], ...keyCols(s), M.fc.p10[i], M.fc.p50[i], M.fc.p90[i], M.fc.rev[i]]); }
      csv('celeris_forecast.csv', ['Date', ...KEYH, 'P10', 'P50', 'P90', 'Planning_Revenue'], rows);
    },
    history(list) {
      const rows = [];
      for (const s of list) for (let t = 0; t < H; t++) { const c = s * H + t; if (ok(M.hd[c]) || ok(M.hs[c])) rows.push([HM[t], ...keyCols(s), M.hd[c], M.hs[c], M.hr[c], M.restored[c] ? 'yes' : '']); }
      csv('celeris_history.csv', ['Date', ...KEYH, 'Demand', 'Shipped', 'Revenue_USD', 'Undocumented_stockout_restored'], rows);
    },
    backtest(list) {
      const rows = [];
      for (const s of list) for (let t = 0; t < B; t++) { const i = s * B + t; if (ok(M.ho.y[i])) rows.push([BM[t], t + 1, ...keyCols(s), M.ho.y[i], M.ho.f[i], M.ho.p10[i], M.ho.p90[i]]); }
      csv('celeris_backtest.csv', ['Date', 'Horizon', ...KEYH, 'Actual', 'Forecast', 'P10', 'P90'], rows);
    },
    anomalies(list, filtered) { csv('celeris_anomaly_register.csv', ANOMH, anomalyRows(Mo.anomalies(M, list, filtered))); },
    anomType(list, filtered) {
      const type = D.anom_lookup.type.indexOf(state.ui.anomType);
      csv(`celeris_anomalies_${state.ui.anomType.toLowerCase().replace(/[^a-z0-9]+/g, '_')}.csv`, ANOMH, anomalyRows(Mo.anomalies(M, list, filtered).filter(i => D.anom.type[i] === type)));
    },
    stockouts(list) {
      const S = D.stock;
      csv('celeris_stockouts.csv', ['Date', ...KEYH, 'Requested', 'Shipped', 'Lost', 'Backordered', 'Stockout_days', 'Reason'],
        Mo.stockouts(M, list).rows.map(i => { const s = Math.floor(S.cell[i] / H); return [HM[S.cell[i] % H], ...keyCols(s), S.req[i], S.ship[i], S.lost[i], S.back[i], S.days[i], D.stock_reasons[S.reason[i]]]; }));
    },
    procurement(list) {
      const rows = [];
      for (const s of list) for (let t = 0; t < state.ui.horizon; t++) { const i = s * F + t; if (ok(M.fc.p50[i])) rows.push([FM[t], ...keyCols(s), M.fc.p50[i], M.fc.p90[i], M.fc.p90[i] - M.fc.p50[i], M.fc.v90[i]]); }
      csv('celeris_procurement_p90.csv', ['Date', ...KEYH, 'P50', 'P90', 'Buffer', 'P90_value_USD'], rows);
    },
    guardrails(list) {
      const G = D.guardrails, f = G.flags;
      csv('celeris_guardrail_flags.csv', ['Check', 'Severity', 'Date', ...KEYH, 'Detail'],
        guardrailIndex(list).map(i => [G.checks[f.c[i]], f.sev[i] ? 'severe' : 'review', f.t[i] < 0 ? '' : FM[f.t[i]], ...(f.s[i] < 0 ? KEYH.map(() => '') : keyCols(f.s[i])), f.d[i]]));
    },
    exceptions(list) {
      const rows = exceptionRows(list), key = state.ui.rank === 'upside' ? r => r.up : r => (ok(r.chg) ? Math.abs(r.chg) : -1);
      rows.sort((a, b) => key(b) - key(a));
      csv('celeris_exceptions.csv', ['Date', ...KEYH, 'P50', 'P90', 'Upside', 'Same_month_last_year', 'Change'], rows.map(r => [FM[r.t], ...keyCols(r.s), r.p50, r.p90, r.up, r.ly, r.chg]));
    },
  };

  /* ---------- navigation and rendering ---------- */
  const VIEWS = [
    { id: 'overview', label: 'Overview', part: 'both', render: overview },
    { id: 'health', label: 'Data health', part: 'history', render: health },
    { id: 'explorer', label: 'Demand explorer', part: 'history', render: explorer },
    { id: 'anomalies', label: 'Anomaly monitor', part: 'history', render: anomaliesView },
    { id: 'stockouts', label: 'Stockouts', part: 'history', render: stockoutsView },
    { id: 'drivers', label: 'Macro drivers', part: 'history', render: drivers },
    { id: 'forecast', label: 'Forecast & accuracy', part: 'forecast', render: forecastView },
    { id: 'whatif', label: 'What-if', part: 'forecast', render: whatif },
    { id: 'procurement', label: 'Procurement', part: 'forecast', render: procurement },
    { id: 'lifecycle', label: 'Lifecycle & events', part: 'forecast', render: lifecycle },
    { id: 'exceptions', label: 'Exceptions', part: 'forecast', render: exceptions },
    { id: 'analysis', label: 'Analysis', part: 'both', render: analysis },
    { id: 'downloads', label: 'Downloads', part: 'both', render: downloadsView },
  ];
  const BYID = Object.fromEntries(VIEWS.map(v => [v.id, v]));

  function renderTabs() {
    const link = v => `<a href="#${v.id}" data-view="${v.id}" class="${v.id === state.view ? 'on' : ''}"${v.id === state.view ? ' aria-current="page"' : ''}>${esc(v.label)}</a>`;
    const group = (label, part) => `<div class="group"><span class="glabel">${label}</span>${VIEWS.filter(v => v.part === part).map(link).join('')}</div>`;
    tabsEl.innerHTML = link(VIEWS[0]) + group('Training data', 'history') + group('Prediction', 'forecast') + `<div class="group end">${link(BYID.analysis)}${link(BYID.downloads)}</div>`;
  }

  function context() {
    const list = Mo.select(M, state.f);
    return { list, filtered: DIMS.some(([d]) => state.f[d] !== null) };
  }

  function render() {
    const ctx = context();
    renderFilters(ctx.list);
    renderTabs();
    purge();
    const v = BYID[state.view];
    try {
      v.render(ctx);
      document.body.dataset.status = 'ok';
      delete document.body.dataset.error;
    } catch (err) {
      console.error(err);
      view.insertAdjacentHTML('afterbegin', `<div class="error"><b>This view could not be drawn.</b> ${esc(err.message)}</div>`);
      document.body.dataset.status = 'error';
      document.body.dataset.error = err.message;
    }
    document.body.dataset.view = v.id;
  }

  function go(scrollTop) { writeHash(); render(); if (scrollTop) window.scrollTo(0, 0); }

  tabsEl.addEventListener('click', e => {
    const a = e.target.closest('[data-view]');
    if (!a) return;
    e.preventDefault();
    state.view = a.dataset.view;
    go(true);
  });

  view.addEventListener('click', e => {
    const t = e.target.closest('[data-table],[data-ui][data-v],[data-set],[data-dl],[data-crumb]');
    if (!t) return;
    if (t.dataset.table) {
      const c = document.getElementById(t.dataset.table + '-card'), box = document.getElementById(t.dataset.table + '-table');
      const on = !c.classList.contains('astable');
      if (on) box.innerHTML = traceTable(t.dataset.table);
      c.classList.toggle('astable', on);
      t.textContent = on ? 'Chart' : 'Table';
      if (!on) Plotly.Plots.resize(document.getElementById(t.dataset.table));
    } else if (t.dataset.ui) {
      const v = t.dataset.v;
      state.ui[t.dataset.ui] = /^-?\d+(\.\d+)?$/.test(v) ? +v : v;
      render();
    } else if (t.dataset.set) {
      const [d, k] = t.dataset.set.split(':');
      state.f[d] = +k;
      go(true);
    } else if (t.dataset.crumb !== undefined) {
      const path = ['family', 'sku', 'region', 'customer'], n = +t.dataset.crumb;
      path.forEach((d, i) => { if (i >= n) state.f[d] = null; });
      go();
    } else if (t.dataset.dl) {
      const ctx = context();
      DL[t.dataset.dl](ctx.list, ctx.filtered);
    }
  });
  view.addEventListener('keydown', e => {
    if (e.key === 'Enter' && e.target.matches('tr[data-set]')) e.target.click();
  });
  view.addEventListener('change', e => {
    const k = e.target.dataset.ui;
    if (!k || e.target.dataset.v !== undefined) return;
    const v = e.target.value;
    state.ui[k] = /^-?\d+(\.\d+)?$/.test(v) ? +v : v;
    render();
  });
  view.addEventListener('input', e => {
    if (e.target.dataset.ui !== 'shock') return;
    const v = +e.target.value, out = document.getElementById('shock-val');
    if (out) out.textContent = `${v >= 0 ? '+' : '−'}${Math.abs(v).toFixed(1)} points`;
  });
  window.addEventListener('hashchange', () => { readHash(); render(); });

  document.getElementById('span').textContent = `Cleaned history ${windowLabel(HM[0], HM[H - 1])} · forecast ${windowLabel(FM[0], FM[F - 1])} · ${fmt(D.meta.manifest.input_rows.test)} SKU–region–months planned`;
  document.getElementById('build').innerHTML = `Build ${esc(D.meta.build)}<br>Exported ${esc(D.meta.generated)} · ${esc(SEL)}`;
  readHash();
  render();
})();
