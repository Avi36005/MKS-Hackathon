/* Click-through test for dashboard/index.html in headless Chrome, driven over the DevTools protocol.
   Usage: node check_dashboard_ui.js <chrome-binary> <file:// URL of index.html>
   Prints one JSON object: {steps: [...], errors: [...]}. Needs Node 22+ (built-in fetch and WebSocket). */
'use strict';
const { spawn } = require('child_process');
const fs = require('fs'), os = require('os'), path = require('path');
const [chrome, page] = process.argv.slice(2);
const profile = fs.mkdtempSync(path.join(os.tmpdir(), 'celeris-ui-'));
const browser = spawn(chrome, ['--headless=new', '--disable-gpu', '--no-first-run', '--no-default-browser-check',
  `--user-data-dir=${profile}`, '--remote-debugging-port=0', '--window-size=1440,1000', 'about:blank'], { stdio: 'ignore' });
const sleep = ms => new Promise(r => setTimeout(r, ms));

async function main() {
  let port;
  for (let i = 0; i < 200 && !port; i++) {
    try { port = fs.readFileSync(path.join(profile, 'DevToolsActivePort'), 'utf8').split('\n')[0]; } catch (e) { await sleep(100); }
  }
  const targets = await (await fetch(`http://127.0.0.1:${port}/json/list`)).json();
  const ws = new WebSocket(targets.find(t => t.type === 'page').webSocketDebuggerUrl);
  await new Promise(r => ws.addEventListener('open', r));
  let id = 0;
  const pending = new Map(), errors = [];
  ws.addEventListener('message', ev => {
    const msg = JSON.parse(ev.data);
    if (msg.id && pending.has(msg.id)) { pending.get(msg.id)(msg); pending.delete(msg.id); }
    if (msg.method === 'Runtime.exceptionThrown') errors.push(msg.params.exceptionDetails.exception?.description || msg.params.exceptionDetails.text);
    if (msg.method === 'Runtime.consoleAPICalled' && msg.params.type === 'error') errors.push(msg.params.args.map(a => a.value || a.description).join(' '));
  });
  const send = (method, params = {}) => new Promise(r => { const n = ++id; pending.set(n, r); ws.send(JSON.stringify({ id: n, method, params })); });
  const run = async expr => {
    const r = await send('Runtime.evaluate', { expression: `(async () => { ${expr} })()`, awaitPromise: true, returnByValue: true });
    if (r.result.exceptionDetails) throw new Error(r.result.exceptionDetails.exception?.description || 'evaluate failed');
    return r.result.result.value;
  };
  await send('Runtime.enable');
  await send('Page.enable');
  const open = async hash => {
    await send('Page.navigate', { url: page + hash });
    for (let i = 0; i < 300; i++) { if (await run("return document.body && document.body.dataset.status").catch(() => null) === 'ok') return; await sleep(50); }
    throw new Error('page did not render ' + hash);
  };
  const state = `return {status: document.body.dataset.status, view: document.body.dataset.view, hash: location.hash,
    count: document.querySelector('.count').textContent, plots: document.querySelectorAll('.js-plotly-plot').length};`;
  // Capture CSV downloads instead of saving files; other links (the tabs) keep working.
  const download = clicks => `const orig = HTMLAnchorElement.prototype.click; let got = null;
    HTMLAnchorElement.prototype.click = function () { if (this.download) got = {name: this.download, href: this.href}; else orig.call(this); };
    try { ${clicks} } finally { HTMLAnchorElement.prototype.click = orig; }
    const text = await (await fetch(got.href)).text();
    return {status: document.body.dataset.status, name: got.name, lines: text.trim().split('\\n').length - 1, header: text.split('\\n')[0]};`;
  const pick = (dim, label) => `const s = document.querySelector('select[data-dim=${dim}]');
    const o = [...s.options].find(o => o.textContent === ${JSON.stringify(label)} || o.textContent.startsWith(${JSON.stringify(label)} + ' '));
    s.value = o.value; s.dispatchEvent(new Event('change', {bubbles: true}));`;
  const steps = [];
  const step = async (name, action, check = state) => {
    try { if (action) await run(action); steps.push({ name, ...(await run(check)) }); }
    catch (e) { steps.push({ name, status: 'exception', message: String(e.message || e) }); }
  };

  await open('#overview');
  await step('load overview');
  await step('family filter', pick('family', 'Electrical Assemblies'));
  await step('revenue toggle', "document.querySelector('[data-ui=measure][data-v=revenue]').click();",
    "return {status: document.body.dataset.status, legend: [...document.querySelectorAll('.legendtext')].map(e => e.textContent).join('|')};");
  await step('table toggle', "document.querySelector('[data-table]').click();",
    "return {status: document.body.dataset.status, rows: document.querySelectorAll('.card.astable tbody tr').length};");
  await step('forecast csv for family', null, download("document.querySelector('[data-view=downloads]').click(); document.querySelector('[data-dl=forecast]').click();"));
  await step('clear filters', "document.querySelector('.reset').click();", state);
  for (const v of ['overview', 'health', 'explorer', 'anomalies', 'stockouts', 'drivers', 'forecast', 'whatif', 'procurement', 'lifecycle', 'exceptions', 'analysis', 'downloads']) {
    await step('tab ' + v, `document.querySelector('[data-view=${v}]').click();`);
  }
  await step('analysis charts load', "document.querySelector('[data-view=analysis]').click(); await Promise.all([...document.images].map(i => i.complete ? 0 : new Promise(r => { i.onload = i.onerror = r; })));",
    "const imgs = [...document.querySelectorAll('.card.fig img')]; return {status: document.body.dataset.status, images: imgs.length, loaded: imgs.filter(i => i.naturalWidth > 0).length};");
  await step('explorer drill to family', "document.querySelector('[data-view=explorer]').click(); document.querySelector('tr[data-set]').click();",
    "return {status: document.body.dataset.status, family: document.querySelector('select[data-dim=family]').value, crumbs: document.querySelectorAll('.crumbs a').length};");
  await step('explorer drill to sku', "document.querySelector('tr[data-set]').click();",
    "return {status: document.body.dataset.status, sku: document.querySelector('select[data-dim=sku]').value, crumbs: document.querySelectorAll('.crumbs a').length};");
  await step('breadcrumb back to all', "document.querySelector('[data-crumb=\"0\"]').click();",
    "return {status: document.body.dataset.status, family: document.querySelector('select[data-dim=family]').value, sku: document.querySelector('select[data-dim=sku]').value};");
  await step('anomaly chip', "document.querySelector('[data-view=anomalies]').click(); document.querySelectorAll('.chips button')[1].click();",
    "return {status: document.body.dataset.status, active: document.querySelector('.chips button.on').firstChild.textContent};");
  await step('anomaly csv', null, download("document.querySelector('[data-dl=anomType]').click();"));
  await step('accuracy by horizon', "document.querySelector('[data-view=forecast]').click(); document.querySelector('[data-ui=accDim][data-v=horizon]').click();",
    "return {status: document.body.dataset.status, rows: document.querySelectorAll('#acc-table tbody tr').length};");
  await step('what-if indicator', "document.querySelector('[data-view=whatif]').click(); const s = document.querySelector('select[data-ui=indicator]'); s.value = s.options[1].value; s.dispatchEvent(new Event('change', {bubbles: true}));",
    "return {status: document.body.dataset.status, indicator: document.querySelector('select[data-ui=indicator]').value};");
  await step('what-if shock', "const r = document.querySelector('input[data-ui=shock]'); r.value = '5'; r.dispatchEvent(new Event('input', {bubbles: true})); r.dispatchEvent(new Event('change', {bubbles: true}));",
    "return {status: document.body.dataset.status, label: document.getElementById('shock-val').textContent, scenario: document.querySelectorAll('.tile .v')[1].textContent};");
  await step('procurement 19 months by SKU', "document.querySelector('[data-view=procurement]').click(); document.querySelector('[data-ui=horizon][data-v=\"19\"]').click(); document.querySelector('[data-ui=level][data-v=sku]').click();",
    "return {status: document.body.dataset.status, rows: document.querySelectorAll('.scroll tbody tr').length, months: document.querySelectorAll('.js-plotly-plot .xtick').length};");
  await step('procurement csv', null, download("document.querySelector('[data-dl=procurement]').click();"));
  await step('exceptions by change', "document.querySelector('[data-view=exceptions]').click(); document.querySelector('[data-ui=rank][data-v=change]').click();",
    "return {status: document.body.dataset.status, rows: document.querySelectorAll('tbody tr').length};");
  await step('guardrails section', null,
    "return {status: document.body.dataset.status, cards: [...document.querySelectorAll('.card h3')].map(h => h.textContent).filter(t => /Guardrails|Flags for review|flags/.test(t)).length, limits: [...document.querySelectorAll('.card td')].filter(td => td.textContent === 'Passed').length};");
  await step('guardrails csv', null, download("document.querySelector('[data-dl=guardrails]').click();"));
  await open('#overview?sku=PTC-029');
  for (const v of ['overview', 'health', 'explorer', 'anomalies', 'stockouts', 'drivers', 'forecast', 'whatif', 'procurement', 'lifecycle', 'exceptions', 'analysis', 'downloads']) {
    await step('launch SKU tab ' + v, `document.querySelector('[data-view=${v}]').click();`);
  }
  console.log(JSON.stringify({ steps, errors }));
  ws.close();
}

main().catch(e => { console.log(JSON.stringify({ steps: [], errors: ['harness: ' + (e.stack || e)] })); })
  .finally(() => { browser.kill(); setTimeout(() => fs.rmSync(profile, { recursive: true, force: true }), 500); });
