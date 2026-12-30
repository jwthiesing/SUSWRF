// The test drive's fetch layer (chase/testdrive.js) and the page's poll (chase/game.js): a failed /api/state neither
// starts the test storm over a real run nor drops the run.
// node tests/testdrive.cjs
'use strict';
const fs = require('fs'), path = require('path'), vm = require('vm'), assert = require('assert');
const src = f => fs.readFileSync(path.resolve(__dirname, '../web/js/chase', f), 'utf8');
let pass = 0, fail = 0;
async function test(name, fn) {
  try { await fn(); pass++; console.log('PASS ' + name); } catch (e) { fail++; console.log('FAIL ' + name + '\n     ' + (e.stack || e)); }
}
const RUN = { run_id: 'real', status: 'running', t: 9000, model_ms: 0, warnings: [], tornado_tracks: [] };
function page() {
  const P = { answer: RUN };                           // an object: a good reply; a number: that status; null: no server
  const w = { location: { search: '', href: 'http://h/chase', origin: 'http://h' }, URL, URLSearchParams, Response, performance,
    console: { info() {} }, TextEncoder,
    fetch: async u => {
      if (String(u).startsWith('/api/c/testdrive')) return new Response(JSON.stringify({ lat0: 35.3, lon0: -97.6, proj: null }));
      if (!String(u).startsWith('/api/state')) return new Response('"server"');
      if (P.answer === null) throw new TypeError('Failed to fetch');
      return typeof P.answer === 'number' ? new Response('{}', { status: P.answer }) : new Response(JSON.stringify(P.answer));
    } };
  w.window = w;
  const c = vm.createContext(w);
  vm.runInContext(src('testdrive-storm.js') + ';globalThis.TDStorm=TDStorm;', c);
  vm.runInContext(src('testdrive.js') + ';globalThis.TestDrive=TestDrive;', c);
  P.drive = () => w.TestDrive.on;
  P.fetch = u => w.fetch(u);
  P.state = async () => { const r = await w.fetch('/api/state'); return r.ok ? r.json() : r.status; };
  return P;
}
(async () => {
  await test('a failed answer during a run is passed on, and the test drive stays off', async () => {
    const P = page();
    assert.equal((await P.state()).run_id, 'real');
    for (const bad of [502, 403, null]) {
      P.answer = bad;
      if (bad === null) await assert.rejects(P.state()); else assert.equal(await P.state(), bad);
      assert.equal(P.drive(), false);
      assert.equal(await (await P.fetch('/api/c/damage')).json(), 'server');
      P.answer = RUN;
      assert.equal((await P.state()).run_id, 'real');
    }
  });
  await test('no run on the server: the test drive, through failed answers, until a run is loaded', async () => {
    const P = page();
    P.answer = { status: 'none' };
    const id = (await P.state()).run_id;
    assert.match(id, /^testdrive-/);
    for (const bad of [502, null]) { P.answer = bad; assert.equal((await P.state()).run_id, id); }
    P.answer = RUN;
    assert.equal((await P.state()).run_id, 'real');
    assert.equal(P.drive(), false);
  });
  await test('the first answer failing decides nothing', async () => {
    const P = page();
    P.answer = 502;
    assert.equal(await P.state(), 502);
    assert.deepEqual(await (await P.fetch('/api/pmw/targets')).json(), { tornadoes: [], patches: [] });
    P.answer = { status: 'none' };
    assert.match((await P.state()).run_id, /^testdrive-/);
  });
  await test('the page keeps its run through a failed poll', async () => {
    const g = src('game.js'), a = g.indexOf('  async function poll() {'), body = g.slice(a, g.indexOf('\n  }\n', a) + 4);
    let bad = false, updates = 0;
    const st = { run: null, vis: {} };
    const poll = new Function('st', 'getJSON', 'pollTargets', 'Net', 'policy', 'priority', 'document', 'camCut', 'probeLeave', 'FieldProbes',
      body + ';return poll;')(st, async () => { if (bad) throw new Error('502'); return RUN; }, async () => {}, {}, () => null,
      { update() { updates++; } }, { visibilityState: 'visible' }, () => {}, () => {}, { clear() {} });
    bad = true; await poll(); assert.equal(st.run, null);
    bad = false; await poll(); assert.equal(st.run.run_id, 'real');
    bad = true; await poll(); assert.equal(st.run && st.run.run_id, 'real');
    assert.equal(updates, 1);
  });
  console.log(`testdrive: ${pass} passed, ${fail} failed`);
  process.exitCode = fail ? 1 : 0;
})();
