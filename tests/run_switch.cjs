// Another run taking over in chase mode (game.js loadVolume, loadFar, skyReset): none of the last run's clouds stay.
// node tests/run_switch.cjs
'use strict';
const fs = require('fs'), path = require('path'), vm = require('vm'), assert = require('assert');
const src = fs.readFileSync(path.resolve(__dirname, '../web/js/chase/game.js'), 'utf8');
const cut = (a, b) => { const i = src.indexOf(a), j = src.indexOf(b, i); assert(i >= 0 && j > i, a); return src.slice(i, j); };
let pass = 0, fail = 0;
async function test(name, fn) {
  try { await fn(); pass++; console.log('PASS ' + name); } catch (e) { fail++; console.log('FAIL ' + name + '\n     ' + (e.stack || e)); }
}
function page(status) {
  const P = { now: 1e6, drawn: [], far: [null, null], asked: [], cloud: 'A', last: 7200, hold: null };
  const answer = async u => {
    P.asked.push(u);
    const body = P.cloud;
    if (P.hold) await P.hold;
    return { status: 200, headers: { get: k => (k === 'X-Model-Time' ? '600' : '') }, arrayBuffer: async () => body };
  };
  const c = vm.createContext({ console, performance: { now: () => P.now }, document: { hidden: false }, P,
    st: { run: { status, run_id: 'a' }, vis: { haze: 180, far: 'on' }, volAt: 0 },
    Render: { head: () => P.drawn.length > 0, setVolume: (b, buf, ms) => P.drawn.push([buf, ms]), setFar: (i, buf) => { P.far[i] = buf; } },
    Net: { local: true, st: {} }, activeActor: () => ({ p: [0, 0, 0] }), policy: () => null, camCut() {}, groundIn() {}, emptyVolume: () => 'empty',
    api: answer, skyRequest: answer, getJSON: async () => ({ times: [P.last] }),
    BOX_KM: 100, RECENTRE_KM: 10, VOL_MIN: 1000, VOL_MAX: 5000, VOL_LOAD: 1, BLEND_MIN: 300, BLEND_MAX: 90000 });
  vm.runInContext(cut('  function weatherTier()', '  // a cloud volume with nothing in it') + '\nObject.assign(P, { loadVolume, loadFar, skyReset, st });', c);
  P.load = async () => { P.now += 60000; await P.loadVolume(false); };
  return P;
}
(async () => {
  await test('a finished run whose last snapshot has the time of the last run\'s: its own clouds are fetched', async () => {
    const P = page('finished');
    await P.load(); P.cloud = 'B'; P.skyReset(); await P.load();
    assert.deepStrictEqual(P.drawn.map(d => d[0]), ['A', 'B']);
  });
  await test('a running one: not asked for as "since" the last run\'s time, nor blended from its storm', async () => {
    const P = page('running');
    await P.load(); await P.load();
    assert(P.asked[1].includes('since=600') && P.drawn[1][1] > 0, 'the same run: since= and a blend');
    P.cloud = 'B'; P.skyReset(); await P.load();
    assert(!P.asked[2].includes('since=')); assert.strictEqual(P.drawn[2].join(), 'B,0');
  });
  await test('the last run\'s volume, still on its way, is dropped', async () => {
    const P = page('running');
    let go; P.hold = new Promise(r => { go = r; });
    const late = P.load(); P.skyReset(); go(); await late; P.hold = null;
    assert.strictEqual(P.drawn.length, 0);
    P.cloud = 'B'; await P.load();
    assert.strictEqual(P.drawn.map(d => d[0]).join(), 'B');
  });
  await test('the far clouds go at once, and one still on its way is dropped', async () => {
    const P = page('running');
    await P.loadFar(); assert.strictEqual(P.far[0], 'A');
    P.now += 60000; let go; P.hold = new Promise(r => { go = r; });
    const late = P.loadFar(); P.skyReset(); assert.deepStrictEqual(P.far, [null, null]);
    go(); await late; assert.deepStrictEqual(P.far, [null, null]);
  });
  console.log(`run_switch: ${pass} passed, ${fail} failed`);
  process.exitCode = fail ? 1 : 0;
})();
