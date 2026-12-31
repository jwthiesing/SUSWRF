// The Go somewhere key (G, rebindable) in chase mode: it opens the big map and closes it again without going anywhere.
// The real key handler, picker open / close, goSomewhere, specGo and key binding text from chase/game.js.
// node tests/map_key.cjs
'use strict';
const fs = require('fs'), path = require('path'), vm = require('vm'), assert = require('assert');
const game = fs.readFileSync(path.resolve(__dirname, '../web/js/chase/game.js'), 'utf8').replace(/\r\n/g, '\n');
function cut(from, to) {
  const a = game.indexOf(from), b = game.indexOf(to, a + from.length);
  assert.ok(a >= 0 && b > a, 'not found in game.js: ' + from);
  return game.slice(a, b);
}
const CODE = [
  cut('  function openPicker(msg) {', '  function pickGeom() {'),
  cut('  async function specGo() {', '  // a click on the minimap: a chaser there'),
  cut('  async function goSomewhere() {', '  function dash(g, W, H) {'),
  cut('  const KEY_BIND = [', '  function sceneryTrees('),
  cut("    window.addEventListener('keydown', e => {\n      // driving keys always reach the car", "    window.addEventListener('keyup', e => st.keys.delete"),
].join('\n');

function page({ binds, started = true, car = true, spec = false } = {}) {
  const P = { went: [], msg: '' };
  let handler = null;
  const el = { classList: { add() {}, remove() {} }, set textContent(t) { P.msg = t; } };
  const c = vm.createContext({
    st: { started, car: car ? {} : null, spec: spec ? {} : null, spawned: true, foot: false, keys: new Set() },
    pick: { open: false, done: null, raf: 0 },
    $: id => (id === 'picker' || id === 'pickMsg' ? el : null),
    window: { addEventListener: (type, fn) => { handler = fn; } },
    localStorage: { getItem: () => JSON.stringify(binds || {}), setItem() {} },
    KeyboardEvent: function (type, o) { Object.assign(this, o, { type, isTrusted: false, defaultPrevented: false, preventDefault() {} }); },
    SPEC_NO: new Set(), activeActor: () => ({ p: [0, 0] }), storm: () => null, drawPicker() {}, cancelAnimationFrame() {},
    say() {}, teleport: (...a) => P.went.push(a), specFlyTo: (...a) => P.went.push(a), specWatch: (...a) => P.went.push(a),
    startNear: () => [0, 0], onMap: () => [], ruler: { on: false },
  });
  vm.runInContext(CODE + '\nglobalThis.api = { openPicker, closePicker, keyRemap };', c);
  // a key as the browser gives it: the rebinding first (capture), then the handler
  P.key = (code, { repeat = false, target } = {}) => {
    let stopped = false;
    const t = target || { tagName: 'BODY' };
    const e = { type: 'keydown', code, key: '', repeat, target: t, isTrusted: true, preventDefault() {}, stopImmediatePropagation() { stopped = true; } };
    t.dispatchEvent = ev => { ev.target = t; handler(ev); };
    c.api.keyRemap(e);
    if (!stopped) handler(e);
  };
  P.open = () => c.pick.open;
  P.api = c.api;
  return P;
}
const tick = () => new Promise(r => setImmediate(r));
let pass = 0, fail = 0;
async function test(name, fn) {
  try { await fn(); pass++; console.log('PASS ' + name); } catch (e) { fail++; console.log('FAIL ' + name + '\n     ' + (e.stack || e)); }
}
(async () => {
  for (const spec of [false, true]) {
    const who = spec ? 'spectating' : 'driving';
    await test(`${who}: G opens the map, G closes it, nowhere gone, and again`, async () => {
      const P = page({ spec });
      for (let i = 0; i < 2; i++) {
        P.key('KeyG');
        assert.equal(P.open(), true);
        assert.match(P.msg, /· G or Esc: close$/);
        P.key('KeyG');
        await tick();
        assert.equal(P.open(), false);
      }
      assert.deepEqual(P.went, []);
    });
    await test(`${who}: a held G does not flicker the map`, async () => {
      const P = page({ spec });
      P.key('KeyG');
      P.key('KeyG', { repeat: true });
      assert.equal(P.open(), true);
      P.key('KeyG'); await tick();
      P.key('KeyG', { repeat: true });
      assert.equal(P.open(), false);
    });
  }
  await test('Escape still closes it', async () => {
    const P = page();
    P.key('KeyG'); P.key('Escape'); await tick();
    assert.equal(P.open(), false);
    assert.deepEqual(P.went, []);
  });
  await test('a G typed in a text box does nothing', async () => {
    const P = page();
    const boxes = [{ tagName: 'INPUT', type: 'text' }, { tagName: 'INPUT', type: 'search' }, { tagName: 'TEXTAREA' }];
    for (const target of boxes) P.key('KeyG', { target });
    assert.equal(P.open(), false);
    P.key('KeyG');
    for (const target of boxes) P.key('KeyG', { target });
    assert.equal(P.open(), true);
  });
  await test('a rebound key opens and closes it; G then does neither', async () => {
    const P = page({ binds: { KeyG: 'Semicolon' } });
    P.key('KeyG');
    assert.equal(P.open(), false);
    P.key('Semicolon');
    assert.equal(P.open(), true);
    assert.match(P.msg, /· ; or Esc: close$/);
    P.key('KeyG');
    assert.equal(P.open(), true);
    P.key('Semicolon'); await tick();
    assert.equal(P.open(), false);
  });
  await test('before the start the keys do nothing', async () => {
    const P = page({ started: false, car: false });
    P.key('KeyG');
    assert.equal(P.open(), false);
    P.api.openPicker('start');
    P.key('KeyG'); P.key('Escape');
    assert.equal(P.open(), true);
  });
  await test('the start’s spot picker (no car yet): G leaves it, Escape closes it', async () => {
    const P = page({ car: false });
    let got;
    P.api.openPicker('start').then(v => { got = v; });
    P.key('KeyG');
    assert.equal(P.open(), true);
    P.key('Escape'); await tick();
    assert.equal(P.open(), false);
    assert.equal(got, null);
  });
  console.log(`${pass} passed, ${fail} failed`);
  process.exit(fail ? 1 : 0);
})();
