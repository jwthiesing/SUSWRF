'use strict';
// The performance recorder's page side (web/js/chase/perfrec.js) against a made-up page and server.  node tests/perfrec.cjs [OUT.json]
// OUT.json: the batches it sent, for tests/test_perfrec.py to write and read back.
const fs = require('node:fs'), path = require('node:path'), assert = require('node:assert/strict');
let now = 1000, clockCalls = 0, vis = 'visible', fail = false, reply = {}, posts = [], beacons = [], timers = [], gc = [], observers = [];
const listeners = () => { const m = {}; return { m, addEventListener: (t, f) => (m[t] = m[t] || []).push(f), removeEventListener: (t, f) => { m[t] = m[t].filter(g => g !== f); }, fire: (t, e) => (m[t] || []).slice().forEach(f => f(e)) }; };
const T0 = 1.8e12, win = listeners(), doc = listeners(), view = listeners();
Object.defineProperty(doc, 'visibilityState', { get: () => vis }); Object.defineProperty(doc, 'hidden', { get: () => vis === 'hidden' });
const def = (k, v) => Object.defineProperty(globalThis, k, { value: v, configurable: true, writable: true });
def('performance', { timeOrigin: T0, now: () => { clockCalls++; return now; }, memory: { usedJSHeapSize: 50 * 1048576 } });
def('window', win); def('document', doc);
def('navigator', { sendBeacon: (u, s) => { beacons.push(JSON.parse(s)); return true; } });
def('setInterval', f => { timers.push(f); return timers.length; }); def('clearInterval', () => { timers = []; });
def('fetch', async (u, o) => { if (fail) throw Error('down'); const b = JSON.parse(o.body); posts.push([u, b]); return { ok: true, json: async () => ({ on: true, id: '20260101-000000', dir: 'output/perf/20260101-000000', mb: 1, now: T0, ...reply }) }; });
def('FinalizationRegistry', class { constructor(f) { this.f = f; } register() { gc.push(this.f); } });
def('PerformanceObserver', class { static supportedEntryTypes = ['longtask', 'long-animation-frame']; constructor(f) { this.f = f; observers.push(this); } observe(o) { this.o = o; } disconnect() { this.off = true; } });
const P = require('../web/js/chase/perfrec.js');

const calls = [], render = { setVolume() { calls.push('v'); now += 12; return 7; }, setRoads() { now += 3; }, gone: 1 }, original = render.setVolume;
class GL { compileShader() { now += 40; } bufferData() { now += 1; } texSubImage3D() { now += 8; } } const gl = new GL();
let cut = null, cap = 0, sampled = 0, said = [], changed = [];
const env = { render, world: { update() { now += 2; } }, gl: () => gl, view, say: m => said.push(m), changed: v => changed.push(v), start: () => ({ gpu: 'Apple M2', shaders: { ready: 5 } }),
  sample: () => { sampled++; return { set: { temporal: 'balanced', scale: 1 }, w: 1920, h: 1080, sc: 0.875, cap, gpu: 12.34567, none: null, x: 10 }; } };
let n = 0; const test = async (name, f) => { await f(); n++; console.log('PASS', name); };
// a frame ms after the last one, its code taking cpu ms, then work() before the next
const tick = (ms, cpu = 4, work = null) => { tick.at = Math.max(tick.at + ms, now); now = tick.at; if (P.on) P.frame(now, cut); now += cpu; if (P.on) P.done(); if (work) work(); };
tick.at = now;
const flush = async () => { timers.slice().forEach(f => f()); await new Promise(setImmediate); };
const lines = k => posts.filter(p => p[0].endsWith('/add')).flatMap(p => p[1].lines).filter(d => !k || d.k === k);

(async () => {
  await test('off: nothing wrapped, sent, timed or listened to', async () => {
    P.init(env); clockCalls = 0;
    for (let i = 0; i < 100; i++) tick(16);
    assert.equal(clockCalls, 0); assert.equal(render.setVolume, original); assert(!Object.hasOwn(gl, 'compileShader'));
    assert.equal(posts.length + timers.length + Object.keys(win.m).length + observers.length, 0); assert.equal(sampled, 0);
  });
  await test('on: every frame is in the seconds, their times add up', async () => {
    await P.start(); assert(P.on); assert.deepEqual(changed, [true]);
    tick(16); const from = now - 4;
    for (let i = 0; i < 130; i++) tick(16);
    await flush();
    const s = lines('s'); assert.equal(s.length, 2); assert.equal(sampled, 2);
    assert.equal(s[0].f.length, 63); assert(s[0].f.every(v => v === 160)); assert.deepEqual(s[0].cpu, [4, 4]); assert(!s[0].slow);
    assert.equal(s[0].t, T0 + from); assert.equal(s[1].t, s[0].t + 63 * 16);
    assert.equal(s[0].gpu, 12.346); assert.equal(s[0].heap, 50); assert(!('none' in s[0]));
    assert.equal(lines('set').length, 1); assert.equal(lines('start')[0].gpu, 'Apple M2');
  });
  await test('a long frame says what happened in it', async () => {
    posts = [];
    tick(16, 4, () => { assert.equal(render.setVolume(1, 2), 7); gl.compileShader(); gl.texSubImage3D(); });
    tick(70, 9); tick(16, 4, () => { gc[gc.length - 1](); win.fire('resize'); cut = { n: 1, reason: 'respawn' }; }); tick(50);
    for (let i = 0; i < 70; i++) tick(16);
    await flush();
    const q = lines('s').flatMap(s => s.slow || []);
    assert.equal(q.length, 2); assert.deepEqual(q[0].slice(1), [4, { volume: 12, shader: 40, tex3d: 8 }, []]); assert.deepEqual(q[1][3], ['gc', 'resize', 'cut: respawn']);
    assert(lines('s').some(s => s.w === 1920 && s.did && s.did.shader === 40));
  });
  await test('a capped frame rate is not a stutter', async () => {
    cap = 30; for (let i = 0; i < 40; i++) tick(33.4);
    posts = []; for (let i = 0; i < 40; i++) tick(33.4); tick(60); for (let i = 0; i < 40; i++) tick(33.4);
    await flush(); assert.equal(lines('s').flatMap(s => s.slow || []).length, 1); cap = 0;
    for (let i = 0; i < 70; i++) tick(16); await flush();
  });
  await test('a hidden tab is marked, and is no long frame', async () => {
    posts = []; beacons = [];
    vis = 'hidden'; doc.fire('visibilitychange'); assert.equal(beacons.length, 1); assert(!beacons[0].bye); assert.equal(beacons[0].lines.at(-1).k, 'hid');
    now += 60000; vis = 'visible'; doc.fire('visibilitychange');
    for (let i = 0; i < 70; i++) tick(16);
    await flush();
    assert.equal(lines('vis')[0].ms, 60000); assert(lines('s').every(s => s.f.every(v => v < 200)));
  });
  await test('the browser\'s long frames: script names without addresses', async () => {
    posts = [];
    observers[0].f({ getEntries: () => [{ startTime: 5, duration: 120.4, blockingDuration: 70, scripts: [{ sourceFunctionName: 'applyReplies', sourceURL: 'http://127.0.0.1:8830/static/js/chase/world/world.js?join=123', duration: 99.6 }] }] });
    await flush(); assert.deepEqual(lines('long')[0].scripts, [['applyReplies world.js', 100]]); assert(!JSON.stringify(posts).includes('127.0.0.1'));
  });
  await test('server away: the same batch again under its number, and what is kept has a limit', async () => {
    posts = []; fail = true;
    for (let i = 0; i < 70; i++) tick(16);
    await flush(); for (let i = 0; i < 70; i++) tick(16); await flush();
    fail = false; await flush(); await flush();
    const b = posts.map(p => p[1]); assert.equal(b.length, 2); assert.equal(b[1].n, b[0].n + 1); assert(b.every(x => x.sent > T0 && x.id === '20260101-000000'));
    posts = []; fail = true; await flush();
    for (let i = 0; i < 1000; i++) tick(1000);
    await flush(); fail = false; for (let i = 0; i < 5; i++) await flush();
    assert(posts.every(p => p[1].lines.length <= 300)); assert(lines('s').length > 850 && lines('s').length <= 901); assert(posts.some(p => p[1].lost > 50));
  });
  await test('closing the tab: the rest goes by beacon', async () => {
    beacons = []; for (let i = 0; i < 20; i++) tick(16); win.fire('pagehide');
    assert.equal(beacons[0].bye, 1); assert.equal(beacons[0].lines.at(-1).f.length >= 19, true);
  });
  const all = [];
  await test('off again: everything as it was', async () => {
    posts = []; await P.stop();
    assert(!P.on); assert.equal(render.setVolume, original); assert(!Object.hasOwn(gl, 'compileShader')); assert(observers[0].off);
    assert([...Object.values(win.m), ...Object.values(doc.m), ...Object.values(view.m)].every(l => !l.length)); assert.equal(timers.length, 0);
    assert.equal(posts.at(-1)[0], '/api/perf/stop'); assert.equal(lines('end').length, 1); const c = gc.length; gc.at(-1)(); assert.equal(gc.length, c);
  });
  await test('ended by the server (its size limit): off by itself, and said', async () => {
    await P.start(); reply = { on: false }; for (let i = 0; i < 70; i++) tick(16); await flush(); assert(!P.on); assert.equal(said.length, 1); reply = {};
  });
  await test('game.js: the switch in the menu, the address and the second\'s numbers', async () => {
    const vm = require('node:vm'), g = fs.readFileSync(path.join(__dirname, '../web/js/chase/game.js'), 'utf8');
    const from = g.indexOf('  function perfSample()'), code = g.slice(from, g.indexOf('  // ----', from)); assert(from > 0);
    const run = (over = {}) => {
      const kept = {}, sel = { value: 'off', blur() {} }, row = { classList: { remove: () => { row.shown = true; } } }, log = [];
      const Rec = { init: e => { Rec.e = e; }, start: async () => { log.push('start'); Rec.e.changed(true); }, stop: async () => { log.push('stop'); Rec.e.changed(false); }, info: () => ({ dir: 'd' }) };
      const box = { Rec, Math, Infinity, location: { hostname: '127.0.0.1', search: '' }, URLSearchParams, navigator: { userAgent: 'X Chrome/143.0 Safari/1', hardwareConcurrency: 8 }, screen: { width: 1, height: 2 }, window: { devicePixelRatio: 2 },
        sessionStorage: { getItem: k => kept[k] ?? null, setItem: (k, v) => { kept[k] = v; }, removeItem: k => { delete kept[k]; } }, say() {}, WorldLink: {},
        $: id => ({ perfRec: sel, perfRecRow: row, view: { width: 1920, height: 1080 }, help: { classList: { contains: () => true } } })[id],
        policy: () => ({ level: 2, fps: 30 }), hostCap: b => b.fps, weatherTier: () => 1, temporalMode: () => 'balanced', activeActor: () => ({ p: [10.4, 20, 0], v: [3, 4, 0] }), Damage: { state: { n: 5 } },
        Net: { local: true, st: { others: new Map(), rtt: 3 } }, st: { vis: { fpsCap: '0', temporal: 'off' }, cam: { mode: 'hood' }, run: { speed: 1 } },
        Render: { gl: () => ({}), gpuMs: () => 9, drawn: () => ({ w: 960, h: 540, scale: 0.5, timerMs: 80 }), temporalStats: () => null, motion: () => ({ shown: 100 }), startLog: () => ({}) }, ...over };
      vm.runInNewContext(`${code}; perfInit();`, box);
      return { Rec, sel, row, log, kept };
    };
    const a = run(); assert(a.row.shown); assert.deepEqual(a.log, []);
    const s = a.Rec.e.sample(); assert.equal([s.w, s.dw, s.level, s.cap, s.x, s.v, s.cam, s.debris, s.gpuRaw, s.set.temporal].join(), '1920,960,2,30,10,5,hood,5,80,off'); assert.equal(a.Rec.e.start().browser, 'Chrome/143');
    a.sel.value = 'on'; a.sel.onchange(); await new Promise(setImmediate); assert.equal(a.kept['chase.record'], '1');
    a.sel.value = 'off'; a.sel.onchange(); await new Promise(setImmediate); assert.deepEqual(a.kept, {}); assert.deepEqual(a.log, ['start', 'stop']);
    assert.deepEqual(run({ location: { hostname: 'localhost', search: '?record=1' } }).log, ['start']);
    const far = run({ location: { hostname: '10.0.0.5', search: '?record=1' } }); assert.deepEqual(far.log, []); assert(!far.row.shown);
  });
  if (process.argv[2]) {                             // a short drive for the reader's test
    posts = []; await P.start();
    for (let i = 0; i < 400; i++) { tick(i === 200 ? 180 : 16, 4, i === 199 ? () => { render.setVolume(); gl.compileShader(); } : null); if (i % 120 === 0) await flush(); }
    await P.stop(); fs.writeFileSync(process.argv[2], JSON.stringify(posts.map(p => p[1])));
  }
  console.log(`perfrec: ${n} passed`);
})().catch(e => { console.error(e); process.exit(1); });
