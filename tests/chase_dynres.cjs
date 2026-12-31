'use strict';
// Dynamic resolution (render.js budget()): node tests/chase_dynres.cjs
const fs = require('node:fs'), path = require('node:path'), assert = require('node:assert/strict');
const js = fs.readFileSync(path.join(__dirname, '../web/js/chase/render.js'), 'utf8');
const a = js.indexOf('  const perf = {'), z = js.indexOf('  // what the bug report says of the last frame', a);
const a0 = a, z0 = z;
assert(a > 0 && z > a);
// the scale after 30 s of frames gapMs apart, the GPU's timer saying gpuMs (null: no timer)
function settle(o) { return run(o).scale; }
function run({ gapMs, gpuMs, dpr = 1, res = 'auto', height = 868, from = null, dynRes = true, secs = 30, pause = 0 }) {
  let now = 1000;
  const gl = { getExtension: () => (gpuMs === null ? null : {}), getParameter: () => false, deleteQuery() {}, QUERY_RESULT: 1, QUERY_RESULT_AVAILABLE: 2,
    getQueryParameter: (q, k) => (k === 2 ? true : gpuMs * 1e6) };
  const { perf, budget } = new Function('gl', 'cv', 'window', 'performance', js.slice(a, z) + '; return { perf, budget };')(gl, { clientHeight: height }, { devicePixelRatio: dpr }, { now: () => now });
  if (from) perf.scale = from;
  const step = () => { if (gpuMs !== null) perf.pending = {}; budget({ res, dynRes, frameBudget: 16.67 }); };
  for (const end = now + secs * 1000; now < end; now += gapMs) step();
  if (pause) { now += pause; step(); }
  return { scale: perf.scale, over: perf.over ? perf.last - perf.over : 0 };
}
assert.equal(settle({ gapMs: 16.7, gpuMs: 8 }), 1);
assert.equal(settle({ gapMs: 40, gpuMs: 40 }), .625);
assert.equal(settle({ gapMs: 40, gpuMs: 40, dpr: 2 }), .625);
assert.equal(settle({ gapMs: 40, gpuMs: null, dpr: 2 }), .625);
console.log('PASS the lowest scale: 62.5 %, on a dense screen too');
assert.equal(settle({ gapMs: 16.7, gpuMs: 122 }), 1);
assert.equal(settle({ gapMs: 40, gpuMs: 122, dpr: 2 }), .625);
console.log('PASS a timer that says more than the time between frames costs no resolution at full speed');
assert.equal(settle({ gapMs: 16.7, gpuMs: 8, dpr: 2, from: .625 }), 1);
console.log('PASS it comes back when the GPU catches up');
assert.equal(settle({ gapMs: 300, gpuMs: 290 }), .625);
console.log('PASS three frames a second is slow, not unknown');
// how long over budget with nothing lower to go to (game.js: Temporal clouds when slow, from 5 s)
assert.equal(run({ gapMs: 16.7, gpuMs: 8 }).over, 0);
assert.equal(run({ gapMs: 16.7, gpuMs: 122 }).over, 0);
assert.equal(run({ gapMs: 40, gpuMs: 40, secs: 1 }).over, 0);                    // (the resolution still on its way down)
assert(run({ gapMs: 40, gpuMs: 40 }).over > 5000);
assert(run({ gapMs: 40, gpuMs: 122 }).over > 5000);
assert(run({ gapMs: 40, gpuMs: null }).over > 5000);
assert(run({ gapMs: 40, gpuMs: 40, dynRes: false, secs: 7 }).over > 5000);
assert.equal(run({ gapMs: 40, gpuMs: 40, pause: 60000 }).over, 0);               // (the tab was away)
console.log('PASS over budget at the lowest scale is counted; full speed, a wrong timer and a hidden tab are not');
// a slow Mac: a machine whose frame takes a + b x scale^2 ms, drawn at 60 Hz; view.leastScale as game.js gives it at 720p
function play({ a, b, timer = true, least, secs = 120, screen = 16.667, hitch = [], frameBudget = 16.67 }) {
  let now = 1000, q = 0, lowest = 0; const log = [];
  const gl = { getExtension: () => (timer ? {} : null), getParameter: () => false, deleteQuery() {}, QUERY_RESULT: 1, QUERY_RESULT_AVAILABLE: 2, getQueryParameter: (_, k) => (k === 2 ? true : q * 1e6) };
  const { perf, budget } = new Function('gl', 'cv', 'window', 'performance', js.slice(a0, z0) + '; return { perf, budget };')(gl, { clientHeight: 1080 }, { devicePixelRatio: 1 }, { now: () => now });
  for (let was = 1; now < 1000 + secs * 1000;) {
    const g = a + b * perf.scale ** 2; q = 1.5 * g; const was0 = now; now += Math.ceil(g / screen) * screen; if (hitch.some(h => was0 < 1000 + h && now >= 1000 + h)) now += 200; if (timer) perf.pending = {};
    budget({ frameBudget, leastScale: least }); lowest = Math.max(lowest, perf.low ? perf.last - perf.low : 0);
    if (perf.scale !== was) log.push([(now - 1000) / 1000, was = perf.scale]);
  }
  return { scale: perf.scale, slow: perf.slow, log, low: lowest, at30: perf.at30, wait: perf.wait };
}
{
  const far = play({ a: 15, b: 60 }), least = play({ a: 25, b: 30, least: .5 }), odd = play({ a: 10, b: 14, timer: false });
  assert.equal(far.scale, .625); assert(far.log.at(-1)[0] < 3, 'two steps at once'); assert(far.slow);
  assert.equal(least.scale, .5); assert.equal(play({ a: 25, b: 30 }).scale, .625); assert.equal(play({ a: 1, b: 7, least: .5 }).scale, 1);
  assert(odd.log.filter(l => l[0] > 60).length <= 4, 'no timer: it does not go up and down for good ' + JSON.stringify(odd.log));
  const low = play({ a: 2, b: 6, timer: false, screen: 33.333 });
  assert.equal(low.scale, 1); assert(low.at30 && low.log.at(-1)[0] < 20, 'a browser that draws 30 a second gets the resolution back ' + JSON.stringify(low.log));
  console.log('PASS a slow Mac: down in under 3 s, to half only where that is allowed and needed, and no flapping without a timer');
}
{
  // no timer: the time between frames also has the browser's own hitches in it, and the screen's pace
  const hitch = play({ a: 0, b: 8, timer: false, hitch: [5000, 6500] });
  assert.deepEqual(hitch.log, [], 'two hitches cost no resolution');
  const half = play({ a: 2, b: 28, timer: false });
  assert(!half.at30, 'a GPU that reaches 60 a second at a lower resolution is not left at 30'); assert(half.scale < 1);
  const limit = play({ a: 0, b: 5, timer: false, frameBudget: 1000 / 144 });
  assert.deepEqual([limit.scale, limit.slow, limit.low], [1, false, 0], 'a frame limit over what the screen shows costs nothing');
  console.log('PASS no timer: hitches, a screen at 60 with a limit of 144, and a GPU that needs a lower resolution for 60');
}
