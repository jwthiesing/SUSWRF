// The chase roads are built a few ms at a time (chase/roads.js inSlices), the old ones driven on until the new are done.
// node tests/road_slices.cjs
'use strict';
const fs = require('fs'), path = require('path'), vm = require('vm'), assert = require('assert');
const src = fs.readFileSync(path.resolve(__dirname, '../web/js/chase/roads.js'), 'utf8');
// a grid of streets, 60 each way over 12 km, and one main road
const town = [[2, 1, [-6, 0.01, 6, 0.01]]];
for (let i = 0; i < 60; i++) { const q = -5.9 + i * 0.2; town.push([6, 1, [q, -6, q, 6]], [6, 0, [-6, q, 6, q]]); }
function page(hidden) {
  const doc = { hidden };
  let pauses = 0, data = town, clock = 0;
  // (a clock that only moves when read: 0.5 ms a look, so the slices don't hang on this computer's speed)
  const c = vm.createContext({ console, window: {}, document: doc, performance: { now: () => (clock += 0.5) },
    setTimeout: go => { pauses++; setImmediate(go); }, fetch: async () => ({ ok: true, json: async () => ({ roads: data, pending: 0 }) }) });
  vm.runInContext(src + '\nthis.R = Roads;', c);
  return { R: c.R, pauses: () => pauses, set: d => { data = d; } };
}
const flat = () => 100;
(async () => {
  const p = page(false), R = p.R;
  await R.update(0, 0, flat, () => {});
  const S = R.state, n = S.segs.n;
  assert(p.pauses() > 3, `only ${p.pauses()} pauses`);
  assert(S.mesh.length === (n * 18 + town.length * 60) * 7, 'the mesh is not filled exactly');
  assert(S.mesh[S.mesh.length - 7 + 2] > 99 && S.mesh.every(Number.isFinite), 'the mesh ends in empty vertices');
  assert(R.at(100, 10).cls === 2 && R.at(150, 60).cls === -1, 'the road is not where it was drawn');
  assert(R.nearest(103, 50, 6).cls === 6);
  // the next box: the old roads stay under the car until it is done
  p.set([[0, 1, [-1, 1, 1, 1]]]);
  let done = false;
  const next = R.update(5000, 0, flat, () => { done = true; });
  assert(R.at(100, 10).cls === 2 && S.segs.n === n && !done);
  await next;
  assert(done && R.at(100, 10).cls === -1 && R.at(100, 1000).cls === 0);
  // a hidden tab's timers wait a second each: built without pauses there
  const h = page(true);
  await h.R.update(0, 0, flat, () => {});
  assert(h.pauses() === 0 && h.R.state.segs.n === n);
  console.log('PASS the roads are built in slices, the old ones kept until then');
})().catch(e => { console.error(e); process.exit(1); });
