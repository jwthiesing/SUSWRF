// The towns' light on the night sky (chase/game.js lightPollution): how bright over a village, a city, and far from both.
// node tests/town_glow.cjs
'use strict';
const fs = require('fs'), path = require('path'), vm = require('vm'), assert = require('assert');
const G = fs.readFileSync(path.resolve(__dirname, '../web/js/chase/game.js'), 'utf8');
const a = G.indexOf('  function lightPollution(eye) {'), b = G.indexOf('  function nightView(eye) {');
assert(a > 0 && b > a, 'lightPollution not found');
const glow = (pop, km) => {                             // x the natural sky, overhead, km from the middle of one town
  const c = vm.createContext({ performance, st: { vis: {} }, lp: { list: [{ x: 0, y: 0, pop }], pos: null, at: 0, z: 0, a: new Float32Array(16) }, townList() {} });
  vm.runInContext(G.slice(a, b), c);
  return c.lightPollution([km * 1000, 0, 0]).z;
};
let last = 0;
for (const pop of [500, 1000, 1e4, 1e5, 1e6]) { const z = glow(pop, 0); assert(z > last, `${pop} people: ${z}, not brighter than a smaller town`); last = z; }
assert(glow(1000, 0) < 4, `a village is ${glow(1000, 0)} x the natural sky`);
assert(glow(1e6, 0) > 30, `a city of a million is only ${glow(1e6, 0)} x`);
for (const [pop, km] of [[1000, 20], [1e5, 60], [1e6, 100]]) {
  const walker = 0.01 * pop * km ** -2.5;
  assert(Math.abs(glow(pop, km) / walker - 1) < 0.05, `${pop} at ${km} km: not Walker's law`);
}
let was = glow(1000, 0);
for (let km = 0.25; km <= 10; km += 0.25) { const z = glow(1000, km); assert(z <= was && z > was * 0.7, `a jump at ${km} km`); was = z; }
console.log('PASS town glow');
