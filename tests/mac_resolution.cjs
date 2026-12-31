// Automatic resolution on a Mac (game.js macLines): 720p for a Mac too slow for 1080p, not for one that also runs the storm.
// node tests/mac_resolution.cjs
'use strict';
const fs = require('fs'), path = require('path'), assert = require('assert');
const src = fs.readFileSync(path.resolve(__dirname, '../web/js/chase/game.js'), 'utf8').replace(/\r\n/g, '\n');
const a = src.indexOf('const ON_MAC ='), b = src.indexOf('\n  }\n', src.indexOf('function macLines()'));
assert(a > 0 && b > a, 'no macLines in game.js');
function page(run, local = true) {
  const P = { low: 0, over: 0, anew: 0, said: 0 };
  P.st = { res720: false, vis: { res: 'auto' }, run };
  P.lines = new Function('st', 'Render', 'camCut', 'showVis', 'say', 'Net', 'navigator', src.slice(a, b + 5) + '\nreturn macLines;')(P.st,
    { lowFor: () => P.low, overFor: () => P.over, mainReady: () => true, budgetAnew: () => { P.anew++; P.low = P.over = 0; } },
    () => {}, () => {}, () => { P.said++; }, { local }, { platform: 'MacIntel' });
  return P;
}
const storm = { status: 'running' };
let p = page(storm);
assert.equal(p.lines(), 1080); p.low = 60000; p.over = 60000;
assert.equal(p.lines(), 1080); assert.equal(p.said, 0);
console.log('PASS a Mac that runs the storm stays at 1080p');
p.st.run = { status: 'finished' };
assert.equal(p.lines(), 1080); assert.equal(p.anew, 1);                  // (the slow time beside the model does not count)
p.low = 7000; assert.equal(p.lines(), 1080); assert.equal(p.anew, 1);
p.low = 8000; assert.equal(p.lines(), 720); assert.equal(p.said, 1);
console.log('PASS once the run stops it is judged anew');
for (const [run, local] of [[storm, false], [{ ...storm, testdrive: true }, true], [{ ...storm, replay: {} }, true], [undefined, true]]) {
  p = page(run, local); p.over = 4000;
  assert.equal(p.lines(), 720);
}
console.log('PASS a slow Mac as a client, in a test drive or a replay still goes to 720p');
