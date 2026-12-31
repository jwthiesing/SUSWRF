// The chase camera's lens (game.js): how far it goes each way, and the dashboard that goes with it.   node tests/lens_zoom.cjs
'use strict';
const fs = require('fs'), path = require('path'), assert = require('assert');
const game = fs.readFileSync(path.resolve(__dirname, '../web/js/chase/game.js'), 'utf8').replace(/\r\n/g, '\n');
function cut(from, to) {
  const a = game.indexOf(from), b = game.indexOf(to, a + from.length);
  assert.ok(a >= 0 && b > a, 'not found in game.js: ' + from);
  return game.slice(a, b);
}
const st = { cam: { zoom: 1, zoomT: 1 }, keys: new Set() }, said = [];
const lens = new Function('st', 'say', cut('  const ZOOM_WIDE = ', '  // (f: you on foot') + 'return { stepZoom, setZoom };')(st, m => said.push(m));
const settle = () => { let z; for (let i = 0; i < 200; i++) z = lens.stepZoom(0.05); return z; };

lens.setZoom(0.1); assert.ok(Math.abs(settle() - 0.7) < 1e-3); assert.match(said.pop(), /0\.7×/);
lens.setZoom(50); assert.ok(Math.abs(settle() - 8) < 1e-3);
lens.setZoom(1); assert.ok(Math.abs(settle() - 1) < 1e-3); assert.match(said.pop(), /reset/);
st.keys.add('Minus'); assert.ok(Math.abs(settle() - 0.7) < 1e-3);
st.keys.clear(); st.keys.add('Equal'); assert.ok(Math.abs(settle() - 8) < 1e-3);

// the wheel: out by steps to the widest, and back in with a stop at 1x
const wheel = new Function('st', 'setZoom', 'e', cut('        const z0 = st.cam.zoomT, z = z0 *', '        return;'));
st.keys.clear(); lens.setZoom(1);
const turn = dy => { wheel(st, lens.setZoom, { deltaY: dy }); return +st.cam.zoomT.toFixed(2); };
assert.deepEqual([turn(1), turn(1), turn(1), turn(-1), turn(-1), turn(-1), turn(-1)], [0.85, 0.72, 0.7, 0.83, 0.97, 1, 1.18]);

// the dashboard: as it always was at 1x, smaller with a wider lens, out about the picture's middle
const dash = new Function(cut('  function dash(g, W, H', '  // ------') + 'return dash;')();
const scale = fov => { let k; dash(new Proxy({}, { get: (_, n) => n === 'scale' ? a => { k = a; } : () => {}, set: () => true }), 1600, 900, fov); return k; };
assert.equal(scale(1.2), 1); assert.ok(scale(1.2 / 0.7) < 0.7 && scale(1.2 / 2) > 2);
console.log('lens zoom ok');
