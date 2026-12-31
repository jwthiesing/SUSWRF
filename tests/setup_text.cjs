// A setup someone sends holds any text: every list the pages build from it must show it, not run it.
// node tests/setup_text.cjs
'use strict';
const fs = require('fs'), path = require('path'), vm = require('vm'), assert = require('assert');
const read = f => fs.readFileSync(path.join(__dirname, '../web', f), 'utf8').replace(/\r/g, '');
const cut = (s, a, e) => { const i = s.indexOf(a); assert.ok(i >= 0, a); return s.slice(i, s.indexOf(e, i) + e.length); };
const X = '<img src=x onerror=1>', app = read('js/app.js'), out = {};
const el = id => out[id] || (out[id] = { innerHTML: '', options: [], dataset: {}, style: {}, classList: { toggle() {}, add() {}, remove() {} } });
const S = { run: null, detached: false, sites: [{ icao: X, name: X, type: 1, x: 1, y: 2 }, { icao: 'KAAA', name: X, type: 3, x: 3, y: 4 }], setup: {
  radars: [{ icao: X, vcp: X, sails: X, volume_min: X, volumes: X, noise: X }, { icao: X, kind: 'dow', gate: X, lat: X, lon: X, volumes: X }],
  storms: [{ id: X, why: X, kind: X, x: X, y: X, t0: X, waiting: X }], zones: [{ id: X, rate: X, x0: X, x1: X, y0: X, y1: X }],
  nudgers: [{ id: X, at_min: X, lead_min: X, aim_km: X, motion: X }],
  wind_brushes: [{ back: X, add: X, depth: X, radius: X }, { back: 5, add: X, depth: X, radius: 1 }],
  sounding_pockets: [{ title: X, x_km: X, y_km: X, radius_km: X }], cyclones: [{ vmax_kt: X, rmw_km: X, r0_km: X, x: X, y: X }],
  boundaries: [{ kind: X, id: X, speed: X, heading: X, dT: X, dq: X, init_rate: X, mode: X, points: [[X, X], [X, X]] }],
  fire: { ignitions: [{ x: X, y: X, at_min: X }] } } };
const c = vm.createContext({ S, $: el, runActive: () => false, Fronts: { render() {} }, showFireNote() {}, document: { getElementById: el } });
const run = code => vm.runInContext(code, c);
run(cut(app, 'const esc = v', ';\n').replace('const', 'var') +
  app.split('\n').filter(l => /^const (ico|fmtDur|brushList|pocketList)\b/.test(l)).join('\n').replace(/const /g, 'var ') + '\n' +
  ['brushList', 'pocketList'].map(f => cut(app, `function ${f}(`, '}\n')).join('') +
  ['setHTML', 'gr2Radars', 'renderLists', 'renderBrushes', 'renderPockets'].map(f => cut(app, `function ${f}(`, '\n}\n')).join('') + 'renderLists();');
const fronts = read('js/fronts.js'), tropics = read('js/tropics.js'), render = s => cut(s, '  function render() {', '\n  }\n');
run(`(() => { const COLOR = {}, label = k => k, list = () => S.setup.boundaries, running = () => null, renderLow = () => {};
  ${cut(fronts, '  const lengthKm', '\n')} ${render(fronts)} render(); })()`);
run(`(() => { const cyclones = () => null, CAT_COLORS = {}, CAT_NAMES = {}, catOf = () => 'TD'; ${render(tropics)}
  ${cut(tropics, '  function fillCard(h) {', '\n  }\n')} render(); fillCard({ live: false, c: { ...S.setup.cyclones[0], i: 0 } }); })()`);
run(`(() => { ${render(read('js/wild.js'))} render(); })()`);
run(`(() => { ${cut(read('js/synoptic.js'), '  function describe(d) {', '\n  }\n')}
  describe({ source: 'preview', valid: '1999-05-03T23:00', centre: {}, scenario: '${X}', notes: ['${X}'] }); })()`);
const game = read('js/chase/game.js');
run(`(() => { ${cut(game, '  const esc = t', ';\n')} const site = $('chaseSite'), list = ['${X}'];
  ${cut(game, "site.innerHTML = '<option value=\"nearest\">", '\n')} })()`);
const remote = read('remote.html');
run(`(() => { ${/^ *const esc = .*$/m.exec(remote)?.[0] || ''} const radars = [{ icao: '${X}' }]; ${cut(remote, "$('site').innerHTML = radars", '\n')} })()`);
const shown = Object.entries(out).filter(([, e]) => e.innerHTML);
assert.ok(shown.length >= 12, shown.map(([id]) => id).join());
assert.deepEqual(shown.filter(([, e]) => e.innerHTML.includes('<img')).map(([id]) => id), []);
console.log('setup text ok');
