// The setup form of the main page (app.js): a loaded setup's own values reach it, and an edited sounding's changes
// are not applied to it twice.
// node tests/setup_form.cjs
'use strict';
const fs = require('fs'), path = require('path'), assert = require('assert');
const app = fs.readFileSync(path.resolve(__dirname, '../web/js/app.js'), 'utf8').replace(/\r\n/g, '\n');
let fail = 0;
function test(name, fn) {
  try { fn(); console.log('PASS ' + name); } catch (e) { fail++; console.log('FAIL ' + name + '\n     ' + (e.stack || e)); }
}
function part(start) {                                 // a top-level function or const of app.js, by its first words
  const i = app.indexOf('\n' + start);
  assert(i >= 0, 'no ' + start);
  return start.startsWith('const') ? app.slice(i, app.indexOf('\n', i + 1)) : app.slice(i, app.indexOf('\n}\n', i) + 2);
}
function form() {
  const E = {};
  return id => E[id] || (E[id] = { value: '', checked: false, classList: { toggle() {} } });
}

test("a setup loaded while the last run is stopping keeps its auto-outbreak settings", () => {
  const $ = form(), S = { defaults: { settings: { auto_storms: { on: false, rate: 1.2, area_km: 400, start_min: 15, end_min: 270, push: 10, radius_km: 12 } } },
    run: { status: 'stopping', settings: { auto_storms: { on: false, rate: 1.2 } } }, setup: { auto_storms: { on: true, rate: 6, texture: 2 } } };
  const read = new Function('$', 'S', part('const runActive') + part('function autoCfg') + part('function applyAutoToForm') +
    part('function readAutoForm') + part('function extrasState') + ';applyAutoToForm();return readAutoForm();')($, S);
  assert.deepEqual([read.on, read.rate, read.texture, read.area_km], [true, 6, 2, 400]);
  assert.equal($('olTowers').disabled, false);                 // (towers and mergers go with the outbreak)
  $('olOn').checked = false;
  new Function('$', part('function extrasState') + ';extrasState();')($);
  assert.deepEqual([$('olTowers').disabled, $('olMergers').disabled], [true, true]);
});

test('a sounding whose changes were baked in is not changed again', () => {
  const $ = form();
  $('heatHours').value = '5'; $('heatFlux').value = '350'; $('iceCap').checked = true; $('windScale').value = '0.8'; $('capCin').value = '45';
  $('moistDtd').value = '2'; $('mixOn').checked = true;
  const [before, after] = new Function('$', 'showHeatHint', part('function soundingMods') + part('function clearSoundingMods') +
    ';const a = soundingMods(); clearSoundingMods(); return [a, soundingMods()];')($, () => {});
  assert.equal(before.heating.hours, 5);
  assert.deepEqual(after, {});
});

test("a Mac's menus say how fast each choice is and what its processor runs", () => {
  const $ = form(), opt = (value, text) => ({ value, text, dataset: {} });
  Object.assign($('physMp'), { value: '9', options: [opt('9', 'Milbrandt'), opt('24', 'WSM7')] });
  Object.assign($('physSuite'), { value: '', options: [opt('', 'Built-in core'), opt('kf', 'Morrison + KF')] });
  for (const o of $('physSuite').options) o.dataset.name = o.text;
  $('grid').value = '1km';
  const S = { speeds: { mac: 'Apple M5 Pro', core: { 9: { x: 187.2, cpu: [] }, 24: { x: 20, cpu: ['the main part of WSM7'] } },
    suites: { kf: { x: 90, cpu: [] } }, suites_3km: { kf: { x: 150, cpu: ['the Kain-Fritsch cumulus'] } } } };
  const show = new Function('$', 'S', part('function speedOf') + part('function showSpeeds') + ';return showSpeeds;')($, S);
  show(); show();                                       // (twice: the marks are not added up)
  assert.deepEqual($('physMp').options.map(o => o.text), ['Milbrandt · 187×', 'WSM7 · 20× · part on CPU']);
  assert.deepEqual($('physSuite').options.map(o => o.text), ['Built-in core', 'Morrison + KF · 90×']);
  assert.match($('speedInfo').textContent, /^About 187× .* 1 km, on an M5 Pro .*All of it runs on the GPU\.$/);
  $('grid').value = '3km'; $('physSuite').value = 'kf'; show();
  assert.equal($('physSuite').options[1].text, 'Morrison + KF · 90× · part on CPU');
  assert.equal($('physMp').options[0].text, 'Milbrandt');               // (with a suite, the built-in core's speeds do not apply)
  assert.match($('speedInfo').textContent, /^About 150× .* at 3 km.*\(CPU\) runs the Kain-Fritsch cumulus/);
  const before = $('physMp').options[0].text;
  S.speeds = null; show();                              // (not a Mac's GPU)
  assert.equal($('physMp').options[0].text, before);
});

test('the station list has the balloons of that year, and finds a station by id or name', () => {
  const $ = form(), S = { sfSites: [{ id: 'KOUN', name: 'Norman', first: '', last: '', km: 4 }, { id: 'KOKC', name: 'Oklahoma City', first: '1948', last: '1989', km: 20 },
    { id: 'KLMN', name: 'Lamont', first: '2002', last: '', km: 150 }] };
  $('sfList').replaceChildren = (...o) => { $('sfList').ids = o.map(x => x.value); };
  $('sfSource').value = 'raob'; $('sfStation').value = 'KOUN';
  const list = new Function('$', 'S', 'Option', part('function sfOffered') + part('function listStations') + ';return listStations;')($, S,
    function (text, value) { this.text = text; this.value = value; });
  const at = (date, search) => { $('sfDate').value = date; list(search); return $('sfList').ids; };
  assert.deepEqual(at('1957-06-01'), ['KOUN', 'KOKC']);
  assert.deepEqual(at('1995-06-01'), ['KOUN']);
  assert.deepEqual(at('2011-05-24'), ['KOUN', 'KLMN']);
  assert.equal($('sfCount').textContent, '2 stations in 2011');
  assert.deepEqual(at('2011-05-24', 'lam'), ['KLMN']);
  S.sfSites = [{ id: 'OUN', name: 'Norman', last: '', km: 4 }]; $('sfSource').value = 'hrrr';
  assert.deepEqual(at('2011-05-24', 'koun'), ['OUN']);
  assert.equal($('sfList').value, 'OUN');
});

test('Restart on it now keeps the settings, once', () => {
  const store = {}, sessionStorage = { getItem: k => k in store ? store[k] : null, setItem: (k, v) => { store[k] = v; }, removeItem: k => { delete store[k]; } };
  const setup = { grid: '500m', radars: [{ icao: 'KTLX' }], boundaries: [] };
  const go = (S, active) => new Function('$', 'S', 'sessionStorage', 'readSetupFromForm', 'runActive', part('const RESTART_KEY') +
    part('function keepForRestart') + part('function keptFromRestart') + ';keepForRestart(); return [keptFromRestart(), keptFromRestart()];')(
    () => ({ checked: true }), S, sessionStorage, () => setup, () => active);
  assert.deepEqual(go({ run: null }, false), [{ settings: setup, keepSeed: true }, null]);
  // a front drawn into the run going on, and a radar added to it; the grid is the one picked for the next run
  const run = { settings: { grid: '1km', radars: [{ icao: 'KTLX' }, { icao: 'KINX' }], boundaries: [{ kind: 'cold' }] } };
  assert.deepEqual(go({ run }, true)[0].settings, { grid: '500m', radars: run.settings.radars, boundaries: run.settings.boundaries });
  assert.deepEqual(setup.boundaries, []);
});

test("a past frame's patches and nests are drawn where they were", () => {
  const boxes = new Function('S', 'run', part('function shownBoxes') + ';return shownBoxes(run);');
  const run = { patches: ['now'], nests: ['nest now'] }, frames = [{ patches: ['a'], nests: ['nest a'] }, { patches: ['b'], nests: [] }];
  assert.deepEqual(boxes({ live: true, frames, frameIdx: 0 }, run), { patches: ['now'], nests: ['nest now'], past: false });
  assert.deepEqual(boxes({ live: false, frames, frameIdx: 0 }, run), { patches: ['a'], nests: ['nest a'], past: true });
  assert.deepEqual(boxes({ live: false, frames, frameIdx: 9 }, run), { patches: ['b'], nests: [], past: true });
  assert.deepEqual(boxes({ live: false, frames: [], frameIdx: 0 }, null), { patches: [], nests: [], past: false });
});

test("a new vortex core size reaches the running zoom and the auto zoom's next ones, within its limits", () => {
  const $ = form(), sent = [], S = { run: { tornado: {} } };
  const i = app.indexOf("  $('tornadoCore').onchange = "), j = app.indexOf('\n  };', i) + 5;
  new Function('$', 'S', 'runActive', 'api', 'sendAutoZoom', 'syncZoomMirror', 'notify', part('function coreAsk') + app.slice(i, j))(
    $, S, () => true, async (u, b) => { sent.push([u, b]); }, () => sent.push('auto'), () => {}, m => { throw Error(m); });
  Object.assign($('tornadoCore'), { value: '20' }); Object.assign($('tornadoCoreKm'), { value: '9' }); $('tornadoAuto').checked = true;
  $('tornadoCoreKm').onchange();
  assert.deepEqual(sent, ['auto', ['/api/run/tornado/core', { on: true, dx: 20, km: 3 }]]);
  assert.equal($('tornadoCoreKm').value, 3);
  S.run = null; sent.length = 0; $('tornadoCoreKm').onchange();        // (no zoom on now: still the next ones')
  assert.deepEqual(sent, ['auto']);
});

test("a past frame's tornado zooms are drawn where they were, with their tracks so far", () => {
  const zooms = (S, run) => new Function('S', 'run', part('function shownZooms') + ';return shownZooms(run);')(S, run);
  const z = (id, x) => ({ id, x, y: 0, box: [x - 1, -1, x + 1, 1], found: null });
  const run = { tornadoes: [{ ...z(2, 40), track: [[10, 10, 0], [20, 20, 0], [30, 30, 0], [40, 40, 0]] }] };
  const frames = [{ t: 0 }, { t: 10, zooms: [z(1, 5)] }, { t: 20, zooms: [z(1, 6), z(2, 20)] }, { t: 30, zooms: [z(2, 30)] }];
  assert.equal(zooms({ live: true, frames, frameIdx: 1 }, run), run.tornadoes);
  assert.deepEqual(zooms({ live: false, frames, frameIdx: 0 }, run), []);
  const at = zooms({ live: false, frames, frameIdx: 2 }, run);
  assert.deepEqual(at.map(q => [q.id, q.x, q.past]), [[1, 6, true], [2, 20, true]]);
  assert.deepEqual(at[0].track, [[10, 5, 0], [20, 6, 0]]);                       // (gone from the run: from the frames)
  assert.deepEqual(at[1].track, [[10, 10, 0], [20, 20, 0]]);
  assert.deepEqual(zooms({ live: false, detached: true, frames, frameIdx: 3 }, run)[0].box, [29, -1, 31, 1]);
});

process.exitCode = fail ? 1 : 0;
