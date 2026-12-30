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
    part('function readAutoForm') + ';applyAutoToForm();return readAutoForm();')($, S);
  assert.deepEqual([read.on, read.rate, read.texture, read.area_km], [true, 6, 2, 400]);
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

process.exitCode = fail ? 1 : 0;
