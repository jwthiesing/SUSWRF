// Chase mode's snow and grass fires (web/js/chase/wild.js): grip, whiteout, the fire's front, smoke, heat, the wind shift
const fs = require('fs'), vm = require('vm'), path = require('path');
let clock = 0, reply = { winter: null, fire: null }, bad = 0;
const ok = (c, n) => { console.log(c ? 'ok  ' : 'FAIL', n); if (!c) bad++; };
const src = fs.readFileSync(path.join(__dirname, '../web/js/chase/wild.js'), 'utf8');
const env = { window: {}, module: { exports: {} }, URLSearchParams, location: { search: '' }, performance: { now: () => clock }, console, Math,
  atob: s => Buffer.from(s, 'base64').toString('binary'), TextDecoder, DataView, Uint8Array,
  fetch: async url => (/\/api\/c\/smoke/.test(url) ? smokeReply(url) : { ok: true, status: 200, json: async () => reply }) };
let packet = null; const asked = [];
const smokeReply = url => { asked.push(url); return packet ? { ok: true, status: 200, arrayBuffer: async () => packet } : { ok: true, status: 204 }; };
// the wire form of smoke.py packet(): 60 x 40 x 20 cells of 100 m, mg(x, y, z above the ground) in them
const R = 1.0646, DZ = 30, zMid = k => DZ * (Math.pow(R, k + 0.5) - 1) / (R - 1);
function pack(t, mg) {
  const h = { t, x0: 0, y0: -2000, dx: 100, nx: 60, ny: 40, nz: 20, dz0: DZ, r: R, lo: 0.01, k: 24, ext: 0.0045 };
  let head = JSON.stringify(h); head += ' '.repeat((4 - head.length % 4) % 4);
  const N = 60 * 40 * 20, b = new Uint8Array(4 + head.length + N + 60 * 40);
  new DataView(b.buffer).setUint32(0, head.length, true); b.set(Buffer.from(head), 4);
  for (let k = 0, o = 4 + head.length; k < 20; k++) for (let j = 0; j < 40; j++) for (let i = 0; i < 60; i++, o++) {
    const q = mg(100 * i + 50, 100 * j - 1950, zMid(k)); b[o] = q < 0.005 ? 0 : Math.min(255, 1 + 24 * Math.log2(1 + q / 0.01));
  }
  b[b.length - 1] = 200;
  return b.buffer;
}
const plume = (x, y, z) => 8 * Math.exp(-y * y / (2 * 300 * 300) - z / 200);
vm.runInNewContext(src, env);
const W = env.module.exports;

// ---- nothing in the run: nothing changes
W.step(0.02, 0, 0, 0, 5, 0, true);
ok(W.surface('asphalt', true, 0, 0, () => 1) === null && W.view([0, 0, 2], 5, 0, null) === null && W.power() === 1 && !W.lines(true, () => 'N', 0, 0).length,
   'without snow or fire: no grip change, nothing drawn, full power, no lines');

// ---- snow
W.S.snow = { vis: 0.1, blow: 9, snow: 12, q: 1, wind: 17, t: -9 };
const road = W.surface('asphalt', true, 0, 0, () => 0.2), ice = W.surface('asphalt', true, 0, 0, () => 0.9), field = W.surface('grass', false, 0, 0, () => 0.9);
ok(ice.mu < road.mu && road.mu < 0.5 && field.crr > road.crr, `grip: road ${road.mu}, ice ${ice.mu}; a field drags ${field.crr}`);
ok(W.surface('water', false, 0, 0, () => 0) === null, 'water stays water');
const v = W.view([0, 0, 2], 5, 0, null);
ok(Math.abs(Math.exp(-v.fog.k * 100) - 0.02) < 0.002 && v.snow === 1, 'at the visual range 2% of the contrast is left');
ok(/WHITEOUT/.test(W.lines(false, () => 'N', 0, 0)[0]), W.lines(false, () => 'N', 0, 0)[0]);
W.S.snow = { ...W.S.snow, snow: 0.2 };
ok(W.surface('asphalt', true, 0, 0, () => 1) === null, 'a dusting does not make a road slippery');
W.S.snow = null;

// ---- a fire: a disc burning outward at 1 m/s from (0, 0)
const n = 81, cell = 50, a = new Uint16Array(n * n), T = 1000;
for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) { const r = Math.hypot(i - 40, j - 40) * cell; if (r <= T) a[j * n + i] = 1 + Math.round(r); }
const wire = { ver: 1, t: T, cell, ros: 1, flame_m: 3, fk: 3, fc: 0, wind: 10, wdir: 270, shift: null,
  grid: { x0: -40.5 * cell, y0: -40.5 * cell, nx: n, ny: n, t0: 0, tick: 1, arr: Buffer.from(a.buffer).toString('base64') } };
reply = { winter: null, fire: wire }; clock = 5000;
(async () => {
await W.poll(env.fetch, 0, 0, 'run1', 0);
ok(W.S.grid && W.S.ver === 1 && W.S.t === T, 'the grid arrives through poll()');
const seg = W._trace(T, 0, 0, 5000), far = seg.map(s => Math.hypot((s[0] + s[2]) / 2, (s[1] + s[3]) / 2)), len = seg.reduce((q, s) => q + Math.hypot(s[2] - s[0], s[3] - s[1]), 0);
ok(seg.length > 50 && Math.min(...far) > 880 && Math.max(...far) < 1120, `the front lies ${Math.min(...far).toFixed(0)}-${Math.max(...far).toFixed(0)} m out (1000)`);
ok(Math.abs(len / (2 * Math.PI * 1000) - 1) < 0.15, `and is closed: ${len.toFixed(0)} m long (6283)`);
ok(W.burntAt(0, 0) && !W.burntAt(1500, 0), 'burnt inside, not outside');
{ // crown fire: its flames taller, and named
  const c = new Uint8Array(n * n); for (let k = 0; k < c.length; k++) if (a[k] && k % n > 40) c[k] = 255;
  const V = {}; vm.runInNewContext(src, { ...env, module: V, window: {} });
  const w = V.exports, o = [0, 0]; clock += 2000; await w.poll(async u => (/smoke/.test(u) ? { ok: true, status: 204 } : { ok: true, status: 200,
    json: async () => ({ winter: null, fire: { ...wire, fk: 3, fc: 25, grid: { ...wire.grid, crown: Buffer.from(c.buffer).toString('base64') } } }) }), 0, 0, 'run1', 0);
  const m = w.burnMap(), h = (x, y) => { m.at(x, y, o, 0); return o[1]; };
  ok(Math.abs(h(500, 0) - 25) < 2 && Math.abs(h(-500, 0) - 3) < 0.3, `flames ${h(500, 0).toFixed(0)} m in the crowns, ${h(-500, 0).toFixed(1)} m on the ground`);
  w.step(0.02, 1200, 0, 0, 5, 0, true); const e = w.lines(false, () => 'W', 1200, 0)[0]; w.S.segT = -1e9; w.step(0.02, -1200, 0, 0, 5, 0, true); const g = w.lines(false, () => 'E', -1200, 0)[0];
  ok(/^Crown fire/.test(e) && /^Fire/.test(g), `${e} | ${g}`);
}
{ // the pictures' textures: made once, kept while the fire burns with or without a smoke picture, given back after it
  const run = badShader => {
    let made = 0, freed = 0, programs = 0, now = 1000, bad;
    const gl = new Proxy({}, { get: (_, k) => (typeof k !== 'string' ? undefined : /^[A-Z0-9_]+$/.test(k) ? (k === 'TEXTURE0' || k === 'COLOR_ATTACHMENT0' ? 1000 : k) : (...q) => {
      if (k === 'createTexture') { made++; return {}; } if (k === 'deleteTexture') { freed += q[0] ? 1 : 0; return null; }
      if (k === 'createProgram') { programs++; return {}; } if (k === 'shaderSource' && badShader && q[1].includes(badShader)) bad = q[0];
      if (k === 'attachShader' && q[1] === bad) q[0].bad = true;
      if (k === 'getProgramParameter') return q[1] === 'ACTIVE_UNIFORMS' ? 0 : !q[0].bad;
      return k === 'getAttachedShaders' ? [] : k === 'getProgramInfoLog' ? 'bad' : /^create/.test(k) ? {} : null; }) });
    const g = vm.createContext({ window: {}, console: { warn() {} }, performance: { now: () => now }, URLSearchParams, location: { search: '' }, atob, TextDecoder });
    for (const f of ['wild', 'flames', 'wildfx']) vm.runInContext(fs.readFileSync(path.join(__dirname, `../web/js/chase/${f}.js`), 'utf8').replace(/^const (Wild|Flames|WildFx) =/m, 'var $1 ='), g);
    const S = g.Wild.S; Object.assign(S, { fire: wire, grid: W.S.grid, t: T, got: now, texKey: 1 });
    const c = { gl, vao: {}, gb: { fbo: {}, col: {}, dist: {}, w: 1280, h: 720 }, s: 1, VP: [], eye: [0, 0, 0], W: 1280, H: 720,
      view: { eye: [1200, 0, 2], target: [0, 0, 2], fov: 1, sun: [0, 0, 1], wildGz: 0, quality: 1 } };
    const frames = q => { const was = made; let lit = 0; for (let i = 0; i < q; i++) { now += 16; c.view.wild = g.Wild.view(c.view.eye, 5, 0, null); g.WildFx.ground(c); g.WildFx.over(c); if (g.Flames.S.boxes.length) lit++; } return [made - was, lit]; };
    return { frames, S, letGo: () => g.WildFx.letGo(gl), left: () => made - freed, programs: () => programs };
  };
  const r = run(); r.frames(30);
  const [again, lit] = r.frames(200);
  ok(again === 0 && lit === 200, `a fire with no smoke picture yet: ${again} textures more in 200 frames, flames in ${lit}`);
  const kept = r.left(), n3 = 32 * 32 * 16;
  r.S.pics = [{ id: 1, t: T, got: 1, x0: -1600, y0: -1600, dx: 100, nx: 32, ny: 32, nz: 16, dz0: 30, r: 1.06, lo: 0.01, k: 16, ext: 0.0045, q: new Uint8Array(n3), glow: new Uint8Array(1024) }];
  r.frames(60); const smoky = r.left(); const [more] = r.frames(200);
  ok(smoky > kept && more === 0, `with its smoke: ${smoky} textures, ${more} more in 200 frames`);
  r.letGo(); ok(r.left() === 1, `after the fire ${r.left()} is left (the burnt map's own)`);
  const b = run('hop'); b.S.pics = r.S.pics; b.frames(100); const p = b.programs(); b.frames(100);
  ok(b.programs() === p, `a smoke shader that does not build is tried once (${p} programs)`);
}
{ // the storm in front of them: smoke, flames, sparks and the fire's light are drawn over the finished picture, whose cloud has no
  // depth, so each asks veil(); its nests come finest first after the box, and the coarsest read first had no funnel in it
  const X = require('../web/js/chase/wildfx.js')._src, F = require('../web/js/chase/flames.js'), fx = fs.readFileSync(path.join(__dirname, '../web/js/chase/wildfx.js'), 'utf8');
  const box = F.list('', X.UP).box[0], glow = /const GLOW = [\s\S]*?`;/.exec(fx)[0];
  ok([X.MARCH, X.BV, box, glow].every(q => /veil\(/.test(q)) && /Flames\.list\(COMMON \+ VEIL/.test(fx), 'cloud, rain and tornado dust hide the smoke, flames, sparks and light behind them');
  const order = cN => { const got = [], m = /for \((int j = 1; j <= cN; j\+\+)\) \{[^\n]*\n\s*(int i = [^;]+;)/.exec(X.MARCH); new Function('cN', 'got', `for (${m[1].replace('int', 'let')}) { ${m[2].replace('int', 'let')} got.push(i); }`)(cN, got); return got.join(); };
  ok(order(5) === '1,2,3,4,0' && order(1) === '0', `the volumes are asked in the order ${order(5)}: the finest nest first, the box last`);
  const R = fs.readFileSync(path.join(__dirname, '../web/js/chase/render.js'), 'utf8');
  ok(/insets come finest first/.test(R) && /const wildClouds = [^;]*volTex[\s\S]{0,200}head\.insets/.test(R), 'as render.js hands them over');
}
{ // what the flames are drawn from (flames.js): the model's arrival times, and a guess for the ground just ahead
  const F = require('../web/js/chase/flames.js'), m = W.burnMap(), w = F.arrivals(m, [1000, 0]), N = Math.sqrt(w.a.length / 2);
  const at = (x, y) => { const k = 2 * (Math.floor((y - w.y0) / w.c) * N + Math.floor((x - w.x0) / w.c)); return [w.a[k], w.a[k + 1]]; };
  ok(w.a.every(Number.isFinite), 'every cell round the eye has a time, burnt or not');
  ok(Math.abs(at(500, 0)[0] - 500) < 50 && at(500, 0)[1] > 0, `500 m out it came at ${at(500, 0)[0].toFixed(0)} s, flames ${at(500, 0)[1].toFixed(1)} m`);
  ok(at(1100, 0)[0] > m.t && at(1100, 0)[0] < m.t + 200 && at(2000, 0)[0] > m.t + 500, `just ahead it is due in ${(at(1100, 0)[0] - m.t).toFixed(0)} s; far ahead not yet`);
}
W.step(0.02, 1300, 0, 0, 10, 0, true);
ok(W.S.near && Math.abs(W.S.near.d - 300) < 80 && W.S.near.toward, `downwind: ${W.S.near && W.S.near.d.toFixed(0)} m away and coming`);
W.step(0.02, -1300, 0, 0, 10, 0, true);
ok(W.S.near && !W.S.near.toward, 'upwind: not coming');
// ---- the smoke: the server's own pictures, the last two kept
const settle = () => new Promise(q => setTimeout(q, 5));
await settle();
ok(asked.length === 1 && /have=-1$/.test(asked[0]) && !W.S.pics.length && W.smokeAt(1500, 0, 2) === 0, 'asked for with a fire; none yet: clear air');
ok(!W.view([1500, 0, 2], 10, 0, null).smoke, 'and nothing of it to draw');
const next = async (t, f) => { packet = f && pack(t, f); clock += 1100; await W.poll(env.fetch, 0, 0, 'run1', 0); await settle(); };
await next(1000, plume); await next(1005, plume); await next(1010, plume);
ok(W.S.pics.length === 2 && W.S.pics[0].t === 1005 && W.S.pics[1].t === 1010 && /have=1005$/.test(asked[asked.length - 1]), 'the last two pictures are kept, and the server told which is held');
const p = W.S.pics[1], near = (a, b, e) => Math.abs(a / b - 1) < e;
ok(p.q.length === 48000 && p.glow.length === 2400 && p.glow[2399] === 200, 'unpacked: the cells, then the glow');
const z0 = zMid(0), want = 0.0045 * plume(1500, 50, z0);
ok(near(W.smokeAt(1550, 50, z0), want, 0.04), `at a cell's middle the model's own smoke: ${W.smokeAt(1550, 50, z0).toFixed(4)} 1/m (${want.toFixed(4)})`);
ok(near(W.smokeAt(1550, 50, 400), 0.0045 * plume(0, 50, 400), 0.06), 'its levels by the height above the ground');
ok(W.smokeAt(1550, 1900, 2) === 0 && W.smokeAt(-3000, 0, 2) === 0 && W.smokeAt(1550, 0, 9000) === 0 && W.smokeAt(1550, 0, -5) === 0, 'none beside it, outside the box, over it');
const drawn = W.view([1500, 0, 2], 10, 0, null);
ok(drawn.smoke.length === 2 && !drawn.fog, 'the picture gets both, and no fog in their place');
await next(1010, null); ok(W.S.pics[1].t === 1010, '204: the picture stays');
await next(400, plume); ok(W.S.pics.length === 1 && W.S.pics[0].t === 400, 'time gone back: afresh');
for (let i = 0; i < 300; i++) W.step(1 / 60, 1550, 50, 0, 10, 0, true);
ok(near(W.S.smoke, W.smokeAt(1550, 50, 1.5), 0.02) && /in the smoke, visibility 1\d0 m/.test(W.lines(false, () => 'N', 1550, 50).join()), W.lines(false, () => 'N', 1550, 50).join());
reply = { winter: null, fire: null }; clock += 1100; await W.poll(env.fetch, 0, 0, 'run1', 0); await settle();
const n0 = asked.length; clock += 1100; await W.poll(env.fetch, 0, 0, 'run1', 0); await settle();
ok(!W.S.pics.length && asked.length === n0 && W.view([0, 0, 2], 5, 0, null) === null, 'the fire gone: its smoke too, and it is not asked for');
reply = { winter: null, fire: wire }; clock += 1100; await W.poll(env.fetch, 0, 0, 'run1', 0); await settle();
// ---- heat stops the engine beside flames, and a reset clears it
let said = null; const f = seg.reduce((p, s) => (s[0] > p[0] ? s : p));
for (let i = 0; i < 60 * 60 && !W.S.dead; i++) said = W.step(1 / 60, f[0], f[1], 0, 10, 0, true) || said;
ok(W.S.dead && W.power() === 0, `in the flames the engine stops: ${said && said[0]}`);
W.reset(); ok(W.power() === 1, 'a restart runs again');
W.S.fire.shift = { t: 990, turn: 90, wdir: 315 };
clock += 400; const w1 = W.step(0.02, 5000, 0, 0, 10, 0, true), w2 = W.step(0.02, 5000, 0, 0, 10, 0, true);
ok(w1 && /WIND SHIFT.*NW/.test(w1[0]) && !w2, 'a wind shift is told once');
// ---- driving it: stopping from 20 m/s, and getting away from rest, on each ground
const { Car } = require('../web/js/chase/carphys.js'), dry = { name: 'Asphalt', mu: 1.12, crr: 0.012, kpk: 0.12, apk: 0.125, C: 1.32, rough: 0 }, stop = {}, get = {};
for (const [k, s] of [['dry', dry], ...Object.entries(W.ROADS)]) {
  const on = () => ({ h: 0, n: [0, 0, 1], ...s }), c = new Car('suv', on), sp = () => Math.hypot(c.v[0], c.v[1]);
  for (let i = 0; i < 60; i++) { c.control(0, 0, 0, false); c.update(1 / 60); }
  for (let i = 0; i < 600; i++) { c.control(1, 0, 0, false); c.update(1 / 60); }
  get[k] = sp();
  const d = new Car('suv', () => ({ h: 0, n: [0, 0, 1], ...dry }));
  for (let i = 0; i < 1500 && Math.hypot(d.v[0], d.v[1]) < 20; i++) { d.control(1, 0, 0, false); d.update(1 / 60); }
  d.ground = on; if (d.surf) d.surf = on; const p = [...d.p], v = Math.hypot(d.v[0], d.v[1]);
  let n = 0; while (Math.hypot(d.v[0], d.v[1]) > 0.5 && n++ < 3600) { d.control(0, 1, 0, false); d.update(1 / 60); }
  stop[k] = Math.hypot(d.p[0] - p[0], d.p[1] - p[1]);
  console.log(`     ${k}: ${v.toFixed(0)} m/s to a stop in ${stop[k].toFixed(0)} m; ${get[k].toFixed(0)} m/s after 10 s of full throttle`);
}
ok(stop.snowroad > 2.5 * stop.dry && stop.ice > 1.8 * stop.snowroad, 'a snowy road takes far longer to stop on than a dry one, ice longer still');
ok(get.deep > 1 && get.ice > 3 && get.snowroad < get.dry, 'an AWD car still gets going, slower');
console.log(bad ? `${bad} failed` : 'PASS'); process.exit(bad ? 1 : 0);
})();
