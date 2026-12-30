'use strict';
// Chase mode's detailed map (web/js/chase/world/, from Real Roads Drive): real terrain, aerial-photo ground, roads with
// their lanes and markings, bridges, water, buildings, trees, grass and crops, roadside props, farms and landmarks.
// It is a Three.js world of its own (world.js), in its own coordinates (x east, z south, y up, m: Web Mercator about
// where the car first was), drawn in chase mode's WebGL context into a target the storm's renderer composites and
// lights (render.js: mergeWorld).  This links the two: the run's map plane (Lambert conformal, x east, y north, z up
// above the model's zero) to and from the map's coordinates, the ground under a wheel, what the car runs into, and
// the map drawn from chase mode's eye.
const WorldLink = (() => {
  const st = { W: null, loading: false, err: '', proj: null, zOff: null, ready: false };
  const D2R = Math.PI / 180;
  const PUSH_MAX = 6;                                   // m: the most a wall pushes the car (or you) back in a frame
  // the run's map plane (as map.js): metres <-> degrees
  function inv(x, y) {
    const p = st.proj, dy = p.rho0 - y, sg = p.n > 0 ? 1 : -1;
    const rho = sg * Math.hypot(x, dy), th = Math.atan2(sg * x, sg * dy);
    return [(2 * Math.atan(Math.pow(p.R * p.F / rho, 1 / p.n)) - Math.PI / 2) / D2R, p.lon0 + th / p.n / D2R];
  }
  function fwd(lat, lon) {
    const p = st.proj, dlon = ((lon - p.lon0 + 540) % 360) - 180;
    const rho = p.R * p.F / Math.pow(Math.tan(Math.PI / 4 + lat * D2R / 2), p.n), th = p.n * dlon * D2R;
    return [rho * Math.sin(th), p.rho0 - rho * Math.cos(th)];
  }
  // chase (x, y m) -> the map's [x, z]; and back
  const toW = (x, y) => { const [la, lo] = inv(x, y); return st.W.fromLatLon(la, lo); };
  const fromW = (wx, wz) => { const [la, lo] = st.W.toLatLon(wx, wz); return fwd(la, lo); };
  // a chase direction at a point -> the map's (x, y up, z)
  function dirToW(p, d) {
    const a = toW(p[0], p[1]), b = toW(p[0] + d[0] * 10, p[1] + d[1] * 10);
    return [(b[0] - a[0]) / 10, d[2], (b[1] - a[1]) / 10];
  }

  // loads the map the first time it is wanted, about the car (x, y m on the run's map plane)
  async function start(gl, proj, x, y) {
    if (st.W || st.loading || !proj) return;
    st.loading = true; st.proj = proj;
    try {
      const [lat, lon] = inv(x, y);
      const lm = await fetch('/static/js/chase/world/landmarks.json').then(r => { if (!r.ok) throw new Error(r.status); return r.json(); })
        .catch(e => { console.warn('chase: no landmarks on the detailed map', e); return []; });
      globalThis.CHASE_WORLD = { gl, lat, lon, workerUrl: '/static/js/chase/world/tileworker.js', landmarks: lm };
      await import('/static/js/chase/world/world.js');
      st.W = globalThis.ChaseWorld;
      // the map's own sky is drawn first and never shown (render.js mergeWorld keeps only what has a depth): not drawn
      const sky = st.W.scene.children.find(o => o.renderOrder === -1000);
      if (sky) sky.visible = false;
    } catch (e) { st.err = e.message || String(e); console.warn('chase: detailed map failed', e); }
    st.loading = false;
  }
  // chase metres per metre of the map, at a point (the two projections' scales differ by a fraction of a percent)
  function scaleAt(x, y) {
    const a = toW(x, y), b = toW(x + 500, y);
    return 500 / Math.hypot(b[0] - a[0], b[1] - a[1]);
  }

  // once a frame: the map streams in round the car; the heights' offset (the map's ground is above sea level, the
  // run's above the model's zero) is set the first time the ground under the car has come in, from the model's
  // terrain there, so the car and the storm keep their heights above the ground
  function update(car, modelTerrain) {
    if (!st.W || !car) return;
    const [wx, wz] = toW(car.p[0], car.p[1]);
    const f = [Math.cos(car.yaw || 0), Math.sin(car.yaw || 0), 0], fw = dirToW(car.p, f);
    st.W.focus({ x: wx, z: wz, y: car.p[2] + (st.zOff || 0), heading: Math.atan2(fw[0], fw[2]), vx: 0, vz: 0 });
    st.W.update();
    st.ready = st.W.readyAt(wx, wz);
    if (st.ready && st.zOff === null) {
      const g = st.W.ground(wx, wz);
      if (g) st.zOff = g.h - modelTerrain(car.p[0], car.p[1]);
    }
  }
  // a new place (a jump): the heights' offset is taken again there
  function moved() { st.zOff = null; st.ready = false; }

  // what is under a point (chase x, y m): { h (m above the model's zero), surface, land, road, water } or null
  function ground(x, y, zRef) {
    if (!st.W || st.zOff === null) return null;
    const [wx, wz] = toW(x, y), g = st.W.ground(wx, wz, zRef === undefined ? Infinity : zRef + st.zOff);
    if (!g) return null;
    return { ...g, h: g.h - st.zOff };
  }

  // the car pushed out of what it ran into (trees, buildings, landmarks, posts, fences): its position and velocity
  // changed in place (chase m, m/s)
  function collide(car) {
    if (!st.W || st.zOff === null || !car) return false;
    const p = car.p, [wx, wz] = toW(p[0], p[1]);
    const f = [Math.cos(car.yaw || 0), Math.sin(car.yaw || 0), 0], fw = dirToW(p, f), vw = dirToW(p, [car.v[0], car.v[1], 0]);
    const sc = scaleAt(p[0], p[1]), S = car.spec || {}, dims = S.dims || [4.8, 1.95];
    const yr = car.w ? car.w[2] : 0;                  // counter-clockwise from above: the map's +heading turns left too
    const V = st.W.collide({ x: wx, z: wz, y: p[2] + st.zOff, heading: Math.atan2(fw[0], fw[2]), vx: vw[0], vz: vw[2],
                             yawRate: yr, len: dims[0] / sc, wid: dims[1] / sc, kg: S.mass || 2150,
                             Iz: car.I ? car.I[2] / (sc * sc) : 4800, wheelR: S.wheelR || 0.38 });
    // deep inside a footprint (put there by a reset, a jump or the start on chase's own roads, or a big site mapped
    // as one building): the map would throw it out to the nearest wall, up to a few hundred metres in one frame
    // ("spam teleported", 2026-11-09). A car that drove in is at most a few metres in, so such a push is let go
    if (Math.hypot(V.x - wx, V.z - wz) * sc > PUSH_MAX) return false;
    const moved = Math.hypot(V.x - wx, V.z - wz) > 1e-4 || Math.hypot(V.vx - vw[0], V.vz - vw[2]) > 1e-4;
    if (car.w && Math.abs(V.yawRate - yr) > 1e-6) car.w[2] = V.yawRate;   // a corner clipped: the car turned
    if (!moved) return false;
    const np = fromW(V.x, V.z), nv = fromW(V.x + V.vx, V.z + V.vz);
    car.p[0] = np[0]; car.p[1] = np[1];
    car.v[0] = nv[0] - np[0]; car.v[1] = nv[1] - np[1];
    return true;
  }

  // a point of the car's body (chase x, y, z m; the car's velocity v) inside what the map has standing: { n: outward
  // [x, y, 0], d m } or null -- carphys.js's walls and trunks, as with chase mode's own buildings and trees
  function solid(x, y, z, v) {
    if (!st.W || st.zOff === null || !st.W.solid) return null;
    const [wx, wz] = toW(x, y), vw = v ? dirToW([x, y, z], [v[0], v[1], 0]) : [0, 0, 0];
    const s = st.W.solid(wx, wz, z + st.zOff, vw[0], vw[2]);
    if (!s) return null;
    const a = fromW(wx, wz), b = fromW(wx + s.n[0], wz + s.n[1]), nx = b[0] - a[0], ny = b[1] - a[1], l = Math.hypot(nx, ny) || 1;
    return { n: [nx / l, ny / l, 0], d: s.d * scaleAt(x, y) };
  }

  // something round (a person on foot: rad m) at chase x, y pushed out of the map's buildings, landmarks and trunks:
  // [dx, dy] m or null
  function pushOut(x, y, rad) {
    if (!st.W || st.zOff === null || !st.W.pushOut) return null;
    const [wx, wz] = toW(x, y), d = st.W.pushOut(wx, wz, rad);
    if (!d) return null;
    const a = fromW(wx + d[0], wz + d[1]);
    if (Math.hypot(a[0] - x, a[1] - y) > PUSH_MAX) return null;           // deep inside (as collide)
    return [a[0] - x, a[1] - y];
  }

  // what render.js needs to draw the map from the camera: (W, H) -> { color, depth, near, far, mToBox (map metres
  // to chase metres) }; sun: chase's direction toward the sun
  function drawer(view, sun) {
    if (!st.W || st.zOff === null) return null;
    const z = st.zOff, e = view.eye, t = view.target;
    const [ex, ez] = toW(e[0], e[1]), [tx, tz] = toW(t[0], t[1]);
    const up = dirToW(e, view.up), sw = dirToW(e, sun);
    const el = sun[2], hi = Math.min(1, Math.max(0, (el - 0.02) / 0.43)), day = Math.min(1, Math.max(0, (el + 0.02) / 0.32));
    const sunCol = [0.70 + 0.30 * hi, 0.39 + 0.56 * hi, 0.20 + 0.66 * hi].map(c => c * (1.7 + 0.6 * hi) * day);
    const sky = 1.1 * (0.45 + 0.55 * day), s = scaleAt(e[0], e[1]);
    // the clear day's light, or with gfx a softer one (less of the sun, more of a cooler sky) so walls read as under
    // a storm's diffuse light; the cloud's own shadow is put on in render.js (not darkened twice here)
    const gk = view.gfx ? { sun: 0.75, sky: [0.82, 0.93, 1.08].map(c => c * 1.2), gnd: [0.27, 0.33, 0.22] }
                        : { sun: 1, sky: [0.87, 0.94, 1.0], gnd: [0.29, 0.35, 0.19] };
    const light = { dir: sw, sun: sunCol.map(c => c * gk.sun), sky: gk.sky.map(c => c * sky), ground: gk.gnd.map(c => c * sky) };
    return (W, H) => {
      // wet 0..1 (the model's rain on the roads) and gfx (Settings, Experimental graphics) for the map's own effects
      const r = st.W.draw({ w: W, h: H, fov: view.fov, eye: [ex, e[2] + z, ez], look: [tx, t[2] + z, tz], up,
                            wet: Math.max(0, Math.min(1, +view.wet || 0)), gfx: !!view.gfx,
                            light });
      return { ...r, scale: s };
    };
  }

  // the wind in the map's trees and grass: chase's { u, v (east, north m/s: the model's at the camera), gust }
  function wind(tw) {
    if (!st.W || !st.W.wind) return;
    st.W.wind({ u: tw.u, z: -tw.v, gust: tw.gust });
  }

  // the damage round x, y (world m) into the map's buildings (damage.js: each texel's degree for a house)
  // The texture stays where it was placed (and its texels are redone only inside the boxes damage.js says changed)
  // until the car is 800 m from its centre; then it is placed again round the car and redone whole.
  const DN = 256;
  function damage(x, y) {
    if (!st.W || !st.W.damage || !window.Damage || st.zOff === null) return false;
    const D = Damage.state, far = !st.dPl || Math.hypot(x - st.dPl.x, y - st.dPl.y) >= 800;
    if (st.dGen === D.gen && !far) return false;
    const N = DN;
    if (!st.dDeg) st.dDeg = new Float32Array(N * N);
    const deg = st.dDeg;
    let i0 = 0, j0 = 0, i1 = N - 1, j1 = N - 1, full = far;
    if (far) {
      // this map's axes against ours here (nearly a turn and a scale over a few km)
      const o = toW(x, y), ex = toW(x + 100, y), ey = toW(x, y + 100);
      const a = (ex[0] - o[0]) / 100, b = (ey[0] - o[0]) / 100, c = (ex[1] - o[1]) / 100, d = (ey[1] - o[1]) / 100, det = a * d - b * c;
      const size = 4096 * Math.sqrt(Math.abs(det));
      st.dPl = { x, y, a, b, c, d, det, size, cell: size / N, ox: o[0], oz: o[1], x0: o[0] - size / 2, z0: o[1] - size / 2 };
    } else {
      // only the texels inside the changed box (ours, world m) taken onto the texture, a texel's margin round it
      const bx = Damage.dirtySince(st.dGen), P = st.dPl;
      st.dGen = D.gen;
      if (!bx) return false;
      if (bx[0] <= -1e11 || bx[2] >= 1e11) full = true;
      else {
        let mi0 = Infinity, mj0 = Infinity, mi1 = -Infinity, mj1 = -Infinity;
        for (const [cx, cy] of [[bx[0], bx[1]], [bx[2], bx[1]], [bx[0], bx[3]], [bx[2], bx[3]]]) {
          const dx = cx - P.x, dy = cy - P.y, mx = P.a * dx + P.b * dy, mz = P.c * dx + P.d * dy;
          const fi = (mx + P.size / 2) / P.cell - 0.5, fj = (mz + P.size / 2) / P.cell - 0.5;
          mi0 = Math.min(mi0, fi); mi1 = Math.max(mi1, fi); mj0 = Math.min(mj0, fj); mj1 = Math.max(mj1, fj);
        }
        i0 = Math.max(0, Math.floor(mi0) - 1); i1 = Math.min(N - 1, Math.ceil(mi1) + 1);
        j0 = Math.max(0, Math.floor(mj0) - 1); j1 = Math.min(N - 1, Math.ceil(mj1) + 1);
        if (i0 > i1 || j0 > j1) return false;            // changed somewhere off this texture
      }
    }
    st.dGen = D.gen;
    const P = st.dPl, { a, b, c, d, det, cell, ox, oz, x0, z0 } = P;
    if (!D.fine.size && !D.coarse.size) { deg.fill(0); full = true; }
    else {
      if (full) { i0 = j0 = 0; i1 = j1 = N - 1; }
      for (let j = j0; j <= j1; j++) for (let i = i0; i <= i1; i++) {
        const mx = x0 + (i + 0.5) * cell - ox, mz = z0 + (j + 0.5) * cell - oz;
        const dx = (d * mx - b * mz) / det, dy = (-c * mx + a * mz) / det;
        const g = Damage.gustAt(P.x + dx, P.y + dy);
        deg[j * N + i] = g > 0 ? Damage.degree(0, g) / 10 : 0;
      }
    }
    st.W.damage(full ? { x0, z0, size: P.size, n: N, deg } : { x0, z0, size: P.size, n: N, deg, box: [i0, j0, i1, j1] });
    return true;
  }
  // the fire on the map's trees and grass: Wild.burnMap() (or null) round x, y at the time t; and the trees near by, which
  // Wild's flames stand on: [x, y, z (their foot), crown radius, height, s since the fire came, its flames m] each
  function burn(g, x, y, t) {
    if (!st.W || !st.W.burn || st.zOff === null) return;
    if (!g) { if (st.fire) { st.W.burn(null); st.fire = null; } return; }
    const N = 256, now = performance.now(); let F = st.fire;
    const far = !F || Math.hypot(x - F.x, y - F.y) > 1000;
    if (far || (F.key !== g.key && now - F.at > 900)) {
      const o = toW(x, y), ex = toW(x + 100, y), ey = toW(x, y + 100);
      const a = (ex[0] - o[0]) / 100, b = (ey[0] - o[0]) / 100, c = (ex[1] - o[1]) / 100, d = (ey[1] - o[1]) / 100, det = a * d - b * c;
      if (far) F = st.fire = { x, y, size: N * g.cell * Math.sqrt(Math.abs(det)), ox: o[0], oz: o[1], a: F ? F.a : new Float32Array(2 * N * N), n: N };
      const cell = F.size / N, x0 = F.x0 = F.ox - F.size / 2, z0 = F.z0 = F.oz - F.size / 2;
      for (let j = 0; j < N; j++) for (let i = 0; i < N; i++) {
        const mx = x0 + (i + 0.5) * cell - o[0], mz = z0 + (j + 0.5) * cell - o[1];
        g.at(x + (d * mx - b * mz) / det, y + (-c * mx + a * mz) / det, F.a, 2 * (j * N + i));
      }
      F.key = g.key; F.at = now;
      st.W.burn({ x0, z0, size: F.size, n: N, a: F.a, t });
    } else st.W.burn({ t });
    F.t = t;
  }
  function burnAt(wx, wz) {                               // (world.js's shader does the same sums)
    const F = st.fire, N = F.n, gx = (wx - F.x0) / F.size * N - 0.5, gz = (wz - F.z0) / F.size * N - 0.5, i = Math.floor(gx), j = Math.floor(gz);
    if (i < 0 || j < 0 || i >= N - 1 || j >= N - 1) return null;
    let t = 0, h = 0, w = 0;
    for (let k = 0; k < 4; k++) {
      const o = 2 * ((j + (k >> 1)) * N + i + (k & 1)), q = (k & 1 ? gx - i : 1 - gx + i) * (k >> 1 ? gz - j : 1 - gz + j);
      if (F.a[o] >= 0) { t += q * F.a[o]; h += q * F.a[o + 1]; w += q; }
    }
    return w < 0.5 ? null : [F.t - t / w, h / w];
  }
  function burning(x, y, R) {
    const F = st.fire, out = [];
    if (!F || !st.W.trees) return out;
    const [wx, wz] = toW(x, y), now = performance.now();
    if (!st.near || Math.hypot(wx - st.near.x, wz - st.near.z) > 60 || now - st.near.at > 4000) st.near = { x: wx, z: wz, at: now, a: st.W.trees(wx, wz, R) };
    const a = st.near.a, s = scaleAt(x, y);
    for (let k = 0; k < a.length; k += 5) {
      const b = burnAt(a[k], a[k + 2]);
      if (!b || b[0] > 500) continue;
      const sd = (v => v - Math.floor(v))(a[k] * 0.137 + a[k + 2] * 0.071), age = b[0] - 20 * sd;
      if (age <= 0 || b[1] <= 0.35 * a[k + 4] * (0.6 + 0.8 * sd)) continue;
      const p = fromW(a[k], a[k + 2]);
      out.push([p[0], p[1], a[k + 1] - st.zOff, a[k + 3] * s, a[k + 4], age, sd]);
    }
    return out;
  }
  return { st, burn, burning, start, update, moved, ground, collide, solid, pushOut, drawer, wind, toW, fromW, damage, ready: () => !!(st.W && st.ready && st.zOff !== null) };
})();
window.WorldLink = WorldLink;
