'use strict';
// Chase mode's minimap: a real map underneath (OpenStreetMap, dark OSM or satellite, warped onto the run's map
// plane by tiles.py ground()), and over it any of the viewer's products from the run's radar frames (with a 30-min
// loop over the last 1800 s of model time) -- the map products (composite reflectivity, UH, winds ...) or a radar's
// own sweeps (REF, VEL, SRV, ZDR, CC, SW) from the nearest radar or one picked -- in the viewer's colour tables.
const MiniMap = (() => {
  const GRID = [
    ['cref', 'Composite reflectivity'], ['ref1km', '1 km reflectivity'], ['reflow', 'Lowest-level reflectivity'],
    ['thp', 'Surface θ′ (cold pools)'], ['pprime', 'Surface pressure perturbation'], ['wmax', 'Max updraft'], ['uh25', '2–5 km updraft helicity'],
    ['wspd', 'Lowest-level wind'], ['vort', 'Lowest-level vorticity'], ['ow', 'Lowest-level Okubo-Weiss'],
    ['ow01', '0–1 km minimum Okubo-Weiss'], ['ow03', '0–3 km minimum Okubo-Weiss'],
    ['ow1km', '1 km AGL Okubo-Weiss'], ['ow3km', '3 km AGL Okubo-Weiss'], ['ow5km', '5 km AGL Okubo-Weiss'],
    ['conv', 'Surface convergence'], ['rain', 'Accumulated rain'], ['vis', 'Visibility in snow (winter mode)'], ['snow', 'Snow on the ground (winter mode)'],
    ['uhtrack', 'Storm tracks (run-max UH)'], ['windtrack', 'Wind swaths (run-max)'], ['vorttrack', 'Vorticity swaths (run-max)'],
    ['owtrack', 'Minimum Okubo-Weiss swath'], ['ir', 'Satellite IR (simulated)'],
  ];
  const RADAR = [['REF', 'Radar reflectivity'], ['VEL', 'Radar velocity'], ['SRV', 'Storm-relative velocity'],
                 ['ZDR', 'Differential reflectivity'], ['RHO', 'Correlation coefficient'], ['SW', 'Spectrum width']];
  const SHORT = { cref: 'CREF', ref1km: 'REF 1 km', reflow: 'REF low', thp: 'θ′', pprime: 'p′', wmax: 'W max', uh25: 'UH 2–5', wspd: 'Wind',
                  vort: 'Vort', conv: 'CONV', rain: 'Rain', vis: 'Visibility', snow: 'Snow', uhtrack: 'UH tracks', windtrack: 'Wind swaths', vorttrack: 'Vort swaths', ir: 'IR', REF: 'REF', VEL: 'VEL',
                  ow: 'OW', ow01: 'OW 0–1', ow03: 'OW 0–3', ow1km: 'OW 1 km', ow3km: 'OW 3 km', ow5km: 'OW 5 km', owtrack: 'OW swath',
                  SRV: 'SRV', ZDR: 'ZDR', RHO: 'CC', SW: 'SW' };
  const LOOP_WINDOW_S = 1800, LOOP_STEP_MS = 220;
  const NO_DATA = { key: '', busy: false, kind: null, ppi: null, patches: null, icao: null, at: 0, err: '', t: null };
  const st = {
    bases: {},
    data: { ...NO_DATA },
    frames: { n: 0, at: 0, radars: [], list: [], win: [], busy: false, t: null },
    loop: { on: false, pos: -1, lastAdvance: 0 },
    cache: new Map(),
    layers: {},
  };
  const hdr = () => (window.ChaseAuth ? window.ChaseAuth() : {});
  const isRadar = p => RADAR.some(r => r[0] === p);

  // ---------------------------------------------------------------- the map picture
  function wantBase(base, cx, cy, rangeKm, slot = 'mini') {
    const b = st.bases[slot] || (st.bases[slot] = { key: '', img: null, box: null, busy: false });
    if (base === 'none') return null;
    rangeKm = Math.pow(2, Math.ceil(Math.log2(Math.max(0.25, rangeKm)) - 1e-9));
    const side = rangeKm * 2.2;
    const far = !b.box || Math.abs(cx - (b.box[0] + b.box[2]) / 2) > side * 0.27 || Math.abs(cy - (b.box[1] + b.box[3]) / 2) > side * 0.27 ||
                Math.abs((b.box[2] - b.box[0]) - side) > 1e-6;
    const k = `${base}/${rangeKm}`;
    if ((far || b.key !== k) && !b.busy) {
      b.busy = true;
      const box = [cx - side / 2, cy - side / 2, cx + side / 2, cy + side / 2].map(v => +v.toFixed(3));
      const src = base.startsWith('sat') ? 'sat' : 'osm', labels = base === 'satlabels' ? 1 : 0;
      fetch(`/api/volume/ground?x0=${box[0]}&y0=${box[1]}&x1=${box[2]}&y1=${box[3]}&src=${src}&labels=${labels}&px=900`, { headers: hdr() })
        .then(r => (r.ok ? r.blob() : Promise.reject(new Error(r.status)))).then(createImageBitmap)
        .then(img => { Object.assign(b, { img, box, key: k }); })
        .catch(() => { b.key = k; b.box = box; b.img = null; })
        .finally(() => { b.busy = false; });
    }
    return b.img && b.key === k ? b : (b.img ? b : null);
  }

  // ---------------------------------------------------------------- 30-minute radar loop window
  function updateWindow() {
    const list = st.frames.list;
    if (!list.length) { st.frames.win = []; return; }
    const tLatest = list[list.length - 1].t;
    const win = [];
    for (let i = 0; i < list.length; i++) {
      if (tLatest - list[i].t <= LOOP_WINDOW_S + 1) win.push({ idx: i, t: list[i].t, radars: list[i].radars || [] });
    }
    st.frames.win = win.length ? win : [{ idx: list.length - 1, t: tLatest, radars: list[list.length - 1].radars || [] }];
  }

  function activeFrame() {
    const win = st.frames.win;
    if (!win.length) return { idx: -1, t: null, pos: 0, total: 0, live: true };
    const lp = st.loop, now = performance.now();
    if (lp.on && win.length > 1) {
      const dwell = lp.pos === win.length - 1 ? LOOP_STEP_MS * 2.5 : LOOP_STEP_MS;
      if (now - lp.lastAdvance >= dwell) {
        lp.pos = (lp.pos + 1) % win.length;
        lp.lastAdvance = now;
      }
    }
    if (lp.pos < 0 || lp.pos >= win.length) lp.pos = win.length - 1;
    const f = win[lp.pos];
    return { idx: f.idx, t: f.t, pos: lp.pos, total: win.length, live: !lp.on && lp.pos === win.length - 1 };
  }

  function toggleLoop() {
    const win = st.frames.win;
    st.loop.on = !st.loop.on;
    if (st.loop.on) {
      if (st.loop.pos >= win.length - 1 || st.loop.pos < 0) st.loop.pos = 0;
      st.loop.lastAdvance = performance.now();
    }
    return st.loop.on;
  }

  function stepFrame(delta) {
    const win = st.frames.win;
    if (!win.length) return;
    st.loop.on = false;
    if (st.loop.pos < 0) st.loop.pos = win.length - 1;
    st.loop.pos = (st.loop.pos + delta + win.length) % win.length;
  }

  function goLive() {
    st.loop.on = false;
    st.loop.pos = st.frames.win.length ? st.frames.win.length - 1 : -1;
  }

  // another run: its frames count from 0 again, so nothing kept of the last one's is told apart by number
  let gen = 0;
  function reset() {
    gen++;
    Object.assign(st.data, NO_DATA); Object.assign(st.frames, { n: 0, at: 0, radars: [], list: [], win: [], busy: false, t: null });
    Object.assign(st.loop, { on: false, pos: -1 });
    st.cache.clear(); st.layers = {}; st.bases = {};
  }

  // ---------------------------------------------------------------- the product
  async function refresh(product, site, cx, cy) {
    const d = st.data, f = st.frames;
    if (product === 'none') return;
    const now = performance.now(), run = gen;
    if (now - f.at > 4000 && !f.busy) {
      f.busy = true; f.at = now;
      try {
        const fr = await (await fetch('/api/frames', { headers: hdr() })).json();
        if (run !== gen) return;
        const wasLive = !st.loop.on && (st.loop.pos < 0 || st.loop.pos >= f.win.length - 1);
        f.n = fr.length; f.list = fr; f.radars = fr.length ? fr[fr.length - 1].radars : []; f.t = fr.length ? fr[fr.length - 1].t : null;
        updateWindow();
        if (wasLive) st.loop.pos = Math.max(0, f.win.length - 1);
      } catch (e) { /* next time */ }
      if (run !== gen) return;
      f.busy = false;
    }
    if (!f.n) { d.err = 'no radar frames yet'; return; }
    let icao = null;
    if (isRadar(product)) {
      icao = site !== 'nearest' && f.radars.includes(site) ? site : nearestRadar(cx, cy, f.radars);
      if (!icao) { d.err = 'no radar in this run'; return; }
    }
    const af = activeFrame();
    const k = `${product}/${icao}/${af.idx}/${f.n}`;
    if (k === d.key) return;
    if (st.cache.has(k)) {
      Object.assign(d, st.cache.get(k), { key: k, err: '' });
      for (const L of Object.values(st.layers)) L.key = '';
      return;
    }
    if (d.busy) return;
    d.busy = true;
    try {
      let entry;
      if (icao) {
        const r = await fetch(`/api/ppi?i=${af.idx}&icao=${icao}&moment=${product}`, { headers: hdr() });
        if (!r.ok) throw new Error(`${icao} ${product}: not in this frame`);
        const { header, data } = unpack(await r.arrayBuffer());
        const pal = Colors.DEFAULT_PALETTES[Colors.PRODUCT_PALETTE[product]];
        entry = { kind: 'ppi', ppi: { m: header, codes: data, lut: Colors.buildLUT(pal, header.scale, header.offset) }, patches: null, icao, t: af.t };
      } else {
        const r = await fetch(`/api/frame?i=${af.idx}&product=${product}`, { headers: hdr() });
        if (!r.ok) throw new Error(`${product}: not in this frame`);
        const { header, data } = unpack(await r.arrayBuffer());
        const [scale, offset] = header.codec, pal = Colors.DEFAULT_PALETTES[Colors.PRODUCT_PALETTE[product]];
        const lut = Colors.buildLUT(pal, scale, offset, 0, header.asinh);
        const patches = header.patches.map(p => {
          const cv = Object.assign(document.createElement('canvas'), { width: p.nx, height: p.ny });
          const g = cv.getContext('2d'), img = g.createImageData(p.nx, p.ny), codes = data.subarray(p.offset, p.offset + p.nx * p.ny);
          for (let i = 0; i < codes.length; i++) {
            const c = codes[i] * 4, o = i * 4;
            img.data[o] = lut[c]; img.data[o + 1] = lut[c + 1]; img.data[o + 2] = lut[c + 2]; img.data[o + 3] = lut[c + 3];
          }
          g.putImageData(img, 0, 0);
          return { x0: p.x0 / 1000, y0: p.y0 / 1000, x1: p.x1 / 1000, y1: p.y1 / 1000, cv };
        });
        entry = { kind: 'grid', patches, ppi: null, icao: null, t: af.t };
      }
      if (run !== gen) return;
      st.cache.set(k, entry);
      if (st.cache.size > 48) st.cache.delete(st.cache.keys().next().value);
      Object.assign(d, entry, { key: k, err: '' });
      for (const L of Object.values(st.layers)) L.key = '';
    } catch (e) {
      if (run !== gen) return;
      Object.assign(d, NO_DATA, { err: e.message, key: k });     // (nothing to draw: not the last product under this one's name)
      setTimeout(() => { if (d.key === k && d.err) d.key = ''; }, 5000);                                  // (asked again)
    }
    d.busy = false;
  }
  function nearestRadar(cx, cy, list) {
    const rs = (Chase.st.run && Chase.st.run.radars) || [];
    let best = null, bd = 1e18;
    for (const r of rs) {
      if (!list.includes(r.icao)) continue;
      const d = Math.hypot(r.x / 1000 - cx, r.y / 1000 - cy);
      if (d < bd) { bd = d; best = r.icao; }
    }
    return best || list[0] || null;
  }

  function ppiLayer(S, R, cx, cy, slot = 'mini') {
    const P = st.data.ppi, m = P.m, L = st.layers[slot] || (st.layers[slot] = { cv: null, key: '' });
    const step = 2, w = Math.ceil(S / step), key = `${st.data.key}/${S}/${R}/${cx.toFixed(2)}/${cy.toFixed(2)}`;
    if (L.key === key && L.cv) return L.cv;
    if (!L.cv || L.cv.width !== w) L.cv = Object.assign(document.createElement('canvas'), { width: w, height: w });
    const g = L.cv.getContext('2d'), img = g.createImageData(w, w), px = img.data, lut = P.lut, codes = P.codes;
    const rx = m.x / 1000, ry = m.y / 1000, nrad = m.nrad, ng = m.ngate, first = m.first / 1000, gate = m.gate / 1000;
    const cosE = Math.cos(m.elev * Math.PI / 180), daz = 360 / nrad, conv = m.conv || 0, kmpp = 2 * R / w;
    for (let j = 0; j < w; j++) {
      const wy = cy + R - (j + 0.5) * kmpp - ry;
      for (let i = 0; i < w; i++) {
        const wx = cx - R + (i + 0.5) * kmpp - rx;
        const r = Math.hypot(wx, wy) / cosE, gi = Math.floor((r - first) / gate + 0.5);
        if (gi < 0 || gi >= ng) continue;
        let az = Math.atan2(wx, wy) * 57.29578 + conv;
        if (az < 0) az += 360; if (az >= 360) az -= 360;
        const code = codes[(Math.floor(az / daz) % nrad) * ng + gi];
        if (!code) continue;
        const o = (j * w + i) * 4, q = code * 4;
        px[o] = lut[q]; px[o + 1] = lut[q + 1]; px[o + 2] = lut[q + 2]; px[o + 3] = lut[q + 3];
      }
    }
    g.putImageData(img, 0, 0);
    L.key = key;
    return L.cv;
  }

  function draw(g, x0, y0, S, cx, cy, R, opt) {
    const sc = S / (2 * R), Pk = (x, y) => [x0 + S / 2 + (x - cx) * sc, y0 + S / 2 - (y - cy) * sc];
    const b = wantBase(opt.base, cx, cy, R, opt.slot);
    if (b && b.img) {
      const [ax, ay] = Pk(b.box[0], b.box[3]), [bx, by] = Pk(b.box[2], b.box[1]);
      g.save();
      if (opt.base === 'osmdark') g.filter = 'invert(1) hue-rotate(180deg) brightness(0.85) contrast(0.85) saturate(0.6)';
      g.drawImage(b.img, ax, ay, bx - ax, by - ay);
      g.restore();
      g.fillStyle = `rgba(0,0,0,${opt.dim})`; g.fillRect(x0, y0, S, S);
    }
    refresh(opt.product, opt.site, cx, cy);
    const d = st.data;
    if (opt.product !== 'none' && d.key.startsWith(opt.product + '/')) {
      g.save(); g.globalAlpha = opt.opacity;
      if (d.kind === 'ppi' && d.ppi) {
        g.imageSmoothingEnabled = true;
        g.drawImage(ppiLayer(S, R, cx, cy, opt.slot), x0, y0, S, S);
      } else if (d.kind === 'grid' && d.patches) {
        g.imageSmoothingEnabled = false;
        for (const p of d.patches) {
          const [ax, ay] = Pk(p.x0, p.y0), [bx, by] = Pk(p.x1, p.y1);
          g.save(); g.translate(ax, ay); g.scale((bx - ax) / p.cv.width, (by - ay) / p.cv.height);
          g.drawImage(p.cv, 0, 0); g.restore();
        }
      }
      g.restore();
    }
  }
  function label(product) {
    const d = st.data, f = st.frames;
    if (product === 'none') return '';
    const af = activeFrame();
    let tTag = '';
    if (f.t !== null && af.t !== null && f.win.length > 1) {
      const agoMin = Math.round((f.t - af.t) / 60);
      tTag = af.live ? ' · LIVE' : ` · ${agoMin > 0 ? '-' + agoMin + 'm' : '0m'} (${af.pos + 1}/${af.total})`;
    }
    return `${d.icao && isRadar(product) ? d.icao + ' ' : ''}${SHORT[product] || product}${tTag}${d.err ? ' · ' + d.err : ''}`;
  }

  return { draw, label, reset, toggleLoop, stepFrame, goLive, activeFrame, GRID, RADAR, st, radars: () => st.frames.radars };
})();
window.MiniMap = MiniMap;
