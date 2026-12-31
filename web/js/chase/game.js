'use strict';
// Chase mode (web/chase.html): drive a car on the real roads under the live run's storms.
//  - the storm: the run's cloud volume (100 km around the car, re-fetched every few seconds while the run goes,
//    re-centred when the car has driven far), drawn by the 3-D view's cloud renderer with the sun where it is at
//    the model's clock;
//  - the ground: WorldCover's land cover, OpenStreetMap's roads as drivable geometry (roads.js);
//  - the car: carphys.js, on what is under each wheel (asphalt, gravel, the verge, fields, water); rain from the
//    model wets the roads;
//  - the HUD: speed, gear, revs, the surface, the nearest tornado's distance and bearing, a minimap with the roads,
//    the warnings and the tornadoes.
const $ = id => document.getElementById(id);
const api = async (path, body, extra) => {
  const h = { ...(window.ChaseAuth ? window.ChaseAuth() : {}), ...(extra || {}) };
  const r = await fetch(path, body === undefined ? { headers: h, priority: path.startsWith('/api/volume?') ? 'low' : 'auto' } : {
    method: 'POST', headers: { 'Content-Type': 'application/json', ...h }, body: JSON.stringify(body),
  });
  if (!r.ok) {
    let msg = r.status + '';
    try { msg = (await r.json()).error || msg; } catch (e) { /* binary */ }
    throw new Error(msg);
  }
  return r;
};
const getJSON = async (p, extra) => (await api(p, undefined, extra)).json();
let skyWorker, skyId = 0;
const skyJobs = new Map();
function skyRequest(path) {
  if (skyWorker === undefined) {
    try {
      skyWorker = new Worker('/static/js/chase/weatherworker.js');
      skyWorker.onmessage = ({data:d}) => {
        const job = skyJobs.get(d.id);
        if (!job) return;
        skyJobs.delete(d.id);
        if (d.error) job.reject(Error(d.error));
        else job.resolve({status:d.status, headers:{get:key=>key==='Server-Timing'?d.timing:d.time}, arrayBuffer:()=>d.packet});
      };
      skyWorker.onerror = () => {
        skyWorker?.terminate(); skyWorker = null;
        for (const job of skyJobs.values()) job.resolve(api(job.path));
        skyJobs.clear();
      };
    } catch { skyWorker = null; }
  }
  if (!skyWorker || typeof AbortSignal === "undefined" || typeof AbortSignal.timeout !== 'function') return api(path);
  return new Promise((resolve,reject)=>{
    const id = ++skyId;
    skyJobs.set(id,{resolve,reject,path});
    skyWorker.postMessage({id,path,headers:window.ChaseAuth ? window.ChaseAuth() : {}});
  });
}
function unpack(buf) {
  if (buf.header && buf.data) return buf;
  const dv = new DataView(buf), hl = dv.getUint32(0, true);
  return { header: JSON.parse(new TextDecoder().decode(new Uint8Array(buf, 4, hl))), data: new Uint8Array(buf, 4 + hl) };
}

// the performance recorder (perfrec.js): off unless asked for
const Rec = window.PerfRec || { on: false };

const Chase = (() => {
  // the storm is fetched about once a second (VOL_MIN) and blended into the picture over the time between fetches;
  // a fetch that takes long (a slow model step, the CPU backend, a slow link) spaces the next ones out (VOL_LOAD x
  // its time, up to VOL_MAX), so the page never holds the run's lock for more than a small share of its time
  const BOX_KM = 100, RECENTRE_KM = 18, VOL_MIN = 1000, VOL_MAX = 8000, VOL_LOAD = 2.5;
  const BLEND_MIN = 300, BLEND_MAX = 90000;          // ms: the blend into each new volume (the time they take to come)
  const TARGETS_EVERY = 1000;                         // ms: the tornadoes' positions (cheap)
  const COLORS = { suv: [196, 30, 36], sedan: [235, 235, 232], truck: [70, 74, 66],
                   p_suv: [241, 241, 236], p_pickup: [43, 48, 52], p_sedan: [28, 42, 68], p_van: [185, 190, 194] };   // (the probes' own paints)
  // what is under a wheel: grip (mu), rolling drag, the slip at the grip's peak (driving, cornering), the curve's
  // shape (lower: a flatter peak, looser), roughness m
  const SURF = {
    asphalt: { name: 'Asphalt', mu: 1.12, crr: 0.012, kpk: 0.12, apk: 0.125, C: 1.32, rough: 0 },
    wet: { name: 'Wet asphalt', mu: 0.94, crr: 0.014, kpk: 0.11, apk: 0.12, C: 1.32, rough: 0 },
    gravel: { name: 'Gravel', mu: 0.91, crr: 0.028, kpk: 0.15, apk: 0.165, C: 1.26, rough: 0.015 },
    // off the road: nearly a dirt road's grip (it holds its line), but rolling drag that grows with speed
    verge: { name: 'Verge', mu: 0.94, crr: 0.048, crrV: 19, kpk: 0.145, apk: 0.16, C: 1.3, rough: 0.025 },
    grass: { name: 'Grass', mu: 0.92, crr: 0.065, crrV: 15, kpk: 0.145, apk: 0.16, C: 1.3, rough: 0.05 },
    crops: { name: 'Field', mu: 0.89, crr: 0.095, crrV: 12, kpk: 0.155, apk: 0.17, C: 1.3, rough: 0.07 },
    bare: { name: 'Dirt', mu: 0.92, crr: 0.048, crrV: 17, kpk: 0.145, apk: 0.16, C: 1.3, rough: 0.04 },
    town: { name: 'Lawns and lots', mu: 0.96, crr: 0.028, crrV: 21, kpk: 0.135, apk: 0.15, C: 1.3, rough: 0.02 },
    wood: { name: 'Woods', mu: 0.88, crr: 0.14, crrV: 9, kpk: 0.155, apk: 0.17, C: 1.3, rough: 0.1 },
    marsh: { name: 'Marsh', mu: 0.83, crr: 0.24, crrV: 6, kpk: 0.165, apk: 0.18, C: 1.28, rough: 0.06 },
    water: { name: 'Water', mu: 0.78, crr: 0.48, crrV: 4, kpk: 0.175, apk: 0.19, C: 1.28, rough: 0.0 },
    mud: { name: 'Mud', mu: 0.84, crr: 0.17, crrV: 8, kpk: 0.165, apk: 0.18, C: 1.28, rough: 0.06 },
  };
  const LC = { 10: 'wood', 20: 'grass', 30: 'grass', 40: 'crops', 50: 'town', 60: 'bare', 70: 'bare', 80: 'water', 90: 'marsh', 95: 'marsh', 100: 'grass' };
  const CAMS = ['chase', 'hood', 'driver'];
  // 3.4.8 temporal clouds (Display -> Quality: Temporal clouds). THE default for every player who has not picked one
  // ('off' = native clouds). The accepted values of the four temporal keys, for the load-time check.
  const TEMPORAL_DEFAULT = 'auto';
  const TEMPORAL_MODES = ['off', 'performance', 'balanced', 'quality', 'ultra', 'auto'];
  const CLOUD_SCALES = ['mode', '0.5', '0.6', '0.67', '0.75', '0.85', '1'];
  const TEMPORAL_DEBUG = ['off', 'depth', 'motion', 'valid', 'rejected', 'confidence', 'current', 'resolved'];
  // the look (the 3-D view's cloud-mode settings, plus quality): the menu's Settings tab, kept in this browser
  const VIS0 = { density: 0.5, rain: 1, detail: 0.7, relief: 0.6, haze: 180, sunMode: 'model', sunAz: 235, sunH: 30, lpol: 'on',
                 base: 'plain', scale: 1, tricubic: 1, blend: 0.3, trees: 'full',
                 contrast: 1.3, bounce: 1, mmBase: 'osmdark', mmProduct: 'cref', mmSite: 'nearest', mmOpacity: 0.8, mmDim: 0.15, mmBig: 'small',
                 vol: 0.7, precip: 'on', hailstones: 'off', map: 'detailed', far: 'on', nestStep: '2', markers: 'off', lightning: 'on', ltgIntensity: 1, ltgCloud: 'normal', tags: 'on', tdust: 1, gdust: 'on',
                 pflash: 'on', scoring: 'on', wradio: 'mute', sirens: 'on', wbanner: 'map', stormTint: 1, gfx: 'next', tdTor: 'always', hostLite: 'auto', hostFps: '60',
                 res: 'auto', dynRes: 'on', fpsCap: '0', hudScale: 1, hudOpacity: 1, perfLine: 'on', mouseLook: 'fs', lookSens: 1,
                 temporal: TEMPORAL_DEFAULT, temporalAuto: 'on', cloudScale: 'mode', temporalDiag: false, temporalDebug: 'off' };
  // Settings -> Lightning off: no flashes, bolts, thunder or strike marks (nothing is fetched either)
  const NO_FLASH = { p: [0, 0, 0], I: 0, amb: [0, 0, 0] };
  const lightningOn = () => !st.vis || st.vis.lightning !== 'off';
  const ltgInt = () => (st.vis && Number.isFinite(+st.vis.ltgIntensity) ? +st.vis.ltgIntensity : 1);
  const flashAt = (now, eye) => (lightningOn() ? Lightning.light(now, eye, ltgInt()) : NO_FLASH);
  // Settings -> Power flashes (powerflash.js: transformers blowing where the tornado takes the lines down) and
  // Settings -> Scoring (score.js); each off: nothing stepped, drawn, heard or sent
  const NO_PF = [];
  const pfOn = () => !!(window.PowerFlash && PowerFlash.step) && (!st.vis || st.vis.pflash !== 'off');
  const scoreOn = () => !!(window.Score && Score.step) && (!st.vis || st.vis.scoring !== 'off');
  const QUICK = ['cref', 'REF', 'VEL', 'SRV', 'RHO', 'none'];          // K steps through these
  const TREE_BUDGET = { off: 0, light: 25000, full: 70000 };
  const priority = ChasePriority.create();
  const policy = () => priority.read(Net.local, st.vis?.hostLite, Net.st.hosting, performance.now(),
    st.vis && temporalMode() !== 'off' && Render.temporalStats?.()?.active, Render.gpuMs?.());
  const hostCap = (budget = policy()) => Math.min(+st.vis.hostFps || 60, budget?.fixed ? 60 : budget?.fps || 60);
  // 3.4.8: a camera cut (view switch, teleport, respawn, replay seek, new run, tab back ...): the temporal clouds must not
  // reproject their history across it. Render.frame gets view.camCut = {n, reason}; a changed n resets the history.
  function camCut(reason) {
    const c = st.camCut || (st.camCut = { n: 0, reason: 'init', log: [] });
    c.n++; c.reason = String(reason || 'cut');
    // A jump between viewpoints is not motion through the rain. Keep the
    // driver's velocity through lens and graphics changes at the same eye.
    if (c.reason !== 'fov jump' && c.reason !== 'photo' && !c.reason.startsWith('settings:')) {
      wx.eye = null;
      wx.camV = [0, 0, 0];
      wx.cut = true;                                   // (the first speed measured after it taken whole: weather())
    }
    if (c.reason === 'replay seek' || c.reason === 'replay jump') st.seekAt = performance.now();
    if (['new run','test drive','replay volume'].includes(c.reason)) {
      Damage.clear();
      Render.clearDust();
    }
    if (c.log[0] !== c.reason) { c.log.unshift(c.reason); c.log.length = Math.min(c.log.length, 4); }
  }
  // Settings, Temporal clouds when slow: with Temporal clouds Off, a GPU that stays over its time for TC_SLOW ms though the
  // resolution is as low as it goes gets them at Balanced.  Kept until the page is left: going back would bring the load back
  const TC_SLOW = 5000;
  const temporalMode = () => (st.vis.temporal === 'off' && st.tcHelp && st.vis.temporalAuto !== 'off' ? 'balanced' : st.vis.temporal);
  function temporalHelp() {
    if (st.tcHelp || st.vis.temporal !== 'off' || st.vis.temporalAuto === 'off' || !Render.overFor || !(Render.overFor() >= TC_SLOW)) return;
    if (!Render.mainReady() || Render.temporalStats()?.fallback) return;           // (still compiling, or this GPU cannot)
    st.tcHelp = true; camCut('settings: temporal'); showVis();
    say('The graphics card cannot keep up: temporal clouds switched on (Settings, Display). The view may pause once', 6000);
  }
  // Resolution on a Mac: 720p, 1080p or 1440p.  Automatic (the default): the window's own size, at most 1080 lines -- a Retina
  // screen has several times the pixels a cloud needs -- and at most 720 once this Mac has been at the lowest dynamic
  // resolution for RES_SLOW ms, or too slow at it for RES_OVER: it cannot hold 1080.  Kept until the page is left: going back would bring the load back.
  // Not while this Mac also runs the storm: a frame's time then has the model's work on the same GPU in it and says nothing of
  // what the Mac can draw.  The dynamic resolution follows that load, and comes back; once the run stops it is judged anew
  const ON_MAC = /^Mac/.test(navigator.platform || ''), MAC_RES = ['auto', '1440', '1080', '720'], RES_SLOW = 8000, RES_OVER = 4000;
  const runsStorm = () => { const r = st.run; return !!r && r.status === 'running' && !r.testdrive && !r.replay && Net.local; };
  function macLines() {
    if (!ON_MAC) return 0;
    const shared = runsStorm();
    if (st.gpuShared && !shared) Render.budgetAnew();
    st.gpuShared = shared;
    if (!shared && !st.res720 && st.vis.res === 'auto' && Render.lowFor && (Render.lowFor() >= RES_SLOW || Render.overFor() >= RES_OVER) && Render.mainReady()) {
      st.res720 = true; Render.budgetAnew(.75); camCut('settings: res'); showVis();
      say('This Mac cannot keep up at 1080p: now drawing at 720p (Settings, Display, Resolution)', 6000);
    }
    return st.res720 ? 720 : 1080;
  }
  // the temporal clouds' fields of the Render.frame view (missing in tests/chase_gpu.html: render.js then draws native clouds)
  function temporalView(budget) {
    temporalHelp();
    const v = st.vis, mode = temporalMode(), c = st.camCut;
    return { temporal: mode, cloudScale: cloudScaleFor(mode, v.cloudScale, budget), temporalDebug: mode === 'off' ? 'off' : v.temporalDebug,
             temporalDiag: !!v.temporalDiag, camCut: { n: c.n, reason: c.reason } };
  }
  // the Cloud resolution sent to Render.frame: the player's choice ('mode' or a share), capped by the local simulation
  // priority's level as the render scale is (priority.js cloudCap; no budget = Graphics Priority etc.: the choice as is)
  function cloudScaleFor(mode, pick, budget) {
    const own = pick === 'mode' ? 'mode' : +pick;
    if (!budget || mode === 'off' || !ChasePriority.cloudCap) return own;
    const cap = ChasePriority.cloudCap(budget.level);
    if (!(cap < 1)) return own;
    if (own !== 'mode') return Math.min(own, cap);
    if (mode === 'auto') return 'mode';             // (Automatic follows view.loadLevel itself)
    const pre = typeof CloudTemporal !== 'undefined' && CloudTemporal && CloudTemporal.PRESETS && CloudTemporal.PRESETS[mode];
    const ps = pre && (typeof pre === 'number' ? pre : +pre.scale);
    return ps > 0 && ps > cap ? cap : 'mode';
  }

  const st = {
    run: null, targets: null, car: null, box: null, volBusy: false, volAt: 0, volErr: '', started: false,
    cam: { mode: 'chase', yaw: 0, look: 0, pitch: 0, lookHeld: false, lookT: 0, dist: 1, zoom: 1, zoomT: 1, eye: null },
    keys: new Set(), last: 0, fps: 0, units: 'mph', wet: 0, rain: 0, vis: null,
    name: 'Chaser', kind: 'suv', color: null, spawned: false, msg: '', msgT: 0, help: false,
    role: 'drive', spec: null,                        // spec: watching, no car (the spectating section below)
    camCut: { n: 0, reason: 'init', log: [] },        // (3.4.8: camCut() above; viewKey/fov: the last frame's, in tick)
    viewKey: '', lastFov: 0,
  };

  // ---------------------------------------------------------------- the ground under a point (world m)
  function vnoise(x, y) {
    const h = (i, j) => { let n = Math.imul(i | 0, 374761393) + Math.imul(j | 0, 668265263); n = Math.imul(n ^ (n >>> 13), 1274126177); return ((n ^ (n >>> 16)) >>> 0) / 4294967296; };
    const i = Math.floor(x), j = Math.floor(y), fx = x - i, fy = y - j, sx = fx * fx * (3 - 2 * fx), sy = fy * fy * (3 - 2 * fy);
    return (h(i, j) * (1 - sx) + h(i + 1, j) * sx) * (1 - sy) + (h(i, j + 1) * (1 - sx) + h(i + 1, j + 1) * sx) * sy;
  }
  // the detailed map's surfaces (worldlink.js: its road surfaces, its land classes) as chase mode's
  const W_ROAD = { asphalt: 'asphalt', gravel: 'gravel', dirt: 'bare', grass: 'grass', mud: 'mud', water: 'water' };
  const W_LAND = { grass: 'grass', 'crop field': 'crops', 'bare soil': 'bare', forest: 'wood', mud: 'mud',
                   'gravel / rock': 'gravel', urban: 'town', water: 'water' };
  // (what turns to mud when it is wet: the detailed map's surfaces, the land classes' names)
  const MUD_SURF = new Set([SURF.grass, SURF.crops, SURF.bare]), MUD_LC = new Set(['grass', 'crops', 'bare', 'verge']);
  // winter mode: the surface with its snow on (wild.js); ``road``: driven on, so packed and icy instead of soft
  const surfKey = s => { for (const k in SURF) if (SURF[k] === s) return k; return ''; };
  const snowed = (s, road, x, y) => (Wild.S.snow && Wild.surface(surfKey(s), road, x, y, vnoise)) || s;
  // what the fire and its smoke stand on: the ground drawn, the model's where that has not come in
  const wildGround = (x, y) => {
    const g = detailed() && WorldLink.ready() ? WorldLink.ground(x, y) : null;
    return g ? g.h : Render.terrain(x, y) + ((detailed() && st.gOff) || 0);
  };
  const roughH = (s, x, y) => (s.rough ? s.rough * (vnoise(x / 1.6, y / 1.6) + 0.5 * vnoise(x / 0.55 + 31, y / 0.55)) - s.rough * 0.6 : 0);
  function worldSurf(x, y) {
    if (!detailed() || !WorldLink.ready()) return null;
    const g = WorldLink.ground(x, y, st.car && !st.spec ? st.car.p[2] : undefined);
    if (!g) return null;
    let s;
    if (g.road) s = SURF[W_ROAD[g.surface] || 'asphalt'];
    else s = SURF[W_LAND[g.land] || 'grass'];
    if (s === SURF.asphalt && st.wet > 0.3) s = SURF.wet;
    if (!g.road && st.wet > 0.5 && MUD_SURF.has(s)) s = SURF.mud;
    if (g.water > 0.25) s = SURF.water;
    s = snowed(s, g.road, x, y);
    let h = g.h;
    const world = true;
    if (s.rough) h += s.rough * (vnoise(x / 1.6, y / 1.6) + 0.5 * vnoise(x / 0.55 + 31, y / 0.55)) - s.rough * 0.6;
    return { h, s, world };
  }
  const detailed = () => st.vis && st.vis.map !== 'basic';
  // the ground under a point, kept continuous where the detailed map's tiles come and go (groundTrack): its offset
  // from the model's terrain carried on where a tile has not come in, and any step left when the car's ground
  // changes source eased out over a second or more instead of a jump
  function surfAt(x, y) {
    const r = surfRaw(x, y);
    if (st.gShift) r.h += st.gShift;
    return r;
  }
  function surfRaw(x, y) {
    const ap = Stations.apron(x, y);                   // a gas station's concrete (stations.js)
    if (ap !== null) return { h: ap, s: snowed(st.wet > 0.3 ? SURF.wet : SURF.asphalt, true, x, y) };
    const w = worldSurf(x, y);
    if (w) return w;
    const r = Roads.at(x, y);
    let s;
    if (r.seg >= 0) s = r.paved ? (st.wet > 0.3 ? SURF.wet : SURF.asphalt) : SURF.gravel;
    else if (r.raise > 0.02) s = st.wet > 0.5 ? SURF.mud : SURF.verge;
    else {
      const lc = LC[Land.coverAt(x / 1000, y / 1000)];
      s = SURF[lc || 'grass'];
      if (st.wet > 0.5 && MUD_LC.has(lc)) s = SURF.mud;
    }
    s = snowed(s, r.seg >= 0, x, y);
    let h = Render.terrain(x, y) + r.raise + (st.gOff !== null && st.gOff !== undefined && detailed() ? st.gOff : 0);
    if (s.rough) h += s.rough * (vnoise(x / 1.6, y / 1.6) + 0.5 * vnoise(x / 0.55 + 31, y / 0.55)) - s.rough * 0.6;
    if (s === SURF.water) h -= 0.35;
    return { h, s };
  }
  // surfAt(x, y).h alone, the same height without the objects (damage.js's debris: once per piece per frame)
  function groundH(x, y) {
    const sh = st.gShift || 0, ap = Stations.apron(x, y);
    if (ap !== null) return ap + sh;
    let s;
    const g = detailed() && WorldLink.ready() ? WorldLink.ground(x, y, st.car && !st.spec ? st.car.p[2] : undefined) : null;
    if (g) {
      s = g.road ? SURF[W_ROAD[g.surface] || 'asphalt'] : SURF[W_LAND[g.land] || 'grass'];
      if (s === SURF.asphalt && st.wet > 0.3) s = SURF.wet;
      if (!g.road && st.wet > 0.5 && MUD_SURF.has(s)) s = SURF.mud;
      if (g.water > 0.25) s = SURF.water;
      s = snowed(s, g.road, x, y);
      return g.h + roughH(s, x, y) + sh;
    }
    const r = Roads.at(x, y);
    if (r.seg >= 0) s = r.paved ? SURF.asphalt : SURF.gravel;           // (wet or dry asphalt: no roughness either way)
    else if (r.raise > 0.02) s = st.wet > 0.5 ? SURF.mud : SURF.verge;
    else {
      const lc = LC[Land.coverAt(x / 1000, y / 1000)];
      s = st.wet > 0.5 && MUD_LC.has(lc) ? SURF.mud : SURF[lc || 'grass'];
    }
    s = snowed(s, r.seg >= 0, x, y);
    let h = Render.terrain(x, y) + r.raise + (st.gOff !== null && st.gOff !== undefined && detailed() ? st.gOff : 0);
    h += roughH(s, x, y);
    if (s === SURF.water) h -= 0.35;
    return h + sh;
  }
  function ground(x, y) {
    const a = surfAt(x, y), d = 0.3;
    const hx = surfAt(x + d, y).h, hy = surfAt(x, y + d).h;
    const nx = -(hx - a.h) / d, ny = -(hy - a.h) / d, l = Math.hypot(nx, ny, 1);
    return { h: a.h, n: [nx / l, ny / l, 1 / l], ...a.s };
  }

  // ---------------------------------------------------------------- the sun at the model's clock
  function sunAt(ms, lat, lon) {
    const rad = Math.PI / 180, d = ms / 86400000 + 2440587.5 - 2451545.0;
    const g = (357.529 + 0.98560028 * d) * rad, q = 280.459 + 0.98564736 * d;
    const Ls = (q + 1.915 * Math.sin(g) + 0.020 * Math.sin(2 * g)) * rad, e = (23.439 - 0.00000036 * d) * rad;
    const ra = Math.atan2(Math.cos(e) * Math.sin(Ls), Math.cos(Ls)), dec = Math.asin(Math.sin(e) * Math.sin(Ls));
    const gmst = (18.697374558 + 24.06570982441908 * d) % 24;
    const H = ((gmst * 15 + lon) * rad - ra);
    const la = lat * rad;
    const el = Math.asin(Math.sin(la) * Math.sin(dec) + Math.cos(la) * Math.cos(dec) * Math.cos(H));
    const az = Math.atan2(-Math.sin(H), Math.tan(dec) * Math.cos(la) - Math.sin(la) * Math.cos(H));
    return { az, el, Ls };
  }
  // the moon (low precision: its main terms, ~1 deg): where it is and how much of it is lit
  function moonAt(ms, lat, lon) {
    const rad = Math.PI / 180, d = ms / 86400000 + 2440587.5 - 2451545.0;
    const L = (218.316 + 13.176396 * d) * rad, M = (134.963 + 13.064993 * d) * rad, F = (93.272 + 13.229350 * d) * rad;
    const lam = L + 6.289 * rad * Math.sin(M), bet = 5.128 * rad * Math.sin(F), e = 23.4397 * rad;
    const ra = Math.atan2(Math.sin(lam) * Math.cos(e) - Math.tan(bet) * Math.sin(e), Math.cos(lam));
    const dec = Math.asin(Math.sin(bet) * Math.cos(e) + Math.cos(bet) * Math.sin(e) * Math.sin(lam));
    const gmst = (18.697374558 + 24.06570982441908 * d) % 24, H = (gmst * 15 + lon) * rad - ra, la = lat * rad;
    const el = Math.asin(Math.sin(la) * Math.sin(dec) + Math.cos(la) * Math.cos(dec) * Math.cos(H));
    const az = Math.atan2(-Math.sin(H), Math.tan(dec) * Math.cos(la) - Math.sin(la) * Math.cos(H));
    const s = sunAt(ms, lat, lon);
    return { az, el, lit: (1 - Math.cos(lam - s.Ls)) / 2 };
  }
  // the night for render.js: daylight (1) to night (0) through civil twilight, the eye's adaptation, the moon,
  // the lamps on
  // the sky's clock and place: the model's time (Settings, Sun: "Night": that day at 11 pm local mean time, running on
  // with the model's clock, the real sky that night) and the run's map centre; without a run, now at Norman, Oklahoma
  function skyClock() {
    const r = st.run, vs = st.vis, m = r && r.settings && r.settings.map;
    const lat = m ? m.lat0 : 35.2, lon = m ? m.lon0 : -97.4;
    let ms = r && r.model_ms ? r.model_ms : Date.now();
    if (vs.sunMode === 'night') {
      // (23:00 local mean time on the model's local day, from when Night was picked, running on with the model's
      // clock for up to 6 hours: the stars turn, the moon moves)
      const loc = ms + lon / 15 * 3600000, day = Math.floor(loc / 86400000) * 86400000;
      if (!st.nightAt || st.nightAt.day !== day || ms < st.nightAt.ms) st.nightAt = { day, ms };
      ms = day + 23 * 3600000 - lon / 15 * 3600000 + Math.min(ms - st.nightAt.ms, 6 * 3600000);
    }
    return { ms, lat, lon, real: !!m || vs.sunMode === 'night' };
  }
  // the stars' turn: J2000 equatorial -> the local east, north, up (render.js nightSky: rd * starRot), at the
  // sky's clock (local sidereal time; precession since 2000, ~0.4 deg, left out)
  function starRot() {
    const k = skyClock(), rad = Math.PI / 180, d = k.ms / 86400000 + 2440587.5 - 2451545.0;
    const th = ((18.697374558 + 24.06570982441908 * d) * 15 + k.lon) * rad, la = k.lat * rad;
    const ct = Math.cos(th), sn = Math.sin(th), cl = Math.cos(la), sl = Math.sin(la);
    return [-sn, -sl * ct, cl * ct, ct, -sl * sn, cl * sn, 0, cl, sl];
  }
  // the towns' light pollution at the eye (render.js glowAt; Settings, Light pollution): every town of 500 or more
  // (the server's /api/cities: the Census places with their populations, on the run's map in km) brightens the sky by
  // Walker's law, 0.01 P d^-2.5 x the natural sky (d km).  The law is for a town far off: near and over one its light
  // comes from all round, so the distance is softened by d0 = 0.4 P^0.22 km, for 0.1 P^0.45 x the natural sky over its
  // middle: 2 x over 1000 people, 50 x over a million (3.5.4.8 had 57 x over a village, day-bright) -- glowZ overhead, the sum; glowA the domes low toward the towns farther than
  // their own radius, by azimuth (16 sectors, each town's spread over its width seen from here, +~11 deg of glow).
  // Made again when the eye has moved 500 m (at most every second)
  const lp = { key: '', list: null, busy: false, at: 0, pos: null, z: 0, a: new Float32Array(16) };
  function townList() {
    const k = skyClock(), key = `${k.lat.toFixed(3)},${k.lon.toFixed(3)}`;
    if (lp.key !== key && !lp.busy) {
      lp.busy = true;
      fetch(`/api/cities?lat0=${k.lat}&lon0=${k.lon}&minpop=200`, { headers: window.ChaseAuth ? window.ChaseAuth() : {} }).then(r => (r.ok ? r.json() : []))
        .then(cs => { lp.list = Array.isArray(cs) ? cs : []; }).catch(() => { lp.list = []; })
        .finally(() => { lp.key = key; lp.pos = null; lp.busy = false; });
    }
    return lp.key === key ? lp.list : null;
  }
  function lightPollution(eye) {
    if (st.vis.lpol === 'off' || !eye) return null;
    townList();
    if (!lp.list) return null;
    const now = performance.now(), ex = eye[0] / 1000, ey = eye[1] / 1000;
    if (lp.pos && (Math.hypot(ex - lp.pos[0], ey - lp.pos[1]) < 0.5 || now - lp.at < 1000)) return lp;
    lp.pos = [ex, ey]; lp.at = now; lp.z = 0; lp.a.fill(0);
    for (const c of lp.list) {
      if (c.pop < 500) continue;                       // (listed for the sirens only)
      const dx = c.x - ex, dy = c.y - ey, d = Math.hypot(dx, dy);
      if (d > 250) continue;
      const R = 0.012 * Math.sqrt(c.pop), d0 = 0.4 * Math.pow(c.pop, 0.22), Z = 0.01 * c.pop * Math.pow(d * d + d0 * d0, -1.25);
      lp.z += Z;
      if (d <= R) continue;
      // (its dome: brighter low down than overhead the farther it is, over its width seen from here)
      const az = Math.atan2(dx, dy), half = Math.atan(R / d) + 0.2, dome = Z * 3.0 * d / (d + R);
      for (let b = 0; b < 16; b++) {
        let da = Math.abs(((b * Math.PI / 8 - az) % (2 * Math.PI) + 3 * Math.PI) % (2 * Math.PI) - Math.PI);
        if (da < half + 0.4) lp.a[b] += dome * Math.exp(-((da / half) ** 2));
      }
    }
    return lp;
  }
  function nightView(eye) {
    const r = st.run, vs = st.vis, k = skyClock();
    let el, mo = null;
    if (vs.sunMode === 'manual' || !k.real) el = vs.sunH * Math.PI / 180;
    else {
      el = sunAt(k.ms, k.lat, k.lon).el;
      mo = moonAt(k.ms, k.lat, k.lon);
    }
    const e = el * 180 / Math.PI, sm = (a, b, x) => { const t = Math.max(0, Math.min(1, (x - a) / (b - a))); return t * t * (3 - 2 * t); };
    const dayK = sm(-9, 5, e);
    const moonDir = mo ? [Math.sin(mo.az) * Math.cos(mo.el), Math.cos(mo.az) * Math.cos(mo.el), Math.sin(mo.el)] : [0, 0, -1];
    const moonK = mo ? mo.lit * sm(-1, 8, mo.el * 180 / Math.PI) : 0;
    const g = dayK < 0.95 ? lightPollution(eye) : null;
    return { dayK, expo: 1 + 7 * (1 - dayK) * (1 - dayK), moonDir, moonK, lampK: sm(0.75, 0.3, dayK), el: e,
             starRot: starRot(), glowZ: g ? g.z : 0, glowA: g ? g.a : null };
  }
  // the headlights: yours (L: auto, on, off; auto: on at dusk or in heavy rain) and the nearest others'
  function headlights(night) {
    const auto = night.dayK < 0.6 || wx.rainI > 0.5;
    const mine = st.lights === 'on' || (st.lights !== 'off' && auto);
    const out = [];
    const lamp = (p, M, len, on) => {
      const f = M[0], h = len / 2 + 0.1;
      out.push({ p: [p[0] + f[0] * h, p[1] + f[1] * h, p[2] + f[2] * h + 0.15], d: norm3([f[0], f[1], f[2] - 0.07]), on: on ? 1 : 0 });
    };
    const c = st.car;
    if (!st.spec && !st.riding) lamp(c.p, c.matrix, c.spec.dims[0], mine);     // (a spectator: no car of its own)
    const me = activeActor();
    const others = (st.lastOthers || []).filter(o => !o.pas).map(o => ({ o, d: Math.hypot(o.p[0] - me.p[0], o.p[1] - me.p[1]) })).sort((a, b) => a.d - b.d).slice(0, 3);
    for (const { o } of others) if (o.q) lamp(o.p, CarPhys.qmat(o.q), (CarPhys.SPECS[o.kind] || CarPhys.SPECS.suv).dims[0], auto);
    return out;
  }
  const norm3 = v => { const l = Math.hypot(...v) || 1; return v.map(x => x / l); };
  // a probe car's moving parts and lights (render.js drawProbes): o its state -- id, p, M, v, wind (the air's motion
  // there, world), steer (the front wheels'), brake, reverse, head (headlights), bar (the light bar and hazards);
  // lod 0 for yours, 1 for the others'.  The vane turns into the wind over the car (a few tenths of a second
  // behind it), the propeller spins with that wind; the light bar's halves swap at ~2 Hz, the hazards blink at 1.5.
  const probeAnim = new Map();
  function probeState(o, lod, now) {
    let a = probeAnim.get(o.id);
    if (!a) probeAnim.set(o.id, a = { yaw: 0, prop: 0, t: now });
    const dt = Math.min(0.1, Math.max(0, (now - a.t) / 1000));
    a.t = now;
    const rel = [o.wind[0] - o.v[0], o.wind[1] - o.v[1], o.wind[2] - o.v[2]], rb = CarPhys.toBody(o.M, rel), sp = Math.hypot(rb[0], rb[1]);
    if (sp > 0.3) {
      const want = Math.atan2(-rb[1], -rb[0]), d = Math.atan2(Math.sin(want - a.yaw), Math.cos(want - a.yaw));
      a.yaw += d * Math.min(1, dt * (2 + sp * 0.3));
    }
    a.prop = (a.prop + sp * 3.2 * dt) % (Math.PI * 2000);
    const lit = new Float32Array(16), flash = Math.floor(now / 250) % 2, blink = Math.floor(now / 333) % 2;
    lit[4] = o.head ? 1 : 0; lit[5] = 1; lit[6] = o.head ? 1 : 0; lit[7] = o.brake ? 1 : 0;
    lit[8] = o.bar && blink ? 1 : 0; lit[9] = o.reverse ? 1 : 0;
    lit[10] = o.bar && flash ? 1 : 0; lit[11] = o.bar && !flash ? 1 : 0; lit[12] = 1;
    return { lod, steer: o.steer, vaneYaw: a.yaw, prop: a.prop, lit, glass: o.glass };
  }
  function myProbe(c, now) {
    if (!Probes.isProbe(c.kind)) return null;
    const night = st.night || { dayK: 1 }, auto = night.dayK < 0.6 || wx.rainI > 0.5;
    const ws = c.wheels;
    return probeState({ id: 'me', p: c.p, M: c.matrix, v: c.v, wind: c.wind || [0, 0, 0], steer: (ws[0].steer + ws[1].steer) / 2,
                        brake: c.in.brk > 0.05 || c.in.hand, reverse: c.gear === -1, bar: st.lightBar,
                        head: st.lights === 'on' || (st.lights !== 'off' && auto),
                        glass: !(st.cam.mode !== 'chase' && !st.foot) }, Net.local ? 0 : 1, now);   // (a friend over the link: the light model, LOD0 is 9-13 MB)
  }
  function sunDir() {
    let az = 240 * Math.PI / 180, el = 35 * Math.PI / 180;
    const vs = st.vis, k = skyClock();
    if (vs.sunMode === 'manual' || !k.real) { az = vs.sunAz * Math.PI / 180; el = vs.sunH * Math.PI / 180; }
    else {
      const s = sunAt(k.ms, k.lat, k.lon);
      az = s.az; el = Math.max(s.el, -0.16);     // (down to the end of twilight, dayK 0: held 2 degrees up, a set sun went on lighting the clouds)
    }
    return [Math.sin(az) * Math.cos(el), Math.cos(az) * Math.cos(el), Math.sin(el)];
  }

  // ---------------------------------------------------------------- the run, the storm, the volume
  async function poll() {
    const tg = pollTargets();
    try {
      // (the host page, in front and lightened, tells the server: it leaves the GPU some room for it)
      // X-Chase-Open: this PC's chase page is open and visible (the run drops from maximum GPU usage to balanced);
      // X-Chase-Host-Page: and it wants the speed target to leave it room on the card (host lite)
      const vis = document.visibilityState === 'visible', hdr = {};
      if (Net.local && vis) hdr['X-Chase-Open'] = '1';
      if (policy()?.fixed && vis) hdr['X-Chase-Host-Page'] = '1';
      st.run = await getJSON('/api/state', Object.keys(hdr).length ? hdr : undefined);
      priority.update(st.run, performance.now());
    } catch (e) { /* no answer this time: the run as last heard of (it was dropped, its warnings and tracks too, until the next) */ }
    // 3.4.8: a new run, a restarted one or a test drive taking over (or ending): the temporal clouds start afresh
    const rid = st.run ? st.run.run_id : null;
    if (rid && st.runSeen && rid !== st.runSeen) camCut(st.run.testdrive ? 'test drive' : 'new run');
    if (rid && st.runSeen && rid !== st.runSeen) { probeLeave(); FieldProbes.clear(); MiniMap.reset(); skyReset(); }   // (another storm: the probes, its radar and its clouds are gone)
    if (rid) st.runSeen = rid;
    await tg;
  }
  // the tornadoes' and storms' positions (pmw.targets: small, and quick to make), more often than the whole state
  async function pollTargets() {
    if (st.targetsBusy) return;
    st.targetsBusy = true;
    try { st.targets = await getJSON('/api/pmw/targets'); } catch (e) { st.targets = null; }
    st.targetsBusy = false;
  }
  // a tornado's position on the screen glides from where it was drawn to each new position over about the time
  // between them, as the cloud blends between volumes, instead of jumping every update
  const torGlide = new Map();                         // id -> { fx, fy, tx, ty, t0, dur, seen }
  function glide(id, x, y) {
    const now = performance.now();
    let g = torGlide.get(id);
    if (!g) { g = { fx: x, fy: y, tx: x, ty: y, t0: now, dur: 0, at: now }; torGlide.set(id, g); }
    if (x !== g.tx || y !== g.ty) {
      const k = g.dur > 0 ? Math.min(1, (now - g.t0) / g.dur) : 1;
      g.fx += (g.tx - g.fx) * k; g.fy += (g.ty - g.fy) * k;          // from where it is drawn now
      // a jump of kilometres is a different vortex (or the first fix): no glide
      const far = Math.hypot(x - g.fx, y - g.fy) > 4000;
      g.dur = far ? 0 : Math.max(BLEND_MIN, Math.min(BLEND_MAX, now - g.at));
      if (far) { g.fx = x; g.fy = y; }
      g.tx = x; g.ty = y; g.t0 = now; g.at = now;
    }
    g.seen = now;
    const k = g.dur > 0 ? Math.min(1, (now - g.t0) / g.dur) : 1;
    return [g.fx + (g.tx - g.fx) * k, g.fy + (g.ty - g.fy) * k];
  }
  // the storm to chase: the strongest tornado, else the tornado zoom, else the strongest storm cell (world m),
  // with its motion
  function storm() {
    const tg = st.targets, r = st.run;
    const cells = (r && r.tracks || []).filter(c => c.ended === null || c.ended === undefined);
    const motionNear = (x, y) => {
      let b = null, bd = 3e4;
      for (const c of cells) { const d = Math.hypot(c.x - x, c.y - y); if (d < bd) { bd = d; b = c; } }
      return b ? [b.vx, b.vy] : [10, 5];
    };
    if (tg && tg.tornadoes && tg.tornadoes.length) {
      const t = tg.tornadoes.reduce((a, b) => ((b.wind || 0) > (a.wind || 0) ? b : a));
      return { x: t.x, y: t.y, v: motionNear(t.x, t.y), what: `tornado ${t.id}` };
    }
    if (tg && tg.zoom) return { x: tg.zoom.x, y: tg.zoom.y, v: motionNear(tg.zoom.x, tg.zoom.y), what: 'the tornado zoom' };
    if (cells.length) {
      const c = cells.reduce((a, b) => (b.w > a.w ? b : a));
      return { x: c.x, y: c.y, v: [c.vx, c.vy], what: `storm ${c.id}` };
    }
    if (tg && tg.patches && tg.patches.length) return { x: tg.patches[0].x, y: tg.patches[0].y, v: [10, 5], what: 'the storm patch' };
    return null;
  }
  // the tornadoes on the ground now: { id, x, y, wind, ef } (world m).  Made once a frame (tick) and shared: windAt
  // asks per debris piece and per physics step; a caller off the frames (a timer) gets it remade past 50 ms.  Read
  // only: the same array goes to every caller.
  const torC = { at: -1e9, list: [] };
  // (what the frame hands powerflash.js and score.js: filled in place, not made each frame)
  const pfCtx = { car: null, tornadoes: null, ground: (x, y) => groundH(x, y) };
  const debrisO = [0, 0];                              // (the debris' origin, damage.js)
  const scCtx = { car: null, tornadoes: null, gust: 0, dmg: 0, hail: 0, rolled: false, run: null };
  function tornadoes() {
    const now = performance.now();
    if (now - torC.at > 50) { torC.list = tornadoList(); torC.at = now; }
    return torC.list;
  }
  function tornadoList() {
    const out = [];
    const r = st.run;
    for (const tr of (r && r.tornado_tracks) || []) {
      if (!tr.active || !tr.pts.length) continue;
      // A newer target poll can retire a vortex before the next state poll.
      if (st.targets?.t >= r.t && Array.isArray(st.targets.tornadoes) &&
          !st.targets.tornadoes.some(t => t.id === tr.id)) continue;
      const p = tr.pts[tr.pts.length - 1];
      out.push({ id: tr.id, x: p[1], y: p[2], ef: p[3], wind: p[4], pts: tr.pts });
    }
    if (st.targets) for (const t of st.targets.tornadoes || []) {
      const o = out.find(o => o.id === t.id);
      if (o) { o.x = t.x; o.y = t.y; if (t.wind) o.wind = t.wind; } else out.push({ id: t.id, x: t.x, y: t.y, wind: t.wind, ef: efOf(t.wind), pts: [] });
    }
    // The track and cloud blend use model seconds. Don't glide twice.
    const shown = out.length ? Render.motion().shown : null;
    for (const o of out) {
      const pts = o.pts;
      if (Number.isFinite(shown) && pts.length && shown >= pts[0][0]) {
        let i = pts.length - 1;
        while (i > 0 && pts[i][0] > shown) i--;
        const a = pts[i], tg = st.targets;
        const b = pts[i+1] || (tg && tg.t >= shown && tg.tornadoes?.some(t => t.id === o.id)
          ? [tg.t, o.x, o.y] : null);
        if (b && b[0] > a[0] && Math.hypot(b[1]-a[1], b[2]-a[2]) < 4000) {
          const f = (shown - a[0]) / (b[0] - a[0]);
          o.x = a[1] + f * (b[1] - a[1]);
          o.y = a[2] + f * (b[2] - a[2]);
          torGlide.delete(o.id);
          continue;
        }
      }
      [o.x, o.y] = glide(o.id, o.x, o.y);
    }
    const now = performance.now();
    for (const [id, g] of torGlide) if (now - g.seen > 30000) torGlide.delete(id);
    return out;
  }
  // The model's air at the car (chase.py air(): its 10 m wind, gust, temperature, dew point), twice a second; between
  // answers the numbers glide.  st.fake overrides any of { wind [u, v] m/s, gust, t (deg C), rain (0..1 intensity),
  // tornado (0..1 roar) } for testing, from the console: Chase.st.fake = { wind: [30, 5], gust: 45, t: -3, rain: 0.8 }.
  const AIR_EVERY = 250, AIR_CALM = 1000;   // ms between asks: in a storm's patch, outside them
  const ridingCar = () => (st.riding ? (st.lastOthers || []).find(o => o.id === st.riding && !o.pas) || null : null);
  // (a spectator: what it watches, else its free / tornado camera's point: specActor)
  const activeActor = () => (st.spec ? specActor() : ridingCar() || st.foot || st.car);
  // which way one of them faces (another chaser's car: by its orientation, no yaw is sent)
  const headingOf = a => { if (Number.isFinite(a.yaw)) return a.yaw; const f = CarPhys.qmat(a.q)[0]; return Math.atan2(f[1], f[0]); };
  // your car left far behind (a ride out, then on foot): nothing is loaded round it, so it is not stepped there
  const carFar = () => { const a = activeActor(); return a !== st.car && Math.hypot(a.p[0] - st.car.p[0], a.p[1] - st.car.p[1]) > 3000; };
  // the car another chaser rides in as a passenger (yours too), null for anyone in a car of their own or on foot
  const hostOf = o => (!o.pas ? null : o.pas === Net.st.id ? (st.spec ? null : st.car) : watchedRaw(o.pas));
  // the others as the map and the name tags show them: a passenger is with their driver, not at the car they left
  // (the driver out on foot: the car is shown once, by the names of those still in it)
  const onMap = () => {
    const all = st.lastOthers || [], parked = new Set();
    return all.flatMap(o => {
      const h = hostOf(o);
      if (!h) return [o];
      if (!(h.f || (h === st.car && st.foot)) || parked.has(o.pas)) return [];
      parked.add(o.pas);
      return [{ ...o, name: all.filter(q => q.pas === o.pas).map(q => q.name).join(' + '), p: h.p, fp: null }];
    });
  };
  const crewName = o => [o.name, ...(o.f ? [] : (st.lastOthers || []).filter(q => q.pas === o.id).map(q => q.name))].join(' + ');
  const air = { busy: false, now: null, err: '', grid: null, at: 0 };
  async function pollAir() {
    const c = activeActor();                    // the air where you are: on foot, riding, or in your car
    if (!c || air.busy) return;
    if (!(air.now && air.now.inside) && performance.now() - air.at < AIR_CALM) return;
    air.busy = true; air.at = performance.now();
    try {
      const response = await api(`/api/c/air?grid=1&p=${c.p[0].toFixed(1)},${c.p[1].toFixed(1)}`);
      if (response.status === 204) {
        // Keep the last trusted sample briefly, then drop stale wind.
        if (performance.now()-(air.freshAt || 0)>1500) { air.grid=null; air.now=null; }
        air.busy = false; return;
      }
      const d = await response.json();
      if (!d.stale) air.freshAt=performance.now();
      air.now = d.air && d.air[0] ? d.air[0] : air.now; air.err = '';
      air.grid = air.now && air.now.grid ? air.now.grid : null;
      air.dl = d.dryline || null;               // the nearest dynamic dryline (sim.dryline_near)
      if (!d.stale && d.air && d.air[0]) Mesonet.record(d.air[0], d.t, c.p[0], c.p[1], wx.rainI);     // the mesonet probe's log
    } catch (e) { air.err = e.message; }
    air.busy = false;
  }

  // the field probes' air (fieldprobes.js), about once a second, all in one request of its own
  const probeAir = { busy: false };
  async function pollProbes() {
    const L = FieldProbes.state.list.slice();
    if (!L.length || probeAir.busy) return;
    probeAir.busy = true;
    try {
      const r = await api(`/api/c/air?probes=1&p=${L.map(p => `${p.p[0].toFixed(1)},${p.p[1].toFixed(1)}`).join(';')}`);
      if (r.status === 200) {
        const d = await r.json();
        if (!d.stale) L.forEach((p, i) => FieldProbes.record(p, d.air && d.air[i], Number.isFinite(d.t) ? d.t : null));
      }
    } catch (e) { /* the next one */ }
    probeAir.busy = false;
  }

  // what the car is in now: { wind [u, v], W m/s, gust, t, td, rainI 0..1, snow 0..1, hail 0..1, roar 0..1 } (smoothed per frame)
  const wx = { u: 0, v: 0, gust: 0, t: null, td: null, rainI: 0, snow: 0, hail: 0, roar: 0, camV: [0, 0, 0], eye: null, dust: 0, humid: 0 };
  const sm1 = x => { x = Math.max(0, Math.min(1, x)); return x * x * (3 - 2 * x); };
  function weather(dt, view) {
    const f = st.fake || {}, a = air.now, k = Math.min(1, dt * 2.5);
    const u = f.wind ? f.wind[0] : a ? a.u : 0, v = f.wind ? f.wind[1] : a ? a.v : 0;
    const W = Math.hypot(u, v), gust = f.gust !== undefined ? f.gust : a ? a.gust : W;
    wx.u += (u - wx.u) * k; wx.v += (v - wx.v) * k; wx.gust += (Math.max(gust, W) - wx.gust) * k;
    const T = f.t !== undefined ? f.t : a ? a.t : null;
    wx.t = T === null ? null : wx.t === null ? T : wx.t + (T - wx.t) * k;
    wx.td = f.td !== undefined ? f.td : a ? a.td : null;
    // the model's rain at the car (g/kg a few hundred metres up) as an intensity: 0.03 g/kg nothing, 1 heavy, 3 extreme
    const ws = typeof Wild === 'undefined' ? null : Wild.S.snow;                             // (winter mode: the snow falling at the ground)
    const ri = f.rain !== undefined ? f.rain : ws && ws.q > 0.01 ? Math.min(1, (Math.log10(ws.q) + 2) / 2) : st.rain > 0.03 ? Math.min(1, (Math.log10(st.rain) + 1.5) / 2) : 0;
    wx.rainI += (ri - wx.rainI) * Math.min(1, dt * 0.8);
    // snow below freezing, sleet and wet flakes just above, rain from 2 deg C (the wet bulb would be better)
    const sn = wx.t === null ? 0 : Math.max(0, Math.min(1, (1.8 - wx.t) / 2.3));
    wx.snow += (sn - wx.snow) * Math.min(1, dt * 0.5);
    // strictly visual/auditory & radar/volume-driven hail (no air/surface sampling required)
    const meP = activeActor();
    const rawHail = f.hail !== undefined ? f.hail : (wx.snow < 0.35 && meP && Render.sampleHail ? Render.sampleHail(meP.p[0], meP.p[1]) : 0);
    wx.hail += (rawHail - wx.hail) * Math.min(1, dt * 0.9);
    // a dryline's dry side: hot, very dry and gusty air raises dust and browns the haze (render.js dustHaze); the moist
    // side's humid haze is a little thicker.  From the air at the car, so it comes on as you drive across the line
    // (st.fake.dust overrides it for testing)
    const dd = wx.t === null || wx.td === null ? 0 : wx.t - wx.td, Wd = Math.max(W, 0.7 * gust);
    const dusty = f.dust !== undefined ? f.dust : sm1((dd - 12) / 12) * sm1((Wd - 6) / 9) * (1 - Math.min(1, (st.wet || 0) * 1.5 + wx.rainI * 2));
    wx.dust += (dusty - wx.dust) * Math.min(1, dt * 0.25);
    const humid = wx.td === null ? 0 : sm1((wx.td - 15) / 7) * (1 - sm1((dd - 8) / 6));
    wx.humid += (humid - wx.humid) * Math.min(1, dt * 0.25);
    // a tornado's roar: closer than ~5 km, louder the stronger and nearer it is
    let roar = 0;
    const c = activeActor();
    for (const t of tornadoes()) {
      const d = Math.hypot(t.x - c.p[0], t.y - c.p[1]), V = t.wind || [32, 43, 55, 67, 80, 95][Math.max(0, t.ef || 0)];
      roar = Math.max(roar, Math.max(0, Math.min(1, (5000 - d) / 4600)) ** 1.5 * Math.min(1, Math.max(0.3, V / 70)));
    }
    if (f.tornado !== undefined) roar = f.tornado;
    wx.roar += (roar - wx.roar) * k;
    // the camera's own motion, for the streaks
    if (wx.eye && dt > 0) {
      const cv = view.eye.map((x, i) => (x - wx.eye[i]) / dt);
      const k = wx.cut ? 1 : Math.min(1, dt * 8);
      wx.camV = wx.camV.map((x, i) => x + (Math.max(-80, Math.min(80, cv[i])) - x) * k);
      wx.cut = false;
    }
    wx.eye = view.eye.slice();
    return wx;
  }
  // ---------------------------------------------------------------- the wind on the car (and in the trees)
  // The wind at a point (world m), the model's alone: its 10 m wind on the finest grid holding the car (chase.py
  // air(grid): the tornado zoom's 50 m nest where it is), read bilinearly every physics step from the grid round the car
  // (refreshed four times a second in a storm), else its 10 m wind at the car (the environment's, outside the storms).
  // No gusts made up on top: the nest's own turbulence is in its winds.  st.fake.wind overrides it for testing.
  const EF_V = [32, 43, 55, 67, 80, 95];
  // (bilinear in a grid's field A: k its corner's index, nx its row, a, b the fractions)
  const bilin = (A, k, nx, a, b) => (A[k] * (1 - a) + A[k + 1] * a) * (1 - b) + (A[k + nx] * (1 - a) + A[k + nx + 1] * a) * b;
  // (out: an array to answer in, for the debris: once a piece a step)
  function windAt(x, y, z = 0, out = null) {
    let u = wx.u, v = wx.v, w = 0;
    const g = air.grid;
    if (g && !(st.fake && st.fake.wind)) {
      const fx = (x - g.x0) / g.dx, fy = (y - g.y0) / g.dx;
      if (fx >= 0 && fy >= 0 && fx <= g.nx - 1 && fy <= g.ny - 1 && g.nx >= 2 && g.ny >= 2) {
        const i0 = Math.min(g.nx - 2, Math.floor(fx)), j0 = Math.min(g.ny - 2, Math.floor(fy)), a = fx - i0, b = fy - j0, k = j0 * g.nx + i0;
        u = bilin(g.u, k, g.nx, a, b); v = bilin(g.v, k, g.nx, a, b);
      }
    }
    const W = Math.hypot(u, v);
    if (W > 50) w = Math.max(w, (W - 50) * 0.55);
    const T = tornadoes();
    for (let i = 0; i < T.length; i++) {
      const t = T[i], d = Math.hypot(t.x - x, t.y - y), V = t.wind || EF_V[Math.max(0, t.ef || 0)];
      if (V >= 45 && d < 224) {
        const core = Math.max(0, 1 - d / 224);
        w = Math.max(w, (V - 35) * 0.75 * core * core);
      }
    }
    if (out) { out[0] = u; out[1] = v; out[2] = w; return out; }
    return [u, v, w];
  }
  // the trees' wind (render.js, world.js): the model's air at the camera
  function treeWind() {
    const W = Math.hypot(wx.u, wx.v) || 1;
    return { u: wx.u, v: wx.v, gust: Math.max(1, wx.gust / W) };
  }

  // the rain, snow and hail for Render.frame, and the sound
  function precipView(view) {
    const pc = probeOn(), pr = pc && Render.sample ? Render.sample(pc.p[0], pc.p[1]) : 0;   // (a probe's camera: the rain there)
    const H = st.vis && st.vis.hailstones === 'off' ? 0 : pc ? (wx.snow < 0.35 && Render.sampleHail ? Render.sampleHail(pc.p[0], pc.p[1]) : 0) : wx.hail;
    const I = Math.max(pc ? (pr > 0.03 ? Math.min(1, (Math.log10(pr) + 1.5) / 2) : 0) : wx.rainI, H);
    if (I < 0.01) return null;
    const sun = sunDir(), inside = st.spec ? specCab() : !st.foot && st.cam.mode !== 'chase';
    const nk = st.night ? st.night.dayK : 1, fl = flashAt(performance.now(), view.eye).amb[2];
    const L = (0.32 + 0.5 * Math.min(1, Math.max(0, sun[2]) * 2.2)) * (1 - 0.35 * I) * Math.max(0.06, nk) + 0.3 * Math.min(1, fl);
    // World wrapping must keep the same period through a rain/snow transition.
    return { n: I * (9000 * (1 - wx.snow) + 15000 * wx.snow), snow: wx.snow, hail: H, cube: 24,
             minD: inside ? 1.4 : 0.4, wind: pc ? (pc.last ? [pc.last.u, pc.last.v] : [0, 0]) : [wx.u, wx.v], camV: wx.camV,
             // drops catch the light: brighter than the murk; a cold blue-grey with Settings, Storm tint
             col: ((k) => [(0.25 + 0.62 * L) * (1 - 0.10 * k), (0.27 + 0.65 * L) * (1 - 0.01 * k), (0.30 + 0.68 * L) * (1 + 0.10 * k)])(
               Math.max(0, Math.min(2, Number.isFinite(+st.vis.stormTint) ? +st.vis.stormTint : 1))) };
  }
  // the towns' tornado sirens (sirens.js; Settings, Tornado sirens), heard from the view
  const sirensOn = () => st.vis.sirens !== 'off';
  function sirens(dt, view, rp) {
    if (!sirensOn()) { if (Sirens.state.heard.length || Sirens.state.sounding) { Sirens.off(); } Sound.sirens([]); return; }
    Sirens.setTowns(townList());
    const e = view.eye, r = st.run || {};
    Sound.sirens(Sirens.step(dt, { x: e[0], y: e[1], z: e[2], yaw: Math.atan2(view.target[1] - e[1], view.target[0] - e[0]), warnings: r.warnings, t: r.t,
      speed: rp ? +rp.speed || 1 : +r.speed || 1, paused: !!(rp && rp.paused), u: wx.u, v: wx.v }));
  }
  const NO_POLE = new Set([SURF.asphalt, SURF.wet, SURF.gravel, SURF.water, Wild.ROADS.snowroad, Wild.ROADS.ice]);
  function sirenFree(x, y) {                          // (where a siren's pole can stand: off the roads, the water, the buildings)
    for (const [a, b] of [[0, 0], [2.5, 0], [-2.5, 0], [0, 2.5], [0, -2.5]]) if (NO_POLE.has(surfAt(x + a, y + b).s)) return false;
    return !(detailed() && WorldLink.ready() && WorldLink.pushOut(x, y, 1.5));
  }
  function sound(dt) {
    if (st.spec || st.riding) { specSound(dt); return; }
    const c = st.car, cyl = { suv: 6, sedan: 4, truck: 8 }[c.kind] || 6;
    const slip = Math.max(0, ...c.wheels.map(w => (w.contact ? w.slip || 0 : 0)));
    const rough = Math.max(0, ...c.wheels.map(w => (w.surf && w.surf.rough ? w.surf.rough * 12 : 0)));
    Sound.update({ rpm: c.rpm, idle: c.spec.idle, redline: c.spec.redline, thr: (c.in && c.in.thr) || 0, cyl, speed: c.speed, slip,
                   rough: Math.min(1, rough), wind: Math.hypot(wx.u, wx.v), gust: wx.gust, tornado: wx.roar, rain: wx.rainI,
                   snow: wx.snow, hail: wx.hail, inside: !st.foot && st.cam.mode !== 'chase', vol: st.vis.vol === undefined ? 0.7 : st.vis.vol, dt });
  }

  const efOf = w => (w === null || w === undefined ? null : w < 38 ? 0 : w < 50 ? 1 : w < 61 ? 2 : w < 74 ? 3 : w < 89 ? 4 : 5);

  function weatherTier() {
    if (Net.local) return policy()?.tier || 0;
    // Back off even while the first slow sync is still outstanding.
    const wait = Net.st.pendingAt != null ? performance.now()-Net.st.pendingAt : Net.st.busy ? performance.now()-Net.st.last : 0;
    return Math.max(Net.st.tier || 0, wait > 350 ? 2 : wait > 150 ? 1 : 0);
  }
  function weatherGap(elapsed) {
    if (Net.local) return Math.max(policy()?.gap || VOL_MIN, Math.min(VOL_MAX, VOL_LOAD * elapsed));
    return Math.min(5000, Math.max([1000, 2500, 5000][weatherTier()], VOL_LOAD * elapsed));
  }
  // another run: nothing of the last one's clouds is kept, blended from or taken for up to date, and an answer still on its way is dropped
  let skyRun = 0;
  function skyReset() {
    skyRun++;
    Object.assign(st, { box: null, volT: null, volModelT: null, volNewAt: 0, volIv: 0, volAt: 0 });
    farSt.forEach((s, i) => { s.box = null; s.at = 0; Render.setFar(i, null); });
  }
  async function loadVolume(force) {
    const b0 = activeActor();
    if (st.volBusy || !b0 || (!force && document.hidden)) return;
    const x = b0.p[0] / 1000, y = b0.p[1] / 1000;
    let b = st.box;
    const asked = performance.now();                 // (3.4.8: a replay seek before this request: see below)
    const far = !b || Math.hypot(x - (b[0] + b[2]) / 2, y - (b[1] + b[3]) / 2) > RECENTRE_KM;
    if (!far && !force && performance.now() - st.volAt < Math.max(st.volGap || VOL_MIN, weatherGap(0))) return;
    if (far) { const h = BOX_KM / 2, tile = Net.local ? 1 : 10, cx = Math.round(x/tile)*tile, cy = Math.round(y/tile)*tile; b = [cx - h, cy - h, cx + h, cy + h]; }
    const t0 = performance.now();
    st.volBusy = true; st.volAt = t0;
    const run = skyRun;
    // wind=1: the model's wind and vortices too, so the blend carries the cloud along them (render.js MIX_FS)
    const q = `/api/volume?x0=${b[0]}&y0=${b[1]}&x1=${b[2]}&y1=${b[3]}&field=cloud&wind=1&adaptive=${weatherTier()}`;
    // the same box as the one shown: blend into the new volume over the time volumes take to come in (smoothed, and
    // a little longer), so the picture plays about one volume behind the newest and never stops between them
    // (render.js carries it on along the wind if the next is late)
    const same = !far && !!st.box && Render.head();
    const blendMs = () => {
      if (!same || !st.volNewAt) return 0;
      const gap = performance.now() - st.volNewAt;
      st.volIv = st.volIv ? st.volIv + (gap - st.volIv) * 0.35 : gap;
      return Math.max(BLEND_MIN, Math.min(BLEND_MAX, 1.15 * st.volIv));
    };
    try {
      let r = null;
      if (st.run && st.run.status === 'running') {
        try {
          // since=: the server answers 204 while the model has not moved on from the volume shown
          const since = same && st.volModelT !== null && st.volModelT !== undefined ? `&since=${st.volModelT}` : '';
          r = await (st.run.testdrive ? api : skyRequest)(q + since);
          st.volT = null;
        } catch (e) { r = null; }
        if (r && r.status === 204) {
          st.volGap = weatherGap(performance.now() - t0);
          st.volBusy = false;
          return;
        }
        if (r) {
          const timing = r.headers.get('Server-Timing') || '';
          const ms = key => Math.round(parseFloat(timing.split(key + ';dur=')[1]) || 0);
          st.skyTiming = timing ? {lock:ms('lock'), sample:ms('sample'), wait:ms('wait')} : null;
          const mt = parseFloat(r.headers.get('X-Model-Time'));
          st.volModelT = Number.isFinite(mt) ? mt : null;
        }
      }
      if (!r) {
        st.volModelT = null;
        // a stopped run (or none of its fields in the box yet): the newest 3-D snapshot it saved
        const tt = await getJSON('/api/volume/times');
        if (!tt.times || !tt.times.length) throw new Error('no 3-D snapshots saved in this run');
        const t = tt.times[tt.times.length - 1];
        if (!far && !force && st.volT === t && st.box) { st.volBusy = false; return; }
        r = await skyRequest(`${q}&t=${t}`);
        st.volT = t;
      }
      const buf = await r.arrayBuffer();
      if (run !== skyRun) { st.volT = st.volModelT = null; st.volBusy = false; return; }
      Render.setVolume(b, buf, st.seekAt && asked >= st.seekAt ? 0 : blendMs());   // (a seek: no blend across it)
      st.volNewAt = performance.now();
      // 3.4.8: the first volume asked for after a replay seek is the new time's: no cloud history across its crossfade
      if (st.seekAt && asked >= st.seekAt) { st.seekAt = 0; camCut('replay volume'); }
      st.box = b; st.volErr = ''; st.noStorm = false;
    } catch (e) {
      if (run !== skyRun) { st.volT = st.volModelT = null; st.volBusy = false; return; }
      st.volErr = st.noStorm && !far ? '' : e.message;
      // no storm in the box (none in the run yet, or far from them): an empty sky over it, so the ground and the car
      // are drawn anyway; the storm comes in when a fetch first finds it
      if (!Render.head() || far || st.waitGround) { Render.setVolume(b, emptyVolume(b), 0); st.box = b; st.volErr = ''; st.noStorm = true; }
    }
    if (st.waitGround && st.box === b) groundIn();
    st.volGap = weatherGap(performance.now() - t0);
    st.volBusy = false;
  }

  // ---------------------------------------------------------------- the far cloud (render.js setFar)
  // Past the box: two coarse volumes round the car out to where the haze has it all (3x the visibility, FAR_MAX_KM
  // at most) -- the nearer out to FAR_NEAR_KM on a ~1.25 km grid, the wider beyond on a coarser one -- fetched one at
  // a time every FAR_EVERY ms each, re-centred when the car has gone an eighth of one's width, each blended into
  // over the time to the next
  const FAR_EVERY = [15000, 30000], FAR_NEAR_KM = 160, FAR_MAX_KM = 600;
  const FAR_BLEND = 3000;                      // ms: a far storm barely moves in 15 s; a short blend, then no more mixing
  const farSt = [{ at: 0, box: null }, { at: 0, box: null }];
  let farBusy = false;
  function farTiers() {
    const R = Math.min(FAR_MAX_KM, 3 * (st.vis.haze || 180));
    // grids sized for a laptop's GPU too (the light pass and the blend run over every point): ~1.7 km and ~4-7 km cells
    return [R > BOX_KM / 2 + 5 ? { half: Math.min(R, FAR_NEAR_KM), side: 192, nz: 36 } : null,
            R > FAR_NEAR_KM + 10 ? { half: R, side: 160, nz: 24 } : null];
  }
  async function loadFar() {
    const b0 = activeActor();
    if (farBusy || !b0 || !st.run || document.hidden) return;
    const budget = policy();
    if (budget && (st.volBusy || budget.starting)) return;
    if (!Net.local && st.vis.far !== 'off' && (st.volBusy || weatherTier() === 2 ||
        (weatherTier() && Net.st.busy))) return;
    const on = st.vis.far !== 'off', tiers = farTiers(), x = b0.p[0] / 1000, y = b0.p[1] / 1000;
    for (let i = 0; i < 2; i++) {
      const T = tiers[i], s = farSt[i];
      if (!on || !T) {
        if (s.box) { Render.setFar(i, null); s.box = null; }
        continue;
      }
      const step = T.half / 8, cx = Math.round(x / step) * step, cy = Math.round(y / step) * step;
      const b = [cx - T.half, cy - T.half, cx + T.half, cy + T.half];
      const moved = !s.box || b.some((v, k) => Math.abs(v - s.box[k]) > 1e-6);
      if (!moved && performance.now() - s.at < FAR_EVERY[i] * (1 + (budget?.tier || 0))) continue;
      farBusy = true;
      const run = skyRun;
      try {
        let q = `/api/volume?x0=${b[0]}&y0=${b[1]}&x1=${b[2]}&y1=${b[3]}&field=cloud&far=1&adaptive=${weatherTier()}&side=${T.side}&nz=${T.nz}`;
        if (st.run.status !== 'running') {
          // a stopped run: its newest 3-D snapshot, as the box's
          if (st.volT === null || st.volT === undefined) throw new Error('no snapshot');
          q += `&t=${st.volT}`;
        }
        const r = await (st.run.testdrive ? api : skyRequest)(q);
        if (r.status === 204) { farBusy = false; continue; }
        const buf = await r.arrayBuffer();
        if (run !== skyRun) { farBusy = false; return; }
        Render.setFar(i, buf, s.box ? FAR_BLEND : 0);
      } catch (e) {
        if (run !== skyRun) { farBusy = false; return; }
        Render.setFar(i, null);                 // no storm patch out there (or none yet)
      }
      s.box = b; s.at = performance.now();
      farBusy = false;
      return;                                   // one a call
    }
  }

  // a cloud volume with nothing in it over box b (km), in the server's format (volume.py extract)
  function emptyVolume(b) {
    const n = 4, head = new TextEncoder().encode(JSON.stringify({
      field: 'cloud', units: 'log10 g/kg', nx: n, ny: n, nz: n, box: b.map(v => v * 1000), ztop: 18000, scale: 40, offset: 121,
      channels: 2, ground: false, insets: [] }));
    const buf = new Uint8Array(4 + head.length + n * n * n * 2);
    new DataView(buf.buffer).setUint32(0, head.length, true);
    buf.set(head, 4);
    return buf.buffer;
  }

  // ---------------------------------------------------------------- the car
  function place(x, y, yawHint) {
    const n = Roads.nearest(x, y, 6, 3000) || Roads.nearest(x, y, 7, 15000);
    let px = x, py = y, yaw = yawHint || 0;
    if (n) {
      px = n.x; py = n.y; yaw = n.yaw;
      const d = Math.atan2(Math.sin(yawHint - yaw), Math.cos(yawHint - yaw));
      if (Math.abs(d) > Math.PI / 2) yaw += Math.PI;
      // keep right: half a lane off the middle on two-way roads
      if (n.cls >= 2) { const o = Roads.HALF[n.cls] * 0.45; px += Math.sin(yaw) * o; py -= Math.cos(yaw) * o; }
    }
    st.car.reset(px, py, yaw);
    camCut('respawn'); st.cam.yaw = yaw; st.cam.eye = null;
    return !!n;
  }

  // Play to the first frame: the start panel stays up with what is being waited for (and for how long) instead of a
  // black screen -- a request the model's lock holds waits out a whole model step, seconds to minutes with a tornado
  // zoom's nests, a new run's first steps or a big domain (the user: "sometimes it takes minutes", 2026-11-10)
  let stageT = 0, stageTimer = null;
  function stage(m) {
    const t0 = stageT = performance.now();
    clearInterval(stageTimer);
    const show = () => {
      const s = (performance.now() - t0) / 1000;
      $('startMsg').textContent = `${m}${s >= 1.5 ? ` (${Math.round(s)} s)` : ''}` +
        (s > 8 ? ' -- the model is in the middle of a long step and answers after it' : '');
    };
    show();
    stageTimer = m ? setInterval(show, 500) : null;
  }
  // a run with terrain: drawn at once under an empty sky over flat ground, the car held (no physics, no roads or
  // buildings fetched: they sit on the model's ground) until the first volume brings the model's ground in
  function groundIn() {
    st.waitGround = false;
    const h = st.spawnHint;
    if (h && !st.spec) st.car.reset(h.x, h.y, 0);
    camCut('ground in'); st.cam.eye = null;
    WorldLink.moved();                        // the detailed map's height offset taken again, on the real ground
    say(st.spawnHint && st.spawnHint.what ? `Heading for ${st.spawnHint.what}: loading the roads…` : 'Loading the roads…', 3000);
  }

  // the car (carphys.js) at (x, y): a driver's, or a spectator's placeholder (never stepped, drawn, collided or sent:
  // what a stray read of st.car finds; Start driving makes a new one)
  function makeCar(x, y, yaw) {
    st.car = new CarPhys.Car(st.kind, ground);
    // what the car's body runs into (carphys.js: its points pushed out of walls and trunks): the gas stations, then
    // what is drawn -- the detailed map's buildings, trunks, posts and fences once it is in round the car, else
    // chase mode's own buildings and trees (hidden under the detailed map, so not hit there)
    const otherCarSolid = (x, y, z) => {
      for (const o of st.lastOthers || []) {
        if (o.pas) continue;                            // (a passenger's own car is not there: not drawn, not hit)
        const hit = st.car.probeOtherCar(x, y, z, o);
        if (hit) return hit;
      }
      return null;
    };
    st.car.solid = (x, y, z) => Stations.solid(x, y, z)
      || otherCarSolid(x, y, z)
      || (detailed() && WorldLink.ready() ? WorldLink.solid(x, y, z, st.car.v) : Scenery.solid(x, y, z));
    st.car.windAt = windAt;     // the model's wind at the car, every physics step
    st.car.reset(x, y, yaw);
  }

  async function start() {
    const spec = st.role === 'spectate';               // Drive / Spectate on the start panel
    st.name = ($('name').value || 'Chaser').slice(0, 20);
    st.kind = $('vehicle').value;
    st.color = hexRgb($('color').value);
    try { localStorage.setItem('chase.name', st.name); localStorage.setItem('chase.kind', st.kind); localStorage.setItem('chase.color', $('color').value); localStorage.setItem('chase.role', st.role); } catch (e) { /* private */ }
    $('go').disabled = true; stage(Net.local ? 'Starting…' : 'Joining…');
    try { Sound.start(); } catch (e) { console.warn('chase sound:', e); }       // on the click: browsers want a gesture
    if (!spec && Probes.isProbe(st.kind)) Probes.get(st.kind, 1);  // kick off fast LOD1 immediately on click
    // (joined already: a start again after 'No run', the role switched on the host if it changed meanwhile)
    const joinTask = !Net.st.joined
      ? Net.join(st.name, st.kind, st.color, $('code').value.trim(), { spectate: spec }).catch(e => {
          if (Net.local && /^404|^unknown/.test(e.message)) { Net.st.err = 'restart the viewer for multiplayer and buildings'; Net.st.spectating = spec; return null; }
          throw e;
        })
      : Net.st.spectating !== spec ? Net.setRole(spec) : Promise.resolve();
    // (a friend's page may read the run only once it has joined: asked before that, the first click found "No run")
    const pollTask = st.run && st.run.run_id ? (poll(), Promise.resolve()) : Net.local ? poll() : joinTask.then(poll);
    try { await Promise.all([joinTask, pollTask]); }
    catch (e) { $('go').disabled = false; stage(''); $('startMsg').textContent = `Could not join: ${e.message}`; return; }
    if (Net.local) Net.hostStatus();
    if (!st.run || st.run.status === 'none' || !st.run.run_id) { stage(''); $('startMsg').textContent = 'No run: start one in the viewer first.'; $('go').disabled = false; return; }
    stage('');
    $('start').classList.add('hidden');
    if ($('chatBox')) $('chatBox').classList.remove('hidden');
    st.started = true;
    // no storm yet: a drive anyway, from the middle of the run's map (or a spot picked on it)
    const s = storm() || { x: 0, y: 0, v: [10, 5], what: 'the open road', none: true };
    let sx, sy;
    if (spec) {
      // watching: a free camera 250 m up, 8 km ahead of the storm and looking at it (nothing waits for the roads);
      // the first chaser to come in with the syncs is picked by itself (specTargets)
      [sx, sy] = s.none ? [0, 0] : startNear(s, 8000);
      makeCar(sx, sy, 0);
      st.spec = specState(sx, sy);
      st.spec.free.p[2] = surfAt(sx, sy).h + 250;
      camCut('start'); Object.assign(st.cam, { yaw: s.none ? 0 : Math.atan2(s.y - sy, s.x - sx), look: 0, pitch: 0.06, eye: null });
      say(s.none ? 'Spectating · no storm in the run yet · free camera (C) · [,] [.] to watch a chaser'
                 : `Spectating · free camera ahead of ${s.what} · [,] [.] to watch a chaser · C: camera`, 5000);
    } else {
      // where to start: ahead of the storm on its inflow side (12 km, or 4 km: close), or a spot picked on the map
      const mode = $('spawn').value;
      try { localStorage.setItem('chase.spawn', mode); } catch (e) { /* private */ }
      [sx, sy] = s.none ? [0, 0] : startNear(s, mode === 'close' ? 4000 : 12000);
      if (mode === 'pick') {
        const p = await openPicker('Click where you want to start · wheel: zoom · drag: pan');
        if (Array.isArray(p)) [sx, sy] = p;
      }
      makeCar(sx, sy, 0);
      st.spawnHint = { x: sx, y: sy, yaw: Math.atan2(s.y - sy, s.x - sx), what: s.what };
      say(s.none ? 'No storm in the run yet: a drive anyway (the storm comes in when one forms)…' : `Heading for ${s.what}: loading the storm and the roads…`, 4000);
    }
    st.extraCars = remoteCars; st.extraMap = remoteMap;
    // on flat ground: driving at once under an empty sky over the box, the storm coming in when its volume does
    // (it is made under the model's lock, so the start waited out a whole model step -- seconds with a tornado
    // zoom's nests -- before the first frame); with terrain the car waits for the model's ground under it
    // with terrain the car is held until the model's ground comes in with the first volume (groundIn), the scene
    // drawn meanwhile
    const h = BOX_KM / 2, cx = Math.round(sx / 1000), cy = Math.round(sy / 1000), eb = [cx - h, cy - h, cx + h, cy + h];
    Render.setVolume(eb, emptyVolume(eb), 0);
    st.waitGround = false; st.waitT = performance.now();
    loadVolume(true);
    st.last = st.physicsAt = performance.now();
    setInterval(physicsClock, 1000/120);
    requestAnimationFrame(tick);
    setInterval(poll, 4000);
    setInterval(pollTargets, TARGETS_EVERY);
    setInterval(pollAir, AIR_EVERY);
    setInterval(pollProbes, 1000);
    // the streaming (network) on its own clock, not the frames'
    const stream = () => {
      if (document.hidden && !st.waitGround) return;
      const c = activeActor();                  // (a spectator: what it watches, or its camera's point)
      if (st.waitGround) {
        if (!st.volBusy) loadVolume(true);
        say(`Loading the storm and the model's ground… ${Math.round((performance.now() - st.waitT) / 1000)} s${performance.now() - st.waitT > 8000 ? ' (the model is in a long step)' : ''}`, 1500);
        return;
      }
      Roads.update(c.p[0], c.p[1], Render.terrain, () => Render.setRoads(Roads.state.mesh, Roads.state.origin));
      loadVolume(false);
      Scenery.updateBuildings(c.p[0], c.p[1], Render.terrain, () => Render.setBuildings(Scenery.state.bMesh, Scenery.state.bOrigin));
      Stations.update(c.p[0], c.p[1]);
      if (lightningOn()) Lightning.poll(c.p[0], c.p[1]);
      Damage.poll(c.p[0], c.p[1]);
      const wl = detailed() && WorldLink.ready();
      // (the buildings rebuilt without the stations' own only when which stations stand changed: a mesh rebuilt for
      // the other map's ground covers the same ground)
      if (Stations.near(c.p[0], c.p[1], stationGround, wl ? 'world' : 'basic')) {
        const sk = Stations.state && Stations.state.built ? [...Stations.state.built.keys()].sort().join(',') : null;
        if (sk === null || sk !== st.skipKey) { st.skipKey = sk; Scenery.setSkip(Stations.covers); }
      }
      const me = activeActor();
      if (Scenery.damageUpdate(me.p[0], me.p[1])) Render.setBuildings(Scenery.state.bMesh, Scenery.state.bOrigin);
      if (wl) WorldLink.damage(me.p[0], me.p[1]);
      if (Lights.update(me.p[0], me.p[1], (x, y) => surfAt(x, y).h)) Render.setLamps(Lights.state.inst, Lights.state.origin);
      Stations.follow(me.p[0], me.p[1]);
      if (Stations.route.arrived && !st.arriveSaid) {
        st.arriveSaid = true;
        const d = Stations.route.dest;
        say(`Arrived at ${d ? d.name : 'the gas station'}${st.foot ? '' : ' · F to get out and walk into the store'}`, 6000);
        Stations.clear();
      }
    };
    stream();
    if (Net.local) setInterval(() => { if (Net.st.hosting) Net.hostStatus(); }, 5000);
    setInterval(stream, 500);
    setInterval(() => { if (!st.waitGround) loadFar(); }, 1000);
    // the car to the others on its own clock: it keeps going while this tab is in the background (a spectator: no
    // car, only whom it watches, every sync: the host forgets it otherwise)
    setInterval(() => {
      if (st.spec) { Net.tick(null, { watch: st.spec.mode === 'follow' ? st.spec.target : null, name: st.name }); return; }
      if (!st.car) return;
      const c = st.car, f = st.foot;
      if (!carFar()) st.carHg = c.p[2] - surfAt(c.p[0], c.p[1]).h;          // (far from it: its ground is not loaded)
      const hg = st.carHg;
      const r2 = v => Math.round(v * 100) / 100;
      const fs = !st.riding && f ? [f.p[0], f.p[1], f.p[2] - surfAt(f.p[0], f.p[1]).h, f.yaw, f.phase % 1000, f.gait, f.down, f.lean, f.leanDir || 0, f.air ? 1 : 0, f.speed].map(r2) : null;
      const nt = st.night || { dayK: 1 };
      const W = Math.hypot(wx.u, wx.v), wdir = (Math.atan2(-wx.u, -wx.v) * 180 / Math.PI + 360) % 360;
      const wxArr = [r2(W), r2(Math.max(wx.gust, W)), Math.round(wdir), wx.t !== null ? r2(wx.t) : null, wx.td !== null ? r2(wx.td) : null, air.now && Number.isFinite(air.now.p) ? r2(air.now.p) : null];
      Net.tick(c, { name: st.name, kind: st.kind, color: st.color, hg, f: fs, pas: st.riding || null, wx: wxArr,
                    lb: Probes.isProbe(c.kind) && st.lightBar, sc: scoreOn() ? Score.net() : null,
                    hl: st.lights === 'on' || (st.lights !== 'off' && (nt.dayK < 0.6 || wx.rainI > 0.5)) });
    }, 50);
  }

  // the ground a gas station is built on (stations.js): the detailed map's, or the model's terrain (NaN: not loaded)
  function stationGround(x, y) {
    if (detailed() && WorldLink.ready()) { const g = WorldLink.ground(x, y); return g ? g.h : NaN; }
    return Render.terrain(x, y);
  }
  // Measures how much a tornado at (x, y) with radius r (m) is currently hitting: buildings, trees/woods, crops/fences.
  // Asked every frame for each tornado and for each newly damaged cell: kept a quarter of a second per (10 m, 10 m, r)
  const HIT_MS = 250, hitCache = new Map(), PROBE = [[0, 0], [0.55, 0], [-0.55, 0], [0, 0.55], [0, -0.55]];
  function tornadoHitProbe(x, y, r) {
    const now = performance.now(), ck = `${Math.round(x / 10)},${Math.round(y / 10)},${Math.round(r)}`, hc = hitCache.get(ck);
    if (hc && now - hc.t < HIT_MS) return hc.v;
    if (hitCache.size > 64) for (const [k, e] of hitCache) if (now - e.t >= HIT_MS) hitCache.delete(k);
    const v = hitProbe(x, y, r);
    hitCache.set(ck, { t: now, v });
    return v;
  }
  function hitProbe(x, y, r) {
    let bld = 0, tree = 0, crop = 0;
    // 1. Check loaded Scenery buildings & tree trunks within the vortex footprint (scenery.js near(): its grid of
    // them; else a scan of every footprint and a sample of every other trunk cell)
    if (window.Scenery && typeof Scenery.near === 'function') {
      const nb = Scenery.near(x, y, r);
      if (nb) { bld += 0.38 * (nb.bld || 0); tree += 0.015 * (nb.trunk || 0); }   // (0.06 a trunk in a quarter of the cells)
    } else if (window.Scenery && Scenery.state) {
      const S = Scenery.state;
      if (S.polys && S.polys.length && S.bOrigin) {
        const lx = x - S.bOrigin[0], ly = y - S.bOrigin[1], r2 = r + 35;
        if (Math.abs(lx) < 6000 && Math.abs(ly) < 6000) {
          for (const b of S.polys) {
            const cx = (b.x0 + b.x1) * 0.5, cy = (b.y0 + b.y1) * 0.5;
            if (Math.abs(cx - lx) < r2 && Math.abs(cy - ly) < r2 && Math.hypot(cx - lx, cy - ly) <= r2) bld += 0.38;
          }
        }
      }
      if (S.trunks && S.trunks.size) {
        const ci = Math.floor(x / 8), cj = Math.floor(y / 8), cr = Math.min(8, Math.ceil(r / 8));
        for (let di = -cr; di <= cr; di += 2) for (let dj = -cr; dj <= cr; dj += 2) {
          const l = S.trunks.get((ci + di) * 73856093 ^ (cj + dj) * 19349663);     // (scenery.js key())
          if (l) tree += l.length * 0.06;
        }
      }
    }
    // 2. Sample land cover & Detailed Map (WorldLink) across 5 points in the tornado footprint
    const useWL = detailed() && WorldLink.ready();
    for (let i = 0; i < PROBE.length; i++) {
      const px = x + PROBE[i][0] * r, py = y + PROBE[i][1] * r;
      if (useWL) {
        const g = WorldLink.ground(px, py);
        if (g) {
          if (g.land === 'urban') bld += 0.35;
          else if (g.land === 'forest') tree += 0.26;
          else if (g.land === 'crop field') crop += 0.14;
          else if (g.land === 'grass' || g.land === 'bare soil') crop += 0.06;
          if (g.road) { bld += 0.05; crop += 0.04; }
          continue;
        }
      }
      const lc = Land.coverAt(px / 1000, py / 1000);
      if (lc === 50) bld += 0.35;
      else if (lc === 10 || lc === 95) tree += 0.25;
      else if (lc === 40) crop += 0.14;
      else if (lc === 20 || lc === 30 || lc === 60 || lc === 100) crop += 0.06;
    }
    bld = Math.min(2.2, bld);
    tree = Math.min(1.5, tree);
    crop = Math.min(0.8, crop);
    const score = Math.min(2.5, bld * 1.15 + tree * 0.75 + crop * 0.35);
    return { score, bld: Math.max(0.01, bld), tree: Math.max(0.01, tree), crop: Math.max(0.02, crop) };
  }
  // the dust the model's wind raises round you: past ~8 m/s off bare fields, crops and gravel (less off grass and
  // lawns, little off woods, none off wet ground or water); and in a tornado's or a downburst's winds off anything
  const DUSTY = { bare: 1, crops: 0.85, gravel: 0.8, verge: 0.4, grass: 0.35, town: 0.45, asphalt: 0.25, wet: 0.05, wood: 0.12, marsh: 0.05, water: 0, mud: 0.05 };
  function dustView(view, night) {
    const snow = Wild.S.snow;
    if (snow) {                                        // blowing snow, in dust's place
      const k = Math.min(1, snow.blow / 8), L = 0.1 + 0.85 * night.dayK, me = activeActor();
      return k < 0.02 ? null : { k: 0.75 * k, gz: surfAt(me.p[0], me.p[1]).h, wind: [wx.u, wx.v], col: [0.86 * L, 0.89 * L, 0.93 * L] };
    }
    const me = activeActor(), sf = surfAt(me.p[0], me.p[1]);
    const name = Object.keys(SURF).find(k => SURF[k] === sf.s) || 'grass';
    const W = Math.hypot(wx.u, wx.v), dry = 1 - 0.85 * Math.min(1, st.wet * 1.2 + wx.rainI);
    // (kept subtle, the user 2026-11-10: from ~12 m/s, 55% as thick; the tornado's own dust cloud is the
    // cloud pass's, render.js DUST_GLSL)
    const lift = Math.max(0, Math.min(1, (W - 12) / 20)) * (DUSTY[name] === undefined ? 0.3 : DUSTY[name]) * dry;
    const tor = Math.max(0, Math.min(1, (wx.gust - 38) / 30));
    // and on a dryline's dry side, blowing dust off the ground in its gusty, dry wind (wx.dust)
    const blow = wx.dust * Math.max(0.35, DUSTY[name] === undefined ? 0.5 : DUSTY[name]) * dry;
    const k = 0.55 * Math.max(lift, tor, 1.4 * blow);
    if (k < 0.01) return null;
    const L = 0.18 + 0.72 * night.dayK + Math.min(0.5, (flashAt(performance.now(), view.eye).amb[0]) * 0.3);
    return { k, gz: sf.h, wind: [wx.u, wx.v], col: [0.52 * L, 0.45 * L, 0.35 * L] };
  }
  // O: the way to the nearest gas station, on and off
  function toggleRoute() {
    if (st.spec) { specNoCar(); return; }
    const on = Stations.toggle();
    st.arriveSaid = false;
    if (on) { const c = st.foot || st.car; Stations.follow(c.p[0], c.p[1]); }
    say(on ? (Stations.route.pts ? `Route to ${Stations.route.dest.name}: ${fmtDist(Stations.route.len)}` : 'Finding the nearest gas station…') : 'Route off', 2500);
  }
  const fmtDist = m => (st.units === 'mph' ? (m < 400 ? `${Math.round(m * 3.281 / 10) * 10} ft` : `${(m / 1609.34).toFixed(1)} mi`) : (m < 1000 ? `${Math.round(m / 10) * 10} m` : `${(m / 1000).toFixed(1)} km`));

  // ---------------------------------------------------------------- on foot & riding as passenger (walker.js)
  // F: out of the car by the driver's door (stopped or nearly), and back in when close to yours OR into another player's car as passenger!
  function rideIn(other) {
    if (!other) return;
    if (!st.spawned && !st.spec) { say('Your car is still being placed on a road: ride along once it is there', 2500); return; }
    if (other.pas) { say(`${other.name} is a passenger: ride along with the driver`, 2500); return; }
    const from = activeActor().p;
    st.riding = other.id; st.at = other.p;
    st.foot = null;
    const M = CarPhys.qmat(other.q || [0, 0, 0, 1]), yaw = Math.atan2(M[0][1], M[0][0]);
    if (Math.hypot(other.p[0] - from[0], other.p[1] - from[1]) > 5000) farJump();
    camCut('ride along'); Object.assign(st.cam, { yaw, look: 0, pitch: 0, eye: null });
    say(`Riding as passenger with ${other.name} · C: switch view (passenger seat / chase / hood) · F: get out`, 5000);
  }
  function toggleFoot() {
    probeLeave();
    const c = st.car;
    if (!c || !st.spawned || st.spec) return;
    if (st.riding) {
      const host = ridingCar(), far = carFar();
      st.riding = null;
      if (host && Math.hypot(host.v ? host.v[0] : 0, host.v ? host.v[1] : 0) <= 5) {
        const S = CarPhys.SPECS[host.kind] || c.spec, M = CarPhys.qmat(host.q || [0, 0, 0, 1]);
        const a = S.cgFront, xF = a + (S.dims[0] - S.wheelbase) / 2, yaw = Math.atan2(M[0][1], M[0][0]);
        const door = CarPhys.toWorld(M, [xF - 2.3, -(S.dims[1] / 2 + 0.7), 0]).map((v, i) => v + host.p[i]);
        st.foot = new Walker.Person(door[0], door[1], ground(door[0], door[1]).h, yaw - Math.PI / 2);
        st.footCtl = { dir: [0, 0], run: false, jump: false };
        camCut('on foot'); Object.assign(st.cam, { yaw, look: 0, pitch: 0, eye: null });
        say(`Got out of ${host.name}'s vehicle (on foot)`, 2500);
      } else if (far) teleport(c.p[0], c.p[1]);           // (back to your car: its roads are to come in again)
      else {
        camCut('on foot'); Object.assign(st.cam, { yaw: c.yaw, look: 0, pitch: 0, eye: null });
        say('Back in your car', 1500);
      }
      return;
    }
    if (!st.foot) {
      if (c.speed > 2.5) { say('Stop the car to get out', 1500); return; }
      const S = c.spec, a = S.cgFront, xF = a + (S.dims[0] - S.wheelbase) / 2;
      const door = CarPhys.toWorld(c.matrix, [xF - 2.3, S.dims[1] / 2 + 0.6, 0]).map((v, i) => v + c.p[i]);
      st.foot = new Walker.Person(door[0], door[1], ground(door[0], door[1]).h, c.yaw + Math.PI / 2);
      st.footCtl = { dir: [0, 0], run: false, jump: false };
      camCut('on foot'); Object.assign(st.cam, { yaw: c.yaw, look: 0, pitch: 0, eye: null });
      say('On foot: W A S D walk · Shift run · Space jump · F near any car to get in (or ride as passenger)', 6000);
    } else {
      const f = st.foot, dOwn = Math.hypot(f.p[0] - c.p[0], f.p[1] - c.p[1]);
      let nearOther = null, dBest = 6.5;
      for (const o of st.lastOthers || []) {
        if (!o.p || o.pas) continue;
        const d = Math.hypot(f.p[0] - o.p[0], f.p[1] - o.p[1]);
        if (d < dBest) { dBest = d; nearOther = o; }
      }
      if (nearOther && (dBest < dOwn || dOwn > c.spec.dims[0] / 2 + 2)) {
        rideIn(nearOther);
        return;
      }
      if (dOwn > c.spec.dims[0] / 2 + 2) {
        if (carFar()) { st.foot = null; teleport(c.p[0], c.p[1]); return; }      // (out of a ride, too far to walk)
        say('Walk up to your car (or another chaser’s car) to get in', 1800);
        return;
      }
      st.foot = null;
      camCut('into car'); Object.assign(st.cam, { yaw: c.yaw, look: 0, pitch: 0, eye: null });
      say('Back in the car', 1200);
    }
  }
  // ---------------------------------------------------------------- field probes (fieldprobes.js)
  // st.probeCam: the probe whose camera you look through (0: your own view); probeView: your own view's camera, kept
  let probeView = null;
  const probeOn = () => (!st.spec && st.probeCam ? FieldProbes.get(st.probeCam) : null);
  // the first-person views' mouse and wheel: the hood, driver and on-foot eyes, and a probe's camera
  const fpView = () => st.cam.mode !== 'chase' || !!probeOn();
  function probeLeave() {
    if (!st.probeCam) return;
    st.probeCam = 0;
    if (probeView && !st.spec) Object.assign(st.cam, probeView, { look: 0, eye: null });
    probeView = null;
  }
  function probeNext() {
    if (!st.car || !st.spawned) return;
    const L = FieldProbes.state.list, id = FieldProbes.after(st.probeCam);
    if (!L.length) { say(`No probes out: ${keyLabel('Digit2')} puts one down`, 2000); return; }
    if (!id) { probeLeave(); say('Your own view', 1200); return; }
    if (!st.probeCam) { const c = st.cam; probeView = { mode: c.mode, yaw: c.yaw, pitch: c.pitch, zoom: c.zoom, zoomT: c.zoomT, dist: c.dist }; }
    st.probeCam = id; FieldProbes.get(id).aim = null;
    Object.assign(st.cam, { mode: 'chase', look: 0, pitch: 0, eye: null, zoom: 1, zoomT: 1 });
    say(`Probe ${id} camera · ${keyLabel('Digit3')}: next · ${keyLabel('KeyC')}: your own view`, 2500);
  }
  function probeKey() {
    const c = st.car, f = st.foot;
    if (!c || !st.spawned || st.waitGround) return;
    if (probeOn()) { say(`Leave the probe camera first (${keyLabel('KeyC')})`, 1800); return; }
    if (st.riding) { say('Get out to put a probe down', 1800); return; }
    if (f ? f.air || f.down > 0 : c.speed > 2.5) { say(f ? 'Not while you are off your feet' : 'Stop the car to put a probe down', 1800); return; }
    // on foot: a step in front of you, or the nearest clear side (out of the car, you face it); from the car: behind it
    const S = c.spec, back = S.wheelbase - S.cgFront + (S.dims[0] - S.wheelbase) / 2 + 1, yaw = f ? f.yaw : c.yaw;
    const inCar = (x, y) => {
      const M = c.matrix, dx = x - c.p[0], dy = y - c.p[1], bx = dx * M[0][0] + dy * M[0][1], by = dx * M[1][0] + dy * M[1][1];
      return bx < back && -bx < back && Math.abs(by) < S.dims[1] / 2 + 0.5;
    };
    const round = [0, 0.8, -0.8, 1.6, -1.6, 2.4, -2.4, Math.PI].map(a => [f ? f.p[0] + Math.cos(yaw + a) * 0.9 : 0, f ? f.p[1] + Math.sin(yaw + a) * 0.9 : 0]);
    const at = f ? round.find(q => !inCar(q[0], q[1]) && !footPush(q[0], q[1], 0.45)) || round[0] : [c.p[0] - Math.cos(yaw) * back, c.p[1] - Math.sin(yaw) * back];
    const near = FieldProbes.nearest(at[0], at[1]);
    if (near) { FieldProbes.pickup(near.id); say(`Probe ${near.id} picked up`, 1500); return; }
    if (f && (inCar(at[0], at[1]) || footPush(at[0], at[1], 0.45))) { say('No room for a probe here', 1500); return; }
    const p = FieldProbes.drop(at[0], at[1], surfAt(at[0], at[1]).h, yaw);
    if (!p) { say(`All ${FieldProbes.MAX} probes are out: pick one up first`, 2500); return; }
    say(`Probe ${p.id} is down and recording · ${keyLabel('Digit3')}: its camera · ${keyLabel('Digit2')} beside it: pick it up`, 4000);
    pollProbes();
  }
  // the probes on the ground as it is now: its height there changes with the map's tiles, which come and go with the car
  function probeGround() {
    for (const p of FieldProbes.state.list) { const h = surfAt(p.p[0], p.p[1]).h; if (isFinite(h)) p.p[2] = h; }
  }
  function probeCamera(dt, p) {
    let tor = null, d0 = 40000;
    for (const t of tornadoes()) { const d = Math.hypot(t.x - p.p[0], t.y - p.p[1]); if (d < d0) { d0 = d; tor = t; } }
    const v = FieldProbes.camera(p, st.cam, dt, tor, stepZoom(dt));
    st.cam.eye = v.eye;
    return v;
  }
  // over the view: each probe's name where it lies, and through a camera, what that probe measures
  function probeHud(g, W, project, fr) {
    const on = probeOn(), me = st.foot || st.car;
    if (fr) for (const p of FieldProbes.state.list) {
      if (p === on) continue;
      const s = project(fr.VP, fr.G, [p.p[0], p.p[1], p.p[2] + 1.3]), d = Math.hypot(p.p[0] - me.p[0], p.p[1] - me.p[1]);
      if (!s || s[0] < 0 || s[0] > W || s[1] < 0 || (!on && d > 5000)) continue;
      const label = on ? `Probe ${p.id}` : `Probe ${p.id} · ${d < 1000 ? Math.round(d) + ' m' : (d / 1000).toFixed(1) + ' km'}`;
      g.font = '600 12px Segoe UI'; g.textAlign = 'center';
      const w = g.measureText(label).width + 12;
      g.fillStyle = 'rgba(8,12,18,.55)'; roundRect(g, s[0] - w / 2, s[1] - 18, w, 19, 6); g.fill();
      g.fillStyle = '#ffb27a'; g.fillText(label, s[0], s[1] - 4);
    }
    if (!on) return;
    const d = Math.hypot(on.p[0] - me.p[0], on.p[1] - me.p[1]), a = `PROBE ${on.id} CAMERA · ${d < 1000 ? Math.round(d) + ' m' : (d / 1000).toFixed(1) + ' km'} from you`, b = FieldProbes.line(on, st.units);
    g.textAlign = 'center'; g.font = '600 14px Segoe UI';
    const w = Math.max(g.measureText(a).width, g.measureText(b).width) + 28, y = 64;
    g.fillStyle = 'rgba(8,12,18,.72)'; roundRect(g, W / 2 - w / 2, y, w, 48, 9); g.fill();
    g.fillStyle = '#ffb27a'; g.fillText(a, W / 2, y + 19); g.fillStyle = '#e6edf3'; g.fillText(b, W / 2, y + 38);
  }
  // 3.4.10: the small box under the top-left lines (from y down) while probes are out: each one's wind speed and
  // pressure (dimmed when nothing new has come in for 10 s: the model paused, or the probe out of its area).  Where
  // the mesonet's graphs would be under it, it goes to their right
  function probeBox(g, W, H, y, now) {
    const L = FieldProbes.state.list;
    if (!L.length) return;
    const w = 186, h = 10 + L.length * 17, my = H - 134 - Math.min(300, H - 330), hit = Mesonet.state.on && y + h > my - 6;   // (as Mesonet.draw's place)
    const x = hit ? 14 + Math.min(380, W * 0.42) + 8 : 14;
    g.fillStyle = 'rgba(8,12,18,.55)'; roundRect(g, x, y, w, h, 8); g.fill();
    g.font = '600 12px Segoe UI';
    L.forEach((p, i) => {
      const [wind, pres] = FieldProbes.reading(p, st.units), ty = y + 17 + i * 17, old = !p.last || now - p.t > 10000;
      g.textAlign = 'left'; g.fillStyle = p.id === st.probeCam ? '#fff' : '#ffb27a'; g.fillText(`Probe ${p.id}`, x + 9, ty);
      g.textAlign = 'right'; g.fillStyle = old ? '#8fa0b0' : '#e6edf3';
      g.fillText(wind, x + 112, ty); g.fillText(pres, x + w - 9, ty);
    });
  }
  function probeMap(g, P) {
    g.textAlign = 'center'; g.font = '700 9px Segoe UI';
    for (const p of FieldProbes.state.list) {
      const s = P(p.p[0], p.p[1]);
      g.fillStyle = p.id === st.probeCam ? '#fff' : '#ff7a1a'; g.strokeStyle = '#1a0d04'; g.lineWidth = 1.5;
      g.beginPath(); g.rect(s[0] - 5, s[1] - 5, 10, 10); g.fill(); g.stroke();
      g.fillStyle = '#1a0d04'; g.fillText(String(p.id), s[0], s[1] + 3.3);
    }
  }
  // the keys (and a pad's left stick) on foot: where to go, relative to the camera
  function footInput(dt) {
    if (probeOn()) { st.footCtl = { dir: [0, 0], run: false, jump: false }; st.car.control(0, 0, 0, true); return; }   // (watching a probe's camera: you stand still)
    const k = st.keys, cam = st.cam;
    let fwd = ((k.has('KeyW') || k.has('ArrowUp')) ? 1 : 0) - ((k.has('KeyS') || k.has('ArrowDown')) ? 1 : 0);
    let side = (k.has('KeyA') ? 1 : 0) - (k.has('KeyD') ? 1 : 0);
    cam.yaw += (((k.has('ArrowLeft')) ? 1 : 0) - (k.has('ArrowRight') ? 1 : 0)) * 1.8 * dt;
    const pads = navigator.getGamepads ? navigator.getGamepads() : [];
    for (const g of pads) {
      if (!g || !g.connected) continue;
      const ax = g.axes[0] || 0, ay = g.axes[1] || 0;
      if (Math.abs(ax) > 0.15) side = -ax;
      if (Math.abs(ay) > 0.15) fwd = -ay;
      const lx = g.axes[2] || 0;
      if (Math.abs(lx) > 0.15) cam.yaw -= lx * 2 * dt;
      break;
    }
    const yaw = cam.yaw + cam.look, l = Math.hypot(fwd, side) || 1, m = Math.min(1, Math.hypot(fwd, side));
    const dir = [(Math.cos(yaw) * fwd - Math.sin(yaw) * side) / l * m, (Math.sin(yaw) * fwd + Math.cos(yaw) * side) / l * m];
    const jump = k.has('Space') && !st.jumpHeld;
    st.jumpHeld = k.has('Space');
    st.footCtl = { dir, run: k.has('ShiftLeft') || k.has('ShiftRight'), jump };
    st.car.control(0, 0, 0, true);                    // the car left in park: the handbrake on
  }
  // the wind on you: the model's at your spot, gusting between its mean and its gusts
  function footWind(now) {
    const f = st.foot || st.car;
    const w3 = windAt(f.p[0], f.p[1], f.p[2]);
    const W = Math.hypot(w3[0], w3[1]) || 1, g = Math.max(1, wx.gust / W);
    const t = now / 1000, k = 1 + (g - 1) * Math.max(0, Math.sin(t * 0.9) * Math.sin(t * 2.3 + 1) + 0.2 * Math.sin(t * 5.1));
    return [w3[0] * k, w3[1] * k, w3[2]];
  }
  // a person against walls and trunks: the detailed map's, or chase mode's own buildings
  function footPush(x, y, rad) {
    const z = st.foot ? st.foot.p[2] + 0.6 : 0;
    const sp = Stations.push(x, y, z, rad);
    if (sp) return sp;
    if (Stations.covers(x, y)) return null;
    if (detailed() && WorldLink.ready()) return WorldLink.pushOut(x, y, rad);
    let s = null;
    for (const [ox, oy] of [[rad, 0], [-rad, 0], [0, rad], [0, -rad], [0, 0]]) {
      s = Scenery.solid(x + ox, y + oy, z);
      if (s) return [s.n[0] * (s.d + 0.02), s.n[1] * (s.d + 0.02)];
    }
    return null;
  }
  const ZOOM_WIDE = 0.7, ZOOM_FAR = 8;          // the lens: wider than 0.7 stretches the edges of the picture badly
  function stepZoom(dt) {
    const cam = st.cam;
    if (!Number.isFinite(cam.zoom)) cam.zoom = 1;
    if (!Number.isFinite(cam.zoomT)) cam.zoomT = 1;
    const k = st.keys;
    if (k.has('Equal') || k.has('NumpadAdd')) cam.zoomT = Math.min(ZOOM_FAR, cam.zoomT * Math.pow(2.2, dt));
    if (k.has('Minus') || k.has('NumpadSubtract')) cam.zoomT = Math.max(ZOOM_WIDE, cam.zoomT / Math.pow(2.2, dt));
    cam.zoom += (cam.zoomT - cam.zoom) * Math.min(1, dt * 14);
    return Math.max(ZOOM_WIDE, cam.zoom);
  }
  function setZoom(z, announce = true) {
    const z0 = st.cam.zoomT;
    st.cam.zoomT = Math.max(ZOOM_WIDE, Math.min(ZOOM_FAR, z));
    // (3.4.8: no camera cut here: the zoom eases in, and tick/render.js reset the cloud history on a large per-frame fov jump)
    if (announce) say(Math.abs(st.cam.zoomT - 1) <= 0.02 ? 'Camera zoom 1× (reset)' : `Camera zoom ${st.cam.zoomT.toFixed(1)}×`, 1100);
  }
  // (f: you on foot, or a spectator's chaser on foot: their Walker.Person, remoteCars)
  function footCamera(dt, f = st.foot) {
    const cam = st.cam, zm = stepZoom(dt);
    // a drag turns the camera for good once let go (on foot the view doesn't swing back behind anything)
    if (!cam.lookHeld && cam.look) { cam.yaw += cam.look; cam.look = 0; }
    const yaw = cam.yaw + cam.look, pitch = cam.pitch;
    if (cam.mode !== 'chase') {
      const eye = [f.p[0], f.p[1], f.p[2] + (f.down > 0 && !f.air ? 0.35 : 1.65)];
      const dir = [Math.cos(yaw) * Math.cos(pitch), Math.sin(yaw) * Math.cos(pitch), Math.sin(pitch)];
      cam.eye = eye;
      return { eye, target: eye.map((v, i) => v + dir[i] * 10), up: [0, 0, 1], fov: 1.2 / zm };
    }
    const dist = 3.6 * cam.dist, hgt = 1.2 + 0.5 * cam.dist;
    const tgt = [f.p[0], f.p[1], f.p[2] + 1.45];
    let eye = [f.p[0] - Math.cos(yaw) * dist * Math.cos(pitch), f.p[1] - Math.sin(yaw) * dist * Math.cos(pitch), f.p[2] + hgt + dist * Math.sin(pitch)];
    if (cam.eye) { const k = 1 - Math.exp(-dt * 14); eye = cam.eye.map((v, i) => v + (eye[i] - v) * k); }
    const gz = surfAt(eye[0], eye[1]).h + 0.3;
    if (eye[2] < gz) eye[2] = gz;
    cam.eye = eye;
    return { eye, target: tgt, up: [0, 0, 1], fov: 1.1 / zm };
  }

  // ---------------------------------------------------------------- input
  function input(dt) {
    if (st.foot) { footInput(dt); return; }
    const k = st.keys;
    let acc = (k.has('KeyW') || k.has('ArrowUp')) ? 1 : 0, brk = (k.has('KeyS') || k.has('ArrowDown')) ? 1 : 0;
    let steer = ((k.has('KeyA') || k.has('ArrowLeft')) ? 1 : 0) - ((k.has('KeyD') || k.has('ArrowRight')) ? 1 : 0);
    let hand = k.has('Space');
    const pads = navigator.getGamepads ? navigator.getGamepads() : [];
    for (const g of pads) {
      if (!g || !g.connected) continue;
      const ax = g.axes[0] || 0, dz = Math.abs(ax) < 0.08 ? 0 : (Math.abs(ax) - 0.08) / 0.92;
      // (the stick only where it steers harder than the keys: a drifting stick just past its dead zone overrode A / D
      // and the arrows with next to nothing, so the car would not turn from the keyboard)
      if (dz && dz * dz > Math.abs(steer)) steer = -Math.sign(ax) * dz * dz;
      if (g.buttons[7] && g.buttons[7].value > 0.02) acc = Math.max(acc, g.buttons[7].value);
      if (g.buttons[6] && g.buttons[6].value > 0.02) brk = Math.max(brk, g.buttons[6].value);
      if (g.buttons[0] && g.buttons[0].pressed) hand = true;
      const camB = g.buttons[3] && g.buttons[3].pressed, rst = g.buttons[2] && g.buttons[2].pressed;
      if (camB && !st.padCam) cycleCam();
      if (rst && !st.padRst) resetCar();
      st.padCam = camB; st.padRst = rst;
      const lx = g.axes[2] || 0, ly = g.axes[3] || 0, fp = fpView(), zScale = 1 / Math.max(ZOOM_WIDE, st.cam.zoom || 1);
      if (Math.abs(lx) > 0.15 || Math.abs(ly) > 0.15) {
        st.cam.look -= lx * 2.2 * dt * zScale;
        st.cam.pitch = Math.max(-0.6, Math.min(0.9, st.cam.pitch + (fp ? 1 : -1) * -ly * 1.4 * dt * zScale));
        st.cam.lookT = performance.now();
      }
      break;
    }
    st.car.control(acc * Wild.power(), brk, steer, hand);
  }
  function cycleCam() { if (probeOn()) { probeLeave(); return; } st.cam.mode = CAMS[(CAMS.indexOf(st.cam.mode) + 1) % CAMS.length]; st.cam.look = 0; st.cam.pitch = 0; st.cam.eye = null; camCut('view switch'); }
  function resetCar() {
    const c = st.car;
    if (!c || st.spec) return;
    Wild.reset();
    if (place(c.p[0], c.p[1], c.yaw)) { st.offroadStart = null; say('Back on the road', 1500); }
    else say(Roads.state.pending ? 'No road loaded near here yet: set upright, the roads are still coming in'
                                 : 'No road or track within 15 km: set upright where you are', 3500);
  }

  // ---------------------------------------------------------------- the camera
  const angd = (a, b) => Math.atan2(Math.sin(a - b), Math.cos(a - b));
  function camera(dt,pose) {
    if (st.spec) return specCamera(dt);
    const probe = probeOn();
    if (probe) probeGround();
    if (probe) return probeCamera(dt, probe);
    if (st.probeCam) probeLeave();                    // (its probe is gone)
    if (st.foot && !st.riding) return footCamera(dt);
    const host = ridingCar();
    if (host) st.at = host.p;                         // (where you were last: a driver who leaves is gone from the list)
    if (st.riding && !host) {
      st.riding = null;
      if (Math.hypot(st.at[0] - st.car.p[0], st.at[1] - st.car.p[1]) > 3000) teleport(st.car.p[0], st.car.p[1]);
      say('Driver disconnected: back in your car', 2500);
    }
    return carCamera(dt, host,pose);
  }
  // your car's views, or another chaser's (host: riding along, or a spectator watching them; the driver's view is
  // then the front passenger seat)
  function carCamera(dt, host, pose) {
    const c = pose || st.car, cam = st.cam, zm = stepZoom(dt);
    const isRide = !!host;
    const kind = isRide ? (CarPhys.SPECS[host.kind] ? host.kind : 'suv') : c.kind;
    const S = CarPhys.SPECS[kind] || c.spec;
    const M = isRide ? CarPhys.qmat(host.q || [0, 0, 0, 1]) : c.matrix;
    const cp = isRide ? host.p : c.p;
    const cv = isRide ? (host.v || [0, 0, 0]) : c.v;
    const cyaw = isRide ? Math.atan2(M[0][1], M[0][0]) : c.yaw;
    const cspd = Math.hypot(cv[0], cv[1]);
    const vf = cv[0] * M[0][0] + cv[1] * M[0][1];
    // Keep look angle where the player aimed it while driving (do not auto-reset to straight ahead)
    if (cam.mode === 'chase') {
      // Keep aim and eye on the same damped suspension height.
      const blend = Math.min(1, Math.max(0, (vf - 2) / 6));
      const head = cyaw + angd(Math.atan2(cv[1], cv[0]), cyaw) * blend * blend * (3 - 2 * blend);
      if (!cam.eye || cam.eye !== cam.lastChaseEye || Math.abs(cp[2] - cam.rideZ) > 5) {
        cam.rideZ = cp[2];
        cam.bodyYaw = cyaw;
        cam.yaw = head;
      }
      cam.bodyYaw += angd(cyaw, cam.bodyYaw) * (1 - Math.exp(-dt * 10));
      cam.rideZ += (cp[2] - cam.rideZ) * (1 - Math.exp(-dt * 7));
      cam.rideZ = Math.max(cp[2] - 0.65, Math.min(cp[2] + 0.65, cam.rideZ));
      cam.yaw += angd(head, cam.yaw) * (1 - Math.exp(-dt * 3.5));
      const dist = (S.dims[0] * 1.35 + 2.2) * cam.dist, hgt = S.dims[2] * 0.85 + 1.1 * cam.dist;
      const yaw = cam.yaw + cam.look, pitch = cam.pitch;
      const tgt = [cp[0] + Math.cos(cam.bodyYaw) * 1.5, cp[1] + Math.sin(cam.bodyYaw) * 1.5, cam.rideZ + S.dims[2] * 0.55];
      let eye = [cp[0] - Math.cos(yaw) * dist * Math.cos(pitch), cp[1] - Math.sin(yaw) * dist * Math.cos(pitch), cam.rideZ + hgt + dist * Math.sin(pitch)];
      cam.lastChaseEye = eye;
      const gz = surfAt(eye[0], eye[1]).h + 0.5;
      if (eye[2] < gz) eye[2] = gz;
      cam.eye = eye;
      return { eye, target: tgt, up: [0, 0, 1], fov: 1.05 / zm };
    }
    // hood and driver (or front-right passenger seat when riding in another user's car: y flipped to -y!)
    const a = S.cgFront, xF = a + (S.dims[0] - S.wheelbase) / 2, seatSign = isRide ? -1 : 1;
    const eyeM = S.model && S.model.eye, mo = eyeM ? [S.cgFront - S.model.hubF, -S.cgH] : null;
    const loc = eyeM ? (cam.mode === 'hood' ? [S.model.hood[0] + mo[0], 0, S.model.hood[1] + mo[1]] : [eyeM[0] + mo[0], seatSign * Math.abs(eyeM[1]), eyeM[2] + mo[1]])
      : cam.mode === 'hood' ? [xF - 0.35, 0, S.ground + (kind === 'sedan' ? 0.72 : kind === 'truck' ? 1.2 : 0.98) - S.cgH]
      : [xF - (kind === 'truck' ? 2.0 : kind === 'sedan' ? 2.25 : 2.05), seatSign * S.dims[1] * 0.2, S.ground + (kind === 'sedan' ? 0.95 : kind === 'truck' ? 1.55 : 1.28) - S.cgH];
    const eye = CarPhys.toWorld(M, loc).map((v, i) => v + cp[i]);
    const yaw = cam.look, pitch = cam.pitch - (cam.mode === 'driver' ? 0.05 : 0.02);
    const dirB = [Math.cos(yaw) * Math.cos(pitch), Math.sin(yaw) * Math.cos(pitch), Math.sin(pitch)];
    const dir = CarPhys.toWorld(M, dirB);
    return { eye, target: eye.map((v, i) => v + dir[i] * 10), up: M[2], fov: (cam.mode === 'driver' ? 1.2 : 1.1) / zm };
  }

  // once a frame, round the car (or you, on foot): the detailed map's ground less the model's terrain (gOff, used
  // where its tiles have not come in yet, so the ground there is the model's shape at the map's level), and when the
  // ground under the car changes source (a tile came in or is not there yet, the map switched) the difference eased
  // out (gShift) over 1.2-8 s (at most ~6 m/s) -- not a snap that drops the car or buries it and sets it back on the
  // road ("spam teleported", 2026-11-09).  A jump (G, a reset far away) starts afresh.
  function groundTrack(b, now) {
    const x = b.p[0], y = b.p[1];
    if (!isFinite(x) || !isFinite(y)) return;
    const jump = !st.gPos || Math.hypot(x - st.gPos[0], y - st.gPos[1]) > 200;
    st.gPos = [x, y];
    const g = detailed() && WorldLink.ready() ? WorldLink.ground(x, y, b.p[2]) : null;
    if (g) st.gOff = g.h - Render.terrain(x, y) - Roads.at(x, y).raise;
    const raw = surfRaw(x, y), src = raw.world ? 1 : 0;
    if (jump) st.gBlend = null;
    else if (src !== st.gSrc && isFinite(st.gLastH)) {
      const d = st.gLastH - raw.h;
      if (Math.abs(d) > 0.05) st.gBlend = { d, t: now, T: Math.min(8000, Math.max(1200, Math.abs(d) / 6 * 1000)) };
    }
    st.gSrc = src;
    st.gShift = 0;
    if (st.gBlend) {
      const f = 1 - (now - st.gBlend.t) / st.gBlend.T;
      if (f > 0) st.gShift = st.gBlend.d * f * f * (3 - 2 * f);   // smooth (eases in and out)
      else st.gBlend = null;
    }
    st.gLastH = raw.h + st.gShift;
  }
  function farJump() { WorldLink.moved(); groundJump(); }          // the view tens of km on: another piece of the map
  function groundJump() { camCut('ground jump'); st.gOff = null; st.gBlend = null; st.gShift = 0; st.gPos = null; st.gLastH = NaN; }

  // ---------------------------------------------------------------- the frame
  // Fixed steps on their own clock. A render hitch only postpones the next batch.
  function physicsClock() {
    const now = performance.now(), c = st.car;
    const dt = Math.min(.25, Math.max(0,(now-st.physicsAt)/1000));
    st.physicsAt = now;
    if (!c || !st.spawned || st.spec || st.riding || st.waitGround || document.hidden || carFar()) return;
    if (!st.foot) input(dt);
    c.update(dt);
    if (st.lastOthers?.length) c.collideCars(st.lastOthers.filter(o => !o.pas));
    if (detailed() && WorldLink.ready()) WorldLink.collide(c);
  }

  function tick(now) {
    // the host profile's frame cap: a frame that comes too soon is skipped before anything is done (st.last kept, so
    // the next frame's dt takes the skipped time in); the schedule steps by the interval, so a 144 Hz screen averages
    // the cap and a 60 Hz one at a 60 cap drops nothing
    // (3.4.3: the player's own frame limit too, Display page; the lower of the two)
    const budget = policy(), lite = budget?.level >= 2, own = +st.vis.fpsCap || 0;
    const cap = budget ? Math.min(own || Infinity, hostCap(budget)) : own;
    if (cap > 0) {
      const I = 1000 / cap;
      if (st.drawAt && now < st.drawAt + I - 2) { requestAnimationFrame(tick); return; }
      st.drawAt = (!st.drawAt || now - st.drawAt > 2 * I) ? now : st.drawAt + I;
    } else st.drawAt = now;
    if (Rec.on) Rec.frame(now, st.camCut);
    if (st.last && now - st.last > 500) camCut('frame gap');     // (3.4.8: a stall, a hidden tab: no history across it)
    const dt = Math.min(0.1, (now - st.last) / 1000);
    st.last = now;
    st.fps += ((dt > 0 ? 1 / dt : 60) - st.fps) * 0.05;
    torC.list = tornadoList(); torC.at = performance.now();      // (the frame's tornadoes, once: tornadoes())
    const c = st.car, sp = st.spec;
    // a spectator: the others first (its camera rides with this frame's states, not the last frame's), no car at all
    // -- nothing spawned, steered, stepped, collided, rolled or reset
    const extraS = sp ? remoteCars() : null;
    if (!sp) {
      // (the roads fetched round where the car was dropped, not the ones from before a jump)
      const h0 = st.spawnHint, rc = Roads.state.centre;
      if (!st.spawned && Roads.state.segs && Roads.state.segs.n && rc && h0 && Math.hypot(rc[0] - h0.x, rc[1] - h0.y) < 3000) {
        const h = st.spawnHint;
        if (place(h.x, h.y, h.yaw)) { st.spawned = true; say(`On the road, ${(Math.hypot(c.p[0] - h.x, c.p[1] - h.y) / 1000).toFixed(1)} km from where you were dropped. Chase ${h.what}!`, 5000); }
      }
      if (!st.spawned && !st.dropT && !st.waitGround) st.dropT = now;
      if (!st.spawned && now - st.dropT > 45000) {
        st.spawned = true; st.offroadStart = [c.p[0], c.p[1]];
        say('The roads are still loading: off-road for now (you go onto a road as soon as one arrives, or press R).', 6000);
      }
      // started off-road: onto the first road that arrives, unless the car has already driven off somewhere
      if (st.offroadStart && Roads.state.segs && Roads.state.segs.n) {
        if (Math.hypot(c.p[0] - st.offroadStart[0], c.p[1] - st.offroadStart[1]) < 150 && place(c.p[0], c.p[1], c.yaw)) say('On the road now', 2500);
        st.offroadStart = null;
      }
      if (st.foot) footInput(dt);
    }
    // the model's rain where you are (a spectator: where it watches): a wet road (the lowest levels' precipitation)
    const here = activeActor();
    const pr = Render.sample ? Render.sample(here.p[0], here.p[1]) : 0;
    st.rain += (pr - st.rain) * Math.min(1, dt * 0.5);
    st.wet = Math.max(st.wet - dt / 600, Math.min(1, st.rain / 0.6));
    // winter mode and fires (wild.js): what is falling is snow and wets nothing; the fire near the car
    Wild.poll(api, here.p[0], here.p[1], st.run && st.run.run_id, st.run && st.run.status === 'running' ? +st.run.speed || 1 : 0);
    if (Wild.demo) st.fake = Wild.fake();
    if (Wild.S.snow) st.wet = 0;
    {
      const said = Wild.step(dt, here.p[0], here.p[1], 1.5, wx.u, wx.v, !sp && !st.foot && !st.riding);
      if (said) say(...said);
    }
    const act = activeActor();
    groundTrack(act, now);                             // (a tile that came in since: eased before the car steps on it)
    if (st.riding) c.control(0, 0, 0, true);
    // rolled over (on its side or roof, stopped): R puts it back on its wheels on the road
    if (sp) { /* no car */ }
    else if (st.spawned && !st.foot && c.upright < 0.35 && c.speed < 3) {
      st.rolledT = (st.rolledT || 0) + dt;
      if (st.rolledT > 2 && !st.rolledSaid) { st.rolledSaid = true; say('Rolled over by the wind! Press R to get back on your wheels', 6000); }
    } else if (c.upright > 0.8) { st.rolledT = 0; st.rolledSaid = false; }
    // fallen through the ground (or lost: NaN): measured against the ground under the car, not the model's zero -- the
    // detailed world's real terrain lies far below it in low country, and every frame there reset the car again
    // (the user: "spam teleported", 2026-11-09); and at most once every 3 s, whatever the cause
    const lost = !sp && (!isFinite(c.p[0]) || !isFinite(c.p[1]) || !isFinite(c.p[2]));
    if (!sp && !st.waitGround && !carFar() && (lost || c.p[2] < surfAt(c.p[0], c.p[1]).h - 50) && now - (st.autoResetT || 0) > 3000) {
      st.autoResetT = now;
      resetCar();
    }
    // on foot: you, on the same ground, in the model's wind, against walls, trunks and the car
    if (st.foot) {
      st.foot.update(dt, st.footCtl, { ground, push: footPush, wind: footWind(now), car: c });
      if (!isFinite(st.foot.p[0]) || st.foot.p[2] < surfAt(st.foot.p[0], st.foot.p[1]).h - 50) { st.foot = null; say('Back in the car', 1500); }
    }
    // the detailed map: loaded the first time it is wanted, streamed in round the car (round you, on foot), what the
    // car runs into
    if (detailed() && st.run && st.run.proj) {
      WorldLink.start(Render.gl(), st.run.proj, act.p[0], act.p[1]);
      WorldLink.update(act, Render.terrain);
    }
    groundTrack(act, now);
    // (the detailed map draws trees of its own: only the near trunks then, for the debris a tornado throws up, hitProbe)
    if (!st.waitGround) sceneryTrees(act, lite, detailed() && WorldLink.ready());
    if (st.box) Land.want(st.box, st.vis.base, { x: act.p[0] / 1000, y: act.p[1] / 1000 }, (x, y) => Render.terrain(x * 1000, y * 1000) / 1000);
    const pose = sp || st.riding ? c : c.renderPose((c.acc + Math.max(0,performance.now()-st.physicsAt)/1000) / CarPhys.DT);
    const view = camera(dt,pose);
    // 3.4.8: a view switch however it came (the hood and driver views never set cam.eye, a spectator's camera can fall
    // back to the free one by itself), and a jump in the field of view: camera cuts for the temporal clouds
    {
      const S = st.spec, key = `${S ? `${S.mode}:${S.target}` : 'car'}|${st.cam.mode}|${st.foot ? 'foot' : ''}|${st.riding ?? ''}|${st.probeCam || ''}`;
      if (key !== st.viewKey) { if (st.viewKey) camCut('view switch'); st.viewKey = key; }
      if (st.lastFov > 0 && Math.abs(view.fov / st.lastFov - 1) > 0.15) camCut('fov jump');
      st.lastFov = view.fov;
    }
    // (the host profile: drawn lighter, the saved settings untouched)
    const q = budget ? { ...st.vis, scale: Math.min(+st.vis.scale, budget.scale),
      tricubic: lite ? 0 : st.vis.tricubic } : st.vis;
    weather(dt, view);
    if (st.fake && st.fake.rain !== undefined && !Wild.S.snow) st.wet = Math.max(st.wet, Math.min(1, st.fake.rain * 1.5));
    sound(dt);
    const extra = sp ? extraS : st.extraCars ? st.extraCars() : [];
    if (!sp) probeGround();
    const cars = sp ? [] : [{ kind: c.kind, color: st.color, p: pose.p, M: pose.matrix, wheels: pose.wheelPoses(), hidden: !!st.riding, decal: 'me', probe: myProbe(c, performance.now()) }];
    if (st.foot && !st.riding && !(st.cam.mode !== 'chase')) cars.push({ parts: st.foot.figure(st.color) });
    cars.push(...extra);
    {
      const sp = Stations.parts().concat(Lights.parts(), FieldProbes.parts(dt, probeOn() ? st.probeCam : 0)), rb = Stations.ribbon((x, y) => surfAt(x, y).h);
      if (rb) sp.push(rb);
      if (sirensOn()) sp.push(...Sirens.parts(view.eye[0], view.eye[1], (x, y) => surfAt(x, y).h, sirenFree, detailed() && WorldLink.ready() ? 'world' : 'basic'));
      if (sp.length) cars.push({ parts: sp });
    }
    const sun = sunDir();
    const night = nightView(view.eye);
    const sources = Render.debrisSources(torC.list);
    // On the displayed volume's clock (slow motion and fast replays too): damage.js advance(), which makes up what a
    // frame could not take in, and drops the debris in the air when the clock jumps (the dust then too).
    debrisO[0] = Math.round(act.p[0]); debrisO[1] = Math.round(act.p[1]);
    const rp = typeof ChaseReplay !== 'undefined' ? ChaseReplay.st.rp : null;
    const runs = rp ? (rp.paused ? 0 : +rp.speed || 1) : st.run && st.run.status === 'running' ? 1 : 0;
    const debrisDt = Damage.advance(Render.motion().shown, dt, windAt, groundH, debrisO, sources, tornadoHitProbe, Render.debrisWind, runs);
    if (Damage.state.jump) Render.clearDust();
    Render.setDebris(Damage.state.inst, Damage.state.n, Damage.state.origin, Damage.state.look);
    if (lightningOn()) Lightning.step(now, act.p, (x, y) => surfAt(x, y).h, (x, y) => Render.cloudBase(x, y), f => Sound.thunder(f.d, f.cg), ltgInt(),
                                        { mode: st.vis.ltgCloud, eye: view.eye, cloudAt: Render.cloudAt });
    sirens(dt, view, rp);
    const sOn = scoreOn();
    if (pfOn()) {
      pfCtx.car = act.p; pfCtx.tornadoes = tornadoes();
      const born = PowerFlash.step(now, pfCtx);
      if (born) for (let i = 0; i < born.length; i++) {
        const f = born[i];
        if (Sound.powerFlash) Sound.powerFlash(f.d, f.I);
        if (sOn && !sp) Score.flash(f, now);
      }
    }
    if (sOn && st.spawned && !sp) {                   // (a spectator scores nothing)
      scCtx.car = act.p; scCtx.tornadoes = tornadoes(); scCtx.gust = wx.gust; scCtx.dmg = Damage.gustAt(act.p[0], act.p[1]);
      scCtx.hail = wx.hail; scCtx.rolled = !st.foot && !st.riding && c.upright < 0.35 && c.speed < 3; scCtx.run = st.run && st.run.run_id;
      Score.step(dt, now, scCtx);
    }
    if (Render.setPowerFlashes) Render.setPowerFlashes(pfOn() && PowerFlash.lights ? PowerFlash.lights(now, view.eye) : NO_PF);
    st.night = night;
    const tw = treeWind();
    if (detailed() && WorldLink.ready() && WorldLink.wind) WorldLink.wind(tw);
    if (detailed() && WorldLink.ready() && WorldLink.burn) { const b = Wild.burnMap(); WorldLink.burn(b, view.eye[0], view.eye[1], b ? b.t : 0); }
    // Settings, Experimental graphics (the 3.3.2-test build): 'next' turns on the new effects (gfx below, and the map's)
    const gfx = st.vis.gfx !== 'off';
    const world = detailed() && WorldLink.ready() ? WorldLink.drawer({ ...view, wet: st.wet, gfx }, sun) : null;
    const scene = { ...view, res: q.res, autoLines: macLines(), leastScale: ON_MAC && (q.res === '720' || q.res === 'auto' && st.res720) ? .5 : .625, dynRes: q.dynRes !== 'off', loadLevel: budget?.level || 0, frameBudget: 1000 / (cap || 60), vortices: sources, gfx, sun, world, treeWind: tw, scale: q.scale, trees: q.trees !== 'off', density: 2 * q.density, rain: q.rain, detail: q.detail, relief: q.relief, haze: q.haze * (1 - 0.78 * wx.dust) * (1 - 0.3 * wx.humid), dustHaze: wx.dust, base: q.base, wet: st.wet, contrast: q.contrast, stormTint: Number.isFinite(+q.stormTint) ? +q.stormTint : 1, bounce: q.bounce, far: q.far !== 'off', nestStep: Number.isFinite(+q.nestStep) ? +q.nestStep : 2, tdust: Number.isFinite(+q.tdust) ? +q.tdust : 1, quality: q.tricubic, blend: q.blend, seed: (now / 16.7) % 64, precip: q.precip === 'off' ? null : precipView(view),
                              night, flash: flashAt(now, view.eye), heads: headlights(night), bolts: lightningOn() ? Lightning.bolts(now, view.eye, wx.rainI, ltgInt()) : [],
                              wild: Wild.view(view.eye, wx.u, wx.v, night), wildGz: surfAt(view.eye[0], view.eye[1]).h, wildGround,
                              dust: st.vis.gdust === 'off' ? null : dustView(view, night),   // (Settings, Ground dust)
                              debrisDt, still: !!(rp && rp.paused), ...temporalView(budget) };
    const fr = Render.frame(scene, cars);
    st.shown = { scene, cars };
    if (fr && fr.temporal && fr.temporal.active) st.tcWarm = true;
    hud(fr, view);
    if (Rec.on) Rec.done();
    requestAnimationFrame(tick);
  }

  // ---------------------------------------------------------------- the performance recorder (perfrec.js)
  // what it writes once a second: numbers, and words from the settings' own lists
  function perfSample() {
    const g = policy(), d = Render.drawn?.() || {}, t = Render.temporalStats?.() || {}, a = activeActor() || st.car, v = st.vis, cv = $('view'), sky = st.skyTiming || {};
    const own = +v.fpsCap || 0, m = Render.motion?.() || {};
    return {
      set: { gpu: st.gpu || '', temporal: v.temporal, temporalAuto: v.temporalAuto, cloudScale: v.cloudScale, far: v.far, nestStep: v.nestStep, tricubic: v.tricubic, blend: v.blend,
             trees: v.trees, map: v.map, base: v.base, gfx: v.gfx, res: v.res, scale: v.scale, dynRes: v.dynRes, fpsCap: v.fpsCap, hostLite: v.hostLite, hostFps: v.hostFps,
             precip: v.precip, gdust: v.gdust, haze: v.haze },
      w: cv.width, h: cv.height, dw: d.w, dh: d.h, dpr: window.devicePixelRatio, sc: d.scale,
      tc: temporalMode(), tcOn: t.active ? 1 : 0, tw: t.lw, th: t.lh, cloudMs: t.cloudMs, resolveMs: t.resolveMs, resets: t.resets,
      level: g ? g.level : null, tier: weatherTier(), cap: g ? Math.min(own || Infinity, hostCap(g)) : own,
      gpu: Render.gpuMs?.(), gpuRaw: d.timerMs,       // (a Mac's timer reads too high)
      nests: d.nests, drops: d.drops, debris: Damage.state.n, torKm: d.tornadoKm,
      x: a && a.p ? Math.round(a.p[0]) : null, y: a && a.p ? Math.round(a.p[1]) : null, v: a && a.v ? Math.hypot(a.v[0], a.v[1]) : null,
      cam: st.spec ? `watch ${st.spec.mode}` : st.foot ? 'foot' : st.cam.mode, menu: $('help').classList.contains('hidden') ? 0 : 1,
      shown: m.shown, mx: st.run ? st.run.speed : null, volGap: st.volGap, volWait: sky.wait, volLock: sky.lock, volSample: sky.sample,
      rtt: Net.st.rtt, others: Net.st.others.size, host: Net.st.hosting ? 1 : 0,
    };
  }
  // the menu's switch, this PC only.  Kept for this tab (a reload goes on), never for the next visit
  function perfInit() {
    const sel = $('perfRec');
    if (!Rec.init || !sel || !['127.0.0.1', 'localhost', '[::1]'].includes(location.hostname)) return;
    $('perfRecRow').classList.remove('hidden');
    const keep = on => { try { if (on) sessionStorage.setItem('chase.record', '1'); else sessionStorage.removeItem('chase.record'); } catch (e) { /* private */ } };
    Rec.init({
      sample: perfSample, render: Render, world: WorldLink, gl: () => Render.gl(), view: $('view'), say,
      changed: on => { sel.value = on ? 'on' : 'off'; if (!on) keep(false); },
      start: () => ({ gpu: st.gpu || '', browser: (navigator.userAgent.match(/(Edg|OPR|Firefox|Chrome|Version)\/\d+/) || [''])[0], screen: [screen.width, screen.height],
                      dpr: window.devicePixelRatio, cores: navigator.hardwareConcurrency, local: Net.local ? 1 : 0, shaders: Render.startLog?.() }),
    });
    const go = () => Rec.start().then(() => { keep(true); say(`Recording performance to ${Rec.info().dir}`, 4000); })
      .catch(() => { sel.value = 'off'; say('The performance recording could not start: restart SUS-WRF once', 5000); });
    sel.onchange = () => { if (sel.value === 'on') go(); else Rec.stop().then(() => say(`Recording kept in ${Rec.info().dir}`, 5000)); sel.blur(); };
    let want = new URLSearchParams(location.search).get('record') === '1';
    try { want = want || sessionStorage.getItem('chase.record') === '1'; } catch (e) { /* private */ }
    if (want) go();
  }

  // ---------------------------------------------------------------- spectating (no car)
  // A spectator (the start panel's Spectate, or Multiplayer: Spectate) has no car at all: st.car is a placeholder
  // never stepped, drawn, collided or sent (what a stray read finds), and nothing scores.  st.spec:
  //   target   the chaser watched (an id from Net.others(); never you, never another spectator: those are not in it)
  //   mode     'follow' (their car: the chase view, the hood, the front passenger seat -- C; on foot: behind them or
  //            their eyes), 'free' (fly: W A S D, Q / E, Shift, drag, wheel: speed) or 'tornado' (circling one)
  //   at       { p, v, yaw }: the free / tornado camera's point on the ground, what everything loads round when not
  //            following (activeActor(): the storm's volume, the roads, buildings, the detailed map, trees, the air,
  //            lightning, damage, lamps -- all as round a car)
  //   free     { p (the eye), v, speed (m/s, the wheel; Shift x4, 250 at most) }; orb { tid, ang, dist, snap }
  //   auto     the first chaser in picked by itself (until a key or a click says otherwise); view: the last frame's
  const SPEC_NO = new Set(['Digit2', 'Digit3', 'KeyF', 'KeyO', 'KeyR', 'KeyT', 'KeyB', 'KeyX', 'KeyL']);       // the car's keys
  const FREE_MSG = 'Free camera · W A S D fly · Q / E down / up · Shift faster · drag: look · wheel: speed';
  function specState(x, y) {
    const z = surfAt(x, y).h;
    return { target: null, name: '', mode: 'free', auto: true, t0: performance.now(), view: null,
             at: { p: [x, y, z], v: [0, 0, 0], yaw: 0 }, free: { p: [x, y, z + 120], v: [0, 0, 0], speed: 30 },
             orb: { tid: null, ang: 0, dist: 2200, snap: true } };
  }
  const watchedRaw = id => (st.lastOthers || []).find(o => o.id === id) || null;
  // whom we watch now: { o (their state), car (the car they are in: theirs, or the one they ride in; null on foot),
  // foot, walker (their figure, remoteCars) }, or null (not following, or their state not in yet)
  function specView() {
    const S = st.spec;
    if (!S || S.mode !== 'follow' || S.target === null) return null;
    const o = watchedRaw(S.target);
    if (!o) return null;
    if (o.pas) { const h = watchedRaw(o.pas); if (h) return { o, car: h, foot: false }; }
    if (o.f && !o.pas) return { o, car: null, foot: true, walker: walkers.get(o.id) || null };
    return { o, car: o, foot: false };
  }
  function specActor() {
    const w = specView();
    if (!w) return st.spec.at;
    if (w.car) return w.car;
    const f = w.o.f, sp = f[10] || 0;
    return { p: w.o.fp || [f[0], f[1], surfAt(f[0], f[1]).h + f[2]], v: [Math.cos(f[3]) * sp, Math.sin(f[3]) * sp, 0], yaw: f[3] };
  }
  const specCarId = () => { const w = specView(); return w && w.car ? w.car.id : null; };
  const specCab = () => { const w = specView(); return !!(w && w.car) && st.cam.mode !== 'chase'; };   // (the rain, the sound: in the cab)
  function specCamName() {
    const w = specView();
    if (w) return w.foot ? (st.cam.mode === 'chase' ? 'following' : 'their eyes') : ({ chase: 'chase view', hood: 'hood view', driver: 'passenger seat' }[st.cam.mode] || st.cam.mode);
    return st.spec.mode === 'tornado' ? 'tornado cam' : 'free camera';
  }
  // the sound: the watched car's engine (or the one you ride in) guessed from its speed (no revs are sent), nothing of the kind off a car
  function specSound(dt) {
    const w = specView(), car = st.riding ? ridingCar() : w && w.car, S = car && CarPhys.SPECS[car.kind] || CarPhys.SPECS.suv;
    const v = car && car.v ? Math.hypot(car.v[0], car.v[1]) : 0;
    Sound.update({ rpm: car ? S.idle + (S.redline - S.idle) * Math.min(0.55, v / 70) : 0, idle: S.idle, redline: S.redline,
                   thr: car ? Math.min(0.5, v / 60) : 0, cyl: { suv: 6, sedan: 4, truck: 8 }[car && car.kind] || 6, speed: v, slip: 0, rough: 0,
                   wind: Math.hypot(wx.u, wx.v), gust: wx.gust, tornado: wx.roar, rain: wx.rainI, snow: wx.snow, hail: wx.hail,
                   inside: st.riding ? st.cam.mode !== 'chase' : specCab(), vol: st.vis.vol === undefined ? 0.7 : st.vis.vol, dt });
  }
  function specCamera(dt) {
    const S = st.spec;
    specTargets();
    let v = null;
    if (S.mode === 'follow') {
      const w = specView();
      if (w) {
        // (on foot: behind them, turning after where they face; their eyes: their facing, plus a drag)
        if (w.foot) st.cam.yaw += angd(w.o.f[3], st.cam.yaw) * (st.cam.mode === 'chase' ? 1 - Math.exp(-dt * 2) : 1);
        v = w.foot ? footCamera(dt, w.walker || { p: specActor().p, down: 0, air: false }) : carCamera(dt, w.car);
        S.at.p = specActor().p.slice(); S.at.yaw = st.cam.yaw;
        S.free.p = v.eye.slice(); S.free.v = [0, 0, 0];          // (the free camera starts where this one is)
      }                                                          // (their state not in yet: the free camera meanwhile)
    } else if (S.mode === 'tornado') v = orbitCamera(dt);
    if (!v) v = freeCamera(dt);
    S.view = v;
    return v;
  }
  // the free camera takes over from the last view: its eye, looking where it looked
  function specLookFrom() {
    const S = st.spec, v = S.view, cam = st.cam;
    if (v) {
      const d = v.target.map((x, i) => x - v.eye[i]);
      S.free.p = v.eye.slice();
      Object.assign(cam, { yaw: Math.atan2(d[1], d[0]), look: 0, pitch: Math.max(-1.4, Math.min(1.4, Math.atan2(d[2], Math.hypot(d[0], d[1])))) });
    }
    camCut('free camera'); S.free.v = [0, 0, 0]; cam.eye = null;
  }
  // fly: W A S D / arrows along the view, Q / E down and up, Shift x4 (60 m/s at most, 250 with Shift: the tiles
  // keep up), eased; never under 2 m above the ground
  function freeCamera(dt) {
    const S = st.spec, F = S.free, cam = st.cam, k = st.keys, zm = stepZoom(dt);
    cam.yaw += ((k.has('ArrowLeft') ? 1 : 0) - (k.has('ArrowRight') ? 1 : 0)) * 1.5 * dt;
    const yaw = cam.yaw + cam.look, pitch = cam.pitch;
    const fwd = ((k.has('KeyW') || k.has('ArrowUp')) ? 1 : 0) - ((k.has('KeyS') || k.has('ArrowDown')) ? 1 : 0);
    const side = (k.has('KeyA') ? 1 : 0) - (k.has('KeyD') ? 1 : 0), up = (k.has('KeyE') ? 1 : 0) - (k.has('KeyQ') ? 1 : 0);
    const vmax = k.has('ShiftLeft') || k.has('ShiftRight') ? Math.min(250, F.speed * 4) : Math.min(60, F.speed);
    const dir = [Math.cos(yaw) * Math.cos(pitch), Math.sin(yaw) * Math.cos(pitch), Math.sin(pitch)];
    const want = [dir[0] * fwd - Math.sin(yaw) * side, dir[1] * fwd + Math.cos(yaw) * side, dir[2] * fwd + up];
    const l = Math.hypot(...want) || 1, m = Math.min(1, l), kk = Math.min(1, dt * 3);
    for (let i = 0; i < 3; i++) { F.v[i] += (want[i] / l * m * vmax - F.v[i]) * kk; F.p[i] += F.v[i] * dt; }
    const gz = surfAt(F.p[0], F.p[1]).h;
    if (Number.isFinite(gz) && !(F.p[2] >= gz + 2)) { F.p[2] = gz + 2; if (F.v[2] < 0) F.v[2] = 0; }
    if (F.p[2] > 15000) { F.p[2] = 15000; F.v[2] = Math.min(0, F.v[2]); }
    S.at.p = [F.p[0], F.p[1], Number.isFinite(gz) ? gz : F.p[2]]; S.at.v = F.v.slice(); S.at.yaw = yaw;
    const eye = F.p.slice();
    cam.eye = eye;
    return { eye, target: eye.map((v, i) => v + dir[i] * 10), up: [0, 0, 1], fov: 1.15 / zm };
  }
  // the tornado cam onto tornado t, from the side the view looks from
  function specOrbit(t) {
    const S = st.spec, O = S.orb, a = S.view ? S.view.eye : S.at.p, fresh = S.mode !== 'tornado' || O.tid === null;
    S.mode = 'tornado'; S.auto = false;
    O.tid = t.id; O.ang = Math.atan2(t.y - a[1], t.x - a[0]); O.snap = true;
    Object.assign(st.cam, { look: 0, pitch: 0 });
    say(`${fresh ? 'Tornado cam' : 'Tornado cam: on to'} tornado ${t.id}${Number.isFinite(t.ef) ? ` (EF${t.ef})` : ''} · drag: angle · wheel: distance`, 3000);
  }
  // circling the tornado (the nearest, or the one picked) 1.5-3 km out by default, slowly (a turn in ~3 min; held while
  // you drag), looking at its lower funnel; gone: the next nearest, none left: the free camera
  function orbitCamera(dt) {
    const S = st.spec, O = S.orb, cam = st.cam, T = tornadoes(), now = performance.now();
    let t = T.find(q => q.id === O.tid);
    // (the one circled missing: held 3 s first -- a poll that failed, a list between updates -- then the next)
    if (t || O.tid === null) O.gone = 0;
    else if (!O.gone) O.gone = now;
    if (!t && O.gone && now - O.gone < 3000 && S.view) return S.view;
    if (!T.length) { specLookFrom(); S.mode = 'free'; O.tid = null; say('No tornado on the ground: free camera', 3000); return null; }
    if (!t) {
      const a = S.view ? S.view.eye : S.at.p;
      t = T.reduce((b, q) => (Math.hypot(q.x - a[0], q.y - a[1]) < Math.hypot(b.x - a[0], b.y - a[1]) ? q : b));
      specOrbit(t);
    }
    const zm = stepZoom(dt);
    if (!cam.lookHeld) O.ang += dt * 0.035;
    const yaw = O.ang + cam.look, el = Math.max(0.02, Math.min(1.3, 0.12 + cam.pitch));
    const gz = surfAt(t.x, t.y).h, tgt = [t.x, t.y, gz + 350];
    let eye = [t.x - Math.cos(yaw) * O.dist * Math.cos(el), t.y - Math.sin(yaw) * O.dist * Math.cos(el), gz + 80 + O.dist * Math.sin(el)];
    if (cam.eye && !O.snap) { const f = 1 - Math.exp(-dt * 5); eye = cam.eye.map((v, i) => v + (eye[i] - v) * f); }
    O.snap = false;
    const eg = surfAt(eye[0], eye[1]).h + 5;
    if (eye[2] < eg) eye[2] = eg;
    cam.eye = eye;
    S.at.p = [t.x, t.y, gz]; S.at.v = [0, 0, 0]; S.at.yaw = yaw;
    return { eye, target: tgt, up: [0, 0, 1], fov: 1.0 / zm };
  }
  // once a frame: the chaser watched gone (left, or spectating now) -> the next one, else the free camera; and at the
  // start the first chaser in (the one nearest the storm) taken by itself
  function specTargets() {
    const S = st.spec, L = st.lastOthers || [];
    if (S.target !== null && !Net.st.others.has(S.target) && !L.some(o => o.id === S.target)) {
      const why = `${S.name || 'The chaser'} ${(Net.st.spectators || []).some(q => q.id === S.target) ? 'is spectating now' : 'left'}`;
      const was = S.mode === 'follow';
      S.target = null;
      if (was) {
        if (L.length) specNext(1, why);
        else { specLookFrom(); S.mode = 'free'; say(`${why}: free camera`, 3000); }
      }
    }
    if (S.auto && S.target === null) {
      if (L.length) {
        const s = storm(), d = o => (s ? Math.hypot(o.p[0] - s.x, o.p[1] - s.y) : 0);
        specWatch(L.reduce((b, o) => (d(o) < d(b) ? o : b)).id);
      } else if (performance.now() - S.t0 > 8000) S.auto = false;
    }
  }
  function specWatch(id, pre) {
    const S = st.spec, o = watchedRaw(id) || Net.st.others.get(id);
    if (!S || !o) return;
    const q = o.fp || o.p;
    if (q && Math.hypot(q[0] - S.at.p[0], q[1] - S.at.p[1]) > 5000) { WorldLink.moved(); groundJump(); }   // (a far jump, as teleport)
    Object.assign(S, { target: id, name: o.name, mode: 'follow', auto: false });
    const M = o.q ? CarPhys.qmat(o.q) : null;
    camCut('watch chaser'); Object.assign(st.cam, { yaw: M ? Math.atan2(M[0][1], M[0][0]) : st.cam.yaw, look: 0, pitch: 0, eye: null });
    st.mmPan = null;
    say(`${pre ? pre + ' · w' : 'W'}atching ${o.name} · C: camera · [,] [.] other chasers`, 3500);
  }
  // , / . : the previous / next chaser (by id: a steady order)
  function specNext(dir, pre) {
    const ids = (st.lastOthers || []).map(o => o.id).sort((a, b) => a - b);
    if (!ids.length) { say('Nobody driving to watch yet', 2000); return; }
    const i = ids.indexOf(st.spec.target), j = i < 0 ? (dir > 0 ? 0 : ids.length - 1) : (i + dir + ids.length) % ids.length;
    specWatch(ids[j], pre);
  }
  // C: through the watched car's views (chase, hood, passenger seat; on foot: behind them, their eyes), then the free
  // camera, the tornado cam (with one on the ground), and back to the chaser
  function specCam() {
    const S = st.spec, w = specView(), cam = st.cam;
    S.auto = false;
    if (w) {
      const i = CAMS.indexOf(cam.mode);
      if (i >= 0 && i < CAMS.length - 1 && !(w.foot && cam.mode !== 'chase')) {
        cam.mode = w.foot ? 'driver' : CAMS[i + 1];
        camCut('spectator view'); Object.assign(cam, { look: 0, pitch: 0, eye: null });
        say(`${w.o.name}: ${specCamName()}`, 1500);
        return;
      }
      specLookFrom(); S.mode = 'free'; say(FREE_MSG, 4000);
      return;
    }
    const T = tornadoes();
    if (S.mode === 'free' && T.length) {
      const a = S.view ? S.view.eye : S.at.p;
      specOrbit(T.reduce((b, q) => (Math.hypot(q.x - a[0], q.y - a[1]) < Math.hypot(b.x - a[0], b.y - a[1]) ? q : b)));
      return;
    }
    const pre = S.mode === 'free' ? 'No tornado on the ground' : '';
    cam.mode = 'chase';
    if (S.target !== null && watchedRaw(S.target)) specWatch(S.target, pre);
    else if ((st.lastOthers || []).length) specNext(1, pre);
    else {
      if (S.mode !== 'free') { specLookFrom(); S.mode = 'free'; }
      say(pre ? 'No tornado on the ground and nobody driving: free camera' : 'Nobody driving to watch: free camera', 2500);
    }
  }
  // the free camera to (x, y), 150 m up, facing the storm (G on the big map, a right-click on the minimap)
  function specFlyTo(x, y) {
    const S = st.spec, s = storm(), gz = surfAt(x, y).h;
    Object.assign(S, { mode: 'free', target: null, auto: false });
    S.free.p = [x, y, gz + 150]; S.free.v = [0, 0, 0]; S.at.p = [x, y, gz];
    camCut('fly to'); Object.assign(st.cam, { yaw: s ? Math.atan2(s.y - y, s.x - x) : st.cam.yaw, look: 0, pitch: 0.05, eye: null });
    WorldLink.moved(); groundJump();
    st.mmPan = null;
    say('Free camera: flown there · loading round it…', 2500);
  }
  // G: the big map -- a click on a chaser watches them, anywhere else flies the free camera there
  async function specGo() {
    if (pick.open) return;
    const p = await openPicker(`Click a chaser to watch them, or anywhere to fly there · wheel: zoom · drag: pan · ${keyLabel('KeyG')} or Esc: close`);
    const s = storm();
    if (p === 'auto' && s) { specFlyTo(...startNear(s, 8000)); return; }
    if (!Array.isArray(p)) return;
    // (the picker is closed by now: its scale from the window it filled)
    const R = 14 * pick.km * 1000 / Math.max(innerWidth, innerHeight, 1);
    let best = null, bd = R;
    for (const o of onMap()) { const q = o.fp || o.p, d = Math.hypot(q[0] - p[0], q[1] - p[1]); if (d < bd) { bd = d; best = o; } }
    if (best) specWatch(best.id); else specFlyTo(p[0], p[1]);
  }
  // a click on the minimap: a chaser there (10 px) watched, else a tornado (markers on) circled
  function specMapPick(x, y) {
    const r = st.mmRect, sc = r.S / (st.mapKm * 1000), [cx, cy] = mapCentre();
    const px = cx + (x - (r.x0 + r.S / 2)) / sc, py = cy - (y - (r.y0 + r.S / 2)) / sc, R = 10 / sc;
    let best = null, bd = R;
    for (const o of onMap()) { const q = o.fp || o.p, d = Math.hypot(q[0] - px, q[1] - py); if (d < bd) { bd = d; best = o; } }
    if (best) { specWatch(best.id); return; }
    for (const t of st.mmTors || []) if (Math.hypot(t.x - px, t.y - py) < R) { if (st.spec.mode !== 'tornado') specLookFrom(); specOrbit(t); return; }
  }
  // the wheel off the minimap: the free camera's speed, the tornado cam's distance (following: the views' own)
  function specWheel(dy) {
    const S = st.spec;
    if (specView()) return false;
    if (S.mode === 'tornado' && S.orb.tid !== null) { S.orb.dist = Math.max(300, Math.min(9000, S.orb.dist * (dy > 0 ? 1.12 : 1 / 1.12))); return true; }
    const F = S.free, mph = st.units === 'mph';
    F.speed = Math.max(3, Math.min(60, F.speed * (dy < 0 ? 1.25 : 0.8)));
    say(`Free camera ${Math.round(F.speed * (mph ? 2.23694 : 3.6))} ${st.units} (Shift: ×4, up to ${mph ? 560 : 900})`, 1000);
    return true;
  }
  const specNoCar = () => say('Spectating: no car · Menu (H), Multiplayer: Start driving', 2000);
  const fitTxt = (g, t, w) => { if (g.measureText(t).width <= w) return t; while (t.length > 4 && g.measureText(t + '…').width > w) t = t.slice(0, -1); return t + '…'; };
  // the speedo's corner for a spectator: whom (or what) it watches, how fast, their score, the nearest tornado
  function specHud(g, H) {
    const S = st.spec, w = specView(), a = activeActor(), mph = st.units === 'mph', spd = v => Math.round(v * (mph ? 2.23694 : 3.6));
    const from = w ? a.p : S.view ? S.view.eye : a.p, T = tornadoes();
    let near = null, title, sub;
    for (const t of T) { const d = Math.hypot(t.x - from[0], t.y - from[1]); if (!near || d < near.d) near = { t, d }; }
    if (w) {
      const v = a.v || [0, 0, 0];
      title = `Spectating ${w.o.name}${w.foot ? ' (on foot)' : w.car !== w.o ? ` (riding with ${w.car.name})` : ''}`;
      sub = `${spd(Math.hypot(v[0], v[1]))} ${st.units}${Number.isFinite(w.o.sc) ? ` · ${w.o.sc.toLocaleString()} pts` : ''}`;
    } else if (S.mode === 'tornado' && S.orb.tid !== null) {
      const t = T.find(q => q.id === S.orb.tid);
      title = `Tornado cam · T${S.orb.tid}${t && Number.isFinite(t.ef) ? ` · EF${t.ef}` : ''}`;
      sub = `${fmtDist(S.orb.dist)} out${t && t.wind ? ` · ${spd(t.wind)} ${st.units} winds` : ''}`;
    } else {
      const F = S.free;
      title = S.mode === 'follow' && S.target !== null ? `Waiting for ${S.name || 'the chaser'}…` : 'Free camera';
      sub = `${spd(Math.hypot(...F.v))} ${st.units} · ${fmtDist(Math.max(0, F.p[2] - surfAt(F.p[0], F.p[1]).h))} up`;
    }
    const tl = near ? `Nearest tornado ${fmtDist(near.d)} ${bearing(near.t.x - from[0], near.t.y - from[1])}${Number.isFinite(near.t.ef) ? ` (EF${near.t.ef})` : ''}` : 'No tornado on the ground';
    const x0 = 18, y0 = H - 18, bw = 250, tw = bw - 28;
    g.fillStyle = 'rgba(8,12,18,.55)'; roundRect(g, x0, y0 - 104, bw, 104, 10); g.fill();
    g.textAlign = 'left';
    g.font = '700 17px Segoe UI'; g.fillStyle = '#fff'; g.fillText(fitTxt(g, title, tw), x0 + 14, y0 - 76);
    g.font = '600 14px Segoe UI'; g.fillStyle = '#e8eef4'; g.fillText(fitTxt(g, sub, tw), x0 + 14, y0 - 52);
    g.font = '600 13px Segoe UI'; g.fillStyle = near && near.d < 5000 ? '#ffb3a8' : '#c9d4de'; g.fillText(fitTxt(g, tl, tw), x0 + 14, y0 - 30);
    g.font = '11px Segoe UI'; g.fillStyle = '#8fa0b0'; g.fillText(`${keyLabel('KeyC')} camera · [,] [.] chaser · ${keyLabel('KeyG')} map · H menu`, x0 + 14, y0 - 12);
  }
  // on the minimap, where your car would be: a ring round whom you watch, else the camera and its view
  function specMap(g, P, x0, y0, S) {
    const w = specView(), v = st.spec.view;
    const at = q => { const s = P(q[0], q[1]), away = s[0] < x0 || s[0] > x0 + S || s[1] < y0 || s[1] > y0 + S;
                      return [Math.max(x0 + 10, Math.min(x0 + S - 10, s[0])), Math.max(y0 + 10, Math.min(y0 + S - 10, s[1])), away]; };
    if (w) {
      const s = at(specActor().p);
      g.strokeStyle = '#4fc3ff'; g.lineWidth = 2.5; g.beginPath(); g.arc(s[0], s[1], 10, 0, 7); g.stroke();
      return;
    }
    if (!v) return;
    const s = at(v.eye), yaw = Math.atan2(v.target[1] - v.eye[1], v.target[0] - v.eye[0]);
    g.save();
    g.translate(s[0], s[1]); g.rotate(-yaw); g.globalAlpha = s[2] ? 0.6 : 1;
    g.fillStyle = 'rgba(79,195,255,.3)'; g.beginPath(); g.moveTo(0, 0); g.arc(0, 0, 24, -0.45, 0.45); g.closePath(); g.fill();
    g.fillStyle = '#4fc3ff'; g.strokeStyle = '#fff'; g.lineWidth = 1.5; g.beginPath(); g.arc(0, 0, 5, 0, 7); g.fill(); g.stroke();
    g.restore();
  }
  // Multiplayer: Spectate -- the car dropped (not sent, drawn or stepped from now on; the host takes it off everyone's
  // map at once), the camera on the chaser you rode with or the nearest, else free where you were
  async function startSpectating() {
    if (st.spec || st.roleBusy || !st.car) return;
    st.roleBusy = true;
    try { await Net.setRole(true); } catch (e) { say(`Could not switch to spectating: ${e.message}`, 3000); return; } finally { st.roleBusy = false; }
    const p = (ridingCar() || st.foot || st.car).p.slice(), rid = st.riding, eye = st.cam.eye;
    probeLeave();                                     // (its view kept: Start driving came back to the probe's camera)
    st.foot = null; st.riding = null;
    if (Stations.route.on || Stations.route.pts) Stations.clear();
    st.spec = specState(p[0], p[1]);
    st.spec.auto = false;
    st.spec.free.p = eye ? eye.slice() : [p[0], p[1], p[2] + 40];
    st.role = 'spectate';
    try { localStorage.setItem('chase.role', 'spectate'); } catch (e) { /* private */ }
    const L = st.lastOthers || [];
    if (rid && L.some(o => o.id === rid)) specWatch(rid, 'Spectating');
    else if (L.length) specWatch(L.reduce((b, o) => (Math.hypot(o.p[0] - p[0], o.p[1] - p[1]) < Math.hypot(b.p[0] - p[0], b.p[1] - p[1]) ? o : b)).id, 'Spectating');
    else { camCut('spectate'); Object.assign(st.cam, { look: 0, pitch: 0, eye: null }); say('Spectating · your car is gone · free camera (C) · Multiplayer: Start driving', 5000); }
  }
  // Multiplayer: Start driving -- a new car where you watch (25 m behind the chaser you follow, as Drive to), onto
  // the nearest road; none loaded yet: held there until they come in (as the start)
  async function startDriving() {
    if (!st.spec || st.roleBusy) return;
    st.roleBusy = true;
    try { await Net.setRole(false); } catch (e) { say(`Could not start driving: ${e.message}`, 3000); return; } finally { st.roleBusy = false; }
    const w = specView(), a = activeActor(), v = st.spec.view;
    // (the tornado cam: where the camera is, not the tornado it circles)
    const at = st.spec.mode === 'tornado' && v ? v.eye : a.p;
    let x = at[0], y = at[1], yaw = v ? Math.atan2(v.target[1] - v.eye[1], v.target[0] - v.eye[0]) : st.cam.yaw;
    if (w && w.car && w.car.q) { const M = CarPhys.qmat(w.car.q); yaw = Math.atan2(M[0][1], M[0][0]); x -= Math.cos(yaw) * 25; y -= Math.sin(yaw) * 25; }
    st.spec = null; st.role = 'drive'; st.foot = null; st.riding = null;
    try { localStorage.setItem('chase.role', 'drive'); } catch (e) { /* private */ }
    if (Probes.isProbe(st.kind)) Probes.get(st.kind, 1);
    makeCar(x, y, yaw);
    camCut('start driving'); Object.assign(st.cam, { mode: 'chase', look: 0, pitch: 0, eye: null });
    st.mmPan = null; st.rolledT = 0; st.autoResetT = performance.now();
    if (place(x, y, yaw)) { Object.assign(st, { spawned: true, offroadStart: null }); say(w ? `Driving · behind ${w.o.name}` : 'Driving · on the nearest road', 3000); }
    else {
      const s = storm();
      Object.assign(st, { spawned: false, dropT: 0, offroadStart: null, spawnHint: { x, y, yaw, what: s ? s.what : 'the storm' } });
      say('Driving · loading the roads…', 3000);
    }
  }

  // ---------------------------------------------------------------- the HUD
  // the cinematic view (V): every bit of GUI hidden -- the HUD canvas (speedo, minimap, labels, tags, messages,
  // graphs) and the menu -- until V (or H / Esc) again
  function setCinema(on) {
    st.cinema = on;
    document.body.classList.toggle('cinema', on);
    if (on) $('help').classList.add('hidden');
  }
  function say(m, ms) { st.msg = m; st.msgT = performance.now() + ms; }
  const COMPASS = ['N', 'NNE', 'NE', 'ENE', 'E', 'ESE', 'SE', 'SSE', 'S', 'SSW', 'SW', 'WSW', 'W', 'WNW', 'NW', 'NNW'];
  const bearing = (dx, dy) => COMPASS[Math.round(((Math.atan2(dx, dy) * 180 / Math.PI + 360) % 360) / 22.5) % 16];
  const fmtT = s => { s = Math.max(0, Math.round(s)); return `${Math.floor(s / 3600)}:${String(Math.floor(s / 60) % 60).padStart(2, '0')}:${String(s % 60).padStart(2, '0')}`; };

  // 3.4.3: the HUD's size (Display, HUD size): everything drawn in a W x H that many times smaller than the window,
  // scaled up to fill it (the mouse's hits on it, hudXY, divided the same)
  const hudK = () => { const s = +(st.vis && st.vis.hudScale); return s >= 0.5 && s <= 2 ? s : 1; };
  const GA = Object.getOwnPropertyDescriptor(CanvasRenderingContext2D.prototype, 'globalAlpha');
  // the Cloud diagnostics lines (3.4.8): Render.frame's `temporal` stats (agreed fields: active, fallback, mode, lw, lh,
  // W, H, scale, cloudMs, resolveMs, accept, weight, resets, reasons, vramBytes; plus reason when not running).
  // Only this frame's stats are used: null or inactive -> 'Temporal: off' (never another frame's figures).
  function temporalDiagLines(fr) {
    const t = fr && fr.temporal, c = st.camCut, cuts = `cuts ${c.n} (last: ${c.log.join(', ') || c.reason})`;
    const f = (x, d = 2) => (Number.isFinite(+x) ? (+x).toFixed(d) : '?');
    if (!t || !t.active) {
      let ts = null;
      if (typeof Render.temporalStats === 'function') { try { ts = Render.temporalStats(); } catch (e) { ts = null; } }
      const prep = [t, ts].some(x => x && /^(compiling|preparing)$/.test(String(x.reason || x.mode || '')));
      if (prep && temporalMode() !== 'off') return [`Temporal: preparing (compiling shaders; ${temporalMode()} once ready) · ${cuts}`];
      const why = t && (t.fallback || t.reason) ? ` (${t.reason || 'unsupported'})` : '';
      return [`Temporal: off${temporalMode() !== 'off' ? ` (setting: ${temporalMode()})${why}` : ''} · ${cuts}`];
    }
    const rs = Array.isArray(t.reasons) ? t.reasons.slice(0, 4).join(', ') : t.reasons ? String(t.reasons) : '';
    const dbg = st.vis.temporalDebug !== 'off' ? ` · view: ${st.vis.temporalDebug}` : '';
    return [
      `Temporal: ${t.mode || temporalMode()}${st.vis.temporal === 'off' ? ' (switched on by itself)' : ''}${dbg}`,
      `cloud ${t.lw}×${t.lh} (${Math.round(100 * (+t.scale || 0))} %) → out ${t.W}×${t.H}`,
      `cloud ${f(t.cloudMs)} ms · resolve ${f(t.resolveMs)} ms · frame ${f(Render.gpuMs())} ms`,
      `history ${Number.isFinite(+t.accept) ? Math.round(100 * t.accept) : '?'} % accepted · weight ${f(t.weight)} · +${f((+t.vramBytes || 0) / 1048576, 1)} MB VRAM`,
      `resets ${t.resets ?? '?'}${rs ? ` (last: ${rs})` : ''} · ${cuts}`,
    ];
  }
  function hud(fr, view) {
    const cv = $('hud'), dpr = Math.min(window.devicePixelRatio || 1, 2), hs = hudK(), W = cv.clientWidth / hs, H = cv.clientHeight / hs;
    if (cv.width !== Math.round(cv.clientWidth * dpr) || cv.height !== Math.round(cv.clientHeight * dpr)) { cv.width = Math.round(cv.clientWidth * dpr); cv.height = Math.round(cv.clientHeight * dpr); }
    const g = cv.getContext('2d');
    delete g.globalAlpha; g.globalAlpha = 1;             // (last frame's HUD opacity let go: the dashboard is drawn solid)
    g.setTransform(dpr * hs, 0, 0, dpr * hs, 0, 0); g.clearRect(0, 0, W, H);
    const project = (VP, G, p) => { const s = Render.project(VP, G, p); return s && [s[0] / hs, s[1] / hs]; };
    const c = activeActor(), own = st.car, now = performance.now();          // (distances and warnings: where you are)
    if (st.cam.mode === 'driver' && !st.foot && !st.spec) dash(g, W, H, view.fov);
    radioCheck(c, now);                                // (heard in the cinematic view too)
    if (st.cinema) return;                             // V: the cinematic view, no HUD at all (the dashboard is the car's)
    // HUD opacity: every alpha the HUD sets from here on (its own fades too) times the setting
    const op = Math.max(0.2, Math.min(1, +st.vis.hudOpacity || 1));
    if (op < 1) { Object.defineProperty(g, 'globalAlpha', { configurable: true, get() { return GA.get.call(g) / op; }, set(v) { GA.set.call(g, v * op); } }); g.globalAlpha = 1; }
    // the tornadoes on the screen (and on the minimap, and the nearest's distance in the HUD): only with Settings ->
    // Tornado markers on; off, you find them as a chaser does, by the radar, the warnings and your own eyes
    const marks = st.vis.markers === 'on', tors = marks ? tornadoes() : [];
    if (fr) for (const t of tors) {
      const s = project(fr.VP, fr.G, [t.x, t.y, Render.terrain(t.x, t.y) + 250]);
      const d = Math.hypot(t.x - c.p[0], t.y - c.p[1]);
      if (!s || s[0] < 0 || s[0] > W || s[1] < 0 || s[1] > H) continue;
      g.strokeStyle = 'rgba(255,70,70,.9)'; g.lineWidth = 2;
      g.beginPath(); g.moveTo(s[0] - 8, s[1] - 14); g.lineTo(s[0], s[1] - 4); g.lineTo(s[0] + 8, s[1] - 14); g.stroke();
      g.font = '600 12px Segoe UI'; g.fillStyle = '#ffd0d0'; g.textAlign = 'center';
      g.fillText(`T${t.id}${t.ef !== null && t.ef !== undefined ? ' EF' + t.ef : ''} · ${fmtDist(d)}`, s[0], s[1] - 20);
    }
    // the other chasers' names and recent chat bubbles over their cars (Settings -> Player tags)
    if (fr && st.vis.tags !== 'off') for (const o of onMap()) {
      const at = o.fp ? [o.fp[0], o.fp[1], o.fp[2] - 0.4] : o.p;
      const s = project(fr.VP, fr.G, [at[0], at[1], at[2] + 2.4]);
      if (!s || s[0] < 0 || s[0] > W || s[1] < 0 || s[1] > H) continue;
      const me = st.spec ? { p: view.eye } : c, d = Math.hypot(at[0] - me.p[0], at[1] - me.p[1]);
      g.font = '600 13px Segoe UI'; g.textAlign = 'center';
      const label = `${crewName(o)}${o.fp ? ' (on foot)' : ''} · ${fmtDist(d)}`;
      const w = g.measureText(label).width + 12;
      g.fillStyle = 'rgba(8,12,18,.55)'; roundRect(g, s[0] - w / 2, s[1] - 18, w, 20, 6); g.fill();
      g.fillStyle = `rgb(${o.color.map(v => Math.min(255, v + 90)).join(',')})`; g.fillText(label, s[0], s[1] - 4);
      const bbl = st.chatBubbles && st.chatBubbles.get(o.id);
      if (bbl && now - bbl.at < 8000) {
        g.font = '600 12px Segoe UI';
        const txt = bbl.text.length > 64 ? bbl.text.slice(0, 62) + '…' : bbl.text;
        const bw = g.measureText(txt).width + 16;
        g.fillStyle = 'rgba(12, 20, 30, 0.85)'; roundRect(g, s[0] - bw / 2, s[1] - 42, bw, 20, 6); g.fill();
        g.strokeStyle = 'rgba(79, 195, 255, 0.45)'; g.lineWidth = 1; g.stroke();
        g.fillStyle = '#ffffff'; g.fillText(txt, s[0], s[1] - 28);
      }
    }
    if (!st.spec) probeHud(g, W, project, fr);
    // the speedo (a spectator: what it watches instead)
    if (st.spec) specHud(g, H);
    else {
      const c = own, ride = ridingCar(), v = ride ? Math.hypot(ride.v[0], ride.v[1]) : c.forwardSpeed, sp = st.units === 'mph' ? Math.abs(v) * 2.23694 : Math.abs(v) * 3.6;
      const x0 = 18, y0 = H - 18;
      g.fillStyle = 'rgba(8,12,18,.55)'; roundRect(g, x0, y0 - 104, 250, 104, 10); g.fill();
      g.fillStyle = '#fff'; g.textAlign = 'left'; g.font = '700 46px Segoe UI';
      g.fillText(String(Math.round(sp)), x0 + 14, y0 - 48);
      g.font = '600 13px Segoe UI'; g.fillStyle = '#b8c4d0';
      g.fillText(st.units, x0 + 16 + g.measureText(String(Math.round(sp))).width * 46 / 13 + 6, y0 - 50);
      if (ride) { g.font = '600 13px Segoe UI'; g.fillStyle = '#c9d4de'; g.fillText(fitTxt(g, `Riding with ${ride.name}`, 222), x0 + 14, y0 - 18); }
      else {
      const gear = c.gear === -1 ? 'R' : c.gear === 0 ? 'N' : String(c.gear);
      g.font = '700 30px Segoe UI'; g.fillStyle = c.gear === -1 ? '#ffb347' : '#e8eef4'; g.textAlign = 'right';
      g.fillText(gear, x0 + 236, y0 - 50);
      const rf = Math.min(1, c.rpm / c.spec.redline);
      g.fillStyle = 'rgba(255,255,255,.12)'; g.fillRect(x0 + 14, y0 - 40, 222, 7);
      g.fillStyle = rf > 0.92 ? '#ff5b4a' : rf > 0.8 ? '#ffb347' : '#6fd3ff'; g.fillRect(x0 + 14, y0 - 40, 222 * rf, 7);
      g.textAlign = 'left'; g.font = '12px Segoe UI'; g.fillStyle = '#c9d4de';
      const ws = c.wheels.map(w => w.surf && w.surf.name).filter(Boolean);
      const surf = ws.length ? ws.sort((a, b) => ws.filter(x => x === b).length - ws.filter(x => x === a).length)[0] : '';
      const slide = c.wheels.some(w => w.contact && w.slip > 1.3);
      g.fillText(`${surf}${st.wet > 0.3 ? ' · wet' : ''}${slide ? ' · sliding' : ''}`, x0 + 14, y0 - 16);
      g.textAlign = 'right'; g.fillStyle = '#8fa0b0';
      g.fillText(`${c.tc ? 'TC' : 'tc off'} ${c.abs ? 'ABS' : 'abs off'}`, x0 + 236, y0 - 16);
      }
    }
    // the run and the nearest tornado
    const r = st.run;
    g.textAlign = 'left'; g.font = '600 13px Segoe UI'; g.fillStyle = '#e6edf3';
    const lines = [];
    const rt = r && r.realtime && r.realtime.on ? r.realtime : null;
    if (r && r.t !== undefined) {
      // real-time chase: the model's own speed (the car is always in real time) and how far it is behind the clock
      const sp = rt ? (rt.speed || r.speed || 0) : r.speed;
      const pz = rt && rt.paced;
      // the run-ahead buffer: what is shown plays at the speed cap while the buffer has something in it (the model's
      // own speed differs while it fills it or catches up: said beside it)
      const ra = r.run_ahead, capx = +(r.settings && r.settings.speed_limit) || 1;
      const shown = ra && ra.lead > 0.5 ? capx : sp;
      const mdl = ra && Math.abs(sp - shown) > 0.03 * shown ? ` (model ${sp.toFixed(2)}×${sp > shown ? ', filling the buffer' : ''})` : '';
      const pace = !sp ? r.status
        : pz && pz.pace > 1 ? `storm-paced · ${pz.stage} · ${shown.toFixed(1)}×${mdl} (up to ${pz.pace}×)`
        : rt ? `${pz ? `storm-paced · ${pz.stage}` : 'real-time chase'} · ${shown.toFixed(2)}×${mdl}${rt.at_limit ? ' (at its fastest)' : ''}${rt.lag_s >= 1 && !(ra && ra.lead > 0.5) ? ` · ${rt.lag_s.toFixed(0)} s behind` : ''}`
        : shown.toFixed(1) + '× real time' + mdl;
      const buf = ra ? ` · buffer ${Math.round(ra.lead / capx)} s` : '';
      lines.push(`Model ${r.model_ms ? new Date(r.model_ms).toISOString().slice(11, 16) + 'Z ' : ''}+${fmtT(r.t)} · ${pace}${buf}`);
    }
    let near = null;
    for (const t of tors) { const d = Math.hypot(t.x - c.p[0], t.y - c.p[1]); if (!near || d < near.d) near = { ...t, d }; }
    if (near) lines.push(`Tornado ${near.id}${near.wind ? ` · ${Math.round(near.wind * 2.23694)} mph` : ''}${near.ef !== null && near.ef !== undefined ? ` (EF${near.ef})` : ''} · ${fmtDist(near.d)} ${bearing(near.x - c.p[0], near.y - c.p[1])}`);
    else if (marks) { const s = storm(); if (s) lines.push(`No tornado on the ground · ${s.what} ${fmtDist(Math.hypot(s.x - c.p[0], s.y - c.p[1]))} ${bearing(s.x - c.p[0], s.y - c.p[1])}`); }
    {
      const W = Math.hypot(wx.u, wx.v), mph = st.units === 'mph', ws = x => Math.round(x * (mph ? 2.23694 : 3.6));
      const from = W > 0.5 ? COMPASS[Math.round(((Math.atan2(-wx.u, -wx.v) * 180 / Math.PI + 360) % 360) / 22.5) % 16] + ' ' : '';
      const T = wx.t === null ? '' : ` · ${mph ? Math.round(wx.t * 9 / 5 + 32) + ' °F' : wx.t.toFixed(1) + ' °C'}`;
      const hlTxt = wx.hail >= 0.05 ? ` · hail ${wx.hail < 0.35 ? 'small' : wx.hail < 0.7 ? 'moderate' : 'large'}` : '';
      const pr = (wx.rainI < 0.05 ? '' : ` · ${wx.snow > 0.7 ? 'snow' : wx.snow > 0.3 ? 'sleet' : 'rain'} ${wx.rainI < 0.35 ? 'light' : wx.rainI < 0.7 ? 'moderate' : 'heavy'}`) + hlTxt;
      if (air.now || st.fake) lines.push(`Wind ${from}${ws(W)}${wx.gust > W + 2 ? ` gusting ${ws(wx.gust)}` : ''} ${mph ? 'mph' : 'km/h'}${T}${pr}${st.fake ? ' (test values)' : ''}`);
      if (Wild.S.snow || Wild.S.fire) lines.push(...Wild.lines(mph, bearing, c.p[0], c.p[1]));
      if (!air.now && !st.fake && air.err && !/no run/.test(air.err)) lines.push(`Wind at the car: ${/^404$|^unknown/.test(air.err) ? 'restart the viewer (new in this version)' : air.err}`);
      // the nearest dynamic dryline (sim.dryline_near): which side of it you are, what it is doing, the cloud bases
      const dl = air.dl;
      if (dl && Math.abs(dl.ahead_km) < 300) {
        const a = Math.abs(dl.ahead_km), dist = mph ? `${Math.round(a / 1.609)} mi` : `${Math.round(a)} km`;
        const spd = x => `${Math.round(x * (mph ? 2.23694 : 3.6))} ${mph ? 'mph' : 'km/h'}`;
        const hgt = m => (mph ? `${(Math.round(m * 3.281 / 500) * 500).toLocaleString()} ft` : `${(m / 1000).toFixed(1)} km`);
        const side = a < 2 ? 'on the dryline' : dl.ahead_km > 0 ? `${dist} ahead of the dryline` : `${dist} behind the dryline (dry air)`;
        const way = COMPASS[Math.round(((dl.heading % 360) + 360) % 360 / 22.5) % 16];
        const mv = dl.speed > 0.4 ? `mixing out ${way} at ${spd(dl.speed)}` : dl.speed < -0.4 ? `retreating at ${spd(-dl.speed)}` : 'holding still';
        const cap = dl.ready >= 0.95 ? 'cap breaking' : dl.ready >= 0.6 ? 'cap weakening' : dl.mixing > 0.5 ? 'cap holding' : '';
        lines.push(`Dryline: ${side} · ${mv} · bases ~${hgt(dl.moist.lcl)}${cap ? ' · ' + cap : ''}${dl.rounds ? ` · ${dl.rounds} round${dl.rounds > 1 ? 's' : ''} of towers` : ''}`);
      }
    }
    {
      const Ls = Lightning.state;
      if (!lightningOn()) { /* Settings: off */ }
      else if (Ls.total > 0) {
        let nd = Infinity, nm = null;
        for (const m of Ls.marks) { const d = Math.hypot(m.x - c.p[0], m.y - c.p[1]); if (m.cg && now - m.t < 60000 && d < nd) { nd = d; nm = m; } }
        lines.push(`Lightning ${Math.round(Ls.total * 60)} flashes/min in the area${nm ? ` · nearest strike ${fmtDist(nd)} ${bearing(nm.x - c.p[0], nm.y - c.p[1])}` : ''}`);
      } else if (Ls.err) lines.push(`Lightning: ${Ls.err}`);
      const dg = Damage.gustAt(c.p[0], c.p[1]);
      if (dg >= 29) { const e = Damage.ef(dg); lines.push(`Damage here: peak gust ${Math.round(dg * (st.units === 'mph' ? 2.23694 : 3.6))} ${st.units === 'mph' ? 'mph' : 'km/h'}${e >= 0 ? ` (EF${e})` : ''}`); }
      else if (Damage.state.err) lines.push(`Damage: ${Damage.state.err}`);
      if (st.night && st.night.dayK < 0.6 && !st.spec) lines.push(`Headlights ${st.lights === 'on' ? 'on' : st.lights === 'off' ? 'off' : 'auto'} (L)`);
    }
    const wr = activeWarnings(c.p[0] / 1000, c.p[1] / 1000);
    if (wr.length) lines.push(`You are in a ${wr.map(w => w.kind === 'TOR' ? 'TORNADO WARNING' : w.kind === 'SVR' ? 'severe thunderstorm warning' : w.kind).join(' and a ')}`);
    const ns = Net.st;
    if (Net.local && ns.hosting && ns.stats) {
      const m = ns.stats;
      lines.push(`Server CPU ${m.cpu}% · VRAM ${m.vram} · Sky ${m.mbps} Mbps · Sync ${m.sync} ms`);
    }
    if (Net.local && ns.hosting) lines.push(`Hosting · join code ${ns.code} · ${ns.others.size} friend${ns.others.size === 1 ? '' : 's'} here`);
    else if (!Net.local) lines.push(`Joined the host${st.spec ? ' (spectating)' : ''} · ${ns.others.size + (st.spec ? 0 : 1)} chasers · ${Math.round(ns.rtt)} ms ${ns.transport || "HTTP"} · Sky ${["Full","Reduced","Low"][weatherTier()]} · Server ${ns.serverMs ?? "?"} ms`);
    else if (ns.others.size) lines.push(`${ns.others.size} other chaser${ns.others.size > 1 ? 's' : ''} on this PC`);
    if (ns.err) lines.push(`Multiplayer: ${ns.err}`);
    const hp = st.run && st.run.host_page;
    if (hp && hp.applied && Number.isFinite(+hp.share)) lines.push(`GPU room kept for this page (speed target plans ${Math.round(hp.share * 100)} % of each step)`);
    if (st.run && st.run.gpu_mode === 'balanced' && Net.local) lines.push('GPU usage balanced while this page is open (maximum again ~15 s after you leave chase mode)');
    if (Net.local && st.vis.perfLine !== 'off' && policy()) {
      const b = policy(), t = st.skyTiming, gpu = Render.gpuMs();
      lines.push(`Local L${b.level} | ${b.gap/1000}s sky | ${st.run?.nests?.length || 0} nests${st.run?.tornado ? ' + zoom' : ''}` +
        (st.run?.chase_vram && st.run.chase_vram !== 'n/a' ? ` | ${ON_MAC ? 'GPU memory' : 'VRAM'} ${st.run.chase_vram}` : '') +
        (gpu ? ` | GPU ${gpu.toFixed(1)} ms` : '') + (t ? ` | wait ${t.wait} / lock ${t.lock} / sample ${t.sample} ms` : ''));
    }
    const osmBusy = (Roads.state.pending && Roads.state.osmBusy) || (Scenery.state.bPending && Scenery.state.bOsmBusy);
    if (osmBusy) lines.push(`OpenStreetMap (Overpass) is busy: ${Roads.state.pending + Scenery.state.bPending} area${Roads.state.pending + Scenery.state.bPending > 1 ? 's' : ''} of roads / buildings fill in when it answers`);
    else if (Scenery.state.bPending) lines.push(`Fetching buildings from FEMA USA Structures (${Scenery.state.bPending} area${Scenery.state.bPending > 1 ? 's' : ''} to go)…`);
    if (Scenery.state.bErr) lines.push(`Buildings: ${Scenery.state.bErr}`);
    if (Roads.state.pending && !osmBusy) lines.push(`Fetching roads from OpenStreetMap (${Roads.state.pending} area${Roads.state.pending > 1 ? 's' : ''} to go)…`);
    if (st.volErr) lines.push(`Storm volume: ${st.volErr}`);
    if (st.glLost) lines.push('The graphics were reset (GPU driver): reload the page (F5) to draw the 3-D view again');
    const infoW = Math.max(...lines.map(l => g.measureText(l).width), 10) + 24, infoH = 12 + lines.length * 20;
    g.fillStyle = 'rgba(8,12,18,.5)'; roundRect(g, 14, 14, infoW, infoH, 8); g.fill();
    lines.forEach((l, i) => { g.fillStyle = l.includes('TORNADO WARNING') ? '#ff6b6b' : '#e6edf3'; g.fillText(l, 26, 34 + i * 20); });
    if (!st.spec) probeBox(g, W, H, 34 + lines.length * 20, now);
    g.textAlign = 'right'; g.font = '11px Segoe UI'; g.fillStyle = 'rgba(232,240,246,.95)';
    g.shadowColor = 'rgba(0,0,0,.95)'; g.shadowBlur = 4;       // (over bright cloud as over a dark sky)
    // with the GPU the browser draws with (a laptop's browser is often on its integrated one) and at what size
    if (st.gpu === undefined) {
      const gl = Render.gl(), ext = gl && gl.getExtension('WEBGL_debug_renderer_info');
      st.gpu = ext ? String(gl.getParameter(ext.UNMASKED_RENDERER_WEBGL)).replace(/^ANGLE \(|\)$/g, '').replace(/ Direct3D.*$/, '').replace(/^[^,]*, /, '').replace(/ \(0x[0-9a-f]+\)/i, '') : '';
      // the page asks for the dedicated GPU (render.js), but Chrome and Edge on Windows draw on the one Windows gives
      // the browser: on a built-in one (or none, drawing in software), say once per browser how to switch
      const soft = /SwiftShader|Basic Render|llvmpipe|software/i.test(st.gpu);
      const igpu = /Intel.*(UHD|HD|Iris)|Intel\(R\) Graphics|Intel\(R\) Arc\(TM\) Graphics|AMD Radeon\(TM\)( [0-9]+M| Vega [0-9]+)? Graphics|Radeon\(TM\) Graphics/i.test(st.gpu);
      let told = false; try { told = localStorage.getItem('chase.gpuTold') === st.gpu; } catch (e) { /* private */ }
      if ((soft || igpu) && !told) {
        const msg = soft ? `Drawing in software (${st.gpu}): turn on graphics acceleration in the browser's settings (System), then restart it`
                 : `Drawing on ${st.gpu} (built-in). If this PC has a dedicated GPU: Windows Settings, Display, Graphics, your browser, High performance, then restart the browser`;
        setTimeout(() => say(msg, 14000), 9000);        // (after the start's own messages)
        try { localStorage.setItem('chase.gpuTold', st.gpu); } catch (e) { /* private */ }
      }
    }
    const glc = Render.gl() && Render.gl().canvas;
    if (st.vis.perfLine !== 'off') g.fillText(`${Math.round(st.fps)} fps · ${st.gpu ? st.gpu + ' · ' : ''}${glc ? `${glc.width}×${glc.height} · ` : ''}${st.spec ? `${specCamName()} (${keyLabel('KeyC')}) · [,] [.] chaser` : `${st.cam.mode} camera (${keyLabel('KeyC')})`} · H: help${policy() ? ` · host profile ${hostCap()} fps cap` : ''}`, W - 16, 22);
    // 3.4.8: Settings -> HUD -> Cloud diagnostics (developer): the temporal clouds' figures, under the line above
    if (st.vis.temporalDiag) temporalDiagLines(fr).forEach((l, i) => g.fillText(l, W - 16, 38 + i * 15));
    g.shadowColor = 'transparent'; g.shadowBlur = 0;
    routeHud(g, W);
    Mesonet.draw(g, 14, H - 134 - Math.min(300, H - 330), Math.min(380, W * 0.42), Math.min(300, H - 330), st.units);
    if (st.msg && now < st.msgT) {
      g.font = '600 16px Segoe UI'; g.textAlign = 'center';
      const w = g.measureText(st.msg).width + 30;
      g.fillStyle = 'rgba(8,12,18,.65)'; const y = W / 2 - w / 2 < 14 + infoW + 8 ? Math.max(60, 14 + infoH + 8) : 60;      // (a small window: under the box, not over it)
      roundRect(g, W / 2 - w / 2, y, w, 34, 8); g.fill();
      g.fillStyle = '#fff'; g.fillText(st.msg, W / 2, y + 22);
    }
    minimap(g, W, H, tors);
    radioBanner(g, W, now);                            // (after the minimap: the small ticker sits on top of it)
    if (scoreOn()) {
      if (!st.spec) Score.draw(g, W, H, now);         // (a spectator: no score of its own, only the drivers' board)
      if (Score.st.board) {
        const rows = st.spec ? [] : [{ name: st.name, sc: Score.net(), me: true, color: st.color }];
        for (const o of Net.st.others.values()) if (o.name) rows.push({ name: o.name, sc: o.sc, color: o.color });
        const nw = Math.max((Net.st.spectators || []).length, st.spec ? 1 : 0);
        Score.board(g, W, H, rows, nw ? `${nw} watching${st.spec ? ' (you too)' : ''}` : '', !st.spec);
      }
    }
  }

  // the route's next turn, top middle: an arrow, how far, onto what; the station and how far to it
  function routeHud(g, W) {
    const R = Stations.route;
    if (!R.on) return;
    const n = Stations.next(), y = 104;
    g.save();
    if (!n) {
      g.font = '600 14px Segoe UI'; g.textAlign = 'center';
      const t = `Gas station: ${R.msg || 'finding the way…'}`, w = g.measureText(t).width + 28;
      g.fillStyle = 'rgba(8,12,18,.65)'; roundRect(g, W / 2 - w / 2, y, w, 30, 8); g.fill();
      g.fillStyle = '#9fe8ff'; g.fillText(t, W / 2, y + 20);
      g.restore(); return;
    }
    const what = n.dir === 'arrive' ? `${n.dest.name} on the ${n.side}` : `${n.sharp ? 'Sharp ' : n.slight ? 'Bear ' : 'Turn '}${n.dir} onto ${Roads.NAMES[n.cls].toLowerCase()}`;
    const big = fmtDist(n.dist), sub = n.dir === 'arrive' ? 'Gas station' : `${n.dest.name} · ${fmtDist(n.total)}`;
    g.font = '700 22px Segoe UI'; const w1 = g.measureText(big).width;
    g.font = '600 14px Segoe UI'; const w2 = Math.max(g.measureText(what).width, g.measureText(sub).width);
    const w = 62 + Math.max(w1, w2) + 20, x = W / 2 - w / 2;
    g.fillStyle = 'rgba(8,12,18,.72)'; roundRect(g, x, y, w, 64, 10); g.fill();
    g.strokeStyle = 'rgba(79,195,255,.6)'; g.lineWidth = 1.5; g.stroke();
    // the arrow
    g.save();
    g.translate(x + 32, y + 32);
    g.strokeStyle = '#4fd8ff'; g.fillStyle = '#4fd8ff'; g.lineWidth = 4; g.lineCap = 'round'; g.lineJoin = 'round';
    if (n.dir === 'arrive') {
      g.beginPath(); g.arc(0, -4, 9, Math.PI, 0); g.lineTo(0, 16); g.closePath(); g.fill();
      g.fillStyle = '#04121c'; g.beginPath(); g.arc(0, -4, 3.5, 0, 7); g.fill();
    } else {
      const a = (n.dir === 'left' ? -1 : 1) * (n.sharp ? 2.4 : n.slight ? 0.6 : Math.PI / 2);
      const ex = Math.sin(a) * 13, ey = -Math.cos(a) * 13;
      g.beginPath(); g.moveTo(0, 16); g.lineTo(0, 0); g.lineTo(ex, ey); g.stroke();
      g.translate(ex, ey); g.rotate(a);
      g.beginPath(); g.moveTo(0, -7); g.lineTo(-7, 2); g.lineTo(7, 2); g.closePath(); g.fill();
    }
    g.restore();
    g.textAlign = 'left';
    g.font = '700 22px Segoe UI'; g.fillStyle = '#fff'; g.fillText(big, x + 62, y + 26);
    g.font = '600 14px Segoe UI'; g.fillStyle = '#cfe9f5'; g.fillText(what, x + 62, y + 44);
    g.font = '12px Segoe UI'; g.fillStyle = '#8fb3c4'; g.fillText(sub, x + 62, y + 59);
    g.restore();
  }

  function activeWarnings(xk, yk) {
    const out = [];
    for (const w of (st.run && st.run.warnings) || []) {
      if (!w.active || !w.poly) continue;
      let inside = false;
      for (let i = 0, j = w.poly.length - 1; i < w.poly.length; j = i++) {
        const [xi, yi] = w.poly[i], [xj, yj] = w.poly[j];
        if ((yi > yk) !== (yj > yk) && xk < (xj - xi) * (yk - yi) / (yj - yi) + xi) inside = !inside;
      }
      if (inside) out.push(w);
    }
    return out.sort((a, b) => (a.kind === 'TOR' ? -1 : 1));
  }

  // ---------------------------------------------------------------- the weather radio (radio.js)
  // A warning that comes in over where you are (or that you drive into) sounds once, EAS fashion: the tones, then a
  // voice reading it; an upgrade of it (observed, PDS, emergency) sounds again. A re-issue of what sounded in the
  // last 5 minutes for the same storm and no worse gets the banner and a chime only. A spectator hears it for whom
  // it watches. Settings, Warning radio: muted (the default: the banner only, no sound), on (tornado and severe
  // thunderstorm warnings, statements a chime), tornado warnings only, off.
  const CODE_RANK = { SPS: 0, SVR: 1, SVRC: 2, SVRD: 3, TOR: 4, TORR: 5, TORP: 6, TORE: 7 };
  const RADIO_TITLE = { SPS: 'SPECIAL WEATHER STATEMENT', SVR: 'SEVERE THUNDERSTORM WARNING', SVRC: 'SEVERE THUNDERSTORM WARNING (considerable)',
                        SVRD: 'SEVERE THUNDERSTORM WARNING (destructive)', TOR: 'TORNADO WARNING', TORR: 'TORNADO WARNING (observed)',
                        TORP: 'TORNADO WARNING (particularly dangerous situation)', TORE: 'TORNADO EMERGENCY' };
  const radio = { heard: new Map(), last: [], inside: new Set(), banner: null, run: null };
  function radioCheck(c, now) {
    const mode = (st.vis && st.vis.wradio) || 'mute';
    if (mode === 'off') { if (WxRadio.playing()) WxRadio.stop(); radio.banner = null; radio.inside.clear(); return; }
    if (!c || !st.run || !c.p) return;
    if (st.run.run_id !== radio.run) { radio.run = st.run.run_id; radio.heard.clear(); radio.last.length = 0; radio.banner = null; }
    const here = activeWarnings(c.p[0] / 1000, c.p[1] / 1000).filter(w => mode !== 'tor' || w.kind === 'TOR');
    radio.inside = new Set(here.map(w => w.id));
    let best = null, bestR = -1;
    for (const w of here) {
      const code = w.code || w.kind, r = CODE_RANK[code] === undefined ? 0 : CODE_RANK[code], had = radio.heard.get(w.id);
      if (had !== undefined && had >= r) continue;
      radio.heard.set(w.id, r);
      if (r > bestR) { best = w; bestR = r; }
    }
    if (!best) return;
    const code = best.code || best.kind, r = st.run;
    const left = Number.isFinite(+best.t1) && Number.isFinite(+r.t) ? Math.max(1, Math.round((best.t1 - r.t) / 60)) : null;
    const until = left && r.model_ms ? new Date(r.model_ms + (best.t1 - r.t) * 1000).toISOString().slice(11, 16) + 'Z' : '';
    const hazard = String(best.hazard || '');
    radio.banner = { id: best.id, t0: now, kind: best.kind,
                     text: `${RADIO_TITLE[code] || code} for your location${until ? ` until ${until}` : ''}${hazard ? ` · ${hazard}` : ''}` };
    // what the voice reads (the hazard's brackets read as a pause)
    const said = hazard.replace(/\s*\(([^)]*)\)/g, ', $1');
    const name = best.kind === 'TOR' ? 'tornado warning' : best.kind === 'SVR' ? 'severe thunderstorm warning' : 'special weather statement';
    let text = `${code === 'TORE' ? 'This is a tornado emergency. ' : ''}A ${name} is in effect for your location${left ? ` for the next ${left} minute${left === 1 ? '' : 's'}` : ''}.`;
    if (said) text += ` Hazard: ${said}.`;
    if (code === 'TORP') text += ' This is a particularly dangerous situation.';
    if (code === 'SVRD') text += ' Destructive winds are possible.';
    if (best.kind === 'TOR') text += ' Take cover now.';
    const again = radio.last.some(l => l.storm === best.storm && l.kind === best.kind && l.r >= bestR && now - l.t < 300000);
    radio.last.push({ storm: best.storm, kind: best.kind, r: bestR, t: now });
    if (radio.last.length > 40) radio.last.shift();
    if (mode !== 'mute') WxRadio.alert({ kind: again ? 'SPS' : best.kind, text: again || best.kind === 'SPS' ? null : text, vol: st.vis.vol === undefined ? 0.7 : st.vis.vol });
  }
  // the banner: under the messages, the warning's text crawling across, while you are in it (25 s at least)
  // where (st.vis.wbanner): 'map' a small ticker just above the minimap (the default), 'big' the wide one across the
  // top of the screen, 'off' none (the radio still sounds, and the warning line stays in the top-left panel)
  function radioBanner(g, W, now) {
    const b = radio.banner;
    if (!b) return;
    if (now - b.t0 > 25000 && !radio.inside.has(b.id)) { radio.banner = null; return; }
    const where = (st.vis && st.vis.wbanner) || 'map', mm = st.mmRect;
    if (where === 'off') return;
    const small = where === 'map' && mm;
    const bw = small ? mm.S : Math.min(W - 40, 680), x = small ? mm.x0 : W / 2 - bw / 2;
    const h = small ? 22 : 30, y = small ? mm.y0 - h - 6 : 142, lab = small ? 'RADIO' : 'WEATHER RADIO';
    const fs = small ? 11 : 14, ty = small ? y + 15 : y + 20;
    g.save();
    g.fillStyle = b.kind === 'TOR' ? 'rgba(150,14,20,.88)' : b.kind === 'SVR' ? 'rgba(140,100,0,.88)' : 'rgba(20,70,120,.88)';
    roundRect(g, x, y, bw, h, 6); g.fill();
    g.font = `800 ${small ? 10 : 12}px Segoe UI`; g.textAlign = 'left';
    const lw = g.measureText(lab).width + (small ? 12 : 20);
    g.fillStyle = 'rgba(0,0,0,.35)'; roundRect(g, x, y, lw, h, 6); g.fill();
    g.fillStyle = (Math.floor((now - b.t0) / 500) % 2 && now - b.t0 < 8000) ? '#ffd0d0' : '#fff';
    g.fillText(lab, x + (small ? 6 : 10), small ? y + 15 : y + 19);
    g.beginPath(); g.rect(x + lw + 4, y, bw - lw - 8, h); g.clip();
    g.font = `700 ${fs}px Segoe UI`; g.fillStyle = '#fff';
    const tw = g.measureText(b.text).width, span = bw - lw - 8, gap = small ? 50 : 80, pace = small ? 55 : 70;
    if (tw <= span) g.fillText(b.text, x + lw + 8, ty);
    else {
      const off = ((now - b.t0) / 1000 * pace) % (tw + gap);
      g.fillText(b.text, x + lw + 8 - off, ty);
      g.fillText(b.text, x + lw + 8 - off + tw + gap, ty);
    }
    g.restore();
  }

  // ---------------------------------------------------------------- the minimap (a map you can zoom and drag)
  // st.mapKm: the side shown (any, by the wheel; M steps through MAP_STEPS); st.mmPan: the centre (world m) when
  // dragged away from the car, null while it follows the car.  The roads (the drivable ones, roads.js) and, close
  // in, the buildings are drawn over the map picture like a road map: cased lines, sized by class and zoom.
  const MAP_STEPS = [6, 20, 60, 150], MAP_MIN = 0.6, MAP_MAX = 300;
  // road classes (roads.js k: 0 motorway, 1 trunk, 2 primary, 3 secondary, 4 tertiary, 5 residential, 6 service,
  // 7 track): real width m, fill (dark map, light map), casing, the zoom (side km) above which it is left out
  const ROAD_STYLE = [
    { w: 24, dark: '#f0a52e', light: '#f6b74a', case: '#5a3a08', lcase: '#c48a22', max: 1e9 },
    { w: 20, dark: '#f3c04c', light: '#fbd06a', case: '#5c4410', lcase: '#c9a23c', max: 1e9 },
    { w: 15, dark: '#f6dc7a', light: '#fde89a', case: '#5f5326', lcase: '#c9b25a', max: 160 },
    { w: 12, dark: '#ffffff', light: '#ffffff', case: '#3d434b', lcase: '#a8adb4', max: 70 },
    { w: 10, dark: '#e8eaed', light: '#ffffff', case: '#3a4048', lcase: '#b4b9bf', max: 80 },
    { w: 8, dark: '#d3d7dc', light: '#ffffff', case: '#353a42', lcase: '#c2c6cb', max: 30 },
    // "minor": every residential, unclassified and service road (OpenFreeMap), most of the local network
    { w: 7, dark: '#c9ced4', light: '#ffffff', case: '#30353c', lcase: '#c2c6cb', max: 30 },
    { w: 4, dark: '#b39b74', light: '#d8c7a5', case: '#3a3226', lcase: '#a8977a', max: 10 },
  ];
  const mmCache = { roads: null, rPaths: null, rOrg: null, bGen: -1, bPath: null, bOrg: null };
  function roadPaths() {
    const polys = Roads.state.polys;
    if (polys !== mmCache.roads) {
      mmCache.roads = polys;
      const org = polys && polys.length && polys[0].pts.length ? [Math.round(polys[0].pts[0][0]), Math.round(polys[0].pts[0][1])] : [0, 0];
      const paths = ROAD_STYLE.map(() => ({ paved: new Path2D(), dirt: new Path2D(), n: 0 }));
      for (const { k, pv, pts } of polys || []) {
        const p = paths[Math.max(0, Math.min(7, k | 0))], path = pv ? p.paved : p.dirt;
        pts.forEach((q, i) => (i ? path.lineTo(q[0] - org[0], q[1] - org[1]) : path.moveTo(q[0] - org[0], q[1] - org[1])));
        p.n++;
      }
      mmCache.rPaths = paths; mmCache.rOrg = org;
    }
    return mmCache;
  }
  function buildingPath() {
    const s = Scenery.state, gen = s.bShapeGen !== undefined ? s.bShapeGen : s.bGen;   // (the footprints', not the damage's)
    if (gen !== mmCache.bGen) {
      mmCache.bGen = gen; mmCache.bOrg = s.bOrigin.slice();
      const p = new Path2D();
      for (const b of s.polys || []) {
        const P = b.P;
        p.moveTo(P[0], P[1]);
        for (let i = 2; i < P.length; i += 2) p.lineTo(P[i], P[i + 1]);
        p.closePath();
      }
      mmCache.bPath = p;
    }
    return mmCache;
  }
  function mapCentre() { const c = activeActor(); return st.mmPan || [c.p[0], c.p[1]]; }
  function mapButtons() {
    const r = st.mmRect;
    if (!r) return [];
    const b = 26, x = r.x0 + r.S - b - 8, y = r.y0 + r.S - b - 8;
    const btns = [{ id: 'ruler', x, y: r.y0 + r.S - 4 * b - 22, b, label: '📏' },
                  { id: 'in', x, y: r.y0 + r.S - 3 * b - 18, b, label: '+' }, { id: 'out', x, y: r.y0 + r.S - 2 * b - 14, b, label: '−' },
                  { id: 'car', x, y, b, label: '⌖' }];
    if (st.vis && st.vis.mmProduct !== 'none') {
      const playing = MiniMap.st.loop && MiniMap.st.loop.on;
      btns.push(
        { id: 'rprev', x: r.x0 + 8, y, b, label: '‹' },
        { id: 'rplay', x: r.x0 + 8 + b + 4, y, b, label: playing ? '⏸' : '▶' },
        { id: 'rnext', x: r.x0 + 8 + 2 * (b + 4), y, b, label: '›' }
      );
    }
    return btns;
  }
  function zoomMap(f, mx, my) {
    const r = st.mmRect, km = Math.max(MAP_MIN, Math.min(MAP_MAX, st.mapKm * f));
    if (r && st.mmPan && mx !== undefined) {
      // the point under the pointer stays where it is
      const [cx, cy] = mapCentre(), sc0 = r.S / (st.mapKm * 1000), sc1 = r.S / (km * 1000);
      const ox = mx - (r.x0 + r.S / 2), oy = my - (r.y0 + r.S / 2);
      st.mmPan = [cx + ox / sc0 - ox / sc1, cy - oy / sc0 + oy / sc1];
    }
    st.mapKm = km;
  }
  const inMap = (x, y) => { const r = st.mmRect; return r && !st.cinema && x >= r.x0 && x <= r.x0 + r.S && y >= r.y0 && y <= r.y0 + r.S; };
  const mapBtnAt = (x, y) => mapButtons().find(b => x >= b.x && x <= b.x + b.b && y >= b.y && y <= b.y + b.b);
  function mapClick(id) {
    if (id === 'in') zoomMap(1 / 1.6);
    else if (id === 'out') zoomMap(1.6);
    else if (id === 'car') st.mmPan = null;
    else if (id === 'ruler') rulerToggle();
    else if (id === 'rplay') say(MiniMap.toggleLoop() ? 'Radar 30-min loop playing' : 'Radar loop paused', 1200);
    else if (id === 'rprev') MiniMap.stepFrame(-1);
    else if (id === 'rnext') MiniMap.stepFrame(1);
  }
  const fmtKm = k => (k < 1 ? `${Math.round(k * 1000)} m` : k < 10 ? `${k.toFixed(1).replace(/\.0$/, '')} km` : `${Math.round(k)} km`);

  // ---------------------------------------------------------------- the minimap's ruler (I, or 📏 on the map)
  // Like the viewer's (map.js): clicks add points (world m, so it stays put as the map pans, zooms and follows);
  // a point within 8 px of the car, a tornado or another chaser snaps onto it and follows it live (k: 'car', 'tor',
  // 'o' + id).  Backspace: the last point off; Esc or right-click on the map: clear; I again: off (and clear).
  const ruler = { on: false, pts: [], hover: null, snap: { x: 0, y: 0, k: '', id: null, d: 0, X: 0, Y: 0 } }, R_DASH = [6, 4], R_SOLID = [];
  function rulerToggle() {
    ruler.on = !ruler.on; ruler.pts.length = 0;
    say(ruler.on ? 'Ruler on (I): click the minimap to measure · Backspace: undo · Esc / right-click: clear' : 'Ruler off', 2000);
  }
  // what is under the minimap pixel (x, y): into ruler.snap (no allocation), snapped to the car / a tornado / a chaser
  function rulerNear(px, py, k, id) {
    const s = ruler.snap, d = (px - s.X) * (px - s.X) + (py - s.Y) * (py - s.Y);
    if (d < s.d) { s.d = d; s.x = px; s.y = py; s.k = k; s.id = id; }
  }
  function rulerAt(x, y) {
    const r = st.mmRect, sc = r.S / (st.mapKm * 1000), c = st.mmPan || activeActor().p, s = ruler.snap;
    s.X = c[0] + (x - (r.x0 + r.S / 2)) / sc; s.Y = c[1] - (y - (r.y0 + r.S / 2)) / sc; s.d = 64 / (sc * sc);   // (8 px)
    s.x = s.X; s.y = s.Y; s.k = ''; s.id = null;
    if (!st.spec) rulerNear(st.car.p[0], st.car.p[1], 'car', null);
    for (const t of st.mmTors || []) rulerNear(t.x, t.y, 'tor', t.id);
    for (const o of onMap()) { const q = o.fp || o.p; rulerNear(q[0], q[1], 'o', o.id); }
    return s;
  }
  function rulerAdd(x, y) {
    const s = rulerAt(x, y), q = ruler.pts[ruler.pts.length - 1], sc = st.mmRect.S / (st.mapKm * 1000);
    if (q && Math.hypot(s.x - q.x, s.y - q.y) * sc <= 4) return;       // (a double-click's 2nd click)
    ruler.pts.push({ x: s.x, y: s.y, k: s.k, id: s.id });
  }
  // a snapped point where its car / tornado / chaser is now (left where it was last seen once that is gone)
  function rulerLive(p) {
    if (p.k === 'car') { if (st.car && !st.spec) { p.x = st.car.p[0]; p.y = st.car.p[1]; } }
    else if (p.k === 'tor') { for (const t of tornadoes()) if (t.id === p.id) { p.x = t.x; p.y = t.y; break; } }
    else if (p.k === 'o') { for (const o of st.lastOthers || []) if (o.id === p.id) { const q = hostOf(o)?.p || o.fp || o.p; p.x = q[0]; p.y = q[1]; break; } }
  }
  const brgTxt = (dx, dy) => { const b = (Math.atan2(dx, dy) * 180 / Math.PI + 360) % 360; return `${Math.round(b) % 360}° ${COMPASS[Math.round(b / 22.5) % 16]}`; };
  const fmtEta = s => (s < 60 ? '<1 min' : s < 3600 ? `${Math.round(s / 60)} min` : `${Math.floor(s / 3600)} h ${String(Math.round(s / 60) % 60).padStart(2, '0')} min`);
  function rulerLabel(g, txt, x, y, bold) {       // white on a dark pill: reads over any map (as map.js's)
    g.font = (bold ? '700' : '600') + ' 11px Segoe UI, sans-serif';
    const w = g.measureText(txt).width + 10;
    g.fillStyle = 'rgba(8,12,18,.82)'; g.fillRect(x - w / 2, y - 9, w, 18);
    g.strokeStyle = 'rgba(255,255,255,.35)'; g.lineWidth = 1; g.strokeRect(x - w / 2 + 0.5, y - 8.5, w - 1, 17);
    g.fillStyle = '#fff'; g.fillText(txt, x - w / 2 + 5, y);
  }
  function rulerStroke(g, dash) {
    g.setLineDash(R_SOLID); g.strokeStyle = 'rgba(0,0,0,.75)'; g.lineWidth = 4.5; g.stroke();
    g.setLineDash(dash ? R_DASH : R_SOLID); g.strokeStyle = dash ? '#ffe066' : '#fff'; g.lineWidth = 2; g.stroke(); g.setLineDash(R_SOLID);
  }
  // drawn by minimap() inside its clip, over its other overlays (map centre cx, cy; sc px per m)
  function rulerDraw(g, x0, y0, S, cx, cy, sc) {
    const R = ruler, n = R.pts.length, ox = x0 + S / 2, oy = y0 + S / 2;
    g.save();
    g.lineCap = 'round'; g.lineJoin = 'round'; g.textBaseline = 'middle'; g.textAlign = 'left';
    rulerLabel(g, '📏 Ruler (I) · Backspace: undo · Esc: clear', x0 + S / 2, y0 + 32);
    for (let i = 0; i < n; i++) rulerLive(R.pts[i]);
    const hv = R.hover && inMap(R.hover[0], R.hover[1]) && !mapBtnAt(R.hover[0], R.hover[1]) ? rulerAt(R.hover[0], R.hover[1]) : null;
    if (n > 1) {                                 // the polyline: dark casing under white
      g.beginPath();
      for (let i = 0; i < n; i++) { const p = R.pts[i], x = ox + (p.x - cx) * sc, y = oy - (p.y - cy) * sc; if (i) g.lineTo(x, y); else g.moveTo(x, y); }
      rulerStroke(g, false);
    }
    if (n && hv) {                               // the live segment to the cursor: dashed yellow
      const q = R.pts[n - 1];
      g.beginPath(); g.moveTo(ox + (q.x - cx) * sc, oy - (q.y - cy) * sc); g.lineTo(ox + (hv.x - cx) * sc, oy - (hv.y - cy) * sc);
      rulerStroke(g, true);
    }
    let total = 0;
    for (let i = 0; i < n; i++) {                // the points (a snapped one ringed in cyan)
      const p = R.pts[i], x = ox + (p.x - cx) * sc, y = oy - (p.y - cy) * sc;
      if (i) total += Math.hypot(p.x - R.pts[i - 1].x, p.y - R.pts[i - 1].y);
      g.fillStyle = '#fff'; g.strokeStyle = '#000'; g.lineWidth = 1.5;
      g.beginPath(); g.arc(x, y, 3.5, 0, 7); g.fill(); g.stroke();
      if (p.k) { g.strokeStyle = '#4fe3ff'; g.lineWidth = 2; g.beginPath(); g.arc(x, y, 8, 0, 7); g.stroke(); }
    }
    if (hv && hv.k) { g.strokeStyle = '#4fe3ff'; g.lineWidth = 2; g.beginPath(); g.arc(ox + (hv.x - cx) * sc, oy - (hv.y - cy) * sc, 8, 0, 7); g.stroke(); }
    for (let i = 1; i < n; i++) {                // each segment's length at its middle
      const a = R.pts[i - 1], b = R.pts[i];
      rulerLabel(g, fmtDist(Math.hypot(b.x - a.x, b.y - a.y)), ox + ((a.x + b.x) / 2 - cx) * sc, oy - ((a.y + b.y) / 2 - cy) * sc - 12);
    }
    // the ETA to the end point at the speed now: along the line when it starts at the car, else straight there
    const c = st.spec ? null : st.car, v = c ? Math.abs(c.forwardSpeed) : 0, last = R.pts[n - 1];
    let eta = '';
    if (n && v > 2 && !(n === 1 && last.k === 'car')) {
      const d = R.pts[0].k === 'car' ? total : Math.hypot(last.x - c.p[0], last.y - c.p[1]);
      eta = `~${fmtEta(d / v)} at ${Math.round(v * (st.units === 'mph' ? 2.23694 : 3.6))} ${st.units}`;
    }
    if (n && hv) {                               // the live segment: length and bearing by the cursor, the total under it
      const hx = ox + (hv.x - cx) * sc, hy = oy - (hv.y - cy) * sc, dx = hv.x - last.x, dy = hv.y - last.y, d = Math.hypot(dx, dy);
      rulerLabel(g, `${fmtDist(d)} · ${brgTxt(dx, dy)}`, hx, hy + 20);
      if (n > 1) rulerLabel(g, `Total ${fmtDist(total + d)}`, hx, hy + 39, true);
      if (eta) rulerLabel(g, eta, hx, hy + (n > 1 ? 58 : 39));
    } else if (n > 1 || (n && eta)) {            // else by the end point: the last leg's bearing (live to a tornado), total, ETA
      const x = ox + (last.x - cx) * sc, y = oy - (last.y - cy) * sc;
      let yy = y + 20;
      if (n > 1) {
        const a = R.pts[n - 2];
        rulerLabel(g, `${n > 2 ? 'Total ' + fmtDist(total) : fmtDist(total)} · ${brgTxt(last.x - a.x, last.y - a.y)}`, x, yy, true); yy += 19;
      }
      if (eta) rulerLabel(g, eta, x, yy);
    }
    g.restore();
  }

  function minimap(g, W, H, tors) {
    const v = st.vis, big = v.mmBig === 'big';
    const S = big ? Math.min(H - 140, W * 0.5) : Math.min(260, W * 0.3), x0 = W - S - 16, y0 = H - S - 16, c = st.car;
    st.mmRect = { x0, y0, S };
    const [cx, cy] = mapCentre();
    const R = st.mapKm * 1000 / 2, sc = S / (2 * R);
    const P = (x, y) => [x0 + S / 2 + (x - cx) * sc, y0 + S / 2 - (y - cy) * sc];
    g.save();
    g.fillStyle = 'rgba(14,20,16,.85)'; roundRect(g, x0, y0, S, S, 10); g.fill(); g.clip();
    // the real map and the radar under everything (minimap.js)
    MiniMap.draw(g, x0, y0, S, cx / 1000, cy / 1000, st.mapKm / 2,
                 { base: v.mmBase, product: v.mmProduct, site: v.mmSite, opacity: v.mmOpacity, dim: v.mmDim });
    const dark = v.mmBase === 'osmdark' || v.mmBase === 'none' || v.mmBase.startsWith('sat');
    // the buildings, close in
    if (st.mapKm <= 3 && Scenery.state.polys && Scenery.state.polys.length) {
      const m = buildingPath();
      g.save();
      g.translate(...P(m.bOrg[0], m.bOrg[1])); g.scale(sc, -sc);
      g.globalAlpha = Math.min(1, (3 - st.mapKm) / 1.2) * 0.9;
      g.fillStyle = dark ? '#5d636b' : '#d6d1c6'; g.fill(m.bPath);
      g.lineWidth = 1 / sc; g.strokeStyle = dark ? '#7a8088' : '#bdb6a8'; g.stroke(m.bPath);
      g.restore();
    }
    // the roads: casings first, then the fills, the small roads under the big
    if (Roads.state.polys && Roads.state.polys.length) {
      const m = roadPaths();
      g.save();
      g.translate(...P(m.rOrg[0], m.rOrg[1])); g.scale(sc, -sc);
      g.lineCap = 'round'; g.lineJoin = 'round';
      const width = k => Math.max(k <= 1 ? 2.6 : k <= 3 ? 2 : 1.3, Math.min(22, ROAD_STYLE[k].w * sc)) / sc;
      for (const pass of ['case', 'fill']) {
        for (let k = 7; k >= 0; k--) {
          const s = ROAD_STYLE[k], p = m.rPaths[k];
          if (!p.n || st.mapKm > s.max) continue;
          const w = width(k);
          if (pass === 'case') {
            g.strokeStyle = dark ? s.case : s.lcase; g.lineWidth = w + 1.6 / sc;
            g.setLineDash([]); g.stroke(p.paved); g.stroke(p.dirt);
          } else {
            g.strokeStyle = dark ? s.dark : s.light; g.lineWidth = w;
            g.setLineDash([]); g.stroke(p.paved);
            g.strokeStyle = dark ? '#b39b74' : '#d8c7a5'; g.setLineDash([4 / sc, 3 / sc]); g.stroke(p.dirt); g.setLineDash([]);
          }
        }
      }
      g.restore();
    }
    // the dynamic drylines (sim._dryline_json): a tan line, open scallops toward the moist air
    for (const dl of (st.run && st.run.drylines) || []) {
      const pts = dl.points;
      if (!pts || pts.length < 2) continue;
      g.strokeStyle = '#d9a35b'; g.lineWidth = 2.5; g.setLineDash([]); g.beginPath();
      pts.forEach((p, i) => { const s = P(p[0], p[1]); if (i) g.lineTo(s[0], s[1]); else g.moveTo(s[0], s[1]); }); g.stroke();
      g.lineWidth = 1.8;
      for (let i = 2; i < pts.length - 1; i += 3) {
        const dx = pts[i + 1][0] - pts[i - 1][0], dy = pts[i + 1][1] - pts[i - 1][1], L = Math.hypot(dx, dy) || 1;
        const m = -(dl.side || 1), nx = m * -dy / L, ny = m * dx / L;        // toward the moist side (world)
        const s = P(pts[i][0], pts[i][1]), ang = Math.atan2(-ny, nx);       // (screen y runs down)
        g.beginPath(); g.arc(s[0], s[1], 4.5, ang - Math.PI / 2, ang + Math.PI / 2); g.stroke();
      }
    }
    // the warnings
    for (const w of (st.run && st.run.warnings) || []) {
      if (!w.active || !w.poly) continue;
      g.strokeStyle = w.kind === 'TOR' ? '#ff3030' : w.kind === 'SVR' ? '#ffd23a' : '#7fd0ff'; g.lineWidth = 2;
      g.beginPath(); w.poly.forEach((p, i) => { const s = P(p[0] * 1000, p[1] * 1000); if (i) g.lineTo(s[0], s[1]); else g.moveTo(s[0], s[1]); }); g.closePath(); g.stroke();
    }
    // the tornadoes and their tracks
    for (const t of tors) {
      if (t.pts && t.pts.length > 1) {
        g.strokeStyle = 'rgba(255,120,120,.8)'; g.lineWidth = 2; g.beginPath();
        t.pts.forEach((p, i) => { const s = P(p[1], p[2]); if (i) g.lineTo(s[0], s[1]); else g.moveTo(s[0], s[1]); }); g.stroke();
      }
      let s = P(t.x, t.y);
      const off = s[0] < x0 || s[0] > x0 + S || s[1] < y0 || s[1] > y0 + S;
      s = [Math.max(x0 + 8, Math.min(x0 + S - 8, s[0])), Math.max(y0 + 8, Math.min(y0 + S - 8, s[1]))];
      g.fillStyle = off ? 'rgba(255,60,60,.6)' : '#ff3b3b'; g.beginPath(); g.arc(s[0], s[1], 6, 0, 7); g.fill();
      g.strokeStyle = '#fff'; g.lineWidth = 1.5; g.stroke();
    }
    if (lightningOn()) Lightning.map(g, P, performance.now());
    if (pfOn() && PowerFlash.marks) pfMap(g, P, performance.now());
    if (!st.spec) probeMap(g, P);
    if (sirensOn() && st.mapKm <= 25) Sirens.map(g, P, x0, y0, S);
    // the gas stations (close in) and the route to one
    {
      const R = Stations.route;
      if (R.pts) {
        g.strokeStyle = 'rgba(4,18,28,.8)'; g.lineWidth = 6; g.lineCap = 'round'; g.lineJoin = 'round';
        const line = () => { g.beginPath(); R.pts.forEach((q, i) => { const s = P(q[0], q[1]); if (i) g.lineTo(s[0], s[1]); else g.moveTo(s[0], s[1]); }); };
        line(); g.stroke();
        g.strokeStyle = '#3fd4ff'; g.lineWidth = 3.5; line(); g.stroke();
      }
      if (st.mapKm <= 25) for (const sn of Stations.state.list) {
        const s = P(sn.x, sn.y);
        if (s[0] < x0 - 8 || s[0] > x0 + S + 8 || s[1] < y0 - 8 || s[1] > y0 + S + 8) continue;
        const dest = R.dest === sn;
        g.fillStyle = dest ? '#3fd4ff' : '#f0a020'; g.strokeStyle = '#fff'; g.lineWidth = 1.2;
        roundRect(g, s[0] - 5, s[1] - 5, 10, 10, 2); g.fill(); g.stroke();
        g.fillStyle = '#1a1206'; g.fillRect(s[0] - 2.2, s[1] - 2.8, 3.4, 5.6);
        if (st.mapKm <= 3 || dest) { g.font = '600 10px Segoe UI'; g.textAlign = 'left'; g.fillStyle = '#fff'; g.fillText(sn.name, s[0] + 8, s[1] + 3); }
      }
    }
    if (st.extraMap) st.extraMap(g, P);
    // the car (at the edge, pointing, when the map is dragged away from it); a spectator: where it watches from
    if (st.spec) specMap(g, P, x0, y0, S);
    else {
      const me = activeActor(), yaw = headingOf(me);
      if (st.foot && !st.riding) {
        const q = P(c.p[0], c.p[1]);
        g.fillStyle = '#4fc3ff'; g.strokeStyle = '#fff'; g.lineWidth = 1.5; g.fillRect(q[0] - 4, q[1] - 4, 8, 8); g.strokeRect(q[0] - 4, q[1] - 4, 8, 8);
      }
      let s = P(me.p[0], me.p[1]);
      const away = s[0] < x0 || s[0] > x0 + S || s[1] < y0 || s[1] > y0 + S;
      s = [Math.max(x0 + 10, Math.min(x0 + S - 10, s[0])), Math.max(y0 + 10, Math.min(y0 + S - 10, s[1]))];
      g.save();
      g.translate(s[0], s[1]); g.rotate(-yaw);
      g.globalAlpha = away ? 0.6 : 1;
      g.fillStyle = '#4fc3ff'; g.strokeStyle = '#fff'; g.lineWidth = 1.5;
      g.beginPath(); g.moveTo(9, 0); g.lineTo(-6, 6); g.lineTo(-3, 0); g.lineTo(-6, -6); g.closePath(); g.fill(); g.stroke();
      g.restore();
    }
    st.mmTors = tors;                               // (what the ruler snaps to)
    if (ruler.on) rulerDraw(g, x0, y0, S, cx, cy, sc);
    // the zoom and back-to-the-car buttons
    for (const b of mapButtons()) {
      const hot = (b.id === 'car' && st.mmPan) || (b.id === 'ruler' && ruler.on);
      g.fillStyle = hot ? 'rgba(79,195,255,.9)' : 'rgba(8,12,18,.72)'; roundRect(g, b.x, b.y, b.b, b.b, 6); g.fill();
      g.strokeStyle = 'rgba(255,255,255,.25)'; g.lineWidth = 1; g.stroke();
      g.fillStyle = hot ? '#04121c' : '#e8eef4'; g.font = '600 17px Segoe UI'; g.textAlign = 'center';
      g.fillText(b.label, b.x + b.b / 2, b.y + b.b / 2 + 6);
    }
    // a scale bar
    const nice = [10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000, 20000, 50000, 100000];
    const len = nice.reduce((a, m) => (m * sc <= S * 0.25 ? m : a), nice[0]);
    const sx0 = v.mmProduct !== 'none' ? x0 + 100 : x0 + 10;
    g.strokeStyle = 'rgba(240,244,248,.9)'; g.lineWidth = 2;
    g.beginPath(); g.moveTo(sx0, y0 + S - 12); g.lineTo(sx0 + len * sc, y0 + S - 12); g.stroke();
    g.font = '10px Segoe UI'; g.textAlign = 'left'; g.fillStyle = 'rgba(240,244,248,.95)';
    g.fillText(len >= 1000 ? `${len / 1000} km` : `${len} m`, sx0 + 2, y0 + S - 17);
    g.restore();
    g.font = '11px Segoe UI'; g.fillStyle = 'rgba(220,230,240,.8)'; g.textAlign = 'left';
    const lab = `N ↑  ${fmtKm(st.mapKm)} (M)  ${MiniMap.label(v.mmProduct)}${v.mmProduct !== 'none' ? ' (K)' : ''}${st.mmPan ? (ruler.on ? '  · dragged: ⌖ to follow' : '  · dragged: ⌖ or double-click to follow') : ''}`;
    g.fillStyle = 'rgba(8,12,18,.6)'; roundRect(g, x0 + 4, y0 + 4, Math.min(S - 8, g.measureText(lab).width + 10), 17, 5); g.fill();
    g.fillStyle = 'rgba(230,236,242,.95)';
    g.save(); g.beginPath(); g.rect(x0 + 4, y0, S - 8, 30); g.clip();
    g.fillText(lab, x0 + 9, y0 + 16);
    g.restore();
  }

  // ---------------------------------------------------------------- the big map: where to start, where to go
  // A full-screen map (the minimap's picture and radar, minimap.js slot 'pick') with the warnings, the storm cells,
  // the tornadoes, the other chasers and the suggested start; a click (not a drag) picks the spot (world m), and the
  // car goes onto the nearest road there.  Resolves [x, y], 'auto' (ahead of the storm) or null (cancelled).
  const pick = { open: false, cx: 0, cy: 0, km: 90, drag: null, hover: null, done: null, raf: 0 };
  // a spot `dist` m ahead of the storm and to the right of its motion: the inflow side, where chasers come from
  function startNear(s, dist) {
    const sp = Math.hypot(...s.v) || 1, ux = s.v[0] / sp, uy = s.v[1] / sp, a = -1.0;
    const dx = ux * Math.cos(a) - uy * Math.sin(a), dy = ux * Math.sin(a) + uy * Math.cos(a);
    return [s.x + dx * dist, s.y + dy * dist];
  }
  function openPicker(msg) {
    const c = st.car ? activeActor() : null, s = storm(), driving = c && (st.spawned || !!st.spec);
    const at = driving ? [c.p[0], c.p[1]] : s ? [s.x, s.y] : [0, 0];
    Object.assign(pick, { open: true, cx: at[0], cy: at[1], km: driving ? 40 : 90, drag: null, hover: null });
    $('pickMsg').textContent = msg;
    $('picker').classList.remove('hidden');
    return new Promise(res => { pick.done = res; drawPicker(); });
  }
  function closePicker(v) {
    if (!pick.open) return;
    pick.open = false; $('picker').classList.add('hidden');
    cancelAnimationFrame(pick.raf);
    const d = pick.done; pick.done = null;
    if (d) d(v);
  }
  function pickGeom() {
    const cv = $('pickCv'), W = cv.clientWidth, H = cv.clientHeight, S = Math.max(W, H);
    return { W, H, S, x0: (W - S) / 2, y0: (H - S) / 2, sc: S / (pick.km * 1000) };
  }
  const pickToWorld = (mx, my) => { const G = pickGeom(); return [pick.cx + (mx - G.W / 2) / G.sc, pick.cy - (my - G.H / 2) / G.sc]; };
  function drawPicker() {
    if (!pick.open) return;
    pick.raf = requestAnimationFrame(drawPicker);
    const cv = $('pickCv'), dpr = Math.min(window.devicePixelRatio || 1, 2), G = pickGeom();
    if (cv.width !== Math.round(G.W * dpr) || cv.height !== Math.round(G.H * dpr)) { cv.width = Math.round(G.W * dpr); cv.height = Math.round(G.H * dpr); }
    const g = cv.getContext('2d'), v = st.vis;
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    g.fillStyle = '#0e1410'; g.fillRect(0, 0, G.W, G.H);
    MiniMap.draw(g, G.x0, G.y0, G.S, pick.cx / 1000, pick.cy / 1000, pick.km / 2,
                 { base: v.mmBase === 'none' ? 'osmdark' : v.mmBase, product: v.mmProduct, site: v.mmSite, opacity: v.mmOpacity, dim: v.mmDim, slot: 'pick' });
    const P = (x, y) => [G.W / 2 + (x - pick.cx) * G.sc, G.H / 2 - (y - pick.cy) * G.sc];
    const label = (t, x, y, col) => {
      g.font = '600 12px Segoe UI'; g.textAlign = 'left';
      const w = g.measureText(t).width + 10;
      g.fillStyle = 'rgba(8,12,18,.7)'; roundRect(g, x, y - 13, w, 18, 5); g.fill();
      g.fillStyle = col; g.fillText(t, x + 5, y);
    };
    for (const w of (st.run && st.run.warnings) || []) {
      if (!w.active || !w.poly) continue;
      g.strokeStyle = w.kind === 'TOR' ? '#ff3030' : w.kind === 'SVR' ? '#ffd23a' : '#7fd0ff'; g.lineWidth = 2;
      g.beginPath(); w.poly.forEach((p, i) => { const s = P(p[0] * 1000, p[1] * 1000); if (i) g.lineTo(s[0], s[1]); else g.moveTo(s[0], s[1]); }); g.closePath(); g.stroke();
    }
    // the storm cells: a ring, their motion, their name
    for (const cl of ((st.run && st.run.tracks) || []).filter(c => c.ended === null || c.ended === undefined)) {
      const s = P(cl.x, cl.y), sp = Math.hypot(cl.vx || 0, cl.vy || 0);
      g.strokeStyle = 'rgba(255,255,255,.9)'; g.lineWidth = 2; g.beginPath(); g.arc(s[0], s[1], 8, 0, 7); g.stroke();
      if (sp > 0.5) {
        const ex = s[0] + cl.vx / sp * 26, ey = s[1] - cl.vy / sp * 26;
        g.beginPath(); g.moveTo(s[0], s[1]); g.lineTo(ex, ey); g.stroke();
      }
      label(`storm ${cl.id}`, s[0] + 11, s[1] - 6, '#e6edf3');
    }
    for (const t of tornadoes()) {
      const s = P(t.x, t.y);
      g.fillStyle = '#ff3b3b'; g.strokeStyle = '#fff'; g.lineWidth = 1.5; g.beginPath(); g.arc(s[0], s[1], 7, 0, 7); g.fill(); g.stroke();
      label(`tornado ${t.id}${t.ef !== null && t.ef !== undefined ? ' EF' + t.ef : ''}`, s[0] + 10, s[1] + 4, '#ffd0d0');
    }
    if (pfOn() && PowerFlash.marks) pfMap(g, P, performance.now(), 1.6);   // 3.4.10: the last minute's power flashes
    // the suggested starts
    const s = storm();
    if (s) for (const [d, nm] of [[12000, 'ahead of the storm'], [4000, 'close']]) {
      const q = P(...startNear(s, d));
      g.fillStyle = '#5ee08a'; g.strokeStyle = '#06210f'; g.lineWidth = 1.5; g.beginPath(); g.arc(q[0], q[1], 5, 0, 7); g.fill(); g.stroke();
      label(nm, q[0] + 8, q[1] + 4, '#b8f5cc');
    }
    remoteMap(g, P);
    if (st.car && st.spawned && !st.spec) {
      const me = activeActor(), q = P(me.p[0], me.p[1]);
      g.save(); g.translate(q[0], q[1]); g.rotate(-headingOf(me));
      g.fillStyle = '#4fc3ff'; g.strokeStyle = '#fff'; g.lineWidth = 1.5;
      g.beginPath(); g.moveTo(10, 0); g.lineTo(-7, 7); g.lineTo(-3, 0); g.lineTo(-7, -7); g.closePath(); g.fill(); g.stroke();
      g.restore();
      label('you', q[0] + 12, q[1] + 4, '#bfe9ff');
    }
    // under the pointer: where that is from the storm
    if (pick.hover && !pick.drag) {
      const [mx, my] = pick.hover, [wx, wy] = pickToWorld(mx, my);
      g.strokeStyle = 'rgba(255,255,255,.8)'; g.lineWidth = 1;
      g.beginPath(); g.moveTo(mx - 12, my); g.lineTo(mx + 12, my); g.moveTo(mx, my - 12); g.lineTo(mx, my + 12); g.stroke();
      if (s) {
        const d = Math.hypot(wx - s.x, wy - s.y);
        label(`${(d / 1000).toFixed(1)} km ${bearing(wx - s.x, wy - s.y)} of ${s.what} · click to go here`, mx + 14, my + 22, '#fff');
      }
    }
    const nice = [100, 200, 500, 1000, 2000, 5000, 10000, 20000, 50000, 100000];
    const len = nice.reduce((a, m) => (m * G.sc <= 160 ? m : a), nice[0]);
    g.strokeStyle = '#fff'; g.lineWidth = 2; g.beginPath(); g.moveTo(20, G.H - 24); g.lineTo(20 + len * G.sc, G.H - 24); g.stroke();
    label(len >= 1000 ? `${len / 1000} km` : `${len} m`, 20, G.H - 32, '#fff');
  }
  function bindPicker() {
    const cv = $('pickCv');
    const at = e => { const r = cv.getBoundingClientRect(); return [e.clientX - r.left, e.clientY - r.top]; };
    cv.addEventListener('mousedown', e => { pick.drag = { x: e.clientX, y: e.clientY, cx: pick.cx, cy: pick.cy, moved: false }; });
    window.addEventListener('mousemove', e => {
      if (!pick.open) return;
      if (pick.drag) {
        const dx = e.clientX - pick.drag.x, dy = e.clientY - pick.drag.y, sc = pickGeom().sc;
        if (Math.abs(dx) + Math.abs(dy) > 4) pick.drag.moved = true;
        if (pick.drag.moved) { pick.cx = pick.drag.cx - dx / sc; pick.cy = pick.drag.cy + dy / sc; }
      }
      pick.hover = e.target === cv ? at(e) : null;
    });
    window.addEventListener('mouseup', e => {
      if (!pick.open || !pick.drag) return;
      const d = pick.drag; pick.drag = null;
      if (!d.moved && e.target === cv) closePicker(pickToWorld(...at(e)));
    });
    cv.addEventListener('wheel', e => {
      e.preventDefault();
      const [mx, my] = at(e), [wx, wy] = pickToWorld(mx, my);
      pick.km = Math.max(2, Math.min(400, pick.km * Math.pow(1.0015, e.deltaY)));
      const G = pickGeom();                             // the point under the pointer stays put
      pick.cx = wx - (mx - G.W / 2) / G.sc; pick.cy = wy + (my - G.H / 2) / G.sc;
    }, { passive: false });
    $('pickAuto').onclick = () => closePicker('auto');
    $('pickCancel').onclick = () => closePicker(null);
  }
  // the car to (x, y) world m, facing the storm: it waits there until the roads around have come in, then goes
  // onto the nearest one (like the start)
  function teleport(x, y) {
    if (st.spec) { specFlyTo(x, y); return; }        // (a spectator: the free camera there)
    if (st.foot) { say('Get back in the car (F) to teleport', 2000); return; }
    const c = st.car;
    if (!c) return;
    st.riding = null;                                 // (from a ride: your own car goes there, with you in it)
    const s = storm(), yaw = s ? Math.atan2(s.y - y, s.x - x) : c.yaw;
    WorldLink.moved();
    groundJump();
    c.reset(x, y, yaw);
    camCut('teleport'); st.cam.yaw = yaw; st.cam.eye = null;
    Object.assign(st, { spawned: false, dropT: 0, offroadStart: null, mmPan: null,
                        spawnHint: { x, y, yaw, what: s ? s.what : 'the storm' } });
    say('Going there: loading the roads…', 4000);
  }
  async function goSomewhere() {
    if (st.spec) { specGo(); return; }
    if (!st.car || pick.open) return;
    if (st.foot) { say('Get back in the car (F) to teleport', 2000); return; }
    const p = await openPicker(`Click where you want to go · wheel: zoom · drag: pan · ${keyLabel('KeyG')} or Esc: close`);
    const s = storm();
    if (p === 'auto' && s) teleport(...startNear(s, 12000));
    else if (Array.isArray(p)) teleport(p[0], p[1]);
  }

  function dash(g, W, H, fov = 1.2) {
    // the dashboard and the A pillars, seen from the driver's seat: drawn for the 1× lens, and grown or shrunk about the
    // picture's middle with it.  What a wider lens shows past the picture's 1× edges is drawn too (beyond a pillar: the side window)
    const k = Math.tan(0.6) / Math.tan(fov / 2);
    g.save(); g.translate(W / 2, H / 2); g.scale(k, k); g.translate(-W / 2, -H / 2);
    g.fillStyle = 'rgba(10,10,12,.96)';
    g.beginPath(); g.moveTo(-W, H * 2); g.lineTo(-W, H * 0.96); g.lineTo(0, H * 0.8); g.quadraticCurveTo(W * 0.5, H * 0.72, W, H * 0.8); g.lineTo(W * 2, H * 0.96); g.lineTo(W * 2, H * 2); g.fill();
    const pillar = (xTop, xLow, yLow, wide) => {         // (its inner edge: from xTop at the top to xLow at yLow)
      const x = y => xTop + (xLow - xTop) * y / yLow, a = -H, b = H * 0.84;
      g.beginPath(); g.moveTo(x(a), a); g.lineTo(x(b), b); g.lineTo(x(b) + wide, b); g.lineTo(x(a) + wide, a); g.fill();
    };
    pillar(W * 0.07, 0, H * 0.75, -W * 0.1); pillar(W * 0.9, W, H * 0.72, W * 0.13);
    g.fillStyle = 'rgba(30,30,34,.98)'; g.beginPath(); g.arc(W * 0.33, H * 1.02, H * 0.2, Math.PI, 2 * Math.PI); g.fill();
    g.strokeStyle = '#111'; g.lineWidth = H * 0.025; g.beginPath(); g.arc(W * 0.33, H * 1.02, H * 0.2, Math.PI * 1.05, Math.PI * 1.95); g.stroke();
    g.restore();
  }

  // ---------------------------------------------------------------- the other chasers
  const mounts = new Map();                         // kind -> the wheels' mounts (from a car of that kind)
  function wheelMounts(kind) {
    if (!mounts.has(kind)) mounts.set(kind, new CarPhys.Car(kind, () => ({ h: 0, n: [0, 0, 1], ...SURF.asphalt })).wheels.map(w => w.mount));
    return mounts.get(kind);
  }
  // whom you ride with or watch went somewhere else at once (net.js cut): the ground and the map there, not a flight
  function rideJump() {
    const id = st.spec ? specCarId() : st.riding, o = id ? watchedRaw(id) : null, was = st.rideCut;
    st.rideCut = o ? { id, cut: o.cut } : null;
    if (o && was && was.id === id && was.cut !== o.cut) { farJump(); st.cam.eye = null; }
  }
  function remoteCars() {
    const list = Net.others();
    st.lastOthers = list;
    rideJump();
    return list.map(o => {
      const kind = CarPhys.SPECS[o.kind] ? o.kind : 'suv', M = CarPhys.qmat(o.q), up = M[2], m = wheelMounts(kind);
      // set on our own ground at the height they are above theirs (older pages send no hg: as sent)
      const z = Number.isFinite(o.hg) ? surfAt(o.p[0], o.p[1]).h + o.hg : o.p[2];
      const p = [o.p[0], o.p[1], z];
      o.p = p;                                          // the name tag over it (st.lastOthers) goes by this too
      const wheels = m.map((mt, i) => {
        const w = CarPhys.toWorld(M, mt);
        return { c: [p[0] + w[0] - up[0] * o.L[i], p[1] + w[1] - up[1] * o.L[i], p[2] + w[2] - up[2] * o.L[i]],
                 steer: i < 2 ? o.st[i] : 0, spin: o.sp[i], left: i % 2 === 0 };
      });
      const probe = Probes.isProbe(kind) ? probeState({ id: o.id, p, M, v: o.v || [0, 0, 0], wind: windAt(p[0], p[1], p[2] + 1),
                                                         steer: (o.st[0] + o.st[1]) / 2, brake: !!o.b, reverse: o.g === -1, bar: !!o.lb,
                                                         head: !!o.hl || (st.night && st.night.dayK < 0.6) }, 1, performance.now()) : null;
      const glassOn = !((st.riding === o.id || (st.spec && specCarId() === o.id)) && st.cam.mode !== 'chase');
      if (probe && !glassOn) probe.glass = false;
      return { remote: true, kind, color: o.color, p, M, wheels, hidden: !!o.pas, decal: o.decal, probe };
    }).concat(list.filter(o => o.f && !o.pas).map(o => {
      let w = walkers.get(o.id);
      if (!w) walkers.set(o.id, w = new Walker.Person(0, 0, 0, 0));
      const f = o.f;
      w.p = [f[0], f[1], surfAt(f[0], f[1]).h + f[2]];
      Object.assign(w, { yaw: f[3], phase: f[4], gait: f[5], down: f[6], lean: f[7], leanDir: f[8], air: !!f[9], v: [f[10], 0, 0] });
      o.fp = w.p;                                        // the name tag and the minimap go by this
      // (a spectator looking through their eyes: not drawn, as your own figure in first person)
      if (st.spec && st.spec.mode === 'follow' && st.spec.target === o.id && st.cam.mode !== 'chase') return null;
      return { parts: w.figure(o.color) };
    })).filter(Boolean);
  }
  const walkers = new Map();                         // the others on foot: id -> a Walker.Person posed from theirs
  // the power flashes on the minimap (powerflash.js marks: { x, y, t } world m, ms; or an age a 0..1): small cyan
  // sparks fading with age
  const PF_KEEP = 120000;
  function pfMap(g, P, now, k = 1) {                  // (k: their size, bigger on the big map)
    const M = PowerFlash.marks(now);
    if (!M || !M.length) return;
    g.strokeStyle = '#6ff7ff'; g.fillStyle = '#c8ffff'; g.lineWidth = 1.5 * k;
    for (let i = 0; i < M.length; i++) {
      const m = M[i], age = Number.isFinite(m.age) ? m.age : Number.isFinite(m.a) ? m.a : (now - m.t) / PF_KEEP;
      if (!(age < 1)) continue;
      const s = P(m.x, m.y), r = (2.5 + 3 * Math.max(0, 1 - age * 6)) * k;
      g.globalAlpha = Math.max(0, 1 - age);
      g.beginPath(); g.moveTo(s[0] - r, s[1]); g.lineTo(s[0] + r, s[1]); g.moveTo(s[0], s[1] - r); g.lineTo(s[0], s[1] + r); g.stroke();
      g.beginPath(); g.arc(s[0], s[1], 1.6 * k, 0, 7); g.fill();
    }
    g.globalAlpha = 1;
  }
  function remoteMap(g, P) {
    for (const o of onMap()) {
      const s = o.fp ? P(o.fp[0], o.fp[1]) : P(o.p[0], o.p[1]);
      g.fillStyle = `rgb(${o.color.join(',')})`; g.strokeStyle = '#fff'; g.lineWidth = 1.5;
      g.beginPath(); g.arc(s[0], s[1], 5, 0, 7); g.fill(); g.stroke();
      g.font = '600 10px Segoe UI'; g.fillStyle = '#fff'; g.textAlign = 'left'; g.fillText(crewName(o), s[0] + 7, s[1] + 3);
    }
  }
  // the internet link's part of the Multiplayer tab
  function tunnelHtml(ns) {
    const t = ns.tunnel || { state: 'off' }, on = t.state === 'on', busy = t.state === 'starting';
    const link = on ? `${t.url}/chase` : '';
    return `<h3>Internet link (friends need only a browser)</h3>` +
      (on ? `<p>Send friends this link and the code: <b>${esc(link)}</b></p>` +
            `<button data-copy="${esc(link)}">Copy link</button> <button data-copy="${esc(link + '?code=' + ns.code)}">Copy link with the code in it</button>` +
            `<p>Anyone with the link still needs the code (unless you send the one with the code in it). A new link each time you start it.</p>`
          : busy ? '<p>Starting a free Cloudflare tunnel… (the first time it downloads Cloudflare’s cloudflared, ~60 MB, once)</p>'
          : `<p>A free Cloudflare quick tunnel gives you an https link to chase mode only: the rest of the viewer stays private.${t.state === 'error' ? ` <span class="warn">Last try: ${esc(t.error)}</span>` : ''}</p>`) +
      `<button id="tunBtn">${on || busy ? 'Stop the internet link' : 'Start the internet link'}</button>`;
  }
  const esc = t => String(t).replace(/[&<>"']/g, ch => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[ch]));
  // the Multiplayer tab: written only when it would read differently, so focus and a click under way survive the timer.
  // reset: something was pressed; the controls go back to what the state says, also when the page reads the same
  let multiHtml = null;
  async function fillMulti(reset) {
    const ns = Net.st, el = $('multi');
    if (!el) return;
    if (Net.local) await Net.hostStatus();
    const players = [...ns.others.values()];
    // (a spectator: Watch on each chaser instead of Ride along / Drive to)
    const spec = !!st.spec, tgt = spec && st.spec.mode === 'follow' ? st.spec.target : null;
    const rows = players.map(o => `<li><i class="dot" style="color:rgb(${o.color.map(v => Math.min(255, v + 80)).join(',')})"></i> ${esc(o.name)}${Number.isFinite(o.sc) ? ` <span class="hint">${o.sc.toLocaleString()} pts</span>` : ''}${st.riding === o.id ? ' <span class="hint">(riding)</span>' : ''}${spec ? `${tgt === o.id ? ' <span class="hint">(watching)</span>' : ''} <button data-watch="${o.id}">${tgt === o.id ? 'Watching' : 'Watch'}</button>` : ` <button data-ride="${o.id}">${st.riding === o.id ? 'Leave car' : 'Ride along'}</button> <button data-go="${o.id}">Drive to</button>`}</li>`).join('');
    const where = ns.urls.length ? ns.urls.map(u => `<b>${esc(u)}</b>`).join(' or ')
      : '<b>http://&lt;this PC address&gt;:8830/chase</b> (the viewer needs --lan, which Atmos-WRF.cmd gives it; on a Mac: bash Atmos-WRF-Mac.command --lan)';
    let html = Net.local
      ? `<label class="chk"><input id="hostOn" type="checkbox" ${ns.hosting ? 'checked' : ''}> Let friends join (LAN or Tailscale)</label>` +
        (ns.hosting ? `<div class="code">${ns.code}</div><p>On your network (or a VPN such as Tailscale) friends open ${where} and type this code.</p>` +
                      '<button id="newCode">New code (kicks everyone)</button>' + tunnelHtml(ns)
                    : '<p>Off: nobody else can reach chase mode or the run.</p>')
      : `<p>Joined the host as <b>${esc(st.name)}</b>${spec ? ' (spectating)' : ''}.</p>`;
    html += `<h3>Chasers</h3><ul class="plist">${spec ? '' : `<li><i class="dot"></i> ${esc(st.name)} (you)${scoreOn() ? ` <span class="hint">${Score.net().toLocaleString()} pts</span>` : ''}</li>`}${rows || (spec ? '<li>Nobody driving yet</li>' : '')}</ul>`;
    // the spectators (the host's list, you among them; an older host or none joined: you alone) and whom they watch
    const sp = ns.spectators && ns.spectators.length ? ns.spectators : spec ? [{ id: ns.id, name: st.name, color: st.color, watch: tgt }] : [];
    if (sp.length) html += `<h3>Watching</h3><ul class="plist">${sp.map(q => {
      const me = spec && q.id === ns.id, w = me ? tgt : q.watch, wo = w !== null && w !== undefined ? ns.others.get(w) : null;
      const what = wo ? esc(wo.name) : w === ns.id && w !== null ? 'you' : me && st.spec.mode === 'tornado' ? 'the tornado cam' : 'a free camera';
      const col = Array.isArray(q.color) ? `rgb(${q.color.map(v => Math.min(255, v + 80)).join(',')})` : 'var(--dim)';
      return `<li><i class="dot ring" style="color:${col}"></i> ${esc(q.name)}${me ? ' (you)' : ''} <span class="hint">· ${what}</span></li>`;
    }).join('')}</ul>`;
    html += spec
      ? '<h3>Drive</h3><p>A car of your own on the nearest road where you are watching (behind the chaser you follow).</p><button id="roleBtn">Start driving</button>'
      : '<h3>Spectate</h3><p>Leave your car and watch: follow the other chasers, fly a free camera or circle a tornado.</p><button id="roleBtn">Spectate</button>';
    if (html === multiHtml) {
      if (reset) {
        for (const b of el.querySelectorAll('button')) b.disabled = false;
        if ($('hostOn')) $('hostOn').checked = !!ns.hosting;
      }
      return;
    }
    multiHtml = el.innerHTML = html;
    const on = $('hostOn');
    if (on) on.onchange = async () => { try { await Net.host(on.checked); } catch (e) { say(e.message, 3000); } fillMulti(true); };
    const tb = $('tunBtn');
    if (tb) tb.onclick = async () => {
      tb.disabled = true;
      try { await Net.tunnel(!(ns.tunnel && ['on', 'starting'].includes(ns.tunnel.state))); } catch (e) { say(e.message, 3000); }
      fillMulti(true);
    };
    for (const b of el.querySelectorAll('[data-copy]')) b.onclick = async () => {
      try { await navigator.clipboard.writeText(b.dataset.copy); say('Copied', 1000); } catch (e) { prompt('Copy this:', b.dataset.copy); }
    };
    const nc = $('newCode');
    if (nc) nc.onclick = async () => { await Net.host(true, true); fillMulti(true); };
    const rb = $('roleBtn');
    if (rb) rb.onclick = async () => { rb.disabled = true; try { await (st.spec ? startDriving() : startSpectating()); } finally { fillMulti(true); } };
    for (const b of el.querySelectorAll('[data-watch]')) b.onclick = () => { if (st.spec) specWatch(+b.dataset.watch); fillMulti(true); };
    for (const b of el.querySelectorAll('[data-ride]')) b.onclick = () => {
      const id = +b.dataset.ride;
      if (st.riding === id) { toggleFoot(); fillMulti(true); return; }
      const o = (st.lastOthers || []).find(o => o.id === id) || Net.others().find(o => o.id === id);
      if (!o) { say('Waiting for player position…', 1500); return; }
      rideIn(o);
      fillMulti(true);
    };
    for (const b of el.querySelectorAll('[data-go]')) b.onclick = () => {
      if (st.foot) { say('Get back in the car (F) to teleport', 2000); return; }
      st.riding = null;
      const o = watchedRaw(+b.dataset.go), h = o && (hostOf(o) || o);
      if (!h || !st.car) return;
      const M = CarPhys.qmat(h.q), yaw = Math.atan2(M[0][1], M[0][0]), x = h.p[0] - Math.cos(yaw) * 25, y = h.p[1] - Math.sin(yaw) * 25;
      if (Math.hypot(x - st.car.p[0], y - st.car.p[1]) > 3000) { teleport(x, y); return; }     // (their roads are not in yet)
      place(x, y, yaw);
      say(`Behind ${o.name}`, 1500);
    };
  }

  // a photo: the view at full size and quality (Shift+P: with the HUD), saved as a PNG
  let showVis = () => {};
  // 3.4.3: the menu's helpers, set up with it (init)
  let presetSync = () => {}, footSync = () => {}, bindCancel = () => {}, bindReset = () => {};
  // (the Storm data page: drawn when it is opened, key 1 opens it; set up after the menu's pages)
  let dataShow = () => {}, openDataPage = () => {};
  const lookK = () => { const s = +(st.vis && st.vis.lookSens); return s > 0 ? s : 1; };
  // key bindings: the rebindable actions by their default key; the keys that keep their own jobs
  const KEY_BIND = [['KeyW', 'Throttle / forward'], ['KeyS', 'Brake / back'], ['KeyA', 'Steer left'], ['KeyD', 'Steer right'],
    ['Space', 'Handbrake / jump'], ['KeyQ', 'Free camera down'], ['KeyE', 'Free camera up'], ['KeyC', 'Camera'], ['KeyZ', 'Zoom'],
    ['KeyV', 'Cinematic view'], ['KeyP', 'Photo'], ['KeyR', 'Back onto the road'], ['KeyF', 'Out of / into the car'], ['KeyG', 'Go somewhere'],
    ['KeyO', 'Route to gas'], ['KeyM', 'Minimap range'], ['KeyK', 'Radar product'], ['KeyI', 'Ruler'], ['KeyJ', 'Mesonet graphs'], ['Digit1', 'Storm data page'],
    ['Digit2', 'Field probe: put down / pick up'], ['Digit3', 'Probe cameras'],
    ['KeyX', 'Light bar'], ['KeyL', 'Headlights'], ['KeyN', 'Sound'], ['KeyT', 'Traction control'], ['KeyB', 'ABS'], ['KeyU', 'Units'],
    ['Tab', 'Scoreboard'], ['KeyY', 'Chat']];
  const KEY_FIXED = new Set(['ArrowUp', 'ArrowDown', 'ArrowLeft', 'ArrowRight', 'KeyH', 'F1', 'F11', 'Escape', 'Enter', 'NumpadEnter',
    'Comma', 'Period', 'Digit0', 'Backslash', 'BracketLeft', 'BracketRight', 'Backspace', 'Equal', 'Minus', 'NumpadAdd', 'NumpadSubtract',
    'ShiftLeft', 'ShiftRight', 'ControlLeft', 'ControlRight', 'AltLeft', 'AltRight', 'MetaLeft', 'MetaRight', 'CapsLock', 'ContextMenu', '']);
  let keyBinds = {}, keyMap = new Map();
  const keyBound = d => keyBinds[d] || d;
  const keyName = c => !c ? '?' : c.startsWith('Key') ? c.slice(3) : c.startsWith('Digit') ? c.slice(5) : c.startsWith('Numpad') ? 'Num ' + c.slice(6)
    : ({ Semicolon: ';', Quote: "'", Slash: '/', Backquote: '`', IntlBackslash: '\\', PageUp: 'PgUp', PageDown: 'PgDn' }[c] || c);
  const keyLabel = d => keyName(keyBound(d));
  // the key pressed -> the default key it stands for (null: a default whose action moved to another key)
  const keyBuild = () => {
    keyMap = new Map();
    for (const [d] of KEY_BIND) if (keyBound(d) !== d) keyMap.set(keyBound(d), d);
    for (const [d] of KEY_BIND) if (keyBound(d) !== d && !keyMap.has(d)) keyMap.set(d, null);
  };
  const keySave = () => {
    for (const [d] of KEY_BIND) if (keyBinds[d] === d) delete keyBinds[d];
    keyBuild();
    try { localStorage.setItem('chase.keys', JSON.stringify(keyBinds)); } catch (e) { /* private */ }
  };
  try {
    const kb = JSON.parse(localStorage.getItem('chase.keys') || '{}'), seen = new Set();
    for (const [d] of KEY_BIND) {            // (a saved set kept only as far as it still makes sense: one action a key)
      const c = kb[d];
      if (typeof c === 'string' && c && !KEY_FIXED.has(c) && !seen.has(c)) { keyBinds[d] = c; seen.add(c); }
    }
    for (const [d] of KEY_BIND) if (!keyBinds[d] && seen.has(d)) { keyBinds = {}; break; }   // (a default taken, its own action not moved)
  } catch (e) { keyBinds = {}; }
  keyBuild();
  function keyRemap(e) {
    if (!e.isTrusted || !keyMap.size || !keyMap.has(e.code)) return;
    const t = e.target, tag = t && t.tagName;
    if ((tag === 'INPUT' && ['text', 'number', 'search', 'password'].includes(t.type)) || tag === 'TEXTAREA') return;
    e.stopImmediatePropagation();
    const to = keyMap.get(e.code);
    if (to == null) { e.preventDefault(); return; }
    const ev = new KeyboardEvent(e.type, { code: to, key: e.key, location: e.location, repeat: e.repeat, shiftKey: e.shiftKey,
                                           ctrlKey: e.ctrlKey, altKey: e.altKey, metaKey: e.metaKey, bubbles: true, cancelable: true });
    (t || document.body).dispatchEvent(ev);
    if (ev.defaultPrevented) e.preventDefault();
  }
  function sceneryTrees(act, lite, trunksOnly) {
    if (!Scenery.updateTrees(act.p[0], act.p[1], Render.terrain, TREE_BUDGET[lite && st.vis.trees === 'full' ? 'light' : st.vis.trees] || 0, trunksOnly)) return;
    const ss = Scenery.state;
    Render.setTrees(ss.trees, ss.treeN, ss.treeNear, ss.treeOrigin);
  }
  function photo(withHud) {
    if (!st.shown) return;
    // (a photo is drawn without the detailed map: all the trees for it, not only the near trunks)
    if (!st.waitGround && detailed() && WorldLink.ready()) { Scenery.state.treeAt = -1e9; sceneryTrees(activeActor(), false, false); }
    // what the screen last showed, storm, lightning, rain and all, as a sharp still without the detailed map.
    // 3.4.8: a native one (temporal off: no history, no reallocation); the next screen frame resumes the temporal clouds
    // afresh (the cut below)
    const { scene: view, cars } = st.shown;
    // (3.4.11) the native still's program not made yet (the first seconds after a first start): the picture on the screen
    if (!Render.mainReady || Render.mainReady()) Render.frame({ ...view, autoLines: ON_MAC ? 1080 : 0, world: null, dynRes: false, loadLevel: 0, scale: 1, quality: 1, blend: 0, seed: 0,
                                                               debrisDt: 0, temporal: 'off' }, cars);
    camCut('photo');
    const v = $('view'), out = document.createElement('canvas');
    out.width = v.width; out.height = v.height;
    const g = out.getContext('2d');
    g.drawImage(v, 0, 0);
    if (withHud) g.drawImage($('hud'), 0, 0, out.width, out.height);
    const r = st.run, t = r && r.model_ms ? new Date(r.model_ms).toISOString().slice(0, 16).replace(/[-:T]/g, '') : 'chase';
    out.toBlob(b => {
      const a = document.createElement('a');
      a.href = URL.createObjectURL(b); a.download = `atmoswrf-chase-${t}Z.png`; a.click();
      setTimeout(() => URL.revokeObjectURL(a.href), 5000);
    }, 'image/png');
    say('Photo saved', 1200);
    if (scoreOn() && !st.spec) Score.photo({ eye: view.eye, target: view.target, fov: view.fov, aspect: v.width / Math.max(1, v.height) }, tornadoes(), performance.now());
  }

  function roundRect(g, x, y, w, h, r) {
    g.beginPath(); g.moveTo(x + r, y); g.arcTo(x + w, y, x + w, y + h, r); g.arcTo(x + w, y + h, x, y + h, r);
    g.arcTo(x, y + h, x, y, r); g.arcTo(x, y, x + w, y, r); g.closePath();
  }
  const hexRgb = h => [1, 3, 5].map(i => parseInt(h.slice(i, i + 2), 16));

  // ---------------------------------------------------------------- the page
  function loadDecalDataUrl(url, save) {
    if (!url) {
      Render.setDecal(null);
      Net.sendDecal(null);
      if (save) try { localStorage.removeItem('chase.decal'); } catch (e) {}
      return;
    }
    const img = new Image();
    img.onload = () => {
      Render.setDecal(img);
      try {
        const cv = document.createElement('canvas');
        const m = 256, sc = Math.min(1, m / Math.max(img.width || 1, img.height || 1));
        cv.width = Math.max(1, Math.round(img.width * sc));
        cv.height = Math.max(1, Math.round(img.height * sc));
        cv.getContext('2d').drawImage(img, 0, 0, cv.width, cv.height);
        const compact = cv.toDataURL('image/png');
        if (save) localStorage.setItem('chase.decal', compact);
        Net.sendDecal(compact);
      } catch (e) {
        Net.sendDecal(url);
      }
    };
    img.src = url;
  }

  function bindDecalAndSpeed() {
    const onFile = e => {
      const f = e.target.files && e.target.files[0];
      if (!f) return;
      const r = new FileReader();
      r.onload = () => { loadDecalDataUrl(r.result, true); say('Side decal applied to vehicle', 1800); };
      r.readAsDataURL(f);
    };
    const onClear = () => {
      if ($('decalStart')) $('decalStart').value = '';
      if ($('decalMenu')) $('decalMenu').value = '';
      loadDecalDataUrl(null, true);
      say('Side decal cleared', 1500);
    };
    if ($('decalStart')) $('decalStart').onchange = onFile;
    if ($('decalMenu')) $('decalMenu').onchange = onFile;
    if ($('decalStartClear')) $('decalStartClear').onclick = onClear;
    if ($('decalMenuClear')) $('decalMenuClear').onclick = onClear;
    try {
      const savedDecal = localStorage.getItem('chase.decal');
      if (savedDecal) loadDecalDataUrl(savedDecal, false);
    } catch (e) {}
    const rtSel = $('chaseRealtime');
    if (rtSel) {
      rtSel.onchange = async () => {
        const was = st.rtSel || 'off', v = rtSel.value, on = v !== 'off', paced = v === 'paced';
        try {
          const r = await fetch('/api/run/realtime', { method: 'POST', headers: { 'Content-Type': 'application/json', ...hdr() }, body: JSON.stringify({ on, paced }) });
          if (!r.ok) throw new Error(String(r.status));
          st.rtSel = v;
          if (on && !paced && sc) sc.value = '1';
          say(paced ? 'Storm-paced: fast while the storms grow, 1× real time just before tornadogenesis'
              : on ? 'Real-time chase: the model held as close to 1× real time as the GPU allows' : 'Real-time chase off', 2400);
        } catch (e) { say('Only the host PC can change run speed', 2000); rtSel.value = was; }
      };
    }
    const sc = $('chaseSpeedCap');
    if (sc) {
      sc.onchange = async () => {
        const lim = Math.max(0, +sc.value || 0);
        if (lim !== 1 && rtSel) rtSel.value = 'off';          // (another cap turns real-time chase off)
        try {
          await fetch('/api/run/speed', { method: 'POST', headers: { 'Content-Type': 'application/json', ...hdr() }, body: JSON.stringify({ limit: lim }) });
          say(lim > 0 ? `Run speed capped at ${lim}× real time` : 'Run speed uncapped', 1800);
        } catch (e) { say('Only the host PC can change run speed', 2000); }
      };
    }
  }

  function bindChat() {
    const box = $('chatBox'), logEl = $('chatLog'), inp = $('chatInput'), btn = $('chatSend');
    if (!box || !logEl || !inp) return;
    st.chatBubbles = new Map();
    let fadeTimer = null;
    const wakeChat = () => {
      box.classList.remove('faded');
      clearTimeout(fadeTimer);
      fadeTimer = setTimeout(() => box.classList.add('faded'), 10000);
    };
    Net.st.onChat = m => {
      const div = document.createElement('div');
      div.className = 'chat-msg' + (m.sys ? ' sys' : '');
      const c = m.color || [79, 195, 255];
      const col = `rgb(${c.map(v => Math.min(255, v + 75)).join(',')})`;
      if (m.sys) {
        div.innerHTML = `<span class="chat-name" style="color:${col}">${esc(m.name)}</span>${esc(m.text)}`;
      } else {
        div.innerHTML = `<span class="chat-name" style="color:${col}">${esc(m.name)}:</span><span>${esc(m.text)}</span>`;
        if (m.pid) st.chatBubbles.set(m.pid, { text: m.text, at: performance.now() });
      }
      logEl.appendChild(div);
      while (logEl.children.length > 60) logEl.removeChild(logEl.firstChild);
      logEl.scrollTop = logEl.scrollHeight;
      wakeChat();
    };
    const send = async () => {
      const txt = inp.value.trim();
      inp.value = '';
      if (txt) {
        try { await Net.sendChat(txt); } catch (e) { say('Chat: ' + e.message, 2000); }
      }
      inp.blur();
    };
    inp.addEventListener('focus', () => {
      st.keys.clear();
      box.classList.add('active');
      wakeChat();
    });
    inp.addEventListener('blur', () => {
      box.classList.remove('active');
      wakeChat();
    });
    inp.addEventListener('keydown', e => {
      e.stopPropagation();
      if (e.code === 'Enter' || e.code === 'NumpadEnter') {
        e.preventDefault();
        send();
      } else if (e.code === 'Escape') {
        e.preventDefault();
        inp.value = '';
        inp.blur();
      }
    });
    if (btn) btn.onclick = () => send();
  }

  function init() {
    st.mapKm = 6;
    CarMesh.load();                  // the cars' models (web/models/cars): until they come in, the cars made from code
    Walker.setSay(m => say(m, 2500));
    try {
      $('name').value = localStorage.getItem('chase.name') || 'Chaser';
      $('vehicle').value = localStorage.getItem('chase.kind') || 'suv';
      const col = localStorage.getItem('chase.color');
      if (col) $('color').value = col;
    } catch (e) { /* private */ }
    if (Probes.isProbe($('vehicle').value)) Probes.get($('vehicle').value, 1);  // pre-warm probe vehicle mesh
    $('vehicle').onchange = () => {
      const v = $('vehicle').value;
      $('color').value = '#' + COLORS[v].map(x => x.toString(16).padStart(2, '0')).join('');
      if (Probes.isProbe(v)) Probes.get(v, 1);
    };
    // (3.4.8: the settings loaded before Render.init, which prepares the temporal clouds' shaders during the loading
    // screen when they are on; an older render.js ignores the second argument)
    st.vis = { ...VIS0 };
    try { Object.assign(st.vis, JSON.parse(localStorage.getItem('chase.vis') || '{}')); } catch (e) { /* private */ }
    if (ON_MAC && !MAC_RES.includes(String(st.vis.res))) st.vis.res = VIS0.res;
    // 3.4.8: the temporal clouds' saved values checked (an unknown one: the default); the debug view never outlives a reload
    if (!TEMPORAL_MODES.includes(String(st.vis.temporal))) st.vis.temporal = VIS0.temporal;
    if (!CLOUD_SCALES.includes(String(st.vis.cloudScale))) st.vis.cloudScale = VIS0.cloudScale;
    else st.vis.cloudScale = String(st.vis.cloudScale);
    st.vis.temporalDiag = st.vis.temporalDiag === true || st.vis.temporalDiag === 'on' || st.vis.temporalDiag === 'true';
    st.vis.temporalDebug = 'off';
    // (3.4.11) the shaders made side by side with their count on the start panel, then the rest of the page. What
    // prepare() cannot do, Render.init does as before and says why it failed
    if (typeof Render.prepare !== 'function') { begin(); return; }
    const went = shaderProgress();
    $('go').disabled = true;
    Render.prepare($('view'), { temporal: st.vis.temporal }, went).catch(e => console.warn('chase start:', e)).then(() => { went(null); $('go').disabled = false; begin(); });
  }
  // "Compiling shaders: 27 of 31 ready (12 s)": programs really done, of those the start waits for. still: one is being
  // made in the graphics driver's own thread, when the page cannot be redrawn
  function shaderProgress() {
    const t0 = performance.now();
    let n = 0, m = 0, still = false;
    const show = () => {
      const s = Math.round((performance.now() - t0) / 1000);
      $('startMsg').textContent = (m ? `Compiling shaders: ${n} of ${m} ready` : 'Compiling shaders') + (s >= 2 ? ` (${s} s)` : '')
        + (still ? '. The largest ones are being finished: this page may stand still until then.' : '')
        + (s >= 4 ? ' The first start after an update or a new graphics driver takes longest.' : '');
    };
    show();
    const timer = setInterval(show, 500);
    return (a, b, c) => {
      if (a === null) { clearInterval(timer); $('startMsg').textContent = ''; return; }
      n = a; m = b; still = c; show();
    };
  }
  function begin() {
    try { if (!Render.init($('view'), { temporal: st.vis.temporal })) { $('startMsg').textContent = 'This browser has no WebGL2.'; return; } }
    catch (e) { $('startMsg').textContent = 'WebGL: ' + e.message; return; }
    // 3.4.8: the tab back in front (rAF stopped while hidden), and the GPU driver resetting WebGL: no temporal cloud
    // history across either. render.js cannot rebuild its textures and programs after a restore (nor could 3.4.7), so
    // the restored page asks for a reload rather than drawing with dead resources.
    document.addEventListener('visibilitychange', () => { if (document.visibilityState === 'visible') camCut('tab visible'); });
    // (no preventDefault: as in 3.4.7 the context stays lost and Render.frame returns early, rather than drawing with
    // the dead context's objects after a restore)
    $('view').addEventListener('webglcontextlost', () => {
      st.glLost = 'lost'; camCut('context lost');
      say('The graphics were reset (GPU driver): reload the page (F5) to draw the 3-D view again', 30000);
    });
    $('view').addEventListener('webglcontextrestored', () => {
      st.glLost = 'lost'; camCut('context restored');      // (not fired without preventDefault; harmless if a browser does)
      if (typeof Render.resetTemporal === 'function') { try { Render.resetTemporal('context restored'); } catch (e) { /* (a dead resource) */ } }
      say('WebGL is back after a driver reset: reload the page (F5) to draw the 3-D view again', 30000);
    });
    bindDecalAndSpeed();
    bindChat();
    if (Net.local) poll().then(() => {
      if (st.run && st.run.settings && $('chaseSpeedCap')) {
        $('chaseSpeedCap').value = String(+(st.run.settings.speed_limit || 0));
      }
      if (st.run && st.run.realtime && $('chaseRealtime')) {
        const rv = !st.run.realtime.on ? 'off' : st.run.realtime.paced ? 'paced' : 'on';
        $('chaseRealtime').value = rv; st.rtSel = rv;
      }
    }).catch(() => {});
    $('go').onclick = start;
    perfInit();
    window.addEventListener('keydown', e => {
      // driving keys always reach the car, unless a text box is being typed in: a menu control that still has
      // the keyboard (a dropdown, a slider, a button) lets go of it instead of eating W A S D and the arrows
      const t = e.target, tag = t && t.tagName;
      if (!st.started || (tag === 'INPUT' && ['text', 'number', 'search', 'password'].includes(t.type)) || tag === 'TEXTAREA') return;
      if (pick.open) { if (e.code === 'Escape' || (e.code === 'KeyG' && !e.repeat && st.car)) closePicker(null); return; }   // the big map has the keys; G closes it as it opened it (no car yet: the start's map)
      if ((e.code === 'Enter' || e.code === 'NumpadEnter' || e.code === 'KeyY') && !e.repeat && $('chatInput')) {
        e.preventDefault();
        $('chatInput').focus();
        return;
      }
      if (st.spec && SPEC_NO.has(e.code)) { e.preventDefault(); if (!e.repeat) specNoCar(); return; }   // (a spectator: no car)
      if (e.code === 'KeyG' && !e.repeat) { goSomewhere(); return; }
      if (e.code === 'Digit1' && !e.repeat) { openDataPage(); return; }
      if (e.code === 'Digit2') {
        if (e.repeat) return;
        if (e.shiftKey) say(FieldProbes.save() ? 'Probe data saved (CSV)' : 'No probe data yet', 2000); else probeKey();
        return;
      }
      if (e.code === 'Digit3') { if (!e.repeat) probeNext(); return; }
      if (e.code === 'KeyF' && !e.repeat) { toggleFoot(); return; }
      if (e.code === 'KeyO' && !e.repeat) { toggleRoute(); return; }
      if (e.code === 'KeyJ' && !e.repeat) {
        if (e.shiftKey) say(Mesonet.save() ? 'Mesonet log saved (CSV)' : 'Nothing logged yet', 2000);
        else say(Mesonet.toggle() ? 'Mesonet probe: the model’s air where you are, logged every second' : 'Mesonet graphs hidden (still logging)', 2000);
        return;
      }
      if (e.code === 'KeyL' && !e.repeat) {
        st.lights = st.lights === 'on' ? 'off' : st.lights === 'off' ? 'auto' : 'on';
        say(`Headlights ${st.lights}`, 1200); return;
      }
      if (e.code === 'Tab') {                            // the scoreboard (score.js)
        e.preventDefault();
        if (e.repeat) return;
        if (scoreOn()) Score.toggleBoard(); else say('Scoring is off (Menu, Settings, Scoring)', 1500);
        return;
      }
      if (tag === 'SELECT' || tag === 'INPUT' || tag === 'BUTTON') { t.blur(); e.preventDefault(); }
      if (['ArrowUp', 'ArrowDown', 'ArrowLeft', 'ArrowRight', 'Space'].includes(e.code)) e.preventDefault();
      if (e.repeat) return;
      if (e.code === 'KeyI') { rulerToggle(); return; }  // the minimap's ruler: Backspace undoes, Esc clears (then off)
      if (ruler.on && !st.cinema && $('help').classList.contains('hidden') && (e.code === 'Backspace' || e.code === 'Escape')) {
        e.preventDefault();
        if (e.code === 'Backspace') ruler.pts.pop();
        else if (ruler.pts.length) ruler.pts.length = 0;
        else rulerToggle();
        return;
      }
      st.keys.add(e.code);
      if (e.code === 'KeyX' && !e.repeat && st.car && Probes.isProbe(st.car.kind)) { st.lightBar = !st.lightBar; say(`Light bar ${st.lightBar ? 'on' : 'off'}`, 1200); return; }
      if (e.code === 'KeyC') (st.spec ? specCam() : cycleCam());
      if (st.spec && (e.code === 'Comma' || e.code === 'Period' || e.key === ',' || e.key === '.')) specNext(e.code === 'Period' || e.key === '.' ? 1 : -1);
      if (e.code === 'KeyZ') {
        if (e.shiftKey) {
          const steps = [ZOOM_WIDE, 1, 2, 4, ZOOM_FAR];
          const next = steps.find(s => s > st.cam.zoomT + 0.15) || ZOOM_WIDE;
          setZoom(next);
        } else {
          setZoom(st.cam.zoomT > 1.15 ? 1 : 3.5);
        }
      }
      if (e.code === 'Digit0') setZoom(1);
      if (e.code === 'KeyR') resetCar();
      if (e.code === 'KeyV') setCinema(!st.cinema);
      if (e.code === 'KeyH' || e.code === 'F1' || e.code === 'Escape') {
        e.preventDefault();
        if (st.cinema) setCinema(false);                // the menu brings the GUI back
        else $('help').classList.toggle('hidden');
      }
      if (e.code === 'KeyU') st.units = st.units === 'mph' ? 'km/h' : 'mph';
      if (e.code === 'KeyT' && st.car) { st.car.tc = !st.car.tc; say(`Traction control ${st.car.tc ? 'on' : 'off'}`, 1200); }
      if (e.code === 'KeyB' && st.car) { st.car.abs = !st.car.abs; say(`ABS ${st.car.abs ? 'on' : 'off'}`, 1200); }
      if (e.code === 'KeyP') photo(e.shiftKey);
      if (e.code === 'KeyN') { let on = true; if (!Sound.ctx()) Sound.start(); else on = Sound.toggle(); if (!on) WxRadio.stop(); say(`Sound ${on ? 'on' : 'off'}`, 1200); }
      if (e.code === 'KeyM' && e.shiftKey) { st.vis.mmBig = st.vis.mmBig === 'big' ? 'small' : 'big'; showVis(); }
      else if (e.code === 'KeyM') st.mapKm = MAP_STEPS.find(k => k > st.mapKm + 0.01) || MAP_STEPS[0];
      if (e.code === 'KeyK') {
        const i = QUICK.indexOf(st.vis.mmProduct);
        st.vis.mmProduct = QUICK[(i + 1) % QUICK.length]; showVis();
        say(`Minimap: ${st.vis.mmProduct === 'none' ? 'no radar' : (MiniMap.GRID.concat(MiniMap.RADAR).find(p => p[0] === st.vis.mmProduct) || [0, ''])[1]}`, 1200);
      }
      if (e.code === 'Backslash') {
        say(MiniMap.toggleLoop() ? 'Radar 30-min loop playing (\)' : 'Radar loop paused', 1200);
      }
      if (e.code === 'BracketLeft') { MiniMap.stepFrame(-1); }
      if (e.code === 'BracketRight') { MiniMap.stepFrame(1); }
    });
    window.addEventListener('keyup', e => st.keys.delete(e.code));
    // a dropdown picked: give the keyboard back to the car
    document.addEventListener('change', e => { if (e.target && e.target.tagName === 'SELECT') e.target.blur(); });
    // clicking the view gives the keyboard back too
    $('hud').addEventListener('mousedown', () => { if (document.activeElement && document.activeElement !== document.body) document.activeElement.blur(); });
    window.addEventListener('blur', () => st.keys.clear());
    const hudEl = $('hud');
    let drag = null, mapDrag = null;
    const local = e => { const r = hudEl.getBoundingClientRect(), s = hudK(); return [(e.clientX - r.left) / s, (e.clientY - r.top) / s]; };
    // 3.4.3: the mouse captured (Game and vehicle, Mouse): a click on the view locks the pointer; moving it then
    // turns the view as the gamepad's right stick does (no button held, so the views settle back as they do for it)
    let lockNo = false;                                  // (refused once: drag to look for the rest of the visit)
    const lockWanted = () => !lockNo && !!hudEl.requestPointerLock && (st.vis.mouseLook === 'on' || (st.vis.mouseLook !== 'off' && !!document.fullscreenElement));
    const mouseLock = () => { try { const p = hudEl.requestPointerLock(); if (p && p.catch) p.catch(() => {}); } catch (e) { /* refused */ } };
    const lockLook = e => {
      const sf = st.spec && st.spec.mode !== 'follow' && specView() === null;
      const fp = sf ? st.spec.mode === 'free' : fpView(), zScale = lookK() / Math.max(ZOOM_WIDE, st.cam.zoom || 1);
      st.cam.look -= (e.movementX || 0) * 0.004 * zScale;
      st.cam.pitch = Math.max(sf ? -1.45 : -0.6, Math.min(sf ? 1.45 : 0.9, st.cam.pitch + (fp ? -1 : 1) * (e.movementY || 0) * 0.003 * zScale));
      st.cam.lookT = performance.now();
    };
    document.addEventListener('pointerlockerror', () => { lockNo = true; say('This browser would not capture the mouse: drag to look', 2500); });
    document.addEventListener('pointerlockchange', () => {
      if (document.pointerLockElement === hudEl) say('Mouse captured: move it to look · Esc frees it', 1800);
    });
    // the menu, the chat or leaving full screen (with the mouse to look only there) frees the mouse
    const unlock = () => { if (document.pointerLockElement === hudEl) document.exitPointerLock(); };
    new MutationObserver(() => { if (!$('help').classList.contains('hidden')) unlock(); else bindCancel(); }).observe($('help'), { attributes: true, attributeFilter: ['class'] });
    if ($('chatInput')) $('chatInput').addEventListener('focus', unlock);
    document.addEventListener('fullscreenchange', () => { if (!lockWanted()) unlock(); });
    hudEl.addEventListener('mousedown', e => {
      const [x, y] = local(e);
      if (st.car && inMap(x, y)) {                    // the minimap: its buttons, or a drag of the map
        const b = mapBtnAt(x, y);
        if (b) mapClick(b.id);
        else mapDrag = { x: e.clientX, y: e.clientY, c: mapCentre().slice(), moved: false, lx: x, ly: y, btn: e.button };
        e.preventDefault();
        return;
      }
      if (e.button === 0 && lockWanted() && document.pointerLockElement !== hudEl) { mouseLock(); return; }
      if (document.pointerLockElement === hudEl) return;
      drag = { x: e.clientX, y: e.clientY }; st.cam.lookHeld = true;
    });
    hudEl.addEventListener('dblclick', e => { const [x, y] = local(e); if (!ruler.on && inMap(x, y) && !mapBtnAt(x, y)) st.mmPan = null; });
    // right-click on the minimap: go there (with the ruler on: clear it)
    hudEl.addEventListener('contextmenu', e => {
      const [x, y] = local(e);
      if (!st.car || !inMap(x, y)) return;
      e.preventDefault();
      if (ruler.on) { ruler.pts.length = 0; return; }
      const r = st.mmRect, sc = r.S / (st.mapKm * 1000), [cx, cy] = mapCentre();
      teleport(cx + (x - (r.x0 + r.S / 2)) / sc, cy - (y - (r.y0 + r.S / 2)) / sc);
    });
    bindPicker();
    try { const sp = localStorage.getItem('chase.spawn'); if (sp) $('spawn').value = sp; } catch (e) { /* private */ }
    window.addEventListener('mousemove', e => {
      if (document.pointerLockElement === hudEl) { lockLook(e); return; }
      if (ruler.on) ruler.hover = local(e);
      if (mapDrag && !st.cinema) {
        const dx = e.clientX - mapDrag.x, dy = e.clientY - mapDrag.y, sc = st.mmRect.S / (st.mapKm * 1000);
        if (Math.abs(dx) + Math.abs(dy) > 3) mapDrag.moved = true;
        if (mapDrag.moved) st.mmPan = [mapDrag.c[0] - dx / sc, mapDrag.c[1] + dy / sc];
        return;
      }
      const [x, y] = local(e);
      hudEl.style.cursor = st.car && inMap(x, y) ? (mapBtnAt(x, y) ? 'pointer' : ruler.on ? 'crosshair' : 'grab') : drag ? 'grabbing' : 'grab';
      if (!drag) return;
      // (a spectator's free camera looks as a first-person view, its tornado cam swings as the chase view; both further)
      const sf = st.spec && st.spec.mode !== 'follow' && specView() === null;
      const fp = sf ? st.spec.mode === 'free' : fpView(), zScale = lookK() / Math.max(ZOOM_WIDE, st.cam.zoom || 1);
      // (by each move, not from where the drag began: a view switched in the middle of one starts straight ahead)
      st.cam.look -= (e.clientX - drag.x) * 0.006 * zScale;
      st.cam.pitch = Math.max(sf ? -1.45 : -0.6, Math.min(sf ? 1.45 : 0.9, st.cam.pitch + (fp ? -1 : 1) * (e.clientY - drag.y) * 0.004 * zScale));
      drag.x = e.clientX; drag.y = e.clientY;
    });
    window.addEventListener('mouseup', () => {
      if (mapDrag && ruler.on && !st.cinema && !mapDrag.moved && mapDrag.btn === 0 && st.mmRect) rulerAdd(mapDrag.lx, mapDrag.ly);   // a click, not a drag
      else if (mapDrag && st.spec && !st.cinema && !mapDrag.moved && mapDrag.btn === 0 && st.mmRect) specMapPick(mapDrag.lx, mapDrag.ly);   // a spectator: a chaser or a tornado to watch
      mapDrag = null;
      if (drag) { drag = null; st.cam.lookHeld = false; st.cam.lookT = performance.now(); }
    });
    hudEl.addEventListener('wheel', e => {
      e.preventDefault();
      const [x, y] = local(e);
      if (st.car && inMap(x, y)) { zoomMap(Math.pow(1.0015, e.deltaY), x, y); return; }
      if (st.spec && !e.shiftKey && specWheel(e.deltaY)) return;     // (a spectator's free camera: speed; tornado cam: distance)
      // In first-person views (hood, driver, passenger, on-foot 1st-person) or with Shift held: optical camera zoom!
      if (fpView() || e.shiftKey) {
        const z0 = st.cam.zoomT, z = z0 * (e.deltaY < 0 ? 1.18 : 1 / 1.18);
        setZoom((z0 - 1) * (z - 1) < -1e-6 ? 1 : z, true);             // (it stops at 1× on its way past)
        return;
      }
      st.cam.dist = Math.max(0.6, Math.min(3, st.cam.dist * (e.deltaY > 0 ? 1.1 : 0.9)));
    }, { passive: false });
    // the menu: Controls / Settings tabs, the settings bound to st.vis by their data-k
    const prodSel = document.querySelector('[data-k=mmProduct]');
    prodSel.innerHTML = '<option value="none">None</option>' +
      `<optgroup label="Map products">${MiniMap.GRID.map(([k, l]) => `<option value="${k}">${l}</option>`).join('')}</optgroup>` +
      `<optgroup label="Radar (nearest or picked site)">${MiniMap.RADAR.map(([k, l]) => `<option value="${k}">${l}</option>`).join('')}</optgroup>`;
    const els = [...document.querySelectorAll('#tabSettings [data-k]')];
    const rowOf = el => el.closest('.set');
    if (ON_MAC) document.querySelector('[data-k=res]').innerHTML = '<option value="auto"></option>' + MAC_RES.slice(1).map(v => `<option value="${v}">${v}p</option>`).join('');
    const show = showVis = () => {
      const site = document.querySelector('[data-k=mmSite]'), list = MiniMap.radars();
      const want = ['nearest', ...list].join(',');
      if (site.dataset.list !== want) {
        site.dataset.list = want;
        site.innerHTML = '<option value="nearest">Nearest to me</option>' + list.map(r => `<option value="${esc(r)}">${esc(r)}</option>`).join('');
      }
      for (const el of els) {
        const k = el.dataset.k;
        if (el.type === 'checkbox') el.checked = !!st.vis[k]; else el.value = String(st.vis[k]);
        const o = el.nextElementSibling;
        if (o && o.tagName === 'OUTPUT') o.textContent = k === 'bounce' ? (st.vis[k] ? `×${st.vis[k]}` : 'off') : k === 'mmOpacity' || k === 'mmDim' || k === 'vol' || k === 'hudScale' || k === 'hudOpacity' || k === 'tdust' || k === 'stormTint' || k === 'ltgIntensity' ? `${Math.round(st.vis[k] * 100)} %` : k === 'lookSens' ? `×${(+st.vis[k]).toFixed(1)}` : k === 'sunAz' ? `${st.vis[k]}°` : k === 'sunH' ? `${st.vis[k]}°` : k === 'haze' ? `${st.vis[k]} km` : String(st.vis[k]);
        if (k === 'sunAz' || k === 'sunH') { el.disabled = st.vis.sunMode !== 'manual'; const r = rowOf(el); if (r) r.classList.toggle('dim', el.disabled); }
        if (k === 'cloudScale' || k === 'temporalDebug') { el.disabled = temporalMode() === 'off'; const r = rowOf(el); if (r) r.classList.toggle('dim', el.disabled); }
        if (k === 'temporalAuto') { el.disabled = st.vis.temporal !== 'off'; const r = rowOf(el); if (r) r.classList.toggle('dim', el.disabled); }
        if (k === 'res' && ON_MAC) el.options[0].textContent = st.res720 ? 'Automatic (720p now: slow GPU)' : 'Automatic (1080p, 720p if slow)';
        if (k === 'temporal') el.options[0].textContent = st.vis.temporal === 'off' && temporalMode() !== 'off' ? 'Off (Balanced now: slow GPU)' : 'Off (native clouds)';
      }
    };
    const save = () => { presetSync(); try { localStorage.setItem('chase.vis', JSON.stringify(st.vis)); } catch (e) { /* private */ } };
    for (const el of els) el.oninput = el.onchange = () => {
      const k = el.dataset.k, num = typeof VIS0[k] === 'number', was = st.vis[k];
      st.vis[k] = el.type === 'checkbox' ? el.checked : num ? Number(el.value) : el.value;
      if (k === 'res') { st.res720 = false; Render.budgetAnew(); }     // (picked again: full detail, and on a Mac 1080p, is tried again)
      // 3.4.8: a change to how the picture is made: the temporal clouds' history is not carried across it
      if (['temporal', 'temporalAuto', 'cloudScale', 'temporalDebug', 'gfx', 'res', 'scale', 'dynRes', 'tricubic', 'blend', 'far', 'nestStep'].includes(k)) camCut(`settings: ${k}`);
      // (3.4.8: first switched on this session: render.js compiles the temporal shaders in the background, then pauses once)
      if (k === 'temporal' && was === 'off' && st.vis.temporal !== 'off' && !st.tcWarm) say('Preparing temporal clouds: the view may pause for a few seconds once', 4000);
      if (k === 'base') Land.reset();
      if (k === 'scoring' && window.Score) Score.st.board = false;
      show(); save();
    };
    if (window.Score) {
      Score.opts.dist = fmtDist;
      const sr = $('scoreReset');
      if (sr) sr.onclick = () => { Score.reset(); say('Score reset', 1200); };
    }
    $('visReset').onclick = () => { st.vis = { ...VIS0 }; camCut('settings: reset'); Land.reset(); show(); save(); };
    // 3.4.3: Quality preset (Display): the six heavy settings at once; Custom once one is changed by hand
    const PRESETS = {
      low:    { scale: 0.66, trees: 'off',   tricubic: 0, blend: 0,   far: 'off', nestStep: '2' },
      medium: { scale: 0.75, trees: 'light', tricubic: 0, blend: 0.3, far: 'on',  nestStep: '2' },
      high:   { scale: 1,    trees: 'full',  tricubic: 1, blend: 0.3, far: 'on',  nestStep: '2' },
      ultra:  { scale: 1,    trees: 'full',  tricubic: 1, blend: 0.3, far: 'on',  nestStep: '1' },
    };
    presetSync = () => {
      const p = Object.keys(PRESETS).find(n => Object.entries(PRESETS[n]).every(([k, v]) => String(st.vis[k]) === String(v)));
      $('qPreset').value = p || 'custom';
    };
    $('qPreset').onchange = () => { const p = PRESETS[$('qPreset').value]; if (p) { Object.assign(st.vis, p); camCut('settings: preset'); show(); save(); } $('qPreset').blur(); };
    presetSync();
    // Reset this page: the open settings page's own settings back to their defaults (Controls: the keys)
    footSync = () => {
      const b = navs.find(o => o.classList.contains('on')), pr = $('pageReset');
      const searching = body.classList.contains('searching');
      pr.classList.toggle('hidden', searching || !b || b.dataset.tab === 'tabMulti' || b.dataset.tab === 'tabData' || b.dataset.page === 'run');
      pr.textContent = b && b.dataset.tab === 'tabControls' ? 'Reset keys' : 'Reset this page';
    };
    // (3.4.11) the bug report (bugreport.js): what it may read; it takes numbers and known words only
    if ($('bugReport') && window.BugReport) $('bugReport').onclick = () => BugReport.open(() => {
      const options = {};
      for (const e of document.querySelectorAll('#help select[data-k]')) options[e.dataset.k] = [...e.options].map(o => o.value);
      return { st, started: st.started, vis0: VIS0, options, host: Net.local, render: Render, gl: Render.gl && Render.gl(), view: $('view'), ua: navigator.userAgent, dpr: window.devicePixelRatio };
    });
    $('pageReset').onclick = () => {
      const b = navs.find(o => o.classList.contains('on'));
      if (!b) return;
      if (b.dataset.tab === 'tabControls') { bindReset(); return; }
      const pg = pages.find(p => p.dataset.page === b.dataset.page);
      if (!pg) return;
      for (const el of pg.querySelectorAll('[data-k]')) st.vis[el.dataset.k] = VIS0[el.dataset.k];
      camCut('settings: reset');
      if (pg.querySelector('[data-k=base]')) Land.reset();
      show(); save(); say(`${b.dataset.title}: back to the defaults`, 1400);
    };
    // Key bindings (Controls): click a key cap, press the new key. The game's own key handlers are left as they are:
    // a key pressed is passed on to them as the key it stands for (a copy of the event with that code), before any of
    // them sees it; a default key whose action moved away does nothing. Taking a key another action has swaps them.
    const kHint0 = $('keyHint').textContent;
    const bindHint = (m, warn) => { $('keyHint').textContent = m || kHint0; $('keyBar').classList.toggle('warn', !!warn); };
    let bindWait = null;
    // (the key caps beside settings, .keyhint, only show the key: it is changed on the Controls page, where the hint is)
    const kbdOf = d => [...document.querySelectorAll(`#tabControls kbd[data-code="${d}"]`)];
    const labelKeys = () => {
      for (const k of document.querySelectorAll('kbd[data-code]')) {
        const d = k.dataset.code;
        k.textContent = (k.dataset.shift ? '⇧' : '') + keyLabel(d);
        k.classList.toggle('moved', keyBound(d) !== d);
        k.title = k.classList.contains('keyhint') ? 'This key changes the setting too' : `${(KEY_BIND.find(a => a[0] === d) || [0, ''])[1]}: click to change`;
      }
    };
    bindCancel = () => { if (!bindWait) return; bindWait = null; for (const k of document.querySelectorAll('kbd.wait')) k.classList.remove('wait'); labelKeys(); bindHint(); };
    bindReset = () => { bindCancel(); keyBinds = {}; keySave(); labelKeys(); bindHint('Every key back to its default'); };
    for (const k of document.querySelectorAll('#tabControls kbd[data-code]')) k.onclick = () => {
      const d = k.dataset.code, a = KEY_BIND.find(x => x[0] === d);
      if (!a) return;
      bindCancel();
      bindWait = d;
      for (const o of kbdOf(d)) { o.classList.add('wait'); o.textContent = '…'; }
      bindHint(`Press the new key for ${a[1]} (Esc: cancel)`);
    };
    window.addEventListener('keydown', e => {
      if (!bindWait) return;
      e.preventDefault(); e.stopImmediatePropagation();
      if (e.code === 'Escape') { bindCancel(); return; }
      if (KEY_FIXED.has(e.code)) { bindHint(`${keyName(e.code)} is kept for its own job: pick another key (Esc: cancel)`, true); return; }
      const d = bindWait, a = KEY_BIND.find(x => x[0] === d), was = keyBound(d);
      const other = KEY_BIND.find(([o]) => o !== d && keyBound(o) === e.code);
      if (other) keyBinds[other[0]] = was;
      keyBinds[d] = e.code;
      keySave();
      bindWait = null; for (const o of document.querySelectorAll('kbd.wait')) o.classList.remove('wait');
      labelKeys();
      bindHint(`${a[1]}: ${keyName(e.code)}${other ? ` · ${other[1]} moved to ${keyName(was)}` : ''}`);
    }, true);
    window.addEventListener('keydown', keyRemap, true);
    window.addEventListener('keyup', keyRemap, true);
    labelKeys();
    show();
    // 3.4.3: the menu's pages -- Controls, Multiplayer, and the settings in seven pages (one section each of #tabSettings)
    const navs = [...document.querySelectorAll('#menuNav button')], pages = [...document.querySelectorAll('#tabSettings .page')];
    const srch = $('menuSearch'), body = $('menuBody');
    const rows = [...document.querySelectorAll('#tabSettings .set')].map(r => [r, (r.textContent + ' ' + ((r.querySelector('.lbl') || {}).title || '')).toLowerCase()]);
    const curNav = () => navs.find(o => o.classList.contains('on')) || navs[0];
    const showTab = b => {
      for (const id of ['tabControls', 'tabMulti', 'tabSettings', 'tabData']) $(id).classList.toggle('hidden', id !== b.dataset.tab);
      $('help').classList.toggle('wide', b.dataset.tab === 'tabData');      // (Storm data: a wider sheet)
      $('menuTitle').textContent = b.dataset.title;
    };
    // Find a setting: every page at once, the rows whose name or description has all the words typed
    const findSetting = () => {
      const w = srch.value.trim().toLowerCase().split(/\s+/).filter(Boolean);
      body.classList.toggle('searching', w.length > 0);
      let n = 0;
      for (const [r, s] of rows) { const ok = !w.length || w.every(x => s.includes(x)); r.classList.toggle('nomatch', !ok); n += ok; }
      if (w.length) {
        for (const id of ['tabControls', 'tabMulti', 'tabData']) $(id).classList.add('hidden');
        $('help').classList.remove('wide');
        $('tabSettings').classList.remove('hidden');
        $('menuTitle').textContent = 'Find a setting';
        showVis();
      } else showTab(curNav());
      $('noMatch').classList.toggle('hidden', !w.length || n > 0);
      footSync();
    };
    const openPage = b => {
      if (srch.value) { srch.value = ''; findSetting(); }
      for (const o of navs) o.classList.toggle('on', o === b);
      showTab(b);
      for (const p of pages) p.classList.toggle('hidden', p.dataset.page !== b.dataset.page);
      body.scrollTop = 0;
      if (b.dataset.tab === 'tabMulti') fillMulti();
      if (b.dataset.tab === 'tabSettings') showVis();
      if (b.dataset.tab === 'tabData') dataShow();
      bindCancel(); footSync();
      try { localStorage.setItem('chase.menuPage', b.dataset.page || b.dataset.tab); } catch (e) { /* private */ }
    };
    for (const b of navs) b.onclick = () => openPage(b);
    srch.oninput = findSetting;
    srch.onkeydown = e => { if (e.code === 'Escape') { e.stopPropagation(); if (srch.value) { srch.value = ''; findSetting(); } else srch.blur(); } };
    // each setting's description (its tooltip) shown under its name
    for (const [r] of rows) {
      const l = r.querySelector('.lbl');
      if (l && l.title && !l.querySelector('.desc')) { const d = document.createElement('span'); d.className = 'desc'; d.textContent = l.title; l.appendChild(d); }
    }
    { let p0 = 'tabControls';
      try { p0 = localStorage.getItem('chase.menuPage') || p0; } catch (e) { /* private */ }
      const b = navs.find(o => (o.dataset.page || o.dataset.tab) === p0);
      if (b && b.dataset.tab !== 'tabMulti') openPage(b); }
    footSync();
    // dragging a slider: the menu fades away but for that row, so the change shows on the storm behind it
    const peekOff = () => { document.body.classList.remove('peek'); for (const r of document.querySelectorAll('.set.peeking')) r.classList.remove('peeking'); };
    for (const el of els) if (el.type === 'range') el.addEventListener('pointerdown', () => { document.body.classList.add('peek'); const r = rowOf(el); if (r) r.classList.add('peeking'); });
    window.addEventListener('pointerup', peekOff); window.addEventListener('blur', peekOff);
    // full screen: the button by the menu's, the Display page's, or the browser's F11
    const fsEl = document.documentElement;
    const fsSync = () => {
      const on = !!document.fullscreenElement;
      $('fsBtn').title = on ? 'Leave full screen' : 'Full screen';
      $('fsMenu').textContent = on ? 'Leave full screen' : 'Enter full screen';
    };
    const fsToggle = () => {
      if (document.fullscreenElement) document.exitFullscreen().catch(() => {});
      else fsEl.requestFullscreen({ navigationUI: 'hide' }).catch(() => say('The browser refused full screen', 2000));
    };
    if (fsEl.requestFullscreen) {
      $('fsBtn').onclick = fsToggle; $('fsMenu').onclick = fsToggle;
      document.addEventListener('fullscreenchange', fsSync); fsSync();
    } else { $('fsBtn').classList.add('hidden'); $('fsMenu').disabled = true; }
    // 3.4.3: Storm data (key 1): what a chaser reads off the laptop in the passenger seat -- a big radar round you, the
    // model's ingredients where you are (chase.py env: CAPE, shear, helicity, the composites, a hodograph), the storm
    // cells near you and where they are going, and each tornado's wind and pressure over its life.  Drawn only while
    // the page is open: the radar when something on it changed (looked at every tick), the rest about once a second and
    // only where it reads differently; the ingredients are asked for every 20 s at most, or once you have moved 2 km.
    {
      const DPROD = [['REF', 'REF'], ['VEL', 'VEL'], ['SRV', 'SRV'], ['RHO', 'CC'], ['ZDR', 'ZDR'], ['cref', 'CREF'], ['uh25', 'UH 2–5'],
                     ['vort', 'Vort'], ['pprime', 'p′'], ['thp', 'θ′'], ['none', 'Off']];
      const DRANGE = [10, 25, 50, 100];                                     // (km: the radar's radius)
      const EF_LO = [29, 38, 50, 61, 74, 89];                                // (m/s: where each EF starts, as efOf)
      const EF_COL = ['rgba(120,200,255,.09)', 'rgba(110,220,140,.10)', 'rgba(255,220,90,.10)', 'rgba(255,160,70,.11)',
                      'rgba(255,90,90,.12)', 'rgba(215,100,255,.15)'];
      const HODO_COL = z => (z <= 1 ? '#ff5a5a' : z <= 3 ? '#5ee08a' : z <= 6 ? '#ffd23a' : '#4fd8ff');
      const D = { R: 25, slow: 0, env: null, envErr: '', envBusy: false, envAt: -1e9, envNext: 0, envP: null, envKey: '',
                  radHover: null, radLbl: '', radHov: '', tor: null, torUser: false, torHover: null, torDirty: false, chipKey: '',
                  radSig: null, radAt: null, geoRun: undefined, geo: '', torGeo: '', segKey: '', hodoSig: null, torSig: null };
      try { const r = +localStorage.getItem('chase.radR'); if (DRANGE.includes(r)) D.R = r; } catch (e) { /* private */ }
      const num = x => x !== null && x !== undefined && Number.isFinite(+x);
      const isMph = () => st.units === 'mph';
      const liveCells = () => ((st.run && st.run.tracks) || []).filter(c => c.ended === null || c.ended === undefined);
      // a canvas at its CSS box times the screen's pixel ratio (at most 2); drawn in CSS pixels
      const fit = cv => {
        const r = cv.getBoundingClientRect(), k = Math.min(2, window.devicePixelRatio || 1);
        const w = Math.max(1, Math.round(r.width * k)), h = Math.max(1, Math.round(r.height * k));
        if (cv.width !== w || cv.height !== h) { cv.width = w; cv.height = h; }
        const g = cv.getContext('2d');
        g.setTransform(k, 0, 0, k, 0, 0);
        return [g, r.width, r.height];
      };
      // text with a dark halo, readable over any radar colour
      const halo = (g, t, x, y, col) => {
        g.lineJoin = 'round'; g.lineWidth = 3; g.strokeStyle = 'rgba(0,0,0,.75)'; g.strokeText(t, x, y);
        g.fillStyle = col; g.fillText(t, x, y);
      };
      const nice = x => { const e = 10 ** Math.floor(Math.log10(Math.max(1e-9, x))), f = x / e; return (f <= 1 ? 1 : f <= 2 ? 2 : f <= 5 ? 5 : 10) * e; };
      const sameSig = (p, q) => !!p && p.length === q.length && p.every((x, i) => Object.is(x, q[i]));
      const sizeOf = cv => { const r = cv.getBoundingClientRect(); return [r.width, r.height, window.devicePixelRatio || 1]; };
      const put = (el, h) => { if (el.pageHtml !== h) { el.pageHtml = h; el.innerHTML = h; } };
      const minus = x => `${x < 0 ? '−' : ''}${Math.abs(Math.round(x))}`;

      // ---- the radar: the minimap's product (shared with it on purpose), its own range
      const prodEl = $('radProd'), rangeEl = $('radRange'), radCv = $('radCv');
      prodEl.innerHTML = DPROD.map(([k, l]) => `<button type="button" data-v="${k}">${l}</button>`).join('');
      rangeEl.innerHTML = DRANGE.map(r => `<button type="button" data-v="${r}">${r} km</button>`).join('');
      const LOOP_ICON = on => `<svg viewBox="0 0 16 16" aria-hidden="true">${on ? '<path d="M5.5 3.5v9M10.5 3.5v9"/>' : '<path d="M5 3.2v9.6l7.5-4.8z"/>'}</svg>Loop`;
      const chipSync = () => {
        const key = `${st.vis.mmProduct}|${D.R}|${MiniMap.st.loop.on}`;
        if (key === D.segKey) return;
        D.segKey = key;
        for (const b of prodEl.children) b.classList.toggle('on', b.dataset.v === st.vis.mmProduct);
        for (const b of rangeEl.children) b.classList.toggle('on', +b.dataset.v === D.R);
        $('radLoop').innerHTML = LOOP_ICON(MiniMap.st.loop.on);
      };
      prodEl.onclick = e => { const b = e.target.closest('button'); if (!b) return; st.vis.mmProduct = b.dataset.v; show(); save(); chipSync(); };
      const setR = r => { D.R = r; try { localStorage.setItem('chase.radR', String(r)); } catch (e) { /* private */ } chipSync(); };
      rangeEl.onclick = e => { const b = e.target.closest('button'); if (b) setR(+b.dataset.v); };
      $('radLoop').onclick = () => { MiniMap.toggleLoop(); chipSync(); };
      radCv.addEventListener('wheel', e => {
        e.preventDefault(); e.stopPropagation();
        const i = DRANGE.indexOf(D.R);
        setR(DRANGE[Math.max(0, Math.min(DRANGE.length - 1, i + (e.deltaY > 0 ? 1 : -1)))]);
      }, { passive: false });
      radCv.onmousemove = e => { const r = radCv.getBoundingClientRect(); D.radHover = [e.clientX - r.left, e.clientY - r.top]; };
      radCv.onmouseleave = () => { D.radHover = null; };
      // everything the radar's picture is made of: the same list, the same picture. The run is a new object at every
      // poll (its lines are read once each); minimap.js replaces its map picture, frame list and product data as they
      // arrive. You and the tornadoes count as moved past a quarter of a pixel. The loop's frame comes first.
      const radState = a => {
        const v = st.vis, M = MiniMap.st, b = M.bases.radar, d = M.data, f = M.frames, r = st.run || {};
        const size = sizeOf(radCv), px = size[0] * Math.min(2, size[2]) / (2000 * D.R);
        if (D.geoRun !== st.run) {
          D.geoRun = st.run;
          D.geo = JSON.stringify([(r.warnings || []).filter(w => w.active && w.poly).map(w => [w.kind, w.poly]),
                                  liveCells().map(c => [c.id, c.x, c.y, c.vx, c.vy]), (r.radars || []).map(q => [q.icao, q.x, q.y])]);
          D.torGeo = JSON.stringify((r.tornado_tracks || []).map(t => [t.id, (t.pts || []).map(p => [p[1], p[2]])]));
        }
        if (!a || !a.p) D.radAt = null;
        else {
          const yaw = Number.isFinite(a.yaw) ? a.yaw : 99, m = D.radAt;
          if (!m || Math.hypot(a.p[0] - m[0], a.p[1] - m[1]) * px > 0.25 || Math.abs(yaw - m[2]) > 0.02) D.radAt = [a.p[0], a.p[1], yaw];
        }
        const pos = MiniMap.activeFrame().pos;
        // (drawing also asks for new frames, every 4 s: due, then draw)
        const due = v.mmProduct !== 'none' && !f.busy && performance.now() - f.at > 4000;
        return [pos, ...size, D.radAt, D.R, st.units, v.mmBase, v.mmProduct, v.mmSite, v.mmOpacity, v.mmDim, v.markers, D.radHover,
                b && b.img, b && b.box, b && b.key, d.key, d.busy, f.list, MiniMap.label(v.mmProduct), due ? {} : null, D.geo,
                v.markers === 'on' ? D.torGeo + tornadoes().map(t => `${t.id},${Math.round(t.x * px * 4)},${Math.round(t.y * px * 4)}`).join(';') : ''];
      };
      const radTick = () => {
        const a = activeActor(), was = radState(a);
        if (sameSig(D.radSig, was)) return;
        radDraw(a);
        const now = radState(a);                       // (drawing takes up what had arrived; the loop moved on meanwhile: draw again)
        D.radSig = now[0] === was[0] ? now : was;
      };
      const radDraw = a => {
        const [g, S] = fit(radCv), v = st.vis;
        g.fillStyle = '#0f0f10'; g.fillRect(0, 0, S, S);
        if (!a || !a.p) return;
        const cx = a.p[0], cy = a.p[1], R = D.R * 1000, sc = S / (2 * R), c0 = S / 2;
        const P = (x, y) => [c0 + (x - cx) * sc, c0 - (y - cy) * sc];
        // (no map picked for the minimap: the dark map under the radar all the same, as the big map does)
        MiniMap.draw(g, 0, 0, S, cx / 1000, cy / 1000, D.R,
                     { base: v.mmBase === 'none' ? 'osmdark' : v.mmBase, product: v.mmProduct, site: v.mmSite, opacity: v.mmOpacity, dim: v.mmDim, slot: 'radar' });
        // range rings, their distances on the north-east side, and north
        g.font = '600 10.5px Segoe UI'; g.textAlign = 'left';
        for (let i = 1; i <= 4; i++) {
          const r = R * i / 4 * sc;
          g.strokeStyle = 'rgba(255,255,255,.22)'; g.lineWidth = 1; g.beginPath(); g.arc(c0, c0, r, 0, 7); g.stroke();
          halo(g, fmtDist(R * i / 4), c0 + r * 0.7071 + 3, c0 - r * 0.7071 - 3, 'rgba(230,236,242,.85)');
        }
        g.strokeStyle = 'rgba(255,255,255,.8)'; g.lineWidth = 1.5; g.beginPath(); g.moveTo(c0, 3); g.lineTo(c0, 13); g.stroke();
        g.textAlign = 'center'; halo(g, 'N', c0, 25, '#fff'); g.textAlign = 'left';
        // the warnings, as the minimap draws them
        for (const w of (st.run && st.run.warnings) || []) {
          if (!w.active || !w.poly) continue;
          g.strokeStyle = w.kind === 'TOR' ? '#ff3030' : w.kind === 'SVR' ? '#ffd23a' : '#7fd0ff'; g.lineWidth = 2;
          g.beginPath(); w.poly.forEach((p, i) => { const s = P(p[0] * 1000, p[1] * 1000); if (i) g.lineTo(s[0], s[1]); else g.moveTo(s[0], s[1]); }); g.closePath(); g.stroke();
        }
        // the live storm cells: a ring, where they will be in 30 minutes, their number
        for (const c of (st.run && st.run.tracks) || []) {
          if (c.ended !== null && c.ended !== undefined) continue;
          const s = P(c.x, c.y);
          if (s[0] < -60 || s[0] > S + 60 || s[1] < -60 || s[1] > S + 60) continue;
          g.strokeStyle = '#fff'; g.lineWidth = 1.8; g.beginPath(); g.arc(s[0], s[1], 7, 0, 7); g.stroke();
          const vx = c.vx || 0, vy = c.vy || 0;
          if (Math.hypot(vx, vy) > 0.5) {
            const e = P(c.x + vx * 1800, c.y + vy * 1800), an = Math.atan2(e[1] - s[1], e[0] - s[0]);
            g.beginPath(); g.moveTo(s[0] + Math.cos(an) * 7, s[1] + Math.sin(an) * 7); g.lineTo(e[0], e[1]);
            g.moveTo(e[0] + Math.cos(an + 2.6) * 7, e[1] + Math.sin(an + 2.6) * 7); g.lineTo(e[0], e[1]);
            g.lineTo(e[0] + Math.cos(an - 2.6) * 7, e[1] + Math.sin(an - 2.6) * 7); g.stroke();
          }
          halo(g, '#' + c.id, s[0] + 9, s[1] - 8, '#e6edf3');
        }
        // the tornadoes: only with Tornado markers on (Game), as everywhere else
        if (v.markers === 'on') for (const t of tornadoes()) {
          if (t.pts && t.pts.length > 1) {
            g.strokeStyle = 'rgba(255,120,120,.85)'; g.lineWidth = 2; g.beginPath();
            t.pts.forEach((p, i) => { const s = P(p[1], p[2]); if (i) g.lineTo(s[0], s[1]); else g.moveTo(s[0], s[1]); }); g.stroke();
          }
          const s = P(t.x, t.y);
          g.fillStyle = '#ff3b3b'; g.strokeStyle = '#fff'; g.lineWidth = 1.5; g.beginPath(); g.arc(s[0], s[1], 6, 0, 7); g.fill(); g.stroke();
          halo(g, `T${t.id}`, s[0] + 9, s[1] + 4, '#ffd0d0');
        }
        // you: the car's arrow (pointing +x before the turn, as on the minimap), else a dot
        g.save(); g.translate(c0, c0);
        g.fillStyle = '#4fc3ff'; g.strokeStyle = '#fff'; g.lineWidth = 1.5; g.beginPath();
        if (Number.isFinite(a.yaw)) { g.rotate(-a.yaw); g.moveTo(10, 0); g.lineTo(-7, 7); g.lineTo(-3, 0); g.lineTo(-7, -7); g.closePath(); }
        else g.arc(0, 0, 5, 0, 7);
        g.fill(); g.stroke(); g.restore();
        // under the pointer: how far, which way from you
        let hov = 'Point at the radar: distance and bearing from you · wheel: range';
        if (D.radHover) {
          const [hx, hy] = D.radHover, dx = (hx - c0) / sc, dy = -(hy - c0) / sc, d = Math.hypot(dx, dy);
          g.strokeStyle = 'rgba(255,255,255,.55)'; g.lineWidth = 1; g.setLineDash([3, 3]);
          g.beginPath(); g.moveTo(c0, c0); g.lineTo(hx, hy); g.stroke(); g.setLineDash([]);
          hov = d < 30 ? 'You are here' : `${fmtDist(d)} ${bearing(dx, dy)} of you`;
        }
        if (hov !== D.radHov) { D.radHov = hov; $('radHover').textContent = hov; }
        const lbl = MiniMap.label(v.mmProduct) || 'Radar off';
        if (lbl !== D.radLbl) { D.radLbl = lbl; $('radLbl').textContent = lbl; }
      };

      // ---- the ingredients where you are (chase.py env)
      const envFetch = async (x, y) => {
        D.envBusy = true;
        try {
          const r = await api(`/api/c/env?x=${Math.round(x)}&y=${Math.round(y)}${st.run && st.run.testdrive ? '&testdrive=1' : ''}`);
          if (r.status === 204) D.envNext = performance.now() + 5000;     // (the server is busy: ask again shortly)
          else {
            D.env = await r.json(); D.envErr = ''; D.envP = [x, y]; D.envAt = performance.now(); D.envNext = 0;
          }
        } catch (e) { D.envErr = (e && e.message) || String(e); D.envNext = performance.now() + 20000; }
        D.envBusy = false; D.envKey = '';
      };
      const envPoll = () => {
        const a = activeActor(), now = performance.now();
        if (!a || !a.p || D.envBusy || now < D.envNext) return;
        const moved = D.envP ? Math.hypot(a.p[0] - D.envP[0], a.p[1] - D.envP[1]) : Infinity;
        if (moved > 2000 || now - D.envAt >= 20000) envFetch(a.p[0], a.p[1]);
      };
      const envRender = () => {
        const key = `${D.envAt}|${D.envErr}|${st.units}|${D.envBusy}`;
        if (key === D.envKey) return;
        D.envKey = key;
        const E = D.env, el = $('envBody'), mph = isMph();
        $('envSrc').textContent = E ? `${E.source || 'model'}${num(E.t) ? ' · model time ' + fmtT(E.t) : ''}${D.envP && !D.envBusy ? '' : ' · updating…'}` : '';
        if (!E) {
          put(el, `<p class="dnone">${D.envErr ? 'Could not get the ingredients here (' + D.envErr.replace(/[<&]/g, '') + '); trying again shortly.' : 'Asking the model about the air where you are…'}</p>`);
          return;
        }
        const dg = E.diag || {};
        const up = (x, a, b, c) => (!num(x) ? '' : x >= c ? 'c3' : x >= b ? 'c2' : x >= a ? 'c1' : '');
        const down = (x, a, b, c) => (!num(x) ? '' : x <= c ? 'c3' : x <= b ? 'c2' : x <= a ? 'c1' : '');
        const cap = x => (num(x) && x <= -50 ? 'cap' : '');
        const u = (v, unit) => `${v}${v === '–' ? '' : ` <small>${unit}</small>`}`;
        const j = x => u(num(x) ? String(Math.round(x)) : '–', 'J/kg');
        const ms = x => (!num(x) ? '–' : mph ? u(String(Math.round(x * 1.94384)), 'kt') : u(String(Math.round(x)), 'm/s'));
        const hgt = x => (!num(x) ? '–' : mph ? u(String(Math.round(x * 3.281 / 10) * 10), 'ft') : u(String(Math.round(x / 10) * 10), 'm'));
        const tmp = x => (!num(x) ? '–' : mph ? `${Math.round(x * 9 / 5 + 32)}°F` : `${Math.round(x)}°C`);
        const pw = x => (!num(x) ? '–' : mph ? u((x / 25.4).toFixed(2), 'in') : u(String(Math.round(x)), 'mm'));
        const lap = x => u(num(x) ? (+x).toFixed(1) : '–', '°C/km');
        const m2 = x => u(num(x) ? String(Math.round(x)) : '–', 'm²/s²');
        const cmp = x => (num(x) ? (+x).toFixed(1) : '–');
        // a storm motion as it is written on a chase: where from, how fast, and which way it goes
        const mot = uv => {
          if (!uv || !num(uv[0]) || !num(uv[1])) return '–';
          const s = Math.hypot(uv[0], uv[1]), from = Math.round((Math.atan2(uv[0], uv[1]) * 180 / Math.PI + 540) % 360) % 360;
          return `${String(from).padStart(3, '0')}° / ${mph ? Math.round(s * 1.94384) + ' kt' : Math.round(s) + ' m/s'} <small>(to ${bearing(uv[0], uv[1])})</small>`;
        };
        const tile = (l, v, c, t) => `<div class="tile ${c || ''}"${t ? ` title="${t}"` : ''}><span>${l}</span><b>${v}</b></div>`;
        const grp = (h, ts) => `<h5>${h}</h5><div class="tiles">${ts.join('')}</div>`;
        put(el, (E.err ? `<p class="dnone">${String(E.err).replace(/[<&]/g, '')}</p>` : '') +
          grp('Instability', [
            tile('SBCAPE', j(dg.sbcape), up(dg.sbcape, 1000, 2500, 4000), 'Surface-based CAPE'),
            tile('MLCAPE', j(dg.mlcape), up(dg.mlcape, 1000, 2500, 4000), 'Mixed-layer (lowest 100 hPa) CAPE'),
            tile('MUCAPE', j(dg.mucape), up(dg.mucape, 1000, 2500, 4000), 'Most-unstable parcel CAPE'),
            tile('0–3 km CAPE', j(dg.mlcape3), up(dg.mlcape3, 50, 100, 150), 'Low-level CAPE: stretching near the ground'),
            tile('MLCIN', j(dg.mlcin), cap(dg.mlcin), 'Mixed-layer CIN: the cap (blue: strong)'),
            tile('DCAPE', j(dg.dcape), '', 'Downdraft CAPE: how hard the outflow can come down'),
          ]) +
          grp('Moisture and cloud base', [
            tile('T / Td', `${tmp(dg.t2m)} / ${tmp(dg.td2m)}`, '', '2 m temperature / dew point'),
            tile('PW', pw(dg.pw_mm), '', 'Precipitable water'),
            tile('LCL', hgt(dg.lcl), down(dg.lcl, 1500, 1000, 750), 'Cloud base above the ground (lower: better for tornadoes)'),
            tile('LFC', hgt(dg.lfc), '', 'Level of free convection above the ground'),
          ]) +
          grp('Shear', [
            tile('0–1 km shear', ms(dg.shear1), up(dg.shear1, 10, 15, 20), '0–1 km bulk shear'),
            tile('0–6 km shear', ms(dg.shear6), up(dg.shear6, 18, 23, 30), '0–6 km bulk shear: organised, rotating storms from about 20 m/s'),
            tile('Anvil SR wind', ms(dg.sr_anvil), '', 'Storm-relative wind at the anvil level (Bunkers RM)'),
          ]) +
          grp('Helicity', [
            tile('SRH 0–500 m', m2(dg.srh05), up(dg.srh05, 100, 200, 300), 'Storm-relative helicity, lowest 500 m (Bunkers RM)'),
            tile('SRH 0–1 km', m2(dg.srh1), up(dg.srh1, 100, 200, 300), 'Storm-relative helicity, 0–1 km (Bunkers RM)'),
            tile('SRH 0–3 km', m2(dg.srh3), up(dg.srh3, 150, 250, 400), 'Storm-relative helicity, 0–3 km (Bunkers RM)'),
          ]) +
          grp('Composites', [
            tile('STP', cmp(dg.stp), up(dg.stp, 1, 4, 8), 'Significant tornado parameter'),
            tile('SCP', cmp(dg.scp), up(dg.scp, 2, 8, 16), 'Supercell composite parameter'),
          ]) +
          grp('Lapse rates', [
            tile('0–3 km', lap(dg.lapse03), '', '0–3 km lapse rate'),
            tile('700–500 hPa', lap(dg.lapse75), up(dg.lapse75, 7, 7.5, 8.5), 'Mid-level lapse rate (steep: big CAPE, hail)'),
          ]) +
          grp('Storm motions', [
            tile('Bunkers RM', mot(dg.rm), '', 'Right-moving supercell motion (from / speed)'),
            tile('Bunkers LM', mot(dg.lm), '', 'Left-moving supercell motion (from / speed)'),
            tile('0–6 km mean', mot(dg.mean6), '', '0–6 km mean wind (from / speed)'),
          ]));
      };
      // the hodograph: the wind profile from the ground to 10 km, coloured by layer, with the storm motions
      const hodoDraw = () => {
        const E = D.env, mph = isMph(), k = mph ? 1.94384 : 1;
        // the nearest live cell's own motion, as the tracker has it: how the storm really moves next to Bunkers
        let obs = null;
        const a = activeActor();
        if (a && a.p) {
          let bd = 150000;
          for (const c of liveCells()) {
            const d = Math.hypot(c.x - a.p[0], c.y - a.p[1]);
            if (d < bd && (c.vx || c.vy)) { bd = d; obs = [c.vx, c.vy]; }
          }
        }
        const sig = [...sizeOf($('hodoCv')), E, D.envErr, mph, String(obs)];
        if (sameSig(D.hodoSig, sig)) return;
        D.hodoSig = sig;
        const [g, W, H] = fit($('hodoCv'));
        g.clearRect(0, 0, W, H);
        g.font = '12px Segoe UI'; g.textAlign = 'center';
        if (!E || !E.hodo || !E.hodo.length) { g.fillStyle = '#8b8b91'; g.fillText(D.envErr ? 'No hodograph' : 'Waiting for the model…', W / 2, H / 2); return; }
        const dg = E.diag || {}, pts = E.hodo.filter(p => p && num(p[0]) && num(p[1]) && num(p[2]));
        const uvOk = uv => uv && num(uv[0]) && num(uv[1]);
        let m = 0;
        for (const p of pts) m = Math.max(m, Math.hypot(p[1], p[2]) * k);
        for (const uv of [dg.rm, dg.lm, dg.mean6, obs]) if (uvOk(uv)) m = Math.max(m, Math.hypot(uv[0], uv[1]) * k);
        const step = 10, Rr = Math.max(3, Math.ceil(m / step)) * step, cx = W / 2, cy = H / 2, sc = (Math.min(W, H) / 2 - 16) / Rr;
        const Q = (uu, vv) => [cx + uu * k * sc, cy - vv * k * sc];
        g.lineWidth = 1; g.font = '10px Segoe UI'; g.textAlign = 'left';
        for (let r = step, i = 1; r <= Rr; r += step, i++) {
          g.strokeStyle = r % 50 === 0 ? 'rgba(255,255,255,.2)' : 'rgba(255,255,255,.09)';
          g.beginPath(); g.arc(cx, cy, r * sc, 0, 7); g.stroke();
          if (Rr / step <= 6 || i % 2 === 0) { g.fillStyle = 'rgba(160,175,190,.75)'; g.fillText(String(r), cx + r * sc * 0.7071 + 2, cy + r * sc * 0.7071 + 10); }
        }
        g.strokeStyle = 'rgba(255,255,255,.18)'; g.beginPath();
        g.moveTo(cx - Rr * sc, cy); g.lineTo(cx + Rr * sc, cy); g.moveTo(cx, cy - Rr * sc); g.lineTo(cx, cy + Rr * sc); g.stroke();
        g.fillStyle = 'rgba(160,175,190,.75)'; g.fillText(mph ? 'kt' : 'm/s', 6, 14);
        g.lineWidth = 2.6; g.lineCap = 'round';
        for (let i = 1; i < pts.length; i++) {
          const a0 = Q(pts[i - 1][1], pts[i - 1][2]), b0 = Q(pts[i][1], pts[i][2]);
          g.strokeStyle = HODO_COL((pts[i - 1][0] + pts[i][0]) / 2);
          g.beginPath(); g.moveTo(a0[0], a0[1]); g.lineTo(b0[0], b0[1]); g.stroke();
        }
        g.font = '600 10.5px Segoe UI';
        for (const z of [1, 3, 6, 9]) {
          const p = pts.find(q => Math.abs(q[0] - z) < 0.13);
          if (!p) continue;
          const s = Q(p[1], p[2]);
          g.fillStyle = '#fff'; g.beginPath(); g.arc(s[0], s[1], 2.6, 0, 7); g.fill();
          halo(g, String(z), s[0] + 5, s[1] - 4, '#e6edf3');
        }
        const mark = (uv, col, t, sq) => {
          if (!uvOk(uv)) return;
          const s = Q(uv[0], uv[1]);
          g.fillStyle = col; g.strokeStyle = '#0f0f10'; g.lineWidth = 1.5; g.beginPath();
          if (sq) g.rect(s[0] - 4, s[1] - 4, 8, 8); else g.arc(s[0], s[1], 4.5, 0, 7);
          g.fill(); g.stroke();
          halo(g, t, s[0] + 7, s[1] + 4, col);
        };
        mark(dg.mean6, '#d8dee6', 'mean', true);
        mark(dg.lm, '#7fb8ff', 'LM');
        mark(dg.rm, '#ff8a8a', 'RM');
        mark(obs, '#5ee08a', 'obs');
      };

      // ---- the storm cells near you: where, where to, and how close they come if you stay put
      const cellsDraw = () => {
        const a = activeActor(), el = $('cellTbl');
        if (!a || !a.p) { put(el, '<p class="dnone">Nowhere to measure from yet.</p>'); return; }
        const mph = isMph(), sp = x => (mph ? `${Math.round(x * 1.94384)} kt` : `${Math.round(x * 3.6)} km/h`);
        const rm = D.env && D.env.diag && D.env.diag.rm, rmOk = rm && num(rm[0]) && num(rm[1]) && Math.hypot(rm[0], rm[1]) > 0.5;
        const list = [];
        for (const c of liveCells()) {
          const dx = c.x - a.p[0], dy = c.y - a.p[1], d = Math.hypot(dx, dy);
          if (d <= 150000) list.push([d, c, dx, dy]);
        }
        list.sort((p, q) => p[0] - q[0]);
        if (!list.length) { put(el, '<p class="dnone">No storm cells within 150 km.</p>'); return; }
        let h = '<table class="dtable"><thead><tr><th>Storm</th><th>Where</th><th>Motion</th><th>Passes you</th><th>Updraft</th></tr></thead><tbody>';
        for (const [d, c, dx, dy] of list.slice(0, 8)) {
          const vx = c.vx || 0, vy = c.vy || 0, v2 = vx * vx + vy * vy, s = Math.sqrt(v2);
          let mo = s > 0.5 ? `toward ${bearing(vx, vy)} at ${sp(s)}` : 'nearly still';
          if (s > 0.5 && rmOk) {
            let off = (Math.atan2(vx, vy) - Math.atan2(rm[0], rm[1])) * 180 / Math.PI;
            off = ((off + 540) % 360) - 180;
            mo += ` <span class="dsub">· ${Math.abs(Math.round(off))}° ${off >= 0 ? 'right' : 'left'} of Bunkers RM</span>`;
          }
          // closest approach if you stayed where you are: t* = -(p·v)/|v|²
          let pass = '–';
          if (s > 0.5) {
            const ts = -(dx * vx + dy * vy) / v2;
            if (ts > 0 && ts < 7200) { const qx = dx + vx * ts, qy = dy + vy * ts; pass = `${fmtDist(Math.hypot(qx, qy))} ${bearing(qx, qy)} of you in ${Math.round(ts / 60)} min`; }
            else pass = ts <= 0 ? 'moving away' : 'not within 2 h';
          }
          h += `<tr><td>#${c.id}</td><td>${fmtDist(d)} ${bearing(dx, dy)}</td><td>${mo}</td><td>${pass}</td><td>${num(c.w) ? Math.round(c.w) + ' m/s' : '–'}</td></tr>`;
        }
        put(el, h + '</tbody></table>');
      };

      // ---- the tornadoes: each one's max wind and lowest p' over its life, like a figure in a paper
      const torCv = $('torCv'), torChips = $('torChips');
      const torList = () => (st.run && st.run.tornado_tracks) || [];
      const res = p => (p.length > 9 && p[9] !== null && p[9] !== undefined ? p[9] : 1);
      const ppOf = p => (p.length > 8 && num(p[8]) ? +p[8] : null);
      const peakOf = tr => { let w = 0; for (const p of tr.pts || []) if (num(p[4]) && p[4] > w) w = p[4]; return w; };
      const peakEf = tr => Math.max(efOf(peakOf(tr)) || 0, num(tr.ef) ? +tr.ef : 0);
      torChips.onclick = e => { const b = e.target.closest('button'); if (!b) return; D.tor = b.dataset.v; D.torUser = true; torUpdate(); };
      torCv.onmousemove = e => { D.torHover = e.clientX - torCv.getBoundingClientRect().left; D.torDirty = true; };
      torCv.onmouseleave = () => { D.torHover = null; D.torDirty = true; };
      const torDraw = () => {
        const mph = isMph(), tr = torList().find(t => String(t.id) === D.tor), pts = (tr && tr.pts) || [];
        const sig = [...sizeOf(torCv), JSON.stringify(pts), mph, D.torHover];
        if (sameSig(D.torSig, sig)) return;
        D.torSig = sig;
        const [g, W, H] = fit(torCv);
        g.clearRect(0, 0, W, H);
        if (!pts.length) { $('torRead').textContent = ''; return; }
        const L = 44, Rg = 50, T = 22, B = 24, pw = W - L - Rg, ph = H - T - B;
        const t0 = pts[0][0], tmax = Math.max(1, (pts[pts.length - 1][0] - t0) / 60);
        let wpk = 0, pmin = 0;
        for (const p of pts) { if (num(p[4]) && p[4] > wpk) wpk = p[4]; const q = ppOf(p); if (q !== null && q < pmin) pmin = q; }
        const wTop = Math.max(100, Math.ceil((wpk + 6) / 10) * 10);
        const pB0 = Math.min(-10, pmin * 1.1), pStep = nice(-pB0 / 5), pBot = -Math.ceil(-pB0 / pStep) * pStep;
        const X = p => L + (p[0] - t0) / 60 / tmax * pw, Yw = w => T + ph * (1 - w / wTop), Yp = q => T + ph * (q / pBot);
        // the EF bands, and the line where EF5 starts
        g.font = '600 10px Segoe UI'; g.textAlign = 'left';
        for (let i = 0; i < 6; i++) {
          const y0 = Yw(Math.min(wTop, i < 5 ? EF_LO[i + 1] : wTop)), y1 = Yw(EF_LO[i]);
          g.fillStyle = EF_COL[i]; g.fillRect(L, y0, pw, y1 - y0);
          if (y1 - y0 > 11) { g.fillStyle = 'rgba(220,228,236,.42)'; g.fillText(`EF${i}`, L + 5, (y0 + y1) / 2 + 3.5); }
        }
        // the grid: wind every 10 or 20 m/s, time at a round number of minutes
        const wStep = wTop > 150 ? 20 : 10, xStep = nice(tmax / 6);
        g.lineWidth = 1; g.font = '10px Segoe UI';
        for (let w = 0; w <= wTop; w += wStep) {
          const y = Math.round(Yw(w)) + 0.5;
          g.strokeStyle = 'rgba(255,255,255,.06)'; g.beginPath(); g.moveTo(L, y); g.lineTo(L + pw, y); g.stroke();
          g.fillStyle = 'rgba(200,210,222,.7)'; g.textAlign = 'right'; g.fillText(String(w), L - 6, y + 3.5);
        }
        for (let m = 0; m <= tmax + 1e-6; m += xStep) {
          const x = Math.round(L + m / tmax * pw) + 0.5;
          g.strokeStyle = 'rgba(255,255,255,.06)'; g.beginPath(); g.moveTo(x, T); g.lineTo(x, T + ph); g.stroke();
          g.fillStyle = 'rgba(200,210,222,.7)'; g.textAlign = 'center'; g.fillText(String(+m.toFixed(2)), x, T + ph + 14);
        }
        g.textAlign = 'left';
        for (let q = 0; q >= pBot - 1e-6; q -= pStep) { g.fillStyle = 'rgba(190,160,255,.8)'; g.fillText(minus(q), L + pw + 6, Yp(q) + 3.5); }
        g.strokeStyle = 'rgba(255,120,120,.85)'; g.lineWidth = 2.5;                 // (the EF5 threshold)
        g.beginPath(); g.moveTo(L, Yw(89)); g.lineTo(L + pw, Yw(89)); g.stroke();
        g.strokeStyle = 'rgba(255,255,255,.22)'; g.lineWidth = 1; g.strokeRect(L + 0.5, T + 0.5, pw - 1, ph - 1);
        g.fillStyle = 'rgba(200,210,222,.75)'; g.font = '600 10px Segoe UI';
        g.textAlign = 'left'; g.fillText('m/s', 4, Math.max(9, T - 6));
        g.textAlign = 'right'; g.fillText('p′ hPa', W - 2, Math.max(9, T - 6)); g.fillText('min', L + pw, H - 2);
        // a series: solid where the grid resolves the tornado, dashed where it does not
        const series = (get, Y, col, lw) => {
          g.strokeStyle = col; g.fillStyle = col; g.lineWidth = lw; g.lineJoin = 'round'; g.lineCap = 'round';
          if (pts.length === 1) { const v = get(pts[0]); if (v !== null) { g.beginPath(); g.arc(X(pts[0]), Y(v), 3.5, 0, 7); g.fill(); } return; }
          let open = false, dash = false;
          for (let i = 1; i < pts.length; i++) {
            const a = get(pts[i - 1]), b = get(pts[i]);
            if (a === null || b === null) { if (open) { g.stroke(); open = false; } continue; }
            const d = res(pts[i - 1]) === 0 || res(pts[i]) === 0;
            if (!open || d !== dash) {
              if (open) g.stroke();
              g.setLineDash(d ? [5, 4] : []); g.beginPath(); g.moveTo(X(pts[i - 1]), Y(a)); open = true; dash = d;
            }
            g.lineTo(X(pts[i]), Y(b));
          }
          if (open) g.stroke();
          g.setLineDash([]);
        };
        series(ppOf, Yp, '#b48cff', 1.8);
        series(p => (num(p[4]) ? +p[4] : null), Yw, '#f4f7fa', 2.2);
        // the hover: a cursor line and the values at the nearest point
        let read = 'Point at the graph for the values at a moment';
        if (D.torHover !== null) {
          const mm = (D.torHover - L) / pw * tmax;
          let bi = 0, bd = Infinity;
          for (let i = 0; i < pts.length; i++) { const d = Math.abs((pts[i][0] - t0) / 60 - mm); if (d < bd) { bd = d; bi = i; } }
          const p = pts[bi], x = X(p), w = num(p[4]) ? +p[4] : null, q = ppOf(p);
          g.strokeStyle = 'rgba(255,255,255,.4)'; g.lineWidth = 1; g.beginPath(); g.moveTo(x, T); g.lineTo(x, T + ph); g.stroke();
          if (w !== null) { g.fillStyle = '#fff'; g.beginPath(); g.arc(x, Yw(w), 3.5, 0, 7); g.fill(); }
          if (q !== null) { g.fillStyle = '#b48cff'; g.beginPath(); g.arc(x, Yp(q), 3.5, 0, 7); g.fill(); }
          read = `t+${((p[0] - t0) / 60).toFixed(1)} min · ` +
                 (w === null ? '–' : `${Math.round(w)} m/s (${mph ? Math.round(w * 2.23694) + ' mph' : Math.round(w * 3.6) + ' km/h'}) · ${w < 29 ? 'below EF0' : 'EF' + efOf(w)}`) +
                 ` · p′ ${q === null ? '–' : minus(q) + ' hPa'}${res(p) === 0 ? ' · not resolved (estimated)' : ''}`;
        }
        if ($('torRead').textContent !== read) $('torRead').textContent = read;
      };
      const torUpdate = () => {
        const list = torList(), mph = isMph();
        $('torEmpty').classList.toggle('hidden', list.length > 0);
        $('torBody').classList.toggle('hidden', !list.length);
        if (!list.length) { D.tor = null; D.torUser = false; return; }
        // the one shown: the one picked, else the active one with the strongest wind now, else the newest
        if (!D.torUser || !list.some(t => String(t.id) === D.tor)) {
          D.torUser = false;
          let best = null, bw = -1;
          for (const t of list) if (t.active && t.pts && t.pts.length) { const w = +t.pts[t.pts.length - 1][4] || 0; if (w > bw) { bw = w; best = t; } }
          if (!best) for (const t of list) if (!best || (+t.t0 || 0) >= (+best.t0 || 0)) best = t;
          D.tor = String(best.id);
        }
        const ck = list.map(t => `${t.id}:${peakEf(t)}:${t.active ? 1 : 0}`).join(',') + '|' + D.tor;
        if (ck !== D.chipKey) {
          D.chipKey = ck;
          torChips.innerHTML = list.map(t => `<button type="button" data-v="${t.id}" class="${String(t.id) === D.tor ? 'on' : ''}"${t.active ? ' title="On the ground now"' : ''}>${t.active ? '<i class="live"></i>' : ''}T${t.id} · EF${peakEf(t)}</button>`).join('');
        }
        torDraw();
        const tr = list.find(t => String(t.id) === D.tor), pts = tr.pts || [];
        if (!pts.length) { put($('torStats'), ''); return; }
        let wpk = 0, pmin = null, len = 0, wid = 0;
        for (let i = 0; i < pts.length; i++) {
          const p = pts[i];
          if (num(p[4]) && p[4] > wpk) wpk = +p[4];
          const q = ppOf(p); if (q !== null && (pmin === null || q < pmin)) pmin = q;
          if (num(p[7]) && p[7] > wid) wid = +p[7];
          if (i) len += Math.hypot(p[1] - pts[i - 1][1], p[2] - pts[i - 1][2]);
        }
        const dur = (pts[pts.length - 1][0] - pts[0][0]) / 60, last = pts[pts.length - 1];
        const tile = (l, v, c) => `<div class="tile ${c || ''}"><span>${l}</span><b>${v}</b></div>`;
        const pe = peakEf(tr);
        let h = tile('Peak wind', `${Math.round(wpk)} m/s <small>${mph ? Math.round(wpk * 2.23694) + ' mph' : Math.round(wpk * 3.6) + ' km/h'}</small>`, wpk >= 89 ? 'c3' : wpk >= 61 ? 'c2' : '') +
                tile('Rating', `EF${pe}`, pe >= 4 ? 'c3' : pe >= 2 ? 'c2' : 'c1') +
                (tr.active && num(last[4]) ? tile('Now', `${Math.round(last[4])} m/s <small>EF${efOf(+last[4])}</small>`) : tile('Status', tr.active ? 'On the ground' : 'Lifted')) +
                tile('Lowest p′', pmin === null ? '–' : `${minus(pmin)} <small>hPa</small>`) +
                tile('On the ground', dur < 1 ? '<1 <small>min</small>' : `${Math.round(dur)} <small>min</small>`) +
                tile('Path length', fmtDist(len)) +
                tile('Widest', wid > 0 ? (mph ? `${Math.round(wid * 1.0936)} <small>yd</small>` : `${Math.round(wid)} <small>m</small>`) : '–');
        const a = activeActor();
        if (st.vis.markers === 'on' && tr.active && a && a.p) {
          const dx = last[1] - a.p[0], dy = last[2] - a.p[1];
          h += tile('From you', `${fmtDist(Math.hypot(dx, dy))} ${bearing(dx, dy)}`, 'c3');
        }
        put($('torStats'), h);
      };

      // ---- the page's clock: nothing unless it is open
      const visible = () => st.started && !$('help').classList.contains('hidden') && !$('tabData').classList.contains('hidden');
      const tick = force => {
        if (!visible()) { D.radSig = null; return; }
        if (force === true) D.radSig = D.hodoSig = D.torSig = null;
        const now = performance.now();
        try {
          chipSync(); radTick();
          if (force === true || now - D.slow >= 1000) {
            D.slow = now; D.torDirty = false;
            envPoll(); envRender(); hodoDraw(); cellsDraw(); torUpdate();
          } else if (D.torDirty) { D.torDirty = false; torDraw(); }
        } catch (e) { console.warn('Storm data:', e); }
      };
      setInterval(tick, 150);
      dataShow = () => { D.envKey = ''; D.chipKey = ''; tick(true); };
      // key 1: the page, or closed again if it is already open
      openDataPage = () => {
        const h = $('help'), b = navs.find(o => o.dataset.tab === 'tabData');
        if (!b) return;
        if (!h.classList.contains('hidden') && !$('tabData').classList.contains('hidden')) { h.classList.add('hidden'); return; }
        if (st.cinema) setCinema(false);
        h.classList.remove('hidden');
        openPage(b);
      };
    }
    setInterval(() => {
      if (st.started && !$('tabMulti').classList.contains('hidden') && !$('help').classList.contains('hidden')) fillMulti();
    }, 3000);
    if (!Net.local) {
      $('codeRow').classList.remove('hidden');
      const c = new URLSearchParams(location.search).get('code');
      if (c) $('code').value = c;
    }
    // Drive / Spectate (the start panel): a spectator needs no car, colour, decal or start, and its button says Watch
    const setRoleUi = r => {
      st.role = r === 'spectate' ? 'spectate' : 'drive';
      for (const b of document.querySelectorAll('#roleSeg button')) {
        const on = b.dataset.role === st.role;
        b.classList.toggle('on', on); b.setAttribute('aria-checked', String(on));
      }
      $('driveOnly').classList.toggle('hidden', st.role === 'spectate');
      $('roleHint').classList.toggle('hidden', st.role !== 'spectate');
      const it = $('intro');
      if (it) it.textContent = st.role === 'spectate' ? "Watch the live run's storms with the other chasers: no car of your own, you start ahead of the strongest storm or tornado."
                                                      : "Drive the real roads under the live run's storms. Pick a car: you start on a road ahead of the strongest storm or tornado.";
      $('go').textContent = st.role === 'spectate' ? (Net.local ? 'Watch' : 'Join and watch') : (Net.local ? 'Drive' : 'Join and drive');
    };
    for (const b of document.querySelectorAll('#roleSeg button')) b.onclick = () => setRoleUi(b.dataset.role);
    let r0 = 'drive';
    try { r0 = localStorage.getItem('chase.role') || 'drive'; } catch (e) { /* private */ }
    setRoleUi(r0);
    $('menuBtn').onclick = () => $('help').classList.toggle('hidden');
    $('menuX').onclick = () => $('help').classList.add('hidden');
    $('helpScrim').onclick = () => $('help').classList.add('hidden');
  }

  // goTo(x, y): the car to world x, y m (as the map's click does), from the console
  // camCut(reason): a camera cut for the temporal clouds (replay.js: a seek)
  return { init, st, surfAt, tornadoes, say, camCut, goTo: (x, y) => teleport(x, y) };
})();
window.addEventListener('DOMContentLoaded', Chase.init);
