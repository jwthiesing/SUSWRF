'use strict';
// Atmos-WRF front end: setup, run control, map products, radars, replay.

const $ = id => document.getElementById(id);
const api = async (path, body) => {
  const r = await fetch(path, body === undefined ? {} : {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body),
  });
  if (!r.ok) {
    let msg = r.status + '';
    try { msg = (await r.json()).error || msg; } catch (e) { /* binary */ }
    throw new Error(msg);
  }
  return r;
};
const getJSON = async (path, body) => (await api(path, body)).json();

// the products: a field (the header's menu), then its heights or kinds (beside it) [key, short name, full name]
const PRODUCT_FIELDS = [
  ['Reflectivity', [['cref', 'Composite', 'Composite reflectivity'], ['ref1km', '1 km', '1 km AGL reflectivity'], ['reflow', 'Lowest', 'Lowest-level reflectivity']]],
  ['Radar', [['REF', 'Reflectivity', 'Radar: base reflectivity 0.5°'], ['VEL', 'Velocity', 'Radar: base velocity'],
    ['SRV', 'Storm-relative', 'Radar: storm-relative velocity'], ['ZDR', 'Diff. reflectivity', 'Radar: differential reflectivity'],
    ['RHO', 'Correlation', 'Radar: correlation coefficient'], ['SW', 'Spectrum width', 'Radar: spectrum width']]],
  ['Updraft helicity', [['uh25', '2–5 km', '2–5 km updraft helicity'], ['uhtrack', 'Storm tracks', 'Storm tracks (run-max UH)']]],
  ['Vorticity', [['vort', 'Lowest', 'Lowest-level vorticity'], ['vorttrack', 'Swaths', 'Vorticity swaths (run-max, cyclonic)']]],
  ['Okubo-Weiss', [['ow', 'Lowest', 'Lowest-level Okubo-Weiss'], ['ow01', '0–1 km', '0–1 km minimum Okubo-Weiss'],
    ['ow03', '0–3 km', '0–3 km minimum Okubo-Weiss'], ['ow1km', '1 km', '1 km AGL Okubo-Weiss'], ['ow3km', '3 km', '3 km AGL Okubo-Weiss'],
    ['ow5km', '5 km', '5 km AGL Okubo-Weiss'], ['owtrack', 'Run min', 'Minimum Okubo-Weiss swath']]],
  ['Wind', [['wspd', 'Lowest', 'Lowest-level wind'], ['wind10', '10 m', '10 m wind (1-min sustained)'], ['windtrack', 'Swaths', 'Wind swaths (run-max)'],
    ['efswath', 'EF swath', 'EF swath (tornado winds, ≤200 m grids)']]],
  ['Max updraft', [['wmax', 'Column', 'Max updraft']]],
  ['Convergence', [['conv', 'Surface', 'Surface convergence']]],
  ['Cold pools', [['thp', 'Surface', 'Surface θ′ (cold pools)']]],
  ['Pressure', [['pprime', 'Perturbation', 'Surface pressure perturbation'], ['slp', 'Sea level', 'Sea-level pressure']]],
  ['Rain', [['rain', 'Accumulated', 'Accumulated rain']]],
  ['Sea temperature', [['sst', 'Surface', 'Sea-surface temperature']]],
  ['Satellite IR', [['ir', 'Simulated', 'Satellite IR (simulated)']]],
  ['Snow (winter mode)', [['vis', 'Visibility', 'Visibility in snow (winter mode)'], ['snow', 'On the ground', 'Snow on the ground (winter mode)']]],
];
const RADAR_KEYS = PRODUCT_FIELDS.find(([name]) => name === 'Radar')[1].map(([key]) => key);
// what a product shows, on hovering over the menu
const OW_TIP = 'Compares horizontal deformation with vertical relative vorticity. Negative values indicate rotation-dominated flow. ' +
  'Positive values indicate deformation-dominated flow. Values depend on the grid spacing.';
const SWATH_TIP = 'The highest value each place has had since the run began, drawn with the cells of the grid that had it: a nest or tornado zoom ' +
  'leaves its track at its own spacing, and a finer grid gives stronger values. The pointer shows the grid spacing.';
const PRODUCT_TIP = { ow: OW_TIP, ow01: OW_TIP + ' The lowest value of any level in the layer.', ow03: OW_TIP + ' The lowest value of any level in the layer.',
  ow1km: OW_TIP, ow3km: OW_TIP, ow5km: OW_TIP,
  owtrack: 'The lowest (most rotation-dominated) lowest-level Okubo-Weiss each place has had since the run began. Each grid at its own spacing: ' +
    'a finer grid gives stronger values, and the pointer shows whose value it is. Not a tornado or damage track.',
  uhtrack: SWATH_TIP, windtrack: SWATH_TIP,
  vorttrack: 'The strongest cyclonic (positive; south of the equator, clockwise) vorticity at the lowest level each place has had. ' + SWATH_TIP };
const LEGEND_RANGE = {
  dbz: [-10, 80, 10], vel: [-60, 60, 20], zdr: [-2, 6, 1], cc: [0.2, 1.05, 0.1], sw: [0, 20, 4], thp: [-12, 5, 3], pprime: [-20, 10, 5],
  w: [0, 80, 10], uh: [0, 2000, 250], wspd: [0, 55, 10], vort: [-0.05, 0.25, 0.05], vortmax: [0, 2, 0.5], conv: [-0.04, 0.12, 0.02], rain: [0, 8, 1],
  ir: [-90, 40, 10], sst: [20, 32, 2], vis: [0, 16, 2], snow: [0, 60, 10], slp: [900, 1020, 20], hwind: [0, 75, 15], ef: [25, 100, 15],
};

const S = {
  defaults: null, setup: null, snd: null, run: null, frames: [], frameIdx: -1, live: true,
  product: 'cref', radar: null, sites: [], cities: [], palettes: [], palCache: {},
  tool: 'pan', soundingFiles: [], lastFrameCount: -1, playing: false, mapKey: '',
  hover: null, rasterInfo: null, ppiInfo: null, fetching: false, frameAgain: false,
};
let map;

// ------------------------------------------------------------------ boot
async function boot() {
  map = new MapView($('map'));
  map.overlay = drawOverlay;
  map.onClick = onMapClick;
  map.onHover = onHover;
  map.onDragRect = onZoneDrawn;
  map.zoomBox = () => [Math.min(60, Math.max(0.05, parseFloat($('tornadoBoxKm').value) || 6)), ZOOM_CLICK_SNAP_KM];
  map.onDragPath = onBrushPainted;
  map.onDblClick = () => { if (S.tool === 'front') Fronts.finish(); else if (S.tool === 'domshape') finishDomainShape(); };
  map.onAimHover = zoomAimHover;
  map.onPress = (x, y, e) => {
    const z = zoomHit(x, y);                         // a running tornado zoom: dragged to move it (3.4.4)
    if (z) return zoomGrab(x, y, z);
    return S.tool === 'pan' ? Fronts.press(x, y, e) : S.tool === 'move' ? moveGrab(x, y) : null;  // drag the L
  };
  map.grabbable = (x, y) => !!zoomHit(x, y) || (S.tool === 'pan' && !!Fronts.lowAt(x, y)) || (S.tool === 'move' && !!moveHit(x, y));
  map.rulerSnap = rulerTargets;
  bindUI();
  const [d, scenarios, soundings, palettes, st] = await Promise.all([
    getJSON('/api/defaults'), getJSON('/api/synoptic/status').catch(() => null),
    getJSON('/api/soundings'), getJSON('/api/palettes'), getJSON('/api/state')
  ]);
  S.defaults = d;
  try {                               // synoptic mode's scenarios (synoptic.py)
    const ss = scenarios || { scenarios: null };
    S.synScenarios = ss.scenarios;
    Syn.init(ss.scenarios);
  } catch (e) { Syn.init(null); }
  if (d.backend) {                    // what runs ArWen: the NVIDIA card or the processor (backend.py)
    const sub = document.querySelector('.brand .sub');
    sub.textContent = d.cpu ? 'ArWen WRF core · CPU' : 'ArWen WRF core · GPU';
    sub.classList.toggle('cpu', !!d.cpu);
    sub.title = d.backend + (!d.cpu ? '' : /^CPU \(Apple/.test(d.backend) ? ': the model runs on the processor (slower than on the GPU)' : ': no NVIDIA card, so the model runs on the processor (much slower: use 2-3 km grids)');
  }
  showPollLinks(d.poll);
  S.setup = JSON.parse(JSON.stringify(d.settings));
  S.setup.persistence = 0;               // pure physics by default: the staying-power lift is opt-in
  S.setup.boundaries = S.setup.boundaries || [];
  S.setup.nudgers = S.setup.nudgers || [];
  Fronts.init(d.boundary_kinds);
  for (const [k, g] of Object.entries(d.grids)) $('grid').add(new Option(`${g.label}  (dt ${g.dt} s, ${g.nz} levels)`, k));
  // the speed target's grid (speedgov.plan_base): the finest predicted to keep up, picked at launch
  $('grid').add(new Option('Auto (for the speed target: picked at launch)', 'auto'));
  fillPhysics(d);
  buildFieldMenu();
  S.soundingFiles = soundings;
  fillSoundingList('');
  fillPocketList('');
  S.palettes = palettes;
  const kept = keptFromRestart();                // (Restart on it now: the settings there were)
  if (st.status && st.status !== 'none') adoptRun(st);
  else if (kept) { Object.assign(S.setup, kept.settings); $('keepSeed').checked = !!kept.keepSeed; }
  applySetupToForm();
  runControls(st);
  if (st.status && st.status !== 'none') setStatus(st.status, st.status[0].toUpperCase()+st.status.slice(1));
  await Promise.all([loadSounding(S.setup.sounding), reloadMap()]);
  S.loaded = true;
  showFrame();
  runControls(S.run);
  setInterval(poll, 1000);
  setInterval(pollChasers, 1000);
  setInterval(() => { if (S.chasers && S.chasers.list.length && $('showChasers').checked) map.redraw(); }, 100);
  setInterval(libraryPoll, 1500);
  libraryPoll(true);
  poll();
  checkUpdate(true);
  setInterval(() => checkUpdate(false), 60000);
}

// Atmos-WRF's own code changed since its server started (server.py _update_state): reloading the page (Ctrl+F5)
// restarts the server on it -- at once with no run going, else a note with a button (restarting ends the run)
async function checkUpdate(onLoad) {
  let u;
  try { u = await getJSON('/api/update'); } catch (e) { return; }
  const note = $('updateNote');
  if (!u.changed || !u.supervised) { if (note) note.remove(); return; }
  if (!u.busy && onLoad) { await restartForUpdate(false); return; }
  if (note) return;
  const d = document.createElement('div');
  d.id = 'updateNote';
  d.className = 'note';
  d.innerHTML = `<span>SUS-WRF was updated.${u.busy ? ' Restarting ends the run.' : ''}</span>` +
    '<button id="updateNow" class="accent">Restart on it now</button><button id="updateLater">Later</button>';
  notesBox().append(d);
  $('updateNow').onclick = () => restartForUpdate(u.busy);
  $('updateLater').onclick = () => d.remove();
}

// the settings on the page, kept over a restart for this tab (boot puts them back).  What is changed in a run going on
// is the run's own: its radars, merger cells and fronts
const RESTART_KEY = 'arht.restart';
function keepForRestart() {
  const s = JSON.parse(JSON.stringify(readSetupFromForm())), run = runActive() && !S.detached && S.run.settings;
  if (run) for (const k of ['radars', 'nudgers', 'boundaries', 'low']) if (run[k]) s[k] = run[k];
  sessionStorage.setItem(RESTART_KEY, JSON.stringify({ settings: s, keepSeed: $('keepSeed').checked }));
}

function keptFromRestart() {                       // once: a later reload starts from the defaults, as ever
  try {
    const kept = JSON.parse(sessionStorage.getItem(RESTART_KEY));
    sessionStorage.removeItem(RESTART_KEY);
    return kept && kept.settings ? kept : null;
  } catch (e) { return null; }
}

async function restartForUpdate(force) {
  try { keepForRestart(); }
  catch (e) {
    console.warn('settings not kept', e);
    if (!await ask('Restart without keeping your settings?\n\nThis browser could not store them. Cancel and use Save setup to keep them.', 'Restart anyway')) return;
  }
  setStatus('idle', 'Updating SUS-WRF…');
  try { await api('/api/update/restart', { force: !!force }); }
  catch (e) { keptFromRestart(); notify('Update: ' + e.message); return; }
  await new Promise(r => setTimeout(r, 1500));
  for (let i = 0; i < 180; i++) {               // the server goes down and comes back on the new code: then reload
    try { const u = await getJSON('/api/update'); if (!u.changed) { location.reload(); return; } } catch (e) { /* down */ }
    await new Promise(r => setTimeout(r, 1000));
  }
  setStatus('error', 'Server did not come back');
}

function adoptRun(st) {
  S.run = st;
  S.setup = JSON.parse(JSON.stringify(st.settings));
  if (S.setup.persistence === undefined) S.setup.persistence = 0;
  S.setup.boundaries = S.setup.boundaries || [];
  S.setup.nudgers = S.setup.nudgers || [];
}

// a saved setup (or one someone sent) becomes the setup for the next run (presets.js); no run is going
async function useSetup(settings) {
  S.setup = { ...JSON.parse(JSON.stringify(S.defaults.settings)), ...JSON.parse(JSON.stringify(settings)) };
  if (S.setup.persistence === undefined) S.setup.persistence = 0;
  for (const k of ['storms', 'zones', 'radars', 'boundaries', 'nudgers', 'cyclones']) S.setup[k] = S.setup[k] || [];
  applySetupToForm();
  await loadSounding(S.setup.sounding);
  await recenterSetup();
  fillRadarSelect();
  map.redraw();
}

// ------------------------------------------------------------------ setup form
function applySetupToForm() {
  {
    const cr = (S.setup && S.setup.chase_record) || {};
    if ($('chRec')) {
      $('chRec').checked = !!cr.on; $('chRecZoom').checked = cr.auto_zoom !== false;
      if (cr.every) $('chRecEvery').value = String(cr.every);
      if (cr.fine_every) $('chRecFine').value = String(cr.fine_every);
    }
  }
  const s = S.setup;
  $('overlapNests').checked = !!(s.engine && s.engine.overlap_nests);
  if (s.auto_zoom) { $('tornadoAuto').checked = !!s.auto_zoom.on; $('tornadoAutoSens').value = s.auto_zoom.sensitivity || 'normal';
                     $('tornadoAutoMax').value = String(s.auto_zoom.max || 1);
                     $('tornadoAutoBuild').checked = s.auto_zoom.build !== false;
                     $('tornadoAutoFrom').value = s.auto_zoom.build_from || 'medium';
                     if (s.auto_zoom.on) {                 // (off: the tool keeps the detail chosen on this page)
                       if (s.auto_zoom.detail) $('tornadoDetail').value = s.auto_zoom.detail;
                       $('tornadoCore').value = s.auto_zoom.core ? String(Math.round(s.auto_zoom.core_dx || 20)) : 'off';
                       if (!$('tornadoCore').value) $('tornadoCore').value = '20';
                       if (s.auto_zoom.core_km) $('tornadoCoreKm').value = s.auto_zoom.core_km;
                       showZoomBox(); }
                     syncZoomMirror(); }
  $('lat0').value = s.map.lat0; $('lon0').value = s.map.lon0;
  $('startTime').value = s.start_time.replace('Z', '').slice(0, 16);
  $('grid').value = s.grid;
  const dom = s.domain || {};
  $('domainMode').value = dom.mode === 'fixed' ? 'fixed' : 'unlimited';
  $('domainSize').value = dom.size_km || 160;
  $('domainSizeY').value = dom.size_km_y || dom.size_km || 160;
  $('domainShape').value = ['ellipse', 'custom'].includes(dom.shape) ? dom.shape : 'rect';
  S.domainPolygon = dom.polygon || null;
  $('domainStill').checked = !!dom.still;
  if (S.domainPolygon && dom.at) S.domainShapeAt = [dom.at[0] - domainKm() / 2, dom.at[1] - domainKmY() / 2, domainKm(), domainKmY()];
  $('domainMax').value = dom.max_km > 0 ? dom.max_km : '';
  $('stormPatches').checked = dom.storm_patches !== false;
  const rf = s.refine || {};
  $('refineRatio').value = String(rf.ratio || 0);
  $('refineKm').value = rf.size_km || 40;
  $('refineMax').value = rf.max || 1;
  $('refineInner').value = String(rf.inner_ratio || 0);
  $('refineInnerKm').value = rf.inner_km || 16;
  $('refineRow').classList.toggle('hidden', !(+$('refineRatio').value));
  const tr = s.terrain || {};
  $('terrainKind').value = tr.on ? (tr.kind || 'real') : '';
  $('terrainScale').value = tr.scale ?? 1;
  $('terrainH').value = tr.height_m ?? 800;
  $('terrainA').value = tr.half_width_km ?? 10;
  $('terrainX').value = tr.x_km ?? 0;
  $('terrainY').value = tr.y_km ?? 0;
  $('terrainAngle').value = tr.angle_deg ?? 0;
  $('terrainLen').value = tr.length_km ?? 0;
  showTerrain();
  showDomain();
  $('physSuite').value = s.physics.suite || '';
  const mpWant = String(s.physics.mp_physics || 28);
  if (![...$('physMp').options].some(o => o.value === mpWant))    // a setup with a scheme no longer listed
    $('physMp').add(new Option(mpOld[mpWant] || `Scheme ${mpWant} (no longer listed)`, mpWant));
  $('physMp').value = mpWant;
  $('soilMoist').value = s.physics.soil_moisture ?? 0.25;
  $('vegFrac').value = s.physics.vegetation ?? 50;
  $('rainEvap').value = Math.round(100 * (s.physics.rain_evap ?? 0.6)); showRainEvap();
  showSuite();
  const gm = s.grid_motion || 'rm';
  $('gridMotion').value = Array.isArray(gm) ? 'custom' : gm;
  if (Array.isArray(gm)) { $('gridU').value = gm[0]; $('gridV').value = gm[1]; }
  $('gridFollowMin').value = String(s.grid_follow_min || 10);
  showGridMotion();
  $('optCor').checked = s.physics.coriolis !== false;
  $('optDrag').checked = s.physics.surface_drag !== false;
  $('optLes').checked = !!s.physics.les;
  $('optWeno').checked = !!s.physics.weno_scalars;
  $('optSteady').checked = !!(s.engine && s.engine.steady_environment);
  $('persist').value = s.persistence; $('persistVal').textContent = (+s.persistence).toFixed(2);
  {
    const t = s.speed_target || {};
    $('stOn').checked = !!t.on; $('stSpeed').value = String(t.speed || 1);
    if (![...$('stSpeed').options].some(o => o.value === $('stSpeed').value)) $('stSpeed').add(new Option(`${t.speed}×`, String(t.speed)));
    $('stMaxDetail').value = t.max_detail || 'ultra'; $('stStorms').value = t.storms || 0; $('stRegrid').checked = t.regrid !== false;
    $('stMinDetail').value = t.min_detail || 'medium';
    const rc = s.realtime_chase || {};
    $('rtOn').checked = !!rc.on; $('rtMode').value = rc.paced ? 'paced' : 'realtime';
    const ra = s.run_ahead || {};
    if ($('gpuMax')) $('gpuMax').checked = (s.gpu || {}).max !== false;
    $('raOn').checked = ra.on !== false;
    if (ra.lead) { const lv = String(+ra.lead); if (![...$('raLead').options].some(o => o.value === lv)) $('raLead').add(new Option(`${lv} s`, lv)); $('raLead').value = lv; }
    if (rc.fast) { const fv = String(+rc.fast); if (![...$('rtFast').options].some(o => o.value === fv)) $('rtFast').add(new Option(`${fv}×`, fv)); $('rtFast').value = fv; }
  }
  const limVal = +(s.speed_limit || 0);
  const presets = ['0', '60', '30', '20', '15', '10', '5', '2', '1'];
  $('speed').value = presets.includes(String(limVal)) ? String(limVal) : 'custom';
  if ($('speedCustom')) {
    $('speedCustom').value = limVal > 0 ? limVal : '';
    $('speedCustom').classList.toggle('hidden', $('speed').value !== 'custom');
  }
  if ($('liveSpeed')) $('liveSpeed').value = presets.includes(String(limVal)) ? String(limVal) : 'custom';
  if ($('liveSpeedCustom')) {
    $('liveSpeedCustom').value = limVal > 0 ? limVal : '';
    $('liveSpeedCustom').classList.toggle('hidden', $('liveSpeed') && $('liveSpeed').value !== 'custom');
  }
  $('frameEvery').value = String(s.frame_interval || 60);
  // the sounding's own changes, so reloading it (loadSounding reads them from the form) keeps them
  $('lsW').value = (s.large_scale || {}).w_cms || 0;
  $('lsTop').value = (s.large_scale || {}).top_km || 10;
  const heat = (s.sounding || {}).heating || {};
  $('heatHours').value = heat.hours || 0;
  $('heatFlux').value = heat.flux || 300;
  const mix = (s.sounding || {}).mix;
  $('mixOn').checked = !!(mix && mix.depth);
  if (mix && mix.depth) { $('mixDepth').value = mix.depth; $('mixHeat').value = mix.heat || 0; }
  const moist = (s.sounding || {}).moist || {};
  $('moistDtd').value = moist.dtd || 0;
  $('moistDepth').value = moist.depth || 100;
  const mid = (s.sounding || {}).mid_moist || {};
  $('midRh').value = mid.rh || 0;
  $('midBottom').value = mid.bottom || 750;
  $('midTop').value = mid.top || 450;
  const cap = (s.sounding || {}).cap || {};
  $('capCin').value = cap.cin || 0;
  $('capBase').value = cap.base || 100;
  $('windScale').value = (s.sounding || {}).wind_scale || 1;
  $('iceCap').checked = (s.sounding || {}).ice_cap !== false;
  const jet = (s.sounding || {}).llj || {};
  $('lljSpeed').value = jet.speed || 0;
  $('lljHeight').value = jet.height || 750;
  const aloft = (s.sounding || {}).aloft || {};
  $('aloftSpeed').value = aloft.speed || 0;
  $('aloftBase').value = (aloft.base || 5000) / 1000;
  applyAutoToForm();
  Syn.apply(s.synoptic);
  Trop.apply(s);
  WildTab.apply(s);
  renderLists();
}

function readSetupFromForm() {
  const s = S.setup;
  s.auto_zoom = autoZoomAsk();
  // a new outbreak every run (the server draws a seed, kept in settings.json), unless asked to repeat the last
  if (!$('keepSeed').checked) delete s.seed;
  // (an emptied or impossible box goes back to the centre there was: '' counts as 0, a map off Africa)
  const deg = (id, lim) => { const v = parseFloat($(id).value); if (Math.abs(v) <= lim) return v; $(id).value = s.map[id]; return s.map[id]; };
  s.map = { lat0: deg('lat0', 80), lon0: deg('lon0', 360) };
  s.start_time = ($('startTime').value || '2011-04-27T20:00') + ':00Z';
  s.grid = $('grid').value;
  s.domain = { mode: $('domainMode').value, size_km: domainKm(), size_km_y: domainKmY(), max_km: domainMaxKm(),
    shape: $('domainShape').value, storm_patches: $('stormPatches').checked,
    still: $('domainStill').checked };
  if (s.domain.shape === 'custom') {
    if (S.domainPolygon && S.domainPolygon.length >= 3) s.domain.polygon = S.domainPolygon;
    else s.domain.shape = 'rect';
    if (s.domain.polygon && S.domainShapeAt) s.domain.at = domainCentre();
  }
  s.grid_motion = gridMotionFromForm();
  s.grid_follow_min = +$('gridFollowMin').value;
  s.large_scale = { w_cms: Math.max(0, +$('lsW').value || 0), top_km: Math.min(16, Math.max(4, +$('lsTop').value || 10)) };
  s.refine = { ratio: +$('refineRatio').value, size_km: Math.min(400, Math.max(4, +$('refineKm').value || 40)),
    max: Math.min(12, Math.max(1, Math.round(+$('refineMax').value || 1))),
    inner_ratio: +$('refineInner').value, inner_km: Math.min(200, Math.max(2, +$('refineInnerKm').value || 16)) };
  const tk = $('terrainKind').value;
  s.terrain = tk ? { on: true, kind: tk, scale: Math.min(5, Math.max(0, +$('terrainScale').value || 0)),
    height_m: Math.min(4000, Math.max(0, +$('terrainH').value || 0)),
    half_width_km: Math.min(100, Math.max(1, +$('terrainA').value || 10)),
    x_km: +$('terrainX').value || 0, y_km: +$('terrainY').value || 0,
    angle_deg: +$('terrainAngle').value || 0, length_km: Math.max(0, +$('terrainLen').value || 0) } : { on: false };
  s.physics = { coriolis: $('optCor').checked, surface_drag: $('optDrag').checked, z0: 0.1,
    mp_physics: +$('physMp').value, suite: $('physSuite').value || null, les: $('optLes').checked,
    weno_scalars: $('optWeno').checked,
    soil_moisture: Math.min(0.45, Math.max(0.02, +($('soilMoist').value || 0.25))), vegetation: +$('vegFrac').value,
    rain_evap: +$('rainEvap').value / 100 };
  s.engine = { ...(s.engine || {}), steady_environment: $('optSteady').checked, overlap_nests: $('overlapNests').checked };
  s.speed_target = speedTargetAsk();
  s.realtime_chase = realtimeAsk();
  // a chase replay's recording (arhtmodelviewer/chaserec.py; the Chase tab)
  if ($('chRec')) s.chase_record = { on: $('chRec').checked, every: +$('chRecEvery').value || 30,
    fine_every: +$('chRecFine').value || 5, fine_dx: 150, auto_zoom: $('chRecZoom').checked };
  s.persistence = +$('persist').value;
  s.speed_limit = $('speed').value === 'custom' ? Math.max(0, +($('speedCustom') && $('speedCustom').value) || 0) : +$('speed').value;
  s.frame_interval = +$('frameEvery').value;
  s.auto_storms = readAutoForm();
  s.synoptic = Syn.read();
  if (s.synoptic.on && s.synoptic.source === 'hrrr' && s.synoptic.hrrr?.model === 'era5') s.start_time = s.synoptic.hrrr.cycle;
  s.hurricane = Trop.read();
  s.winter = WildTab.winter(); s.fire = WildTab.fire();
  s.cyclones = s.cyclones || [];
  return s;
}

// a fixed-size domain: one square that follows its storms but never grows (engine.Engine.fixed);
// an unlimited one whose patches grow up to a largest size (engine.Engine.cap), 0 = no limit
const domainKm = () => { const v = parseFloat($('domainSize').value); return isFinite(v) ? Math.min(1000, Math.max(48, v)) : 160; };
const domainKmY = () => { const v = parseFloat($('domainSizeY').value); return isFinite(v) ? Math.min(1000, Math.max(48, v)) : domainKm(); };
const domainMaxKm = () => { const v = parseFloat($('domainMax').value); return isFinite(v) && v > 0 ? Math.min(1000, Math.max(48, v)) : 0; };

// a domain's side in cells: the engine rounds it up to whole 16-cell blocks
const domainSide = (km, g) => Math.max(32, Math.ceil(km * 1000 / g.dx / 16) * 16);

function domainCells(km, g, kmY) {                  // cell_bytes is the engine's GPU memory per cell
  const n = domainSide(km, g), ny = domainSide(kmY || km, g);
  const gb = n * ny * g.nz * (S.defaults.cell_bytes || 600) / 2 ** 30;
  return `${n}×${ny} cells at ${g.label}: about ${gb < 1 ? gb.toFixed(2) : gb.toFixed(1)} GB of GPU memory`;
}

// a fixed domain's outline drawn on the map (Draw the shape): its corners in km while drawing
function finishDomainShape() {
  const P = (S.shapeDraft || []).filter((p, i, a) => !i || Math.hypot(p[0] - a[i - 1][0], p[1] - a[i - 1][1]) > 0.5);
  S.shapeDraft = null;
  setTool('pan');
  if (P.length < 3) { notify('The shape needs at least three corners.'); return; }
  const xs = P.map(p => p[0]), ys = P.map(p => p[1]);
  const x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys);
  const w = Math.max(48, x1 - x0), h = Math.max(48, y1 - y0);
  S.domainPolygon = P.map(([x, y]) => [+((x - x0) / w).toFixed(4), +((y - y0) / h).toFixed(4)]);
  S.domainShapeAt = [x0, y0, w, h];
  $('domainSize').value = Math.round(w); $('domainSizeY').value = Math.round(h);
  $('domainShape').value = 'custom';
  showDomain(); map.redraw();
}

const domainStill = () => $('domainMode').value === 'fixed' && $('domainStill').checked;
// where a domain kept still is centred (km): where its shape was drawn, else the map centre
function domainCentre() {
  const a = $('domainShape').value === 'custom' && S.domainShapeAt;
  return a ? [a[0] + a[2] / 2, a[1] + a[3] / 2] : [0, 0];
}

function drawDomainShape(g, m) {
  const line = (pts, closed) => {
    g.beginPath(); pts.forEach(([x, y], i) => { const [a, b] = m.toScreen(x, y); i ? g.lineTo(a, b) : g.moveTo(a, b); });
    if (closed) g.closePath(); g.stroke();
  };
  g.save(); g.lineWidth = 2; g.strokeStyle = 'rgba(120,200,255,.85)';
  if (S.shapeDraft && S.shapeDraft.length) { g.setLineDash([4, 3]); line(S.shapeDraft, false); }
  const run = S.run, p0 = run && run.domain_shape && run.patches && run.patches[0];
  if (p0) {                                    // the running fixed domain's shape, in its box
    const w = p0.x1 - p0.x0, h = p0.y1 - p0.y0;
    g.setLineDash([]); line(run.domain_shape.map(([fx, fy]) => [(p0.x0 + fx * w) / 1000, (p0.y0 + fy * h) / 1000]), true);
  } else if (!runActive() && S.domainPolygon && S.domainShapeAt && $('domainShape').value === 'custom') {
    const [x0, y0, w, h] = S.domainShapeAt;         // where it was drawn (the run puts it on its storms)
    g.setLineDash([8, 6]); line(S.domainPolygon.map(([fx, fy]) => [x0 + fx * w, y0 + fy * h]), true);
  } else if (!runActive() && domainStill()) {       // one kept still: where it will be
    const gr = S.defaults && S.defaults.grids[$('grid').value], side = km => gr ? domainSide(km, gr) * gr.dx / 1000 : km;
    const w = side(domainKm()) / 2, h = side(domainKmY()) / 2, oval = $('domainShape').value === 'ellipse';
    g.setLineDash([8, 6]);
    line(oval ? Array.from({ length: 72 }, (_, i) => [w * Math.cos(i * Math.PI / 36), h * Math.sin(i * Math.PI / 36)])
      : [[-w, -h], [w, -h], [w, h], [-w, h]], true);
  }
  g.restore();
}

// the grid's motion (CM1's umove/vmove): a named motion, "follow", or [umove, vmove] in m/s
function gridMotionFromForm() {
  const v = $('gridMotion').value;
  if (v !== 'custom') return v;
  const n = id => { const x = parseFloat($(id).value); return Number.isFinite(x) ? Math.max(-60, Math.min(60, x)) : 0; };
  return [n('gridU'), n('gridV')];
}

function showGridMotion() {
  const v = $('gridMotion').value;
  $('gridFollowRow').classList.toggle('hidden', v !== 'follow');
  $('gridCustomRow').classList.toggle('hidden', v !== 'custom');
  if (v === 'custom' && $('gridU').value === '' && $('gridV').value === '') {
    // start from the motion the grid has now, or the sounding's Bunkers right mover
    const m = (runActive() && S.run.grid_motion) || (S.snd && S.snd.diag && S.snd.diag.rm) || [0, 0];
    $('gridU').value = (+m[0]).toFixed(1);
    $('gridV').value = (+m[1]).toFixed(1);
  }
  renderGridNow();
}

// a motion chosen during a run is the run's from now on, as the other settings beside it are
async function applyGridMotion() {
  if (!runActive() || S.detached || S.run.domain_still) return;
  try { await api('/api/run/grid', { motion: gridMotionFromForm(), follow_min: +$('gridFollowMin').value }); }
  catch (e) { notify('Could not change the grid motion: ' + e.message); }
}

// what the running run's grid does now
function renderGridNow() {
  const st = runActive() && !S.detached ? S.run : null;
  $('gridNowRow').classList.toggle('hidden', !st || !st.grid_motion);
  if (!st || !st.grid_motion) return;
  if (st.domain_still) {
    $('gridNow').textContent = "This run's domain stays still; its nests follow the storms.";
    return;
  }
  const [u, v] = st.grid_motion;
  const sp = Math.hypot(u, v), dir = Math.round((Math.atan2(u, v) * 180 / Math.PI + 360) % 360);
  let txt = `This run's grid: ${sp.toFixed(1)} m/s toward ${dir}° (umove ${u.toFixed(1)}, vmove ${v.toFixed(1)})`;
  const f = st.follow;
  if (st.ground_fixed) {
    const dm = st.domain_motion;
    txt += ', fixed to the ground by its physics suite; ' + (dm
      ? `the domain moves instead at ${Math.hypot(dm[0], dm[1]).toFixed(1)} m/s toward ${Math.round((Math.atan2(dm[0], dm[1]) * 180 / Math.PI + 360) % 360)}°.`
      : 'the domain follows its storms.');
  }
  else if (f) {
    const next = Math.max(0, f.next - st.t);
    txt += f.measured ? `, following the storms (measured ${Math.hypot(...f.measured).toFixed(1)} m/s toward ` +
      `${Math.round((Math.atan2(f.measured[0], f.measured[1]) * 180 / Math.PI + 360) % 360)}°)` :
      ', following the storms (measuring: needs 15 min of a deep updraft)';
    txt += next > 0 ? `; next check in ${Math.ceil(next / 60)} min.` : '; checking at the next re-fit.';
  } else txt += '; a domain at its size limit moves with it.';
  setHTML('gridNow', esc(txt));
}

// ------------------------------------------------------------------ panel helpers
// Each section of a tab (an h3 and what follows it, up to the next h3) folds away with a click on its heading;
// which ones are folded is remembered in this browser.
function foldSection(body, shut) {
  const from = body.offsetHeight;                                 // a click on the way turns it round where it is
  for (const an of body.getAnimations()) an.cancel();
  body.classList.remove('hidden');
  if (calm()) { body.classList.toggle('hidden', shut); return; }
  const full = body.offsetHeight, to = shut ? 0 : full, easing = 'cubic-bezier(.22, 1, .36, 1)';
  body.classList.add('moving');
  body.animate([{ height: from + 'px', opacity: from / full }, { height: to + 'px', opacity: shut ? 0 : 1 }], { duration: shut ? 190 : 320, easing })
    .onfinish = () => { body.classList.remove('moving'); body.classList.toggle('hidden', shut); };
  if (!shut) [...body.children].filter(el => el.offsetHeight).forEach((el, i) =>
    el.animate([{ opacity: 0, transform: 'translateY(-12px)' }, {}], { duration: 260, delay: 22 * Math.min(i, 9), easing, fill: 'backwards' }));
}

function makeCollapsible() {
  let folded = new Set();
  try { folded = new Set(JSON.parse(localStorage.getItem('arht.folded') || '[]')); } catch (e) { /* none */ }
  const save = () => { try { localStorage.setItem('arht.folded', JSON.stringify([...folded])); } catch (e) { /* private window */ } };
  for (const h of document.querySelectorAll('.panel-main .tab h3')) {
    const body = document.createElement('div');
    body.className = 'sec-body';
    let n = h.nextSibling;
    while (n && !(n.nodeType === 1 && n.tagName === 'H3')) { const next = n.nextSibling; body.appendChild(n); n = next; }
    h.after(body);
    const key = h.closest('.tab').id + '/' + h.textContent.trim();
    h.classList.add('fold');
    h.tabIndex = 0;
    h.title = 'Click to fold or unfold this section';
    h.classList.toggle('folded', folded.has(key));
    body.classList.toggle('hidden', folded.has(key));
    const toggle = () => {
      const on = !h.classList.contains('folded');
      h.classList.toggle('folded', on);
      foldSection(body, on);
      if (on) folded.add(key); else folded.delete(key);
      save();
    };
    h.addEventListener('click', toggle);
    h.addEventListener('keydown', e => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); toggle(); } });
  }
}

// One line over Launch run: what the next run will be, each part a link to its tab (warnings in amber).
function setupSummary() {
  const el = $('setupSummary');
  if (!el || !S.setup) return;
  const s = S.setup, parts = [];
  const add = (tab, text, warn) => parts.push(`<a data-go="${tab}"${warn ? ' class="warn"' : ''}>${text}</a>`);
  const env = $('envSource').value;
  if ($('winOn').checked) add('wild', $('winKind').value === 'lake' ? 'Lake-effect snow' : 'Blizzard');
  if ($('fireOn').checked) add('fire', $('fireCrown').checked ? 'Wildfire with crown fire' : 'Wildfire');
  if ($('hurOn').checked) add('tropics', 'Hurricane mode');
  else if (env === 'sounding') add('atmos', ($('sndTitle').textContent || 'Sounding').replace(/\s+/g, ' ').trim().slice(0, 30));
  else add(env === 'sim' ? 'weather' : 'atmos', { hrrr: 'HRRR soundings', era5: 'ERA5 reanalysis', sim: 'Simulated weather' }[env] || env);
  const tk = $('terrainKind').value;
  add('domain', $('grid').value.replace(/^([\d.]+)(k?m)$/, '$1 $2') + (tk ? ` · ${tk === 'real' ? 'real terrain' : tk}` : ''));
  const nStorms = (s.storms || []).length, nZones = (s.zones || []).length;
  const storms = [];
  if ($('olOn').checked) storms.push('auto outbreak');
  if (nStorms) storms.push(`${nStorms} cell${nStorms > 1 ? 's' : ''}`);
  if (nZones) storms.push(`${nZones} zone${nZones > 1 ? 's' : ''}`);
  const fed = env !== 'sounding' || $('hurOn').checked || WildTab.starts(s);          // the weather / sea / lake / fire starts its own storms
  add('storms', storms.length ? storms.join(' + ') : fed ? (WildTab.starts(s) ? 'no storm needed' : 'storms from the weather') : 'no storms yet', !storms.length && !fed);
  const nb = (s.boundaries || []).length;
  if (nb) add('fronts', `${nb} front${nb > 1 ? 's' : ''}`);
  const nr = (s.radars || []).length;
  add('radars', nr ? `${nr} radar${nr > 1 ? 's' : ''}` : 'no radar', !nr);
  add('physics', ($('physMp').selectedOptions[0]?.text || '').split(/[(,·]/)[0].trim());
  const html = `<div>${parts.join('')}</div>`;
  if (el.innerHTML !== html) el.innerHTML = html;
}

// Dryline day: every option for a few discrete dryline supercells, set at once on the sounding and place already
// chosen -- a fresh dryline (its defaults: moving with the day, the physics trigger, 100 km spacing, separate cells,
// no latching) 300 km long, ~40 km west of the map's centre; no other fronts, OutbreakLab, satellite towers or
// updraft mergers; a moderate cap (MLCIN 45 J/kg: the trigger breaks it ~13:30 local); a morning (09-16Z)
// sounding heated 5 h first; the run starting ~12:30 local solar time; patches up to 250 km; the steady environment
async function drylineDay() {
  if (runActive()) { notify('Stop the run first: Dryline day sets up the next run.'); return; }
  if (!await ask('Dryline day: set every option for a few discrete dryline supercells?\n\n'
    + 'Keeps your sounding, place, date, grid and physics. Replaces the fronts with one dryline (300 km, just west of '
    + 'the map centre), turns OutbreakLab, satellite towers and updraft mergers off, caps the sounding at MLCIN 45 J/kg '
    + '(heats it 5 h first if it is a morning sounding), and starts the run at about 12:30 local solar time.', 'Set Dryline day')) return;
  const s = S.setup;
  // the storms: only the dryline's
  s.storms = []; s.zones = []; s.nudgers = []; s.cyclones = [];
  $('olOn').checked = false; $('olTowers').checked = false; $('olMergers').checked = false; extrasState();
  s.auto_storms = readAutoForm();
  // the air: the sounding (no simulated weather, HRRR, snow, fire or hurricane run)
  $('winOn').checked = $('fireOn').checked = $('hurOn').checked = false;
  $('envSource').value = 'sounding'; $('envSource').dispatchEvent(new Event('change'));
  // the domain: patches that open on the storms, none bigger than 250 km; the environment held steady
  $('domainMode').value = 'unlimited'; $('domainMax').value = 250; showDomain();
  $('optSteady').checked = true;
  // the sounding: a moderate cap; a morning one heated through the morning first
  const title = String((S.snd && S.snd.sounding && S.snd.sounding.title) || $('sndTitle').textContent || '');
  const hr = (title.match(/\/(\d{2})(\d{2})\b/) || title.match(/\b(\d{2})(\d{2})Z\b/) || title.match(/\b(\d{1,2})Z\b/) || [])[1];
  const morning = hr !== undefined && +hr >= 9 && +hr <= 16;
  $('heatHours').value = morning ? 5 : 0; $('heatFlux').value = 350;
  $('moistDtd').value = 0; $('mixOn').checked = false;
  $('capCin').value = 45;
  // the start: ~12:30 local solar time at the map's longitude, on the setup's date
  const typed = parseFloat($('lon0').value), lon = Number.isFinite(typed) ? typed : -100, utc = ((12.5 - lon / 15) % 24 + 24) % 24;
  const min = Math.round(utc * 6) * 10 % 1440, hh = Math.floor(min / 60), mm = min % 60;
  const day = ($('startTime').value || s.start_time || '2004-05-29T19:00').slice(0, 10);
  $('startTime').value = `${day}T${String(hh).padStart(2, '0')}:${String(mm).padStart(2, '0')}`;
  // one fresh dryline, its defaults, slightly tilted (SSW-NNE) like most
  s.boundaries = [];
  Fronts.addDefault('dry', [[-55000, -150000], [-40000, 0], [-25000, 150000]]);
  readSetupFromForm();
  const ok = await loadSounding(s.sounding);
  setupSummary(); renderLists(); map.redraw();
  const cin = ok && S.snd && S.snd.diag ? S.snd.diag.mlcin : null;
  const note = cin === null ? '' : cin < -70 ? `\n\nThe sounding's own cap is strong (MLCIN ${Math.round(cin)} J/kg): the dryline may not break it. A weaker-capped sounding, or a few hours more heating, would fire storms.`
    : `\n\nMLCIN is now ${Math.round(cin)} J/kg.`;
  notify(`Dryline day is set: start ${$('startTime').value}Z${morning ? ', the morning sounding heated 5 h' : ''}.`
    + note + '\n\nMove the dryline where you want it (drag the map, or edit it in the Fronts tab) and launch.');
}

async function resetSetup() {
  if (!await ask('Reset every setting to the defaults for the next run?\n\nThe sounding, place, grid, physics, storms, fronts and radars all go back to how the viewer starts. A run that is going is not touched. (Save the setup first if you want to keep it.)', 'Reset setup')) return;
  await useSetup(S.defaults.settings);
  setupSummary();
}

function showTerrain() {
  const k = $('terrainKind').value;
  $('terrainRealRow').classList.toggle('hidden', k !== 'real');
  $('terrainIdealRow').classList.toggle('hidden', k !== 'ridge' && k !== 'hill');
  $('terrainAngleLbl').classList.toggle('hidden', k !== 'ridge');
  $('terrainLenLbl').classList.toggle('hidden', k !== 'ridge');
}

function showDomain() {
  showSpeeds();                          // (a suite's cumulus scheme is on or off by the grid)
  const fixed = $('domainMode').value === 'fixed';
  $('domainSizeRow').classList.toggle('hidden', !fixed);
  $('domainMaxRow').classList.toggle('hidden', fixed);
  const g = S.defaults && S.defaults.grids[$('grid').value];
  const cap = domainMaxKm();
  const still = domainStill();
  $('stormPatches').disabled = still;
  lockGridMotion();
  if (g) {
    $('domainMem').textContent = domainCells(domainKm(), g, domainKmY());
    $('domainMaxMem').textContent = cap ? 'Each patch at most ' + domainCells(cap, g) : '';
  }
  $('domainHint').textContent = fixed
    ? `One fixed ${{ rect: domainKm() === domainKmY() ? 'square' : 'rectangle', ellipse: 'ellipse',
        custom: 'hand-drawn domain' }[$('domainShape').value]} that ${still ? 'stays still' : 'follows its storms'}. Storms start only inside it.` +
      ($('domainShape').value === 'custom' && !(S.domainPolygon && S.domainPolygon.length >= 3) ? ' Draw its shape first.' : '')
    : cap ? `Unlimited, with storm areas up to ${cap} km wide.`
    : 'Unlimited: storms can go anywhere on the map.';
}

// ------------------------------------------------------------------ library
// Soundings and color tables on this computer (library.py): its folders, the computer scan and
// imported files.  The server looks through the folders in the background; the lists are
// reloaded when it is done.
let libBusy = true;                   // the server starts by looking through its folders
let libCount = -1;                    // soundings + color tables last shown
const esc = v => String(v).replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));

async function refreshLibraryLists() {
  S.soundingFiles = await getJSON('/api/soundings');
  fillSoundingList($('sndFilter').value);
  fillPocketList($('pkFilter').value);
  S.palettes = await getJSON('/api/palettes');
  fillPaletteSelect();
}

async function libraryPoll(force) {
  if (!force && !libBusy && !$('tab-files').classList.contains('on')) return;
  let d;
  try { d = await getJSON('/api/library'); } catch (e) { return; }
  const busy = d.status.state !== 'idle';
  // a look-through just finished, or (first one on a new PC) more folders are done
  if ((libBusy && !busy) || (busy && d.soundings + d.palettes !== libCount)) await refreshLibraryLists();
  libCount = d.soundings + d.palettes;
  libBusy = busy;
  renderLibrary(d);
}

function renderLibrary(d) {
  const st = d.status;
  $('libStatus').textContent = st.state === 'scanning'
    ? `Scanning this computer… ${st.dirs.toLocaleString()} folders, ${st.found.toLocaleString()} files found`
    : st.state === 'indexing' ? 'Looking through the library folders…'
    : `${d.soundings.toLocaleString()} soundings and ${d.palettes.toLocaleString()} color tables` +
      (/^(Scanned|Stopped)/.test(st.message) ? ` · ${st.message}` : '');
  $('libScan').textContent = st.state === 'scanning' ? 'Stop the scan' : 'Scan this computer';
  const tag = { app: 'built-in', yours: 'added', usual: 'usual place', found: 'found by the scan' };
  const shown = d.roots.filter(r => r.origin === 'yours' || (r.exists && (r.origin === 'app' || r.soundings || r.palettes)));
  setHTML('libFolders', shown.map(r =>
    `<div class="item"><div><b>${esc(r.label)}</b> <span class="meta">${tag[r.origin]} · ${r.soundings} soundings · ` +
    `${r.palettes} color tables${r.exists ? '' : ' · folder missing'}<br>${esc(r.path)}</span></div>` +
    (r.origin === 'yours' || r.origin === 'found' ? `<button data-libremove="${esc(r.path)}">Remove</button>` : '') +
    '</div>').join(''));
}

async function libraryCall(path, body) {
  try { renderLibrary(await getJSON(path, body)); libBusy = true; }
  catch (e) { notify('Library: ' + e.message); }
}

// copy opened files into the library (data/imported) so runs and later sessions find them
async function importFiles(kind, files) {
  const done = [], failed = [];
  for (const f of files) {
    try {
      if (f.size > 3e6) throw new Error('larger than 3 MB');
      done.push(await getJSON('/api/library/import', { kind, name: f.name, text: await f.text() }));
    } catch (e) { failed.push(`${f.name}: ${e.message}`); }
  }
  if (failed.length) notify('Not imported:\n' + failed.join('\n'));
  await refreshLibraryLists();
  libraryPoll(true);
  return done;
}

// ------------------------------------------------------------------ OutbreakLab mode
// storms form on their own from the setup (sim._warm_sector_step, boundaries, _start_storm)
const runActive = () => !!(S.run && !['stopped', 'error'].includes(S.run.status));

function autoCfg() {                  // the run's while it runs, else the setup's
  const a = runActive() ? S.run.settings && S.run.settings.auto_storms : S.setup && S.setup.auto_storms;
  return { ...((S.defaults && S.defaults.settings.auto_storms) || {}), ...(a || {}) };
}

// the form is the next run's setup, also while the last run is still stopping (a setup loaded then got that run's)
function applyAutoToForm() {
  const a = { ...((S.defaults && S.defaults.settings.auto_storms) || {}), ...((S.setup && S.setup.auto_storms) || {}) };
  $('olOn').checked = !!a.on; $('olTowers').checked = a.towers !== false; $('olMergers').checked = a.mergers !== false;
  extrasState();
  $('olRate').value = a.rate; $('olArea').value = a.area_km;
  $('olStart').value = a.start_min; $('olEnd').value = a.end_min;
  $('olPush').value = a.push; $('olRadius').value = a.radius_km;
  $('olTexture').value = a.texture === undefined ? 1 : a.texture;
}

function readAutoForm() {
  const num = (id, lo, hi, d) => { const v = parseFloat($(id).value); return isFinite(v) ? Math.min(hi, Math.max(lo, v)) : d; };
  return { on: $('olOn').checked, towers: $('olTowers').checked, mergers: $('olMergers').checked, rate: num('olRate', 0, 50, 1.2),
           area_km: num('olArea', 50, 3000, 400), start_min: num('olStart', 0, 1e5, 15), end_min: num('olEnd', 0, 1e5, 270),
           push: num('olPush', 3, 20, 10), radius_km: num('olRadius', 4, 20, 12), texture: num('olTexture', 0, 3, 1) };
}

// satellite towers and mergers do nothing without the outbreak (sim._start_storm)
function extrasState() { $('olTowers').disabled = $('olMergers').disabled = !$('olOn').checked; }

async function onAutoChange() {
  extrasState();
  const a = readAutoForm();
  try {
    if (runActive()) await api('/api/run/auto', a);
    else S.setup.auto_storms = a;
  } catch (e) { notify('OutbreakLab mode: ' + e.message); }
  map.redraw();
}

// ------------------------------------------------------------------ physics menu
const mpOld = {};      // the names of schemes the menu no longer offers, for a saved setup that has one
function fillPhysics(d) {
  for (const m of d.microphysics_old || []) mpOld[m.id] = m.label;
  const mp = $('physMp');
  for (const m of d.microphysics || []) mp.add(new Option(m.label, m.id));
  mp.addEventListener('mouseenter', () => { mp.title = mp.selectedOptions[0]?.text || ''; });     // (WRF's longer names do not fit the closed menu)
  const sel = $('physSuite');
  sel.add(new Option('Built-in core', ''));
  const groups = {};
  for (const s of d.suites || []) (groups[s.maturity || 'other'] = groups[s.maturity || 'other'] || []).push(s);
  const order = ['wrf-matched-run', 'wrf-matched-run-candidate', 'supported', 'implemented-unverified', 'experimental-runtime'];
  const names = { 'wrf-matched-run': 'ArWen suites: matched to WRF', 'wrf-matched-run-candidate': 'ArWen suites: WRF-match candidates',
    'supported': 'ArWen suites: supported', 'implemented-unverified': 'ArWen suites: implemented, unverified',
    'experimental-runtime': 'ArWen suites: experimental' };
  for (const key of order.concat(Object.keys(groups).filter(k => !order.includes(k)))) {
    if (!groups[key]) continue;
    const og = document.createElement('optgroup'); og.label = names[key] || ('ArWen suites: ' + key);
    for (const s of groups[key]) og.appendChild(new Option(s.label, s.id));
    sel.appendChild(og);
  }
  S.suites = d.suites || [];
  S.speeds = d.speeds || null;
  for (const o of [...mp.options, ...sel.options]) o.dataset.name = o.text;
  sel.onchange = showSuite;
  mp.onchange = () => { showRainEvap(); showSpeeds(); };
  $('rainEvap').oninput = showRainEvap;
}

// On a Mac's GPU: how fast each scheme and suite ran one small storm (environment.mac_speeds, tests/mac_speeds.py), and which of them leave a part
// to the processor. A suite's cumulus scheme only runs on grids of 3 km and coarser, so the mark follows the Grid.
function speedOf(suite, mp) {
  const d = S.speeds;
  if (!d) return null;
  return suite ? ($('grid').value === '3km' && (d.suites_3km || {})[suite]) || (d.suites || {})[suite] : (d.core || {})[mp];
}

function showSpeeds() {
  const el = $('speedInfo');
  el.classList.toggle('hidden', !S.speeds);
  if (!S.speeds) return;
  const mark = v => v ? ` · ${Math.round(v.x)}×${v.cpu.length ? ' · part on CPU' : ''}` : '';
  const at = suite => (S.speeds.suites || {})[suite] && { x: S.speeds.suites[suite].x, cpu: speedOf(suite).cpu };     // (one grid's speeds in one menu)
  for (const o of $('physMp').options) o.text = (o.dataset.name || (o.dataset.name = o.text)) + ($('physSuite').value ? '' : mark(speedOf('', o.value)));   // (the built-in core's speeds)
  for (const o of $('physSuite').options) o.text = o.dataset.name + (o.value ? mark(at(o.value)) : '');
  const suite = $('physSuite').value, v = speedOf(suite, $('physMp').value), coarse = v && suite && v === (S.speeds.suites_3km || {})[suite];
  el.textContent = !v ? 'The speed of this choice was not measured.' :
    `About ${Math.round(v.x)}× real time for one storm on ${coarse ? '192 × 192 km at 3 km' : '64 × 64 km at 1 km'}, on an ${S.speeds.mac.replace(/^Apple /, '')} with nothing else running. ` +
    'More storms, finer grids, zooms and chase mode are slower. ' +
    (v.cpu.length ? `The processor (CPU) runs ${v.cpu.join(' and ')}; the rest runs on the GPU.` : 'All of it runs on the GPU.');
}

// Thompson's rain evaporation against WRF's own rate (microtweaks.py); the other schemes have no such setting
function showRainEvap() {
  $('rainEvapVal').textContent = $('rainEvap').value + '%' + (+$('rainEvap').value === 100 ? ' (WRF)' : '');
  $('evapRow').classList.toggle('hidden', !['8', '28', '38'].includes($('physMp').value));
}

// the sounding's Surface heating is skipped for a land-surface suite without the steady environment (sim._double_heating)
function showHeatHint() {
  const s = (S.suites || []).find(x => x.id === $('physSuite').value);
  $('heatHint').classList.toggle('hidden', !(s && s.surface && !$('optSteady').checked && +$('heatHours').value > 0));
}

// a domain kept still has no motion to set; with surface physics the motion chosen moves the domain, not the grid (sim.py)
function lockGridMotion() {
  const s = (S.suites || []).find(x => x.id === $('physSuite').value), still = domainStill();
  $('gridMotion').disabled = still;
  $('gridLockHint').classList.toggle('hidden', still || !(s && s.surface));
}

function showSuite() {
  showHeatHint();
  const id = $('physSuite').value;
  const s = (S.suites || []).find(x => x.id === id);
  $('physMp').disabled = !!s;
  if (s) $('physMp').value = String(s.mp_physics);
  showRainEvap();
  showSpeeds();
  $('landRow').classList.toggle('hidden', !(s && s.surface));
  $('lesRow').classList.toggle('hidden', !(s && s.surface));   // the built-in core has no PBL scheme to switch off
  // a suite with surface physics runs on a ground-fixed grid (sim.py): say so where the grid motion is set
  lockGridMotion();
  const info = $('suiteInfo');
  info.classList.toggle('hidden', !s);
  if (s) {
    const c = s.components || {};
    info.textContent = `PBL ${c.pbl || '—'} · surface layer ${c.surface_layer || '—'} · land ${c.land_surface || '—'} · ` +
      `radiation ${c.radiation || '—'}` + (c.cumulus && c.cumulus !== 'off' ? ` · cumulus ${c.cumulus} (off below 3 km)` : '') +
      (s.surface ? '. Runs on a ground-fixed grid (its surface layer needs ground-relative wind).' : '');
  }
}

function fillSoundingList(filter) {
  const sel = $('sndList');
  sel.innerHTML = '';
  const f = filter.toLowerCase();
  let group = null, og = null, n = 0;
  for (const it of S.soundingFiles) {
    if (f && !(it.name.toLowerCase().includes(f) || it.group.toLowerCase().includes(f))) continue;
    if (it.group !== group) { group = it.group; og = document.createElement('optgroup'); og.label = group; sel.appendChild(og); }
    og.appendChild(new Option(it.name, it.path));
    if (++n > 1500) break;
  }
}

// The Atmosphere tab's changes to a sounding (mix, scale winds; under Advanced: moisten, cap, ice
// saturation, jet, winds aloft), applied on top of its file, text or analytic profile every time it loads
const SOUNDING_MODS = ['heating', 'mix', 'moist', 'mid_moist', 'cap', 'wind_scale', 'ice_cap', 'llj', 'aloft'];
const baseSpec = spec => { const b = { ...(spec || {}) }; for (const k of SOUNDING_MODS) delete b[k]; return b; };

function soundingMods() {
  const m = {};
  const hh = +$('heatHours').value;
  if (hh > 0) m.heating = { hours: hh, flux: +$('heatFlux').value || 300, bowen: 1.0 };
  if ($('mixOn').checked) m.mix = { depth: +$('mixDepth').value, heat: +$('mixHeat').value };
  const dtd = +$('moistDtd').value;
  if (dtd > 0) m.moist = { dtd, depth: +$('moistDepth').value || 100 };
  const rh = +$('midRh').value;
  if (rh > 0) m.mid_moist = { rh, bottom: +$('midBottom').value || 750, top: +$('midTop').value || 450 };
  const cin = Math.abs(+$('capCin').value);
  if (cin > 0) m.cap = { cin, base: +$('capBase').value || 100 };
  const scale = +$('windScale').value;
  if (scale > 0 && scale !== 1) m.wind_scale = scale;
  if (!$('iceCap').checked) m.ice_cap = false;
  const jet = +$('lljSpeed').value;
  if (jet > 0) m.llj = { speed: jet, height: +$('lljHeight').value || 750 };
  const up = +$('aloftSpeed').value;
  if (up > 0) {
    const base = (+$('aloftBase').value || 5) * 1000;
    m.aloft = { speed: up, base, full: base + 4000 };
  }
  return m;
}

// every change off but the ice-saturation limit (the sounding editor baked them into its profile)
function clearSoundingMods() {
  $('heatHours').value = 0; showHeatHint();
  $('mixOn').checked = false; $('moistDtd').value = 0; $('midRh').value = 0; $('capCin').value = 0;
  $('windScale').value = 1; $('lljSpeed').value = 0; $('aloftSpeed').value = 0;
}

// the next run's map centre is in the southern hemisphere: helicities and the storm motion are read about the left mover
const southern = () => S.setup.map.lat0 < 0;

async function loadSounding(spec, onError) {
  try {
    spec = baseSpec(spec);
    if (spec.file && !/^[A-Za-z]:/.test(spec.file)) {
      const hit = S.soundingFiles.find(f => f.path.replace(/\\/g, '/').endsWith(spec.file.replace(/^data\/soundings\//, '')));
      if (hit) spec.file = hit.path;
    }
    Object.assign(spec, soundingMods());
    const { lat0, lon0 } = S.setup.map;
    const d = await getJSON('/api/sounding/load', { spec, south: southern(), lat0, lon0 });
    S.snd = { ...d, lat0, lon0 };
    S.setup.sounding = spec;
    showSounding();
    const from = spec.file || spec.text;
    if (d.warning && S.sndWarned !== from) notify(d.warning);       // (once, not again at each change of its settings)
    S.sndWarned = d.warning ? from : null;
    return true;
  } catch (e) { if (onError) onError(e); else notify('Sounding: ' + e.message); return false; }
}

// soundings by station and time (soundfetch.py): weather balloons, and the models' newest forecasts at airports.
// The stations are listed from the map centre outward; the date starts as the setup's own
async function fetchStations() {
  const source = $('sfSource').value, { lat0, lon0 } = S.setup.map;
  if (!$('sfDate').value) {
    const t = ($('startTime').value || '2011-04-27T20:00');
    $('sfDate').value = t.slice(0, 10); $('sfHour').value = +t.slice(11, 13) >= 12 ? 12 : 0;
  }
  try {
    const d = await getJSON(`/api/sounding/stations?source=${source}&lat=${lat0}&lon=${lon0}`);
    if ($('sfSource').value !== source) return;
    S.sfSites = d;
    const near = sfOffered()[0];
    if (near && (!$('sfStation').value || $('sfStation').value === S.sfNear)) $('sfStation').value = S.sfNear = near.id;
    listStations();
  } catch (e) { $('sfNote').textContent = 'Stations: ' + e.message; }
}

// the stations that can have a sounding: a forecast's all do; a balloon's only in the years it flew ("last" is empty while it still does)
function sfOffered() {
  const year = $('sfSource').value === 'raob' ? +$('sfDate').value.slice(0, 4) : 0;
  return (S.sfSites || []).filter(s => !year || !((s.first && +s.first > year) || (s.last && +s.last < year)));
}

// the list under the station: all of them, or those whose id or name has what was typed
function listStations(search) {
  const all = sfOffered(), want = (search || '').trim().toLowerCase(), id = $('sfStation').value.trim().toUpperCase();
  const show = want ? all.filter(s => ('k' + s.id.toLowerCase()).includes(want) || s.name.toLowerCase().includes(want)) : all;
  const rows = show.slice(0, 300).map(s => new Option(`${s.id} · ${s.km} km · ` + (s.last ? `${s.first}–${s.last} · ` : '') + s.name, s.id));
  $('sfList').replaceChildren(...rows);
  $('sfList').value = (show.find(s => s.id === id) || show.find(s => 'K' + s.id === id) || { id: '' }).id;       // (Penn State's OUN is KOUN)
  $('sfCount').textContent = want ? `${show.length} of ${all.length} stations` : `${all.length} stations` + ($('sfSource').value === 'raob' ? ` in ${$('sfDate').value.slice(0, 4)}` : '');
  if (S.tool === 'sndsite') map.redraw();
}

function pickStation(id) { $('sfStation').value = id; listStations(); }

function showStationsOnMap() {
  setTool('sndsite');
  if (S.tool === 'sndsite' && map.scale > map.W / 1200) map.center(0, 0, map.W / 1200);      // (at least 1200 km across)
}

function drawStations(g, m) {
  const id = $('sfList').value, taken = new Set();
  g.font = '10px Segoe UI';
  for (const s of sfOffered()) {                 // the nearest first, so theirs are the ids that find room
    if (s.km > 6000) break;
    const [x, y] = m.toScreen(...m.fwd(s.lat, s.lon));
    if (x < -20 || y < -20 || x > m.W + 20 || y > m.H + 20) continue;
    const on = s.id === id;
    g.fillStyle = on ? '#ffffff' : '#4fd08a';
    g.beginPath(); g.arc(x, y, on ? 5 : 3, 0, 7); g.fill();
    const cell = `${Math.round(x / 44)},${Math.round(y / 14)}`;
    if (on || !taken.has(cell)) { taken.add(cell); g.fillText(s.id, x + 6, y + 3); }
  }
}

function stationNear(x, y) {
  let best = null, d = 20 / map.scale;           // (within 20 pixels)
  for (const s of sfOffered()) {
    if (s.km > 6000) break;
    const [a, b] = map.fwd(s.lat, s.lon), r = Math.hypot(a - x, b - y);
    if (r < d) { d = r; best = s; }
  }
  return best;
}

// a forecast's run: the newest, or one picked by its start. The NAMs ended, so theirs is always picked
const SF_ENDED = { nam: '2026-11-03T06', nam4km: '2026-11-03T06' };
function showForecastRun(fill = true) {              // fill: put a date in; not while one is being typed
  const m = $('sfSource').value, raob = m === 'raob', ended = SF_ENDED[m], every = m === 'hrrr' || m === 'rap' ? 1 : 6;
  if (ended) { if (!S.sfForced) S.sfRunWas = $('sfRunKind').value; $('sfRunKind').value = 'past'; }
  else if (S.sfForced) $('sfRunKind').value = S.sfRunWas;
  S.sfForced = !!ended;
  $('sfRunKind').disabled = !!ended;
  const past = !raob && $('sfRunKind').value === 'past';
  $('sfTimeRow').classList.toggle('hidden', !raob);
  $('sfRunRow').classList.toggle('hidden', raob); $('sfFhRow').classList.toggle('hidden', raob);
  $('sfRunAt').classList.toggle('hidden', !past); $('sfRunNote').classList.toggle('hidden', !past);
  if (!past) return;
  const was = +$('sfRunHour').value || 0;
  $('sfRunHour').innerHTML = Array.from({ length: 24 / every }, (_, k) => `<option value="${k * every}">${String(k * every).padStart(2, '0')}</option>`).join('');
  $('sfRunHour').value = was - was % every;
  if (fill && ended && (!$('sfRunDate').value || $('sfRunDate').value > ended.slice(0, 10))) { $('sfRunDate').value = ended.slice(0, 10); $('sfRunHour').value = +ended.slice(11); }
  if (fill && !$('sfRunDate').value) $('sfRunDate').value = new Date(Date.now() - 864e5).toISOString().slice(0, 10);
  const last = ended ? ended.slice(0, 10) : new Date().toISOString().slice(0, 10);
  if ($('sfRunDate').max !== last) $('sfRunDate').max = last;
  const t = new Date(forecastRun());
  $('sfRunNote').textContent = (isNaN(t) ? '' : `Valid ${new Date(+t + 36e5 * (+$('sfFh').value || 0)).toISOString().slice(0, 13).replace('T', ' ')} UTC. `) +
    (m === 'hrrr' ? 'Runs since July 2014. One older than about three months is about a 70 MB download.' : ended ? 'Its last runs are from early November 2026, and they go away as they get older than about three months.' : 'Runs of about the last three months.');
}
const forecastRun = () => $('sfRunKind').value === 'past' ? `${$('sfRunDate').value}T${String($('sfRunHour').value).padStart(2, '0')}:00:00Z` : '';

async function fetchSounding() {
  const source = $('sfSource').value, note = $('sfNote'), go = $('sfGo');
  const ask = { source, station: $('sfStation').value, hour: +$('sfFh').value || 0 };
  if (source === 'raob') {
    if (!$('sfDate').value) { note.textContent = 'Pick a date first.'; return; }
    ask.time = `${$('sfDate').value}T${String($('sfHour').value).padStart(2, '0')}:00:00Z`;
  } else if ($('sfRunKind').value === 'past') {
    if (!$('sfRunDate').value) { note.textContent = "Pick the run's date first."; return; }
    ask.run = forecastRun();
  }
  go.disabled = true; note.textContent = 'Asking for it…';
  try {
    const d = await getJSON('/api/sounding/fetch', ask);
    await refreshLibraryLists();
    if (!await loadSounding({ file: d.path }, e => { throw e; })) return;
    const syn = S.setup.synoptic;                         // (an HRRR run's start is its cycle's, synoptic.js)
    if (!(syn && syn.on && syn.source === 'hrrr')) $('startTime').value = d.valid.slice(0, 16);
    if ($('sfMove').checked && d.lat != null) {
      $('lat0').value = d.lat.toFixed(2); $('lon0').value = d.lon.toFixed(2);       // (the storms keep their places around the centre)
      readSetupFromForm();
      if (!runActive()) await recenterSetup();
      renderLists(); renderPockets(); map.redraw();
    }
    setupSummary();
    note.textContent = `${d.title}, ${d.levels} levels. It is in the library under Imported.` + (d.notes.length ? ` Note: ${d.notes.join('; ')}.` : '') +
      (d.run ? ` From the run of ${d.run.slice(0, 13).replace('T', ' ')} UTC` + (d.last ? `, which goes to hour ${d.last}.` : '.') : '');
  } catch (e) { note.textContent = e.message; } finally { go.disabled = false; }
}

// the parameters under the skew-T (and in the sounding editor, with the change from ``ref``)
const DIAG = [
  ['MLCAPE', g => g.mlcape, 0], ['MUCAPE', g => g.mucape, 0], ['MLCIN', g => g.mlcin, 0],
  ['LCL m', g => g.lcl, 0], ['0–1 SRH', g => g.srh1, 0], ['0–3 SRH', g => g.srh3, 0],
  ['0–6 shear kt', g => g.shear6 / 0.5144, 0], ['STP', g => g.stp, 1], ['SCP', g => g.scp, 1],
  ['RM kt', g => Math.hypot(...g.rm) / 0.5144, 0], ['PW mm', g => g.pw_mm, 0], ['T/Td °C', g => g.t2m, 0, g => g.td2m],
  ['0–0.5 SRH', g => g.srh05, 0], ['0–1 ωs /s', g => g.swvort1, 3], ['DCAPE', g => g.dcape, 0],
  ['SR 9–11 km m/s', g => g.sr_anvil, 0], ['3CAPE (ML)', g => g.mlcape3, 0],      // 0–3 km CAPE of the mixed-layer parcel
];

function diagHTML(g, ref) {
  const num = v => typeof v === 'number' && isFinite(v);
  const f = (v, n) => num(v) ? v.toFixed(n) : '—';
  return DIAG.map(([k, val, n, second]) => {
    const a = val(g);
    let s = f(a, n) + (second ? '/' + f(second(g), n) : '');
    const b = ref && !second ? val(ref) : null;
    if (num(a) && num(b) && Math.abs(a - b) >= 0.5 * 10 ** -n) {
      s += ` <i class="${a > b ? 'up' : 'dn'}">${a > b ? '+' : '−'}${Math.abs(a - b).toFixed(n)}</i>`;
    }
    return `<div><b>${k}</b>${s}</div>`;
  }).join('');
}

function showSurfaceWarnings(panel, warnings = []) {
  panel.replaceChildren();
  for (const text of warnings) {
    const note = document.createElement('div');
    note.className = 'note';
    note.textContent = text;
    panel.appendChild(note);
  }
}

function showSounding() {
  const d = S.snd;
  if (!d) return;
  showSurfaceWarnings($('sndWarnings'), d.warnings);
  $('sndTitle').textContent = d.sounding.title;
  SkewT.drawSkewT($('skewt'), d.sounding);
  SkewT.drawHodo($('hodo'), d.sounding, d.diag);
  $('diag').innerHTML = diagHTML(d.diag);
}

// ------------------------------------------------------------------ map data
// the map shows the run's projection, until a new center is picked after the run has ended: then
// the next run's (S.detached), and the ended run's frames, drawn around the old center, go away
async function reloadMap() {
  const run = S.run && !S.detached ? S.run : null;
  const lat0 = run ? run.proj.lat0 : S.setup.map.lat0, lon0 = run ? run.proj.lon0 : S.setup.map.lon0;
  const key = `${lat0},${lon0}`;
  if (key === S.mapKey) { S.mapSeq = (S.mapSeq || 0) + 1; return; }
  const seq = S.mapSeq = (S.mapSeq || 0) + 1;
  const proj = run ? run.proj : await projFor(lat0, lon0);
  const [lines, sites, cities] = await Promise.all([
    getJSON(`/api/map?lat0=${lat0}&lon0=${lon0}`),
    getJSON(`/api/sites?lat0=${lat0}&lon0=${lon0}`),
    getJSON(`/api/cities?lat0=${lat0}&lon0=${lon0}&minpop=5000`),
  ]);
  if (seq !== S.mapSeq) return;
  map.setProjection(proj);
  S.sites = sites; S.cities = cities;
  map.setLines(lines);
  S.mapKey = key;
  if (!S.centered) { map.center(0, 0, 1.6); S.centered = true; }
}

// The model's map is a Lambert projection about its centre: north is up only near it.  Storms placed thousands of
// km away (Spain, 6600 km from a map centred on Oklahoma) ran on a grid turned ~50 degrees from true north, with
// the base map turned with it.  A launch whose storms are all far off moves the centre onto them first.
const RECENTRE_KM = 1000;

// the setup's placed things kept where they are on the ground when the map's centre moves to (lat0, lon0): every
// point through latitude / longitude into the new projection (boxes: the box round their moved corners)
async function reprojectSetup(lat0, lon0) {
  const s = S.setup, from = { proj: await projFor(s.map.lat0, s.map.lon0) }, to = { proj: await projFor(lat0, lon0) };
  const km = (x, y) => map.fwd.call(to, ...map.inv.call(from, x, y));          // km -> km
  const m = (x, y) => km(x / 1000, y / 1000).map(v => v * 1000);                // m -> m
  const box = (x0, y0, x1, y1, f) => {
    const c = [f(x0, y0), f(x1, y0), f(x0, y1), f(x1, y1)];
    return [Math.min(...c.map(q => q[0])), Math.min(...c.map(q => q[1])), Math.max(...c.map(q => q[0])), Math.max(...c.map(q => q[1]))];
  };
  const turn = (x, y, v) => {          // a grid-relative vector at (x, y) m, turned as the grid turns there
    const a = m(x, y), b = m(x, y + 1000), ang = Math.atan2(b[0] - a[0], b[1] - a[1]);
    return [v[0] * Math.cos(ang) + v[1] * Math.sin(ang), -v[0] * Math.sin(ang) + v[1] * Math.cos(ang)];
  };
  for (const q of s.storms || []) [q.x, q.y] = m(q.x, q.y);
  for (const q of s.cyclones || []) [q.x, q.y] = m(q.x, q.y);
  for (const q of (s.fire || {}).ignitions || []) [q.x, q.y] = m(q.x, q.y);
  for (const z of s.zones || []) [z.x0, z.y0, z.x1, z.y1] = box(z.x0, z.y0, z.x1, z.y1, m);
  if (s.fire_area) s.fire_area = box(...s.fire_area, m);
  for (const b of [...(s.boundaries || []), ...(s.wind_brushes || [])]) {
    if (b.vel && b.vel.length === b.points.length) b.vel = b.vel.map((v, i) => turn(b.points[i][0], b.points[i][1], v));
    b.points = b.points.map(([x, y]) => m(x, y));
  }
  for (const q of s.sounding_pockets || []) [q.x_km, q.y_km] = km(q.x_km, q.y_km).map(v => +v.toFixed(2));
  const [tx, ty] = km(+$('terrainX').value || 0, +$('terrainY').value || 0);
  $('terrainX').value = tx.toFixed(1); $('terrainY').value = ty.toFixed(1);
  if (S.domainShapeAt) { const [a, b] = km(S.domainShapeAt[0], S.domainShapeAt[1]); S.domainShapeAt = [a, b, S.domainShapeAt[2], S.domainShapeAt[3]]; }
  $('lat0').value = lat0.toFixed(2); $('lon0').value = lon0.toFixed(2);
  s.map = { lat0: +lat0.toFixed(2), lon0: +lon0.toFixed(2) };
}

// before a launch: storms (and surface lows) all over RECENTRE_KM from the centre -> the centre onto them
async function recentreOnStorms() {
  const s = S.setup;
  if (s.synoptic && s.synoptic.on) return false;        // the simulated weather is its own map
  const pts = [...(s.storms || []), ...(s.cyclones || [])].map(q => [q.x / 1000, q.y / 1000]);
  if (!pts.length || pts.some(([x, y]) => Math.hypot(x, y) < RECENTRE_KM)) return false;
  const from = { proj: await projFor(s.map.lat0, s.map.lon0) }, was = [s.map.lat0, s.map.lon0];
  const ll = pts.map(([x, y]) => map.inv.call(from, x, y));
  const lat = ll.reduce((a, q) => a + q[0], 0) / ll.length;
  const lon = Math.atan2(ll.reduce((a, q) => a + Math.sin(q[1] * Math.PI / 180), 0),
                         ll.reduce((a, q) => a + Math.cos(q[1] * Math.PI / 180), 0)) * 180 / Math.PI;
  await reprojectSetup(lat, lon);
  readSetupFromForm();
  s.recentred_from = was;                  // (the run's Log says so)
  S.centered = false; await recenterSetup();
  renderLists(); renderPockets(); map.redraw();
  return true;
}

// Lambert parameters computed the same way as the server (geo.Lambert)
async function projFor(lat0, lon0) {
  const d2r = Math.PI / 180, R = 6370000;
  const t1 = lat0 >= 0 ? lat0 - 5 : lat0 + 5, t2 = lat0 >= 0 ? lat0 + (lat0 ? 5 : 5.1) : lat0 - 5;
  const p1 = t1 * d2r, p2 = t2 * d2r;
  const n = Math.log(Math.cos(p1) / Math.cos(p2)) / Math.log(Math.tan(Math.PI / 4 + p2 / 2) / Math.tan(Math.PI / 4 + p1 / 2));
  const F = Math.cos(p1) * Math.pow(Math.tan(Math.PI / 4 + p1 / 2), n) / n;
  const rho0 = R * F / Math.pow(Math.tan(Math.PI / 4 + lat0 * d2r / 2), n);
  return { lat0, lon0, n, F, rho0, R };
}

// GR2Analyst's polling URLs: this PC's (the page's own address when it is opened through another
// name, a tunnel say) and, when the viewer shares the feed (--lan), other computers'
function showPollLinks(p) {
  const loopback = ['127.0.0.1', 'localhost', '[::1]'].includes(location.hostname);
  $('pollUrl').textContent = loopback && p ? p.local : location.origin + '/poll/';
  $('placeUh').textContent = $('pollUrl').textContent + 'uhtrack.txt';
  $('placeWind').textContent = 'windtrack.txt';
  $('placeVort').textContent = 'vorttrack.txt';
  $('placeWarn').textContent = $('pollUrl').textContent + 'warnings.txt';
  $('placeMetar').textContent = $('pollUrl').textContent + 'metars.txt';
  const el = $('pollLan'), share = (p && p.share) || {};
  $('gr2Share').checked = !!share.on; $('gr2Share').disabled = !!share.forced;
  el.textContent = '';
  const lan = (p && p.lan) || [];
  if (!lan.length) {
    el.textContent = !share.on ? 'Off: only programs on this computer can use the feeds.'
      : 'This computer has no network address right now' + (share.error ? ` (${share.error})` : '') + '.';
    return;
  }
  el.append('In GR2Analyst there, use ');
  lan.forEach((u, i) => {
    if (i) el.append(' or ');
    const c = document.createElement('code');
    c.textContent = u;
    el.append(c);
  });
  el.append(' instead of the address above' + (lan.some(u => u.includes('//10.211.55.')) ? ' (in Parallels, the one that starts with 10.211.55)' : '') + '.');
}

// ------------------------------------------------------------------ polling
function runControls(st) {
  const state = st?.status;
  const stopping = state === 'stopping' || !!S.stopId;
  const busy = stopping || S.launching;
  $('btnStop').disabled = !!busy || !st?.run_id || ['none','error','stopped'].includes(state);
  $('btnStop').textContent = stopping ? 'Stopping...' : 'Stop run';
  $('btnPause').disabled = !!busy || !['running','waiting','paused'].includes(state);
  $('btnPause').textContent = state === 'paused' ? 'Resume' : 'Pause';
  $('newRun').disabled = !!busy || !S.loaded;
  document.documentElement.toggleAttribute('data-running', !!busy || !$('btnStop').disabled);   // no launch card over the map
  if (stopping) {
    setStatus('stopping','Stopping');
    $('perf').textContent = 'Finishing active work and saving the run';
  }
}

let stateSeq = 0, lastState = 0;
async function requestStop(id) {
  if (S.stopId || S.launching) return;
  S.stopId = id;
  lastState = ++stateSeq;
  runControls(S.run);
  try {
    const result = await getJSON('/api/run/stop', {run_id:id});
    if (S.run?.run_id === id && S.stopId === id) S.run.status = result.status;
  } catch (e) {
    if (S.stopId === id) S.stopId = null;
    runControls(S.run);
    throw e;
  } finally {
    poll();
  }
}
async function poll() {
  if (S.launching) return;
  const seq = ++stateSeq;
  setupSummary();                      // storms, radars and fronts are added on the map too, not only in forms
  let st;
  try { st = await getJSON('/api/state'); } catch (e) {
    if (seq === stateSeq) setStatus('error', 'Server offline');
    return;
  }
  if (seq <= lastState) return;
  lastState = seq;
  if (S.stopId && (S.stopId !== st.run_id || ['error','none','stopped'].includes(st.status))) S.stopId = null;
  runControls(st);
  if (S.stopId || st.status === 'stopping') {
    if (S.run?.run_id === st.run_id) S.run.status = 'stopping';
    return;
  }
  $('status').title = '';
  if (!st.status || st.status === 'none') {
    S.run = null;
    $('perf').textContent = $('clock').textContent = '';
    setStatus(st.notice ? 'error' : 'idle', st.notice ? 'Restarted after a GPU error' : 'No run');
    $('status').title = st.notice || '';
    return;
  }
  const firstAdopt = !S.run || S.run.run_id !== st.run_id;
  S.run = st;
  showPlaceNote(st, firstAdopt);
  Syn.onPoll(st);
  Survey.onPoll(st);
  if (firstAdopt) {
    S.detached = false; goLive(); Metar.card(null);
    S.lastFrameCount = -1; S.frames = [];
    reloadMap().catch(e => { S.mapKey = ''; console.warn('Map load failed', e); });
    if (st.sounding) { S.snd = { sounding: st.sounding, diag: st.diag }; showSounding(); }
  }
  setStatus(st.status === 'waiting' ? 'idle' : st.status,
    st.status === 'running' ? 'Running' : st.status === 'waiting' ? 'Waiting for storms'
      : st.status[0].toUpperCase() + st.status.slice(1));
  if (st.status === 'error') {
    console.error(st.error);
    $('status').title = st.error || '';
    $('status').textContent = 'Error: ' + String(st.error || '').split(/\r?\n/)[0].slice(0, 90);
  }
  const t = st.model_ms ? new Date(st.model_ms) : null;
  $('clock').textContent = t ? t.toISOString().replace('T', ' ').slice(0, 19) + 'Z' : '';
  if (st.t !== undefined) {
    const cells = (st.cells / 1e6).toFixed(1);
    if (!st.patches.length) {
      // no patches = nothing to compute: the speed is meaningless, say what is missing instead
      const nothing = !(st.starts || []).length && !(st.zones || []).length && !(st.boundaries || []).length &&
        !(st.settings.auto_storms && st.settings.auto_storms.on) && !st.synoptic;
      $('perf').textContent = `+${fmtDur(st.t)}  ·  ` + (st.synoptic && !st.memory_full
        ? 'the simulated weather is evolving: storms form where it lets them (Weather tab: Where storms can form)'
        : nothing
        ? 'no storms yet: turn on Auto outbreak, place a cell, drag out an initiation zone or draw a front'
        : st.memory_full ? 'GPU memory is full: new storms cannot start (see Log)' : 'waiting for storms to start');
    } else {
      const fw = st.fixed_window;
      const layout = fw ? `fixed ${((fw.x1 - fw.x0) / 1000).toFixed(0)}` +
        (Math.abs((fw.y1 - fw.y0) - (fw.x1 - fw.x0)) > 1 ? ` × ${((fw.y1 - fw.y0) / 1000).toFixed(0)}` : '') +
        ` km domain, storm patches inside (${(st.patches || []).length})`
        : st.fixed_cells ? `fixed ${(st.fixed_cells * st.dx / 1000).toFixed(0)}` +
        (st.fixed_cells_y && st.fixed_cells_y !== st.fixed_cells ? ` × ${(st.fixed_cells_y * st.dx / 1000).toFixed(0)}` : '') + ' km domain'
        : `${st.patches.length} patch${st.patches.length === 1 ? '' : 'es'}` +
          (st.max_side ? ` (up to ${(st.max_side * st.dx / 1000).toFixed(0)} km)` : '');
      // the run's real speed over the last ~20 s (radar, frames and every other job between the steps included);
  // the model steps' own in the tooltip
  $('perf').title = st.step_speed ? `The model steps alone: ${st.step_speed.toFixed(0)}× real time. The figure shown ` +
    'is the real one: the radar sweeps, frames, warnings and patch re-fits between the steps included.' : '';
  $('perf').textContent = `+${fmtDur(st.t)}  ·  ${st.speed ? (st.speed >= 100 ? st.speed.toFixed(0) : st.speed.toFixed(1)) : '–'}× real time  ·  dt ${(+st.dt).toFixed(1)} s  ·  ` +
        `${layout}, ${cells} M cells` + (st.gpu_bytes ? `, GPU ${(st.gpu_bytes / 2 ** 30).toFixed(1)} GB` : '') +
        (st.uh_peak ? `  ·  run-max UH ${Math.round(st.uh_peak.value)} m²/s² (+${fmtDur(st.uh_peak.t).slice(0, -3)})` : '') +
        (st.memory_full ? '  ·  GPU memory full: new storms wait' : '');
    }
  }
  if (st.synoptic_progress) {
    const {fraction, message} = st.synoptic_progress;
    $('perf').textContent = Math.round(100*fraction) + '%  ' + message;
  } else if (st.t === undefined) $('perf').textContent = st.status === 'building' ? 'Preparing model' : '';
  if (!st.step_speed || st.synoptic_progress) $('perf').title = $('perf').textContent;
  if (st.settings && st.settings.speed_limit !== undefined && document.activeElement !== $('speedCustom') && document.activeElement !== $('liveSpeedCustom')) {
    const lv = +(st.settings.speed_limit || 0), ps = ['0', '60', '30', '20', '15', '10', '5', '2', '1'];
    const sv = ps.includes(String(lv)) ? String(lv) : 'custom';
    if ($('speed') && document.activeElement !== $('speed')) $('speed').value = sv;
    if ($('liveSpeed') && document.activeElement !== $('liveSpeed')) $('liveSpeed').value = sv;
    if ($('speedCustom')) { if (sv === 'custom') $('speedCustom').value = lv; $('speedCustom').classList.toggle('hidden', sv !== 'custom'); }
    if ($('liveSpeedCustom')) { if (sv === 'custom') $('liveSpeedCustom').value = lv; $('liveSpeedCustom').classList.toggle('hidden', sv !== 'custom'); }
  }
  Presets.update();
  if ($('l2dir')) $('l2dir').textContent = 'output\\runs\\' + st.run_id;
  renderLog(st.events || []);
  renderLists();
  Trop.onPoll();
  WildTab.onPoll();
  Metar.onPoll();
  renderGridNow();
  tellRefusal(st);
  fillRadarSelect();
  if (!S.detached && st.frames !== S.lastFrameCount) {
    const frames = await getJSON('/api/frames');
    if (seq !== lastState || S.detached) return;
    const refill = !S.frames.length && frames.length > 0;      // (back at the run's place, off Live: its frame again)
    S.lastFrameCount = st.frames;
    S.frames = frames;
    $('rpSlider').max = Math.max(0, S.frames.length - 1);
    if (S.live) { S.frameIdx = S.frames.length - 1; $('rpSlider').value = S.frameIdx; showFrame(); }
    else if (refill) { S.frameIdx = Math.max(0, Math.min(S.frameIdx, frames.length - 1)); $('rpSlider').value = S.frameIdx; showFrame(); }
  }
  map.redraw();
}

// why a storm placed by hand did not start (sim._place_start), on the map for 12 s; not again for one already said
let placeNoteTimer = 0;
function showPlaceNote(st, first) {
  const n = st.place_note, key = n ? `${st.run_id}:${n.id}` : '';
  if (key === S.placeNote) return;
  S.placeNote = key;
  if (!n || first) return;
  $('placenote').textContent = n.text;
  $('placenote').classList.remove('hidden');
  clearTimeout(placeNoteTimer);
  placeNoteTimer = setTimeout(() => $('placenote').classList.add('hidden'), 12000);
}

function setStatus(cls, text) {
  const el = $('status');
  el.className = 'status ' + cls;
  el.textContent = text;
}

const fmtDur = s => { s = Math.max(0, Math.round(s)); return `${Math.floor(s / 3600)}:${String(Math.floor(s / 60) % 60).padStart(2, '0')}:${String(s % 60).padStart(2, '0')}`; };

// ------------------------------------------------------------------ products
function isRadarProduct(p) { return RADAR_KEYS.includes(p); }

function setProduct(key) {
  S.product = key;
  fillPaletteSelect();
  showFrame();
}

// the header's menu of fields: one goes back to the height or kind last picked there
const lastKind = {};
const fieldOf = key => PRODUCT_FIELDS.find(([, kinds]) => kinds.some(k => k[0] === key));
function productButton(text, on, pick) {
  const b = document.createElement('button');
  b.type = 'button';
  b.setAttribute('aria-pressed', on);
  b.onclick = pick;
  b.append(text);
  return b;
}
function buildFieldMenu() {
  for (const [name, kinds] of PRODUCT_FIELDS) {
    const first = kinds[0][0], fam = Colors.PRODUCT_PALETTE[first], pal = Colors.DEFAULT_PALETTES[fam];
    const b = productButton(name, false, () => {
      setPop($('fieldPop'), false);
      $('fieldBtn').focus();
      setProduct(lastKind[name] || first);
    });
    const ramp = document.createElement('canvas');
    ramp.width = 40; ramp.height = 1;
    paintRamp(ramp, pal, ...legendRange(pal, fam));
    b.prepend(ramp);
    b.dataset.field = name;
    $('fieldMenu').append(b);
  }
}
function showProduct() {
  const [name, kinds] = fieldOf(S.product);
  lastKind[name] = S.product;
  $('fieldName').textContent = name;
  for (const b of $('fieldMenu').children) b.setAttribute('aria-pressed', b.dataset.field === name);
  $('levels').replaceChildren(...(kinds.length < 2 ? [] : kinds).map(([key, short, full]) => {
    const b = productButton(short, key === S.product, () => {
      setProduct(key);
      $('levels').querySelector('[aria-pressed=true]').focus();
    });
    b.title = PRODUCT_TIP[key] ? full + '. ' + PRODUCT_TIP[key] : full;
    return b;
  }));
  const on = $('levels').querySelector('[aria-pressed=true]');
  if (on) on.scrollIntoView({ block: 'nearest', inline: 'nearest' });
  $('radarSel').classList.toggle('hidden', name !== 'Radar');
}

async function paletteFor(product) {
  const fam = Colors.PRODUCT_PALETTE[product];
  const sel = $('palette').value;
  const built = (Colors.BUILTIN_PALETTES[fam] || []).find(b => b.key === sel);
  if (built) return built.pal;
  if (sel && sel !== 'default' && (Colors.PAL_FAMILY[fam] || []).length) {
    if (!S.palCache[sel]) {
      const pal = await getJSON('/api/palette?path=' + encodeURIComponent(sel));
      S.palCache[sel] = Colors.adaptGR(pal, fam);
    }
    return S.palCache[sel];
  }
  return Colors.DEFAULT_PALETTES[fam];
}

function fillPaletteSelect() {
  const fam = Colors.PRODUCT_PALETTE[S.product];
  const keys = Colors.PAL_FAMILY[fam] || [];
  const sel = $('palette'), cur = sel.value;
  sel.innerHTML = '';
  sel.add(new Option('Default colors', 'default'));
  const built = Colors.BUILTIN_PALETTES[fam] || [];
  for (const b of built) sel.add(new Option(b.name, b.key));
  for (const p of S.palettes) {
    if (!keys.length) break;
    if (p.product && !keys.includes(p.product)) continue;
    sel.add(new Option(p.name, p.path));
  }
  // a family with built-in tables (the IR) keeps its own choice (switching to reflectivity and back keeps it)
  let want = cur;
  if (built.length) { try { want = localStorage.getItem('pal.' + fam) || 'default'; } catch (e) { want = 'default'; } }
  sel.value = [...sel.options].some(o => o.value === want) ? want : 'default';
  sel.disabled = !keys.length && !built.length;
  showProduct();
  $('windFrame').classList.toggle('hidden', S.product !== 'wspd');
  showOwRange();
}

// the lowest-level wind's legend title: over the ground, or relative to the storm motion in the map's header
function windTitle(header) {
  if (header.product === 'wspd') return 'Ground-relative wind, m/s';
  if (header.product !== 'wspdsr') return '';
  const m = header.storm_motion, from = String(Math.round(m.from) % 360).padStart(3, '0');
  return `Storm-relative wind, m/s. Storm motion from ${from}° at ${m.speed.toFixed(1)} m/s (${m.mover})`;
}

// the Okubo-Weiss tables' custom range: its box shows only while that table is picked
function showOwRange() {
  $('owRange').classList.toggle('hidden', $('palette').value !== 'builtin:ow-custom');
}
function setOwRange(v, keep = true) {
  const hi = Math.min(10, Math.max(1e-6, +v || 0.1));
  $('owMax').value = hi;
  Colors.setOwCustom(hi);
  if (keep) { try { localStorage.setItem('ow.max', hi); } catch (e) { /* not kept */ } }
}

// One frame request at a time.  A change made while one loads (another product, radar, color table
// or frame) is drawn as soon as it is done; it used to be dropped, and the frame that was loading
// could come out with the new product's legend or the old one's colors.
async function showFrame() {
  if (Trop.showingPreview()) return;            // the Tropics tab's SST map owns the map until switched off
  if (!S.frames.length) {                       // no run yet: the color scale alone
    const product = S.product, pal = await paletteFor(product);
    if (product === S.product && !S.frames.length) drawLegend(pal, Colors.PRODUCT_PALETTE[product]);
    return;
  }
  if (S.fetching) { S.frameAgain = true; return; }
  S.fetching = true;
  try {
    do {
      S.frameAgain = false;
      await drawFrame();
    } while (S.frameAgain && S.frames.length);
  } finally { S.fetching = false; }
}

async function drawFrame() {
  const i = S.frameIdx < 0 ? S.frames.length - 1 : Math.min(S.frameIdx, S.frames.length - 1);
  const fr = S.frames[i], product = S.product, radar = isRadarProduct(product);
  const stormRel = product === 'wspd' && $('windFrame').value === 'storm';
  $('rpTime').textContent = `${new Date(fr.ms).toISOString().slice(11, 19)}Z  (+${fmtDur(fr.t)})  ${i + 1}/${S.frames.length}`;
  if (window.Vol) Vol.followTime(S.live ? null : fr.t);      // the 3-D view's replay goes with the map's
  try {
    const pal = await paletteFor(product);
    if (radar) {
      map.setRaster(null); S.rasterInfo = null;
      const icao = S.radar || (fr.radars && fr.radars[0]);
      if (!icao) { map.setPPI(null); S.ppiInfo = null; drawLegend(pal, Colors.PRODUCT_PALETTE[product], 'No radar in this run'); return; }
      const buf = await (await api(`/api/ppi?i=${i}&icao=${icao}&moment=${product}`)).arrayBuffer();
      const { header, data } = unpack(buf);
      const lut = Colors.buildLUT(pal, header.scale, header.offset);
      S.ppiInfo = { meta: header, codes: data };
      map.setPPI({ meta: header, codes: data, lut, smooth: $('smooth').checked });
      drawLegend(pal, Colors.PRODUCT_PALETTE[product]);
    } else {
      map.setPPI(null); S.ppiInfo = null;
      const buf = await (await api(`/api/frame?i=${i}&product=${stormRel ? 'wspdsr' : product}`)).arrayBuffer();
      S.rasterInfo = packedToRaster(buf, pal);
      map.setRaster({ patches: S.rasterInfo.patches, smooth: $('smooth').checked,
                      bg: product === 'ir' ? clearSky(S.rasterInfo, pal) : null });
      drawLegend(pal, Colors.PRODUCT_PALETTE[product], windTitle(S.rasterInfo.header));
    }
    S.drawn = product;
  } catch (e) {
    if (radar) {
      map.setPPI(null); S.ppiInfo = null;
      try { drawLegend(await paletteFor(product), Colors.PRODUCT_PALETTE[product], 'No data from this radar at this time'); } catch (e2) { /* no legend */ }
    } else if (/no product/.test(e.message || '') || S.drawn !== product) {
      // a product this frame has not got (the EF swath before any tornado): an empty map, not the last product's
      map.setRaster(null); S.rasterInfo = null;
      const why = !/no product/.test(e.message || '') ? 'Could not load this frame: ' + e.message : !stormRel ? '' : 'Storm-relative wind not drawn: ' + (fr.patches.length ? 'this run has no storm motion' : 'no storm grid in this frame');
      try { drawLegend(await paletteFor(product), Colors.PRODUCT_PALETTE[product], why); } catch (e2) { /* no legend */ }
    }
  }
}

// a packed map product (products.pack_frame_product) as one canvas per patch in the palette's colors
function packedToRaster(buf, pal) {
  const { header, data } = unpack(buf);
  const [scale, offset] = header.codec;
  const lut = Colors.buildLUT(pal, scale, offset, 0, header.asinh);
  // the band outlines look across a patch's edge into the patch next to it (the EF swath's world-fixed tiles, at
  // different spacings): a tile seam inside a band is no edge
  const across = pal.edges ? nextPatchCodes(header.patches, data) : null;
  const patches = header.patches.map(p => {
    const codes = data.subarray(p.offset, p.offset + p.nx * p.ny);
    const cv = document.createElement('canvas');
    cv.width = p.nx; cv.height = p.ny;
    const g = cv.getContext('2d'), img = g.createImageData(p.nx, p.ny);
    // patch row 0 (south) goes to canvas row 0: map.js draws with a y-flipped transform,
    // which puts canvas row 0 at the patch's south edge
    for (let j = 0; j < p.ny; j++) {
      const src = j * p.nx, dst = j * p.nx;
      for (let k = 0; k < p.nx; k++) {
        const c = codes[src + k] * 4, o = (dst + k) * 4;
        img.data[o] = lut[c]; img.data[o + 1] = lut[c + 1]; img.data[o + 2] = lut[c + 2]; img.data[o + 3] = lut[c + 3];
      }
    }
    if (pal.edges) bandEdges(img.data, codes, p.nx, p.ny, pal, scale, offset, (i, j) => across(p, i, j));
    g.putImageData(img, 0, 0);
    return { x0: p.x0 / 1000, y0: p.y0 / 1000, x1: p.x1 / 1000, y1: p.y1 / 1000, nx: p.nx, ny: p.ny, dx: p.dx, canvas: cv, codes };
  });
  return { header, patches, scale, offset };
}

// the code at pixel (i, j) of patch p when that is outside it: from the patch that holds that point, 0 if none
function nextPatchCodes(list, data) {
  return (p, i, j) => {
    const x = p.x0 + (i + 0.5) * (p.x1 - p.x0) / p.nx, y = p.y0 + (j + 0.5) * (p.y1 - p.y0) / p.ny;
    for (const q of list) {
      if (q === p || x < q.x0 || x >= q.x1 || y < q.y0 || y >= q.y1) continue;
      const a = Math.floor((x - q.x0) / (q.x1 - q.x0) * q.nx), b = Math.floor((y - q.y0) / (q.y1 - q.y0) * q.ny);
      return data[q.offset + b * q.nx + a];
    }
    return 0;
  };
}

// the IR satellite's clear sky outside a run's grids: the colour of the grids' own edges (clear air round the storms
// in a normal run's patches, the warm ground or sea) -- their median code; none for a hurricane run (one domain over
// the sea, the base map round it)
function clearSky(info, pal) {
  if (S.run && S.run.settings && (S.run.settings.hurricane || {}).on) return null;
  const edge = [];
  for (const p of info.patches) {
    const c = p.codes, nx = p.nx, ny = p.ny, step = Math.max(1, Math.floor((nx + ny) / 200));
    for (let i = 0; i < nx; i += step) { edge.push(c[i], c[(ny - 1) * nx + i]); }
    for (let j = 0; j < ny; j += step) { edge.push(c[j * nx], c[j * nx + nx - 1]); }
  }
  const ok = edge.filter(c => c > 0).sort((a, b) => a - b);
  if (!ok.length) return null;
  const rgba = Colors.colorAt(pal.stops, (ok[ok.length >> 1] - info.offset) / info.scale);
  return rgba ? `rgba(${rgba[0]},${rgba[1]},${rgba[2]},${(rgba[3] ?? 255) / 255})` : null;
}

// a banded palette's outlines (the EF swath): a pixel of a band next to a weaker one (or to nothing) goes white,
// as on a damage survey's EF map; ``outside(i, j)``: the code past the patch's edge (its neighbour's), else nothing
function bandEdges(px, codes, nx, ny, pal, scale, offset, outside) {
  const band = new Int8Array(256);
  for (let c = 1; c < 256; c++) {
    const v = (c - offset) / scale;
    let b = 0;
    for (const s of pal.stops) if (v >= s.v) b++;
    band[c] = b;
  }
  const at = (i, j) => (i < 0 || j < 0 || i >= nx || j >= ny) ? (outside ? band[outside(i, j)] : 0) : band[codes[j * nx + i]];
  for (let j = 0; j < ny; j++) {
    for (let i = 0; i < nx; i++) {
      const b = band[codes[j * nx + i]];
      if (!b) continue;
      if (at(i - 1, j) < b || at(i + 1, j) < b || at(i, j - 1) < b || at(i, j + 1) < b) {
        const o = (j * nx + i) * 4;
        px[o] = px[o + 1] = px[o + 2] = 255; px[o + 3] = 255;
      }
    }
  }
}

// the "PC explosion" details' warning before one is placed or switched to (size: the box, km); true to go on
async function pcConfirm(det, size) {
  if (det !== 'pc10' && det !== 'pc1') return true;
  return ask(det === 'pc1'
    ? 'Start a PC explosion at 1 m?\n\nA debris-scale grid ' + size.toFixed(2) + ' km a side, about ' + Math.round(size * 1000) + ' x ' + Math.round(size * 1000) +
      ' cells on ~1 m levels. Expect minutes of real time per model SECOND, and many GB of GPU memory (the box is made smaller to fit).'
    : 'Start a PC explosion at 10 m?\n\nA suction-vortex-scale grid ' + size.toFixed(2) + ' km a side, about ' + Math.round(size * 100) + ' x ' + Math.round(size * 100) +
      ' cells on ~8 m levels. Far slower than real time, several GB of GPU memory.', 'Start it');
}

// the running tornado zoom switched to another detail where it is (no redrawing): the levels both share are kept
async function changeZoomDetail() {
  // the toolbar's detail: every zoom at once (each zoom's own menu changes it alone)
  const tz = S.run && S.run.tornado, det = $('tornadoDetail').value;
  const all = (S.run && S.run.tornadoes) || (tz ? [tz] : []);
  if (!runActive() || !tz || all.every(z => z.detail === det)) return;
  const usual = ZOOM_BOX_USUAL;
  if (!await pcConfirm(det, tz.size_km * usual[det] / usual[tz.detail])) { $('tornadoDetail').value = tz.detail; syncZoomMirror(); return; }
  try { await api('/api/run/tornado/detail', { detail: det }); }
  catch (e) { notify('Tornado zoom: ' + e.message); $('tornadoDetail').value = tz.detail; syncZoomMirror(); }
}

// the tornado zoom's vortex core as asked: off, ~10 or ~20 m, and its box (km)
function coreAsk() {
  const v = $('tornadoCore').value, km = Math.min(3, Math.max(0.2, +$('tornadoCoreKm').value || 0.8));
  return { core: v !== 'off', core_dx: v === 'off' ? null : +v, core_km: km };
}

// the auto tornado zoom as asked (sim._auto_zoom_step): on or off, the zoom's detail (the PC explosion grids only by
// hand: Ultra instead), its vortex core, how early it goes on
function autoZoomAsk() {
  const det = $('tornadoDetail').value, a = coreAsk();
  return { on: $('tornadoAuto').checked, detail: ['pc10', 'pc1'].includes(det) ? 'ultra' : det,
           sensitivity: $('tornadoAutoSens').value || 'normal', core: a.core, core_dx: a.core_dx, core_km: a.core_km,
           max: +$('tornadoAutoMax').value || 1, build: $('tornadoAutoBuild').checked,
           build_from: $('tornadoAutoFrom').value || 'medium' };
}
async function sendAutoZoom() {
  S.setup.auto_zoom = autoZoomAsk();                   // the next run starts with it too
  if (!runActive()) return;
  try { await api('/api/run/tornado/auto', S.setup.auto_zoom); }
  catch (e) { notify('Auto zoom: ' + e.message); }
}

// the Domain panel's tornado zoom settings are the map tool's own, shown twice: each [data-mirror] control follows the
// one it names, and a change goes through that one
function syncZoomMirror() {
  for (const m of document.querySelectorAll('[data-mirror]')) {
    const o = $(m.dataset.mirror);
    if (m === document.activeElement && m.type === 'number') continue;       // (being typed in)
    if (m.type === 'checkbox') m.checked = o.checked; else m.value = o.value;
    if (o.id === 'tornadoCoreKm') m.disabled = $('tornadoCore').value === 'off';
  }
  $('autoZoomRow').classList.toggle('hidden', !$('tornadoAuto').checked);
}
function initZoomMirror() {
  for (const m of document.querySelectorAll('[data-mirror]')) {
    const o = $(m.dataset.mirror);
    if (m.tagName === 'SELECT') m.innerHTML = o.innerHTML;
    m.addEventListener('change', () => {
      if (m.type === 'checkbox') o.checked = m.checked; else o.value = m.value;
      m.blur();
      o.dispatchEvent(new Event('change', { bubbles: true }));
    });
    o.addEventListener('change', syncZoomMirror);
  }
  syncZoomMirror();
}

// a grid spacing in m for a label: whole metres from 10 m, two figures under (the pc grids: 6.2, 0.83)
function fmtM(m) { return m >= 10 ? String(Math.round(m)) : String(+m.toPrecision(2)); }

function unpack(buf) {
  const dv = new DataView(buf);
  const hl = dv.getUint32(0, true);
  const header = JSON.parse(new TextDecoder().decode(new Uint8Array(buf, 4, hl)));
  return { header, data: new Uint8Array(buf, 4 + hl) };
}

const legendRange = (pal, fam) => LEGEND_RANGE[fam] || (pal.axis ? [...pal.axis, 0] : [0, 1, 0.25]);
function paintRamp(cv, pal, lo, hi) {
  const g = cv.getContext('2d');
  const cols = Colors.legendGradient(pal, lo, hi, cv.width);
  g.clearRect(0, 0, cv.width, cv.height);          // (see-through colors: not the last product's under them)
  for (let i = 0; i < cv.width; i++) {
    const c = cols[i];
    g.fillStyle = `rgba(${c[0] | 0},${c[1] | 0},${c[2] | 0},${(c[3] === undefined ? 255 : c[3]) / 255})`;
    g.fillRect(i, 0, 1, cv.height);
  }
}

function drawLegend(pal, fam, title = '') {
  $('legendTitle').textContent = title;
  const [lo, hi, step] = legendRange(pal, fam);
  paintRamp($('legendBar'), pal, lo, hi);
  const ticks = [];
  if (pal.efTicks) {                 // the EF swath: each band's name and lowest gust (mph) at its start
    for (const [n, v, mph] of pal.efTicks) ticks.push(`<span style="left:${((v - lo) / (hi - lo) * 100).toFixed(1)}%">${n} ${mph}</span>`);
    $('legendTicks').innerHTML = ticks.join('');
    return;
  }
  if (pal.axis) {                    // Okubo-Weiss: 0 and the powers of ten either side of it that fit
    const at = [[Colors.legendPlace(pal, lo, hi, 0), '0 s⁻²']];
    for (let e = Math.floor(Math.log10(-lo) + 1e-9), n = 0; n < 12; e--, n++) {
      for (const sgn of hi > 0 ? [-1, 1] : [-1]) {
        const q = Colors.legendPlace(pal, lo, hi, sgn * 10 ** e);
        if (at.every(a => Math.abs(a[0] - q) > 0.125)) at.push([q, (sgn < 0 ? '−' : '') + '10' + Colors.sup(e)]);
      }
    }
    for (const [q, s] of at) ticks.push(`<span style="left:${(q * 100).toFixed(1)}%">${s}</span>`);
    $('legendTicks').innerHTML = ticks.join('');
    return;
  }
  if (pal.marks) {
    for (const v of pal.marks) ticks.push(`<span style="left:${(Colors.legendPlace(pal, lo, hi, v) * 100).toFixed(1)}%">${v}</span>`);
    $('legendTicks').innerHTML = ticks.join('');
    return;
  }
  const label = fam === 'rain' ? v => Colors.rainMm(v) + (v === hi ? ' mm' : '') : v => +v.toFixed(3);
  for (let v = lo; v <= hi + 1e-9; v += step) ticks.push(`<span style="left:${((v - lo) / (hi - lo) * 100).toFixed(1)}%">${label(v)}</span>`);
  $('legendTicks').innerHTML = ticks.join('');
}

// ------------------------------------------------------------------ overlays
// the patches and nests as they are now, or, stepping back through the run, where they were in the frame shown
function shownBoxes(run) {
  const fr = !S.live && S.frames.length ? S.frames[S.frameIdx < 0 ? S.frames.length - 1 : Math.min(S.frameIdx, S.frames.length - 1)] : null;
  return { patches: ((fr || run || {}).patches) || [], nests: ((fr || run || {}).nests) || [], past: !!fr };
}

// the tornado zooms the same way, each with its track up to that frame: the running zoom's own, else (it is gone, or its
// track no longer goes that far back) where the frames had it
function shownZooms(run) {
  const now = run && !S.detached ? (run.tornadoes || (run.tornado ? [run.tornado] : [])) : [];
  if (S.live || !S.frames.length) return now;
  const k = S.frameIdx < 0 ? S.frames.length - 1 : Math.min(S.frameIdx, S.frames.length - 1), fr = S.frames[k];
  return (fr.zooms || []).map(z => {
    const own = now.find(q => q.id === z.id);
    let track = ((own && own.track) || []).filter(p => p[0] <= fr.t + 1);
    if (track.length < 2) {
      track = [];
      for (const f of S.frames.slice(0, k + 1)) {
        const q = (f.zooms || []).find(o => o.id === z.id);
        if (q) track.push([f.t, q.found ? q.found.x : q.x, q.found ? q.found.y : q.y]);
      }
    }
    return { ...z, track, past: true };
  });
}

function drawOverlay(g, m) {
  const run = S.run;
  if (!S.setup) return;
  // the simulated weather (synoptic mode), then fronts and air masses, under everything else
  g.save(); Syn.draw(g, m); g.restore();
  g.save(); Fronts.draw(g, m); g.restore();
  // the automatic warnings in force (warnings_auto.py), NWS colours in a black casing
  if ($('showWarnings').checked && run && run.warnings) drawWarnings(g, m, run.warnings);
  drawBrushes(g, m);
  drawPockets(g, m);
  drawDomainShape(g, m);
  // the storm firing area: orange dashes
  const fa = (runActive() && S.run.settings && S.run.settings.fire_area) || S.setup.fire_area;
  if (fa) {
    const [ax, ay] = m.toScreen(fa[0] / 1000, fa[1] / 1000), [bx, by] = m.toScreen(fa[2] / 1000, fa[3] / 1000);
    g.save(); g.strokeStyle = 'rgba(249,115,22,.9)'; g.lineWidth = 2; g.setLineDash([10, 6]);
    g.strokeRect(Math.min(ax, bx), Math.min(ay, by), Math.abs(bx - ax), Math.abs(by - ay));
    g.fillStyle = 'rgba(249,115,22,.95)'; g.font = '11px Segoe UI';
    g.fillText('storm firing area', Math.min(ax, bx) + 4, Math.min(ay, by) + 14); g.restore();
  }
  // patches
  const was = shownBoxes(run);
  if ($('showPatches').checked && run && run.patches && !S.detached) {
    g.strokeStyle = 'rgba(120,180,255,.55)'; g.setLineDash([6, 5]); g.lineWidth = 1;
    g.font = '11px Segoe UI'; g.fillStyle = 'rgba(160,200,255,.8)';
    for (const p of was.patches) {
      const [a, b] = m.toScreen(p.x0 / 1000, p.y1 / 1000), [c, d] = m.toScreen(p.x1 / 1000, p.y0 / 1000);
      g.strokeRect(a, b, c - a, d - b);
      const held = p.held < 0 ? '  · locked' : p.held > 0 ? `  · held ${Math.ceil(p.held / 60)} min` : '';
      g.fillText(`${run.fixed_cells ? 'domain' : 'patch ' + p.id}  ${p.nx}×${p.ny}${held}`, a + 4, b + 13);
    }
    // refinement nests: solid, with their spacing
    // (white: the warnings' yellow, red and moccasin sit on the same storms)
    g.strokeStyle = 'rgba(255,255,255,.85)'; g.setLineDash([]); g.lineWidth = 1.5; g.fillStyle = 'rgba(255,255,255,.9)';
    for (const p of was.nests) {
      const [a, b] = m.toScreen(p.x0 / 1000, p.y1 / 1000), [c, d] = m.toScreen(p.x1 / 1000, p.y0 / 1000);
      g.strokeRect(a, b, c - a, d - b);
      g.fillText(`nest ${p.id}  ${fmtM(p.dx)} m${p.hand ? ' (yours)' : ''}`, a + 4, b + 13);
    }
    // a patch or nest being dragged with the Move tool
    if (S.moveGhost) {
      const q = S.moveGhost, [a, b] = m.toScreen(q.x0, q.y1), [c, d] = m.toScreen(q.x1, q.y0);
      g.save(); g.strokeStyle = '#f2b84b'; g.lineWidth = 2; g.setLineDash([8, 4]);
      g.fillStyle = 'rgba(242,184,75,.08)'; g.fillRect(a, b, c - a, d - b); g.strokeRect(a, b, c - a, d - b);
      g.fillStyle = '#f2b84b'; g.font = '12px Segoe UI'; g.fillText(q.label, a + 4, b - 5); g.restore();
    }
    g.strokeStyle = 'rgba(120,180,255,.55)'; g.setLineDash([6, 5]); g.lineWidth = 1; g.fillStyle = 'rgba(160,200,255,.8)';
    // a fixed-size domain: where new storms can start
    const sa = runActive() && !was.past && run.start_area;
    if (sa && sa[2] > sa[0] && sa[3] > sa[1]) {
      const [a, b] = m.toScreen(sa[0] / 1000, sa[3] / 1000), [c, d] = m.toScreen(sa[2] / 1000, sa[1] / 1000);
      g.strokeStyle = 'rgba(120,180,255,.3)'; g.setLineDash([2, 4]);
      g.strokeRect(a, b, c - a, d - b);
    }
    g.setLineDash([]);
  }
  // OutbreakLab mode: the square where warm-sector storms can form
  const ao = autoCfg();
  if (ao.on) {
    const h = ao.area_km / 2, [a, b] = m.toScreen(-h, h), [c, d] = m.toScreen(h, -h);
    g.strokeStyle = 'rgba(255,190,90,.6)'; g.setLineDash([10, 6]); g.lineWidth = 1.2;
    g.strokeRect(a, b, c - a, d - b); g.setLineDash([]);
    g.font = '11px Segoe UI'; g.fillStyle = 'rgba(255,200,120,.85)';
    g.fillText('OutbreakLab mode: storms form in the warm sector here', a + 4, d - 6);
  }
  // cities
  if (m.scale > 1.5) {
    g.font = '11px Segoe UI'; g.fillStyle = 'rgba(220,226,235,.75)';
    const minpop = m.scale > 6 ? 5000 : m.scale > 3 ? 25000 : 100000;
    for (const c of S.cities) {
      if (c.pop < minpop) continue;
      const [x, y] = m.toScreen(c.x, c.y);
      if (x < -50 || y < -20 || x > m.W + 50 || y > m.H + 20) continue;
      g.fillRect(x - 1.5, y - 1.5, 3, 3); g.fillText(c.name, x + 4, y - 3);
    }
  }
  if (S.tool === 'sndsite') drawStations(g, m);
  // radar sites while choosing
  if (S.tool === 'radar') {
    const want = +$('radarKind').value;
    g.fillStyle = want === 3 ? '#f2913a' : want === 4 ? '#9b6cf2' : '#4aa3ff'; g.font = '10px Segoe UI';
    for (const s of S.sites) {
      if (!siteOfKind(s, want)) continue;
      const [x, y] = m.toScreen(s.x, s.y);
      g.beginPath(); g.arc(x, y, 3, 0, 7); g.fill(); g.fillText(s.icao, x + 5, y + 3);
    }
  }
  if ($('showTorTracks').checked && run && run.tornado_tracks && !S.detached) drawTornadoTracks(g, m, run.tornado_tracks);
  // radars, storm starts and zones: the run's while it runs, else the setup's (what the next run gets)
  const live = runActive() ? run : null;
  const radars = live ? live.radars : S.setup.radars.map(r => {
    if (r.kind === 'dow') return r.x !== undefined ? r : null;             // parked where it was clicked
    const s = S.sites.find(q => q.icao === r.icao); return s ? { ...r, x: s.x * 1000, y: s.y * 1000 } : null;
  }).filter(Boolean);
  for (const r of radars) {
    const [x, y] = m.toScreen(r.x / 1000, r.y / 1000);
    const dow = r.kind === 'dow';
    g.strokeStyle = r.icao === S.radar ? '#ffffff' : dow ? '#f2b84b' : '#9fc3ff'; g.lineWidth = 1.5;
    if (dow) { g.strokeRect(x - 5, y - 4, 10, 8); } else { g.beginPath(); g.arc(x, y, 5, 0, 7); g.stroke(); }
    g.fillStyle = '#fff'; g.font = 'bold 11px Segoe UI'; g.fillText(r.icao, x + 7, y - 6);
    g.strokeStyle = dow ? 'rgba(242,184,75,.35)' : 'rgba(160,190,230,.25)'; g.lineWidth = 1;
    for (const rk of dow ? [30, 60] : [100, 230]) { g.beginPath(); g.arc(x, y, rk * m.scale, 0, 7); g.stroke(); }
  }
  // storm starts (not the latch pushes, nor the seed vortices: the cyclones draw their own L)
  const starts = live && live.starts ? live.starts.filter(s => s.why !== 'latch' && s.why !== 'thermal' && s.kind !== 'vortex') : S.setup.storms;
  for (const s of $('showStarts').checked ? starts : []) {
    const [x, y] = m.toScreen(s.x / 1000, s.y / 1000);
    g.strokeStyle = '#f2b84b'; g.lineWidth = 1.5;
    g.beginPath(); g.moveTo(x - 6, y); g.lineTo(x + 6, y); g.moveTo(x, y - 6); g.lineTo(x, y + 6); g.stroke();
    if (s.waiting) { g.fillStyle = '#f2b84b'; g.font = '11px Segoe UI'; g.fillText('waiting for GPU memory', x + 8, y + 14); }
    if (s.vx !== undefined && (s.vx || s.vy)) {
      const L = 15 * 60 / 1000 * m.scale;
      g.beginPath(); g.moveTo(x, y); g.lineTo(x + s.vx * L, y - s.vy * L); g.stroke();
    }
  }
  // zones
  const zones = live && live.zones ? live.zones : S.setup.zones;
  g.strokeStyle = 'rgba(242,184,75,.7)'; g.setLineDash([4, 4]);
  for (const z of zones) {
    const [a, b] = m.toScreen(z.x0 / 1000, z.y1 / 1000), [c, d] = m.toScreen(z.x1 / 1000, z.y0 / 1000);
    g.strokeRect(a, b, c - a, d - b);
  }
  g.setLineDash([]);
  // nudger cells: each one's planned path, from its start to where it meets the storm; while a storm
  // is being picked, the storms' deep updrafts (interactions.Tracks)
  if (live) {
    for (const n of $('showStarts').checked ? live.nudgers || [] : []) {
      const [a, b] = m.toScreen(n.start[0] / 1000, n.start[1] / 1000);
      const [c, d] = m.toScreen(n.meet_point[0] / 1000, n.meet_point[1] / 1000);
      const over = ['merged', 'missed', 'no updraft', 'storm gone'].includes(n.status);
      g.strokeStyle = over ? 'rgba(200,160,255,.35)' : 'rgba(200,160,255,.9)'; g.lineWidth = 1.5;
      g.setLineDash([5, 4]); g.beginPath(); g.moveTo(a, b); g.lineTo(c, d); g.stroke(); g.setLineDash([]);
      g.beginPath(); g.arc(c, d, 4, 0, 7); g.stroke();
      g.fillStyle = 'rgba(220,195,255,.9)'; g.font = '11px Segoe UI';
      g.fillText(`nudger #${n.id}: ${n.status}`, a + 6, b + 4);
    }
    if (S.tool === 'nudger') {
      g.font = '10px Segoe UI';
      for (const t of live.tracks || []) {
        const [x, y] = m.toScreen(t.x / 1000, t.y / 1000);
        g.strokeStyle = '#ff9ad5'; g.lineWidth = 1.5;
        g.beginPath(); g.arc(x, y, 3 + Math.min(t.w, 80) / 10, 0, 7); g.stroke();
        g.fillStyle = '#ffd0ea'; g.fillText(`storm ${t.id} · ${t.w.toFixed(0)} m/s`, x + 9, y - 6);
      }
    }
  }
  if (!S.detached) Metar.draw(g, m);
  if ($('showChasers').checked) drawChasers(g, m);
  drawTornadoZoom(g, m, run);
  Vol.drawBox(g, m);
  Trop.draw(g, m);
  g.save(); WildTab.draw(g, m); g.restore();
}

// the tornado zoom (tornado.py): its finest nest's box, the vortex it follows, and the surface pressure minimum's
// track (orange, like the "surface pressure minima" line of a research rendering)
// one "✕ #n" button per zoom while there are several (each removes that one)
// each tornado zoom's own row: its number, its own detail (a menu: that zoom alone, and the speed target's ceiling
// for it) and a remove button
const ZOOM_DETAILS = [['lite', 'Lite ~350 m'], ['medium', 'Medium ~200 m'], ['high', 'High ~110 m'], ['high100', 'High+ 100 m'],
                      ['high83', 'High++ 83 m'], ['ultra67', 'Ultra- 67 m'], ['ultra62', 'Ultra- 62 m'], ['ultra', 'Ultra ~55 m'],
                      ['extreme', 'Extreme ~37 m'], ['pc10', 'PC ~10 m'], ['pc1', 'PC ~1 m']];
function zoomButtons(list) {
  const el = $('tornadoList');
  const key = list.map(z => `${z.id}:${z.detail}:${z.max_detail || ''}:${(+z.size_km || 0).toFixed(2)}:${z.pinned ? 1 : 0}:${z.out || 2}:${z.twin ? 1 : 0}`).join(',');
  if (el.dataset.key === key || el.contains(document.activeElement)) return;
  el.dataset.key = key;
  el.innerHTML = '';
  for (const z of list) {
    const box = document.createElement('span');
    box.className = 'zoomItem';
    box.title = `Tornado zoom #${z.id}: its own detail, a ${(+z.size_km).toFixed(1)} km box` +
      (z.box_max && z.box_max > z.size_km * 1.02 ? ` (put on with ${(+z.box_max).toFixed(1)} km: the speed target made it smaller to keep up, and grows it back when there is room)` : '') +
      (z.max_detail ? ` (the speed target keeps it at or under ${z.max_detail}: picked by hand)` : '');
    if (z.box_max && z.box_max > z.size_km * 1.02) box.classList.add('shrunk');
    if (z.twin) box.title += ' -- holding two vortices (twin tornadoes, or the old and new mesocyclones of a cyclic supercell): its box is sized for both and moves with the storm between them, back to its usual box on the one left when the other is gone';
    if (z.pinned) { box.classList.add('pinned'); box.title += ' -- its detail kept as you set it (the speed target makes everything else give first, then only its box, never past your size; its menu\'s Auto hands it back)'; }
    const lab = document.createElement('b'); lab.textContent = `#${z.id}`;
    const sel = document.createElement('select');
    for (const [v, t] of ZOOM_DETAILS) sel.add(new Option(t, v));
    // Auto: back to the speed target (a detail or box picked here holds the zoom as set: the speed target makes
    // everything else give first, and says so if that is not enough)
    if (z.pinned) sel.add(new Option('Auto (speed target)', 'auto'), 0);
    sel.value = z.detail;
    sel.onchange = async () => {
      if (sel.value === 'auto') {
        try { await api('/api/run/tornado/detail', { detail: 'auto', id: z.id }); } catch (e) { notify(e.message); }
        return;
      }
      const det = sel.value, usual = ZOOM_BOX_USUAL;
      if (!await pcConfirm(det, z.size_km * usual[det] / (usual[z.detail] || 6))) { sel.value = z.detail; return; }
      try { await api('/api/run/tornado/detail', { detail: det, id: z.id }); }
      catch (e) { notify(`Tornado zoom #${z.id}: ` + e.message); sel.value = z.detail; }
    };
    // its own box (km a side, its finest grid's): resized where it is, keeping what it resolved; the speed target's
    // ceiling for it from now on
    const km = document.createElement('input');
    km.type = 'number'; km.min = '0.2'; km.max = '60'; km.step = '0.5'; km.className = 'zoomKm';
    km.value = (+z.size_km).toFixed(1);
    km.title = `Tornado zoom #${z.id}'s box, km a side (its finest grid): change it to resize this zoom where it is, ` +
      'keeping what it resolved. A bigger box costs about the square of its side (a 10 km Ultra box ~2.8x a 6 km one) ' +
      'and needs GPU memory; the speed target never grows it past what you set here, but may make it smaller to keep up';
    km.onchange = async () => {
      const v = +km.value;
      if (!(v > 0)) { km.value = (+z.size_km).toFixed(1); return; }
      try { await api('/api/run/tornado/box', { id: z.id, size_km: v }); }
      catch (e) { notify(`Tornado zoom #${z.id}: ` + e.message); km.value = (+z.size_km).toFixed(1); }
    };
    const kmLab = document.createElement('span'); kmLab.className = 'zoomKmUnit'; kmLab.textContent = 'km';
    // its outer boxes: each this many times the side of the one inside it (1.5-3; 2 usual). Smaller is cheaper (the
    // speed target draws them in first, before the finest box or the detail); bigger feeds the finest box from
    // farther out
    const out = document.createElement('input');
    out.type = 'number'; out.min = '1.5'; out.max = '3'; out.step = '0.25'; out.className = 'zoomKm zoomOut';
    out.value = (+(z.out || 2)).toFixed(2);
    out.title = `Tornado zoom #${z.id}'s outer boxes: each this many times the side of the one inside it (1.5-3, ` +
      'usually 2). The finest box and its detail stay as they are. Smaller is cheaper (at x1.5 a 55 m Ultra zoom costs ' +
      'about 13 % less; the speed target draws them in first when it must, before the box or the detail); bigger ' +
      'feeds the finest box from farther out. The speed target never lets them out past what you set here' +
      (z.out_max && z.out < z.out_max - 0.01 ? ` (now drawn in from x${(+z.out_max).toFixed(2)} to keep up)` : '');
    if (z.out_max && z.out < z.out_max - 0.01) box.classList.add('shrunk');
    out.onchange = async () => {
      const v = +out.value;
      if (!(v >= 1.5 && v <= 3)) { out.value = (+(z.out || 2)).toFixed(2); return; }
      try { await api('/api/run/tornado/outer', { id: z.id, out: v }); }
      catch (e) { notify(`Tornado zoom #${z.id}: ` + e.message); out.value = (+(z.out || 2)).toFixed(2); }
    };
    const outLab = document.createElement('span'); outLab.className = 'zoomKmUnit'; outLab.textContent = '× out';
    const x = document.createElement('button');
    x.className = 'tool'; x.innerHTML = ico('x'); x.title = `Remove tornado zoom #${z.id} (the others carry on)`;
    x.onclick = async () => { try { await api('/api/run/tornado/remove', { id: z.id }); } catch (e) { notify(e.message); } };
    function field(control, unit) {
      const pair = document.createElement('span');
      pair.className = 'zoomField';
      pair.append(control, unit);
      return pair;
    }
    sel.setAttribute('aria-label', 'Tornado '+z.id+' detail');
    km.setAttribute('aria-label', 'Tornado '+z.id+' box size in km');
    out.setAttribute('aria-label', 'Tornado '+z.id+' outer grid multiplier');
    x.setAttribute('aria-label', 'Remove tornado zoom '+z.id);
    box.append(lab, sel, field(km, kmLab), field(out, outLab), x);
    el.appendChild(box);
  }
}
// the speed target (speedgov.py): its settings, sent live to a running run; its state on the status line
function speedTargetAsk() {
  return { on: $('stOn').checked, speed: +$('stSpeed').value || 1, max_detail: $('stMaxDetail').value || 'ultra',
           min_detail: $('stMinDetail').value || 'medium',
           storms: Math.max(0, Math.min(40, Math.round(+$('stStorms').value || 0))), max_zooms: 4, regrid: $('stRegrid').checked };
}
// real-time chase (dynamic time scaling): the speed target at 1x, in its real-time mode (sim.py "realtime")
function realtimeAsk() {
  return { on: $('rtOn').checked, paced: $('rtMode').value === 'paced', fast: +$('rtFast').value || 16 };
}
async function sendRealtime() {
  if (!S.setup) return;
  const on = $('rtOn').checked;
  S.setup.realtime_chase = realtimeAsk();
  if (on) {
    $('stOn').checked = true; $('stSpeed').value = '1';
    S.setup.speed_target = speedTargetAsk();
    S.setup.speed_limit = 1; $('speed').value = '1';
    if ($('speedCustom')) $('speedCustom').classList.add('hidden');
  }
  if (runActive()) { try { await api('/api/run/realtime', S.setup.realtime_chase); } catch (e) { notify('Real-time chase: ' + e.message); } }
}
// GPU usage (engine.GPU_MODES): maximum unless this PC's chase page is open
async function sendGpu() {
  if (!S.setup) return;
  S.setup.gpu = { max: $('gpuMax').checked };
  if (runActive()) { try { await api('/api/run/gpu', S.setup.gpu); } catch (e) { notify('GPU usage: ' + e.message); } }
}
// the run-ahead buffer in chase mode (runahead.py)
async function sendRunAhead() {
  if (!S.setup) return;
  S.setup.run_ahead = { on: $('raOn').checked, lead: +$('raLead').value || 30 };
  if (runActive()) { try { await api('/api/run/run_ahead', S.setup.run_ahead); } catch (e) { notify('Run ahead: ' + e.message); } }
}
async function sendSpeedTarget() {
  if (!S.setup) return;
  if ($('rtOn').checked && (!$('stOn').checked || +$('stSpeed').value !== 1)) {   // another speed: not real time
    $('rtOn').checked = false;
    S.setup.realtime_chase = realtimeAsk();
  }
  S.setup.speed_target = speedTargetAsk();
  if (S.setup.speed_target.on) {              // it caps the run at its speed
    S.setup.speed_limit = S.setup.speed_target.speed;
    const v = String(S.setup.speed_limit);
    $('speed').value = [...$('speed').options].some(o => o.value === v) ? v : 'custom';
    if ($('speed').value === 'custom' && $('speedCustom')) { $('speedCustom').value = v; $('speedCustom').classList.remove('hidden'); }
  }
  if (runActive()) { try { await api('/api/run/speed_target', S.setup.speed_target); } catch (e) { notify('Speed target: ' + e.message); } }
}
function showSpeedTarget(run) {
  const el = $('stStatus'), t = run && run.speed_target, ga = run && run.grid_auto;
  // the run's own target and ceiling on the controls (the speed cap and a zoom detail picked by hand move them)
  if (t) {
    const sp = String(t.target);
    if (document.activeElement !== $('stSpeed') && $('stSpeed').value !== sp) {
      if (![...$('stSpeed').options].some(o => o.value === sp)) $('stSpeed').add(new Option(`${t.target}×`, sp));
      $('stSpeed').value = sp;
      if (S.setup && S.setup.speed_target) S.setup.speed_target.speed = t.target;
    }
    if (t.max_detail && document.activeElement !== $('stMaxDetail') && $('stMaxDetail').value !== t.max_detail) {
      $('stMaxDetail').value = t.max_detail;
      if (S.setup && S.setup.speed_target) S.setup.speed_target.max_detail = t.max_detail;
    }
  }
  const rt = run && run.realtime;
  if (rt && document.activeElement !== $('rtOn') && $('rtOn').checked !== !!rt.on) {
    $('rtOn').checked = !!rt.on;
    if (S.setup) S.setup.realtime_chase = realtimeAsk();
  }
  if (rt && rt.on && document.activeElement !== $('rtMode') && $('rtMode').value !== (rt.paced ? 'paced' : 'realtime')) {
    $('rtMode').value = rt.paced ? 'paced' : 'realtime';
    if (S.setup) S.setup.realtime_chase = realtimeAsk();
  }
  const parts = [];
  if (rt && rt.on && rt.paced) parts.push(`Storm-paced: ${rt.paced.stage}${rt.paced.storm !== null && rt.paced.storm !== undefined ? ` (storm #${rt.paced.storm})` : ''}, capped at ${rt.paced.pace}×`);
  if (rt && rt.on) parts.push(`Real-time chase: the model at ${(rt.speed || 0).toFixed(2)}× real time`
    + (rt.lag_s >= 1 ? `, ${rt.lag_s.toFixed(0)} s behind (catching up)` : '')
    + (rt.capacity ? `, could run ${rt.capacity.toFixed(2)}×` : '')
    + (rt.fields_every > 20.5 ? `, radar fields every ${rt.fields_every.toFixed(0)} s` : ''));
  if (ga) parts.push(`Grid auto: ${ga.grid} (predicted ${ga.speed}× on its own for ${ga.planned_for})`);
  if (run && run.grid_dx) parts.push(`grid now ${fmtM(run.grid_dx)} m` + (run.domain_scale && run.domain_scale < 0.999 ? `, patches' margins ×${run.domain_scale.toFixed(2)}` : ''));
  if (t && t.at_limit && t.limit_note) parts.unshift(`⚠ ${t.limit_note}`);   // (at its fastest, short of the target)
  if (t) parts.push(`Now ${t.status}${t.detail ? ` · zooms at ${t.detail}, on up to ${Math.max(0, t.allowed)} storm${t.allowed === 1 ? '' : 's'}` : ''}`);
  el.textContent = parts.join(' — ');
  el.classList.toggle('hidden', !parts.length);
  el.classList.toggle('warn', !!(t && t.at_limit));
  // the last profile (profiler.py): where each model step's time went
  const po = $('profileOut'), pr = run && run.profile;
  if (po) {
    if (run && run.profiling) po.textContent = 'Profiling… (60 s of wall time)';
    else if (pr) po.textContent = `Last profile: ${pr.speed}× real time, ${pr.steps} steps of ${pr.dt} s on ${pr.device}: ` +
      pr.parts.slice(0, 10).map(q => `${q.part.replace(/^(sim|step)\//, '')} ${Math.round(q.ms_per_step)} ms (${Math.round(q.share * 100)} %` + (q.python_share !== undefined ? `, ${Math.round(q.python_share * 100)} % Python)` : ')')).join(' · ') +
      (pr.file ? ` — saved to ${pr.file.split(/[\\/]/).pop()}` : '');
    po.classList.toggle('hidden', !(run && (run.profiling || pr)));
    $('profileRun').disabled = !!(run && run.profiling);
  }
}

function drawTornadoZoom(g, m, run) {
  showSpeedTarget(run);
  const list = run && !S.detached ? (run.tornadoes || (run.tornado ? [run.tornado] : [])) : [];
  zoomButtons(list);
  // the nest levels' time a model step (nest.Nests._timing) on the overlap switch's tooltip
  const ol = $('overlapLabel'), nm = run && run.nest_ms;
  if (ol.dataset.tip === undefined) ol.dataset.tip = Tips.of(ol);
  ol.title = (nm && Object.keys(nm).length ? 'Now: ' + Object.entries(nm).sort().map(([k, v]) =>
    `${k} (${fmtM(v.dx)} m) ${v.nests} nest${v.nests === 1 ? '' : 's'} ${Math.round(v.ms)} ms/step`).join(', ') + '\n\n' : '') + ol.dataset.tip;
  setHTML('tornadoRemove', ico('x') + (list.length > 1 ? ' zooms' : ' zoom'));
  showZoomState(run, list[0] || null);
  const shown = shownZooms(run);
  for (const z of [...shown].reverse()) drawOneZoom(g, m, z, shown.length);      // (the first, the 3-D view's, on top)
  // a zoom just put on or moved: its box drawn where it is going until the run shows it there (or 30 s)
  const pd = shownBoxes(run).past ? null : S.zoomPending;
  if (pd) {
    const there = list.some(z => z.box && (pd.id == null || z.id === pd.id) &&
      Math.hypot((z.box[0] + z.box[2]) / 2000 - pd.x, (z.box[1] + z.box[3]) / 2000 - pd.y) < Math.max(0.35 * pd.size, 0.3));
    if (there || performance.now() - pd.at > 30000) S.zoomPending = null;
    else {
      const [a, b] = m.toScreen(pd.x - pd.size / 2, pd.y + pd.size / 2), s = pd.size * m.scale;
      g.save(); g.strokeStyle = '#ffb02e'; g.lineWidth = 1.5; g.setLineDash([6, 4]);
      g.lineDashOffset = -(performance.now() / 60) % 10;
      g.strokeRect(a, b, s, s); g.setLineDash([]);
      g.font = '11px Segoe UI'; g.fillStyle = '#ffd38a'; g.fillText(pd.label, a + 4, b - 5); g.restore();
      requestAnimationFrame(() => map.redraw());
    }
  }
}
// the zoom tools' own state: of the run as it is now, whatever frame is shown
function showZoomState(run, tz) {
  // the auto zoom's state on its toggle: what it is doing (sim._auto_zoom_step)
  const az = run && run.auto_zoom;
  $('tornadoAutoLabel').classList.toggle('active', !!(az && az.on && az.mine));
  const lab = $('tornadoAutoLabel');
  if (lab.dataset.tip === undefined) lab.dataset.tip = Tips.of(lab);
  lab.title = (az && az.on && az.status ? `Now: ${az.status}

` : '') + lab.dataset.tip;
  const azn = az && az.zooms ? Object.keys(az.zooms).length : 0;
  $('tornadoAutoLabel').lastChild.textContent = az && az.on && az.mine
    ? (azn > 1 ? ` Auto zoom (${azn} storms)` : ` Auto zoom (storm #${az.storm})`) : ' Auto zoom';
  $('toolAuto').classList.toggle('active', lab.classList.contains('active'));
  $('toolAuto').setAttribute('aria-pressed', $('tornadoAuto').checked);
  $('toolAuto').title = lab.title;
  $('tornadoView').classList.toggle('hidden', !tz);
  $('tornadoRemove').classList.toggle('hidden', !tz);
  $('zoomRun').classList.toggle('hidden', !tz);       // (the running zooms' group: only while there are some)
}
function drawOneZoom(g, m, tz, count) {
  g.save();
  const tr = tz.track || [];
  if (tr.length > 1) {
    g.strokeStyle = 'rgba(0,0,0,.6)'; g.lineWidth = 4; g.beginPath();
    tr.forEach((p, i) => { const [a, b] = m.toScreen(p[1] / 1000, p[2] / 1000); i ? g.lineTo(a, b) : g.moveTo(a, b); });
    g.stroke();
    g.strokeStyle = '#ff8a1e'; g.lineWidth = 2; g.stroke();
  }
  if (tz.box) {
    const [a, b] = m.toScreen(tz.box[0] / 1000, tz.box[3] / 1000), [c, d] = m.toScreen(tz.box[2] / 1000, tz.box[1] / 1000);
    g.strokeStyle = '#ffb02e'; g.lineWidth = 1.5; g.strokeRect(a, b, c - a, d - b);
    g.font = '11px Segoe UI'; g.fillStyle = '#ffd38a';
    const f = tz.found;
    g.fillText(`tornado zoom${count > 1 ? ' #' + tz.id : ''} ${fmtM(tz.dx)} m` + (tz.dz0 ? ` (${fmtM(tz.dz0)} m lowest layer)` : '') +
      (f ? ` · ${(f.dp).toFixed(0)} hPa · ${Math.round(f.vmax)} m/s` : ''), a + 4, b - 5);
  } else {
    const [a, b] = m.toScreen(tz.x / 1000, tz.y / 1000);
    g.fillStyle = '#ffd38a'; g.font = '11px Segoe UI';
    g.fillText(`tornado zoom${count > 1 ? ' #' + tz.id : ''}: ${tz.waiting || 'placing…'}`, a + 8, b);
  }
  const [x, y] = m.toScreen(tz.x / 1000, tz.y / 1000);
  g.strokeStyle = '#ffb02e'; g.lineWidth = 1.5;
  g.beginPath(); g.moveTo(x - 6, y); g.lineTo(x + 6, y); g.moveTo(x, y - 6); g.lineTo(x, y + 6); g.stroke();
  if (tz.box && !tz.past) {                      // its handle: drag it to move the zoom (zoomGrab)
    g.fillStyle = 'rgba(255,176,46,.18)'; g.beginPath(); g.arc(x, y, 9, 0, 2 * Math.PI); g.fill(); g.stroke();
  }
  g.restore();
}

// tornado tracks (Simulation.tornado_tracks): each path colored by its estimated EF rating along it, up to
// the frame on screen when replaying; smoothed again on screen (Chaikin corner cutting) so it reads as a path
const EF_COLORS = ['#7fdcff', '#3ccf7a', '#f5d33a', '#f2913a', '#e8413c', '#c13ae8'];
function chaikin(p, n) {
  for (let k = 0; k < n && p.length > 2; k++) {
    const q = [p[0]];
    for (let i = 0; i < p.length - 1; i++) {
      const [x0, y0, e0] = p[i], [x1, y1, e1] = p[i + 1];
      q.push([0.75 * x0 + 0.25 * x1, 0.75 * y0 + 0.25 * y1, e0], [0.25 * x0 + 0.75 * x1, 0.25 * y0 + 0.75 * y1, e1]);
    }
    q.push(p[p.length - 1]);
    p = q;
  }
  return p;
}
function drawTornadoTracks(g, m, tracks) {
  const fr = S.frames.length ? S.frames[S.frameIdx < 0 ? S.frames.length - 1 : Math.min(S.frameIdx, S.frames.length - 1)] : null;
  const tNow = fr && !S.live ? fr.t : Infinity;
  g.save(); g.lineCap = 'round'; g.lineJoin = 'round';
  for (const tr of tracks) {
    const pts = tr.pts.filter(p => p[0] <= tNow + 1);
    if (pts.length < 2) continue;
    const scr = chaikin(pts.map(p => { const [x, y] = m.toScreen(p[1] / 1000, p[2] / 1000); return [x, y, Math.max(p[3], 0)]; }), 3);
    // a dark casing, then each piece in its EF color and width
    g.strokeStyle = 'rgba(0,0,0,.55)';
    g.lineWidth = 4 + 1.2 * Math.max(...scr.map(p => p[2]));
    g.beginPath(); g.moveTo(scr[0][0], scr[0][1]); for (const p of scr) g.lineTo(p[0], p[1]); g.stroke();
    for (let i = 0; i < scr.length - 1; i++) {
      const ef = Math.round(scr[i][2]);
      g.strokeStyle = EF_COLORS[ef]; g.lineWidth = 2 + 1.2 * ef;
      g.beginPath(); g.moveTo(scr[i][0], scr[i][1]); g.lineTo(scr[i + 1][0], scr[i + 1][1]); g.stroke();
    }
    const efMax = Math.max(...pts.map(p => p[3]));
    const [sx, sy] = scr[0], [ex, ey] = scr[scr.length - 1];
    g.fillStyle = '#fff'; g.beginPath(); g.arc(sx, sy, 3, 0, 7); g.fill();
    if (tr.active && tNow === Infinity) { g.strokeStyle = '#fff'; g.lineWidth = 2; g.beginPath(); g.arc(ex, ey, 6, 0, 7); g.stroke(); }
    const label = `T${tr.id} EF${efMax} (est.)`;
    g.font = '600 11px Inter, Segoe UI, sans-serif';
    const w = g.measureText(label).width;
    g.fillStyle = 'rgba(10,14,20,.8)'; g.fillRect(ex + 8, ey - 16, w + 10, 17);
    g.fillStyle = EF_COLORS[Math.max(efMax, 0)]; g.fillText(label, ex + 13, ey - 4);
  }
  g.restore();
}

// a nudger cell from the Storms tab (sim._send_nudger / _plan_nudger)
function nudgerForm() {
  const num = (id, lo, hi, d) => { const v = parseFloat($(id).value); return isFinite(v) ? Math.min(hi, Math.max(lo, v)) : d; };
  return { motion: $('ndMotion').value, lead_min: num('ndLead', 10, 60, 20), aim_km: num('ndAim', -40, 40, 0),
           strength: num('ndStrength', 3, 20, 8), radius_km: num('ndRadius', 3, 15, 6) };
}

// a storm start from the Place-a-cell form, at (x, y) m. Tendency nudging (Flournoy & Rasmussen 2023) sends its
// peak heating S0 (K/s) as the strength, and when it peaks and ends (min)
function stormForm(x, y) {
  const num = (id, lo, hi, d) => { const v = parseFloat($(id).value); return isFinite(v) ? Math.min(hi, Math.max(lo, v)) : d; };
  const kind = $('stormKind').value;
  const st = { x, y, kind, motion: $('stormMotion').value,
               strength: +$('stormStrength').value, radius: +$('stormRadius').value * 1000 };
  if (kind === 'tendency') {
    st.strength = num('stormS0', 0.005, 0.05, 0.018);
    st.peak_min = num('stormPeak', 1, 240, 60);
    st.end_min = Math.max(num('stormEnd', 2, 300, 80), st.peak_min + 1);
  }
  return st;
}

// the Place-a-cell form for the chosen start kind: tendency nudging has its own heating inputs, in place of Strength
function showStormKind() {
  const tend = $('stormKind').value === 'tendency';
  $('stormTendRow').style.display = tend ? '' : 'none';
  $('stormStrengthLbl').style.display = tend ? 'none' : '';
  const r = $('stormRadius');
  if (tend && +r.value === 10) r.value = 5;              // the paper's 5 km, while the radius is still the push default
  else if (!tend && +r.value === 5) r.value = 10;
}

// the Move tool: what is under (x, y) km -- a nest (the smallest first, they sit inside patches), else a patch
function moveHit(x, y) {
  const run = runActive() ? S.run : null;
  if (!run || shownBoxes(run).past) return null;              // (the outlines shown are a past frame's)
  const inside = p => x * 1000 >= p.x0 && x * 1000 <= p.x1 && y * 1000 >= p.y0 && y * 1000 <= p.y1;
  const nests = (run.nests || []).filter(n => inside(n) && !n.pinned)          // the tornado zoom's follow its vortex
    .sort((a, b) => (a.x1 - a.x0) - (b.x1 - b.x0));
  if (nests.length) return { kind: 'nest', p: nests[0] };
  const p = (run.patches || []).find(inside);
  return p ? { kind: 'patch', p } : null;
}

// dragging one: its outline follows the mouse (S.moveGhost, drawn by drawOverlay), dropped where it is let go;
// let go without moving: a click (a nest added on the storm there)
function moveGrab(x, y) {
  const hit = moveHit(x, y);
  if (!hit) return null;
  const p = hit.p, w = (p.x1 - p.x0) / 1000, h = (p.y1 - p.y0) / 1000;
  const cx = (p.x0 + p.x1) / 2000, cy = (p.y0 + p.y1) / 2000;
  let moved = false, shift = false;
  const at = (a, b) => ({ x: cx + a - x, y: cy + b - y });
  const onKey = e => { shift = e.shiftKey; };
  window.addEventListener('keydown', onKey); window.addEventListener('keyup', onKey);
  return {
    move(a, b) {
      if (Math.hypot(a - x, b - y) * map.scale > 4) moved = true;
      const c = at(a, b);
      S.moveGhost = { x0: c.x - w / 2, y0: c.y - h / 2, x1: c.x + w / 2, y1: c.y + h / 2,
        label: `${hit.kind} ${p.id}` + (hit.kind === 'patch' ? (shift ? ': lock here' : ': hold here 15 min') : '') };
      map.redraw();
    },
    async end(a, b) {
      window.removeEventListener('keydown', onKey); window.removeEventListener('keyup', onKey);
      S.moveGhost = null; map.redraw();
      if (!moved) { await addNestAt(x, y); return; }
      const c = at(a, b);
      try {
        if (hit.kind === 'nest') S.nestAsked = ((S.run && S.run.nest_refused) || { n: 0 }).n;
        if (hit.kind === 'nest') await api('/api/run/nest/move', { id: p.id, x: c.x, y: c.y });
        else await api('/api/run/patch/move', { id: p.id, x: c.x, y: c.y, lock: shift });
      } catch (e) { notify('Move: ' + e.message); }
    },
  };
}

async function addNestAt(x, y) {
  const run = runActive() ? S.run : null;
  if (!run) { notify('Moving patches and nests works on a running model.'); return; }
  S.nestAsked = (run.nest_refused || { n: 0 }).n;            // (a refusal after this one is the answer to it)
  try { await api('/api/run/nest/add', { x, y }); } catch (e) { notify('Nest: ' + e.message); }
}

// why a nest added or moved from this page could not be: the run answers at its next step
function tellRefusal(st) {
  const r = st.nest_refused;
  if (S.nestAsked === undefined || !r || r.n <= S.nestAsked) return;
  S.nestAsked = r.n;
  notify(r.text);
}

// the Radar kind menu: 1 WSR-88D, 3 TDWR, 4 the world's other radars (types 4 S band and 5 C band)
const siteOfKind = (s, want) => want === 4 ? (s.type === 4 || s.type === 5) : s.type === want;

// ------------------------------------------------------------------ map tools
function setPop(pop, open) {
  pop.classList.toggle('open', open);
  pop.querySelector('.pop-btn').setAttribute('aria-expanded', open);
}

function setTool(t) {
  S.tool = S.tool === t ? 'pan' : t;
  map.tool = S.tool;
  if (S.tool !== 'front') Fronts.cancelDraft();
  if (S.tool !== 'domshape') S.shapeDraft = null;
  if (S.tool !== 'ruler') map.rulerClear();
  for (const [id, name] of [['toolRuler', 'ruler'], ['toolStorm', 'storm'], ['toolZone', 'zone'], ['toolRadar', 'radar'], ['pickCenter', 'center'],
                            ['toolFront', 'front'], ['toolFire', 'fire'], ['toolBrush', 'brush'], ['ndSend', 'nudger'],
                            ['synSndTool', 'synsnd'], ['synDomainTool', 'fire'], ['toolLow', 'tclow'], ['toolIgnite', 'ignite'], ['toolVolume', 'volume'], ['toolTornado', 'tornado'], ['toolMove', 'move'], ['toolDow', 'dow'], ['toolPocket', 'pocket'], ['toolDomShape', 'domshape'], ['sfMap', 'sndsite']]) {
    $(id).classList.toggle('on', S.tool === name);
  }
  $('zoomPanel').classList.toggle('hidden', S.tool !== 'tornado');
  $('map').classList.toggle('crosshair', S.tool !== 'pan');
  const hints = { storm: 'Click to start a storm', zone: 'Drag a rectangle for random storm starts',
    nudger: 'Click a storm (its updraft is circled) to send a nudger at it',
    radar: 'Click near a radar site to add it', dow: 'Click where the DOW parks',
    center: 'Click the new map center (before launching a run)',
    front: 'Click points along the boundary — double-click or Enter to finish, Esc to cancel',
    fire: 'Drag a rectangle: new storms only fire inside it',
    volume: 'Drag a box around a storm: its 3-D view',
    tornado: 'Drag a small box (2-10 km) around a tornado or the low-level mesocyclone: a ~100 m grid follows it',
    move: 'Drag a patch or a nest to move it (Shift when dropping a patch: lock it there) · click a storm: add a nest on it',
    sndsite: 'Click a green station to pick it for the sounding (Atmosphere tab), Esc to cancel',
    synsnd: 'Click anywhere: the simulated sounding there (Weather tab)',
    ignite: 'Click where to light a fire',
    tclow: 'Click over warm water to place a surface low (Tropics tab settings)',
    brush: 'Hold the mouse and paint: the low-level winds under the stroke change (Atmosphere tab settings)',
    pocket: 'Click the map: the sounding picked in the Atmosphere tab becomes a pocket there',
    domshape: 'Click the corners of the domain\'s outline — double-click or Enter to finish, Esc to cancel',
    ruler: 'Ruler: click points to measure (great-circle distance, bearing from north; snaps onto storm starts, zooms, tornado tracks and chasers) — double-click or Enter to finish, Backspace removes the last point, right-click or Esc clears, R to stop' };
  $('toolhint').textContent = hints[S.tool] || '';
  $('toolhint').classList.toggle('hidden', S.tool === 'pan');
  map.redraw();
}

// what the ruler snaps onto (km): the storm starts, the tornado zooms' vortices, the tornado tracks' ends and the chasers
function rulerTargets() {
  const run = S.run, live = runActive() ? run : null, T = [];
  if (!S.setup) return T;
  const starts = live && live.starts ? live.starts.filter(s => s.why !== 'latch' && s.why !== 'thermal' && s.kind !== 'vortex') : S.setup.storms;
  if ($('showStarts').checked) for (const s of starts || []) T.push([s.x / 1000, s.y / 1000]);
  if (run && !S.detached) {
    for (const z of run.tornadoes || (run.tornado ? [run.tornado] : [])) T.push([z.x / 1000, z.y / 1000]);
    if ($('showTorTracks').checked) for (const tr of run.tornado_tracks || []) {
      const p = tr.pts || [];
      if (p.length) T.push([p[0][1] / 1000, p[0][2] / 1000], [p[p.length - 1][1] / 1000, p[p.length - 1][2] / 1000]);
    }
  }
  if ($('showChasers').checked) for (const p of S.chasers.list) T.push(chaserNow(p));
  return T;
}

// ---------------------------------------------------------------- the chasers (chase mode's players) on the map
// polled from the host (chase.positions, /api/c/players: this PC only) every second while the Chasers box is ticked;
// between polls each car glides on along its velocity (at most 2 s); a click on one centres the map on it, a second
// click keeps following it
S.chasers = { list: [], at: 0, follow: null, busy: false };
async function pollChasers() {
  const C = S.chasers;
  if (C.busy || !$('showChasers').checked) { if (!$('showChasers').checked) C.list = []; return; }
  C.busy = true;
  try {
    const r = await fetch('/api/c/players');
    if (r.ok) { C.list = (await r.json()).players || []; C.at = performance.now(); }
    else C.list = [];
  } catch (e) { C.list = []; }
  C.busy = false;
  if (C.follow !== null) {
    const p = C.list.find(q => q.id === C.follow);
    if (p) map.center(p.x / 1000, p.y / 1000); else C.follow = null;
  }
  map.redraw();
}
function chaserNow(p) {
  const dt = Math.min(2, (performance.now() - S.chasers.at) / 1000);
  return [(p.x + p.v[0] * dt) / 1000, (p.y + p.v[1] * dt) / 1000];
}
function chaserAt(x, y) {
  const r = 12 / map.scale;                      // within ~12 px
  let best = null, bd = r;
  for (const p of S.chasers.list) {
    const [px, py] = chaserNow(p), d = Math.hypot(px - x, py - y);
    if (d < bd) { bd = d; best = p; }
  }
  return best;
}
const CHASER_COMPASS = ['N', 'NNE', 'NE', 'ENE', 'E', 'ESE', 'SE', 'SSE', 'S', 'SSW', 'SW', 'WSW', 'W', 'WNW', 'NW', 'NNW'];
function drawChasers(g, m) {
  const units = 'mph';
  g.save();
  g.font = '600 11px Segoe UI'; g.textBaseline = 'middle';
  let sel = null;
  for (const p of S.chasers.list) {
    const [x, y] = m.toScreen(...chaserNow(p));
    const c = p.color || [220, 60, 60], col = `rgb(${c[0]},${c[1]},${c[2]})`;
    const isPick = S.chasers.pick === p.id || S.chasers.follow === p.id;
    if (isPick) sel = p;
    g.lineWidth = 2; g.strokeStyle = '#000';
    if (p.foot) {
      g.beginPath(); g.arc(x, y, 5, 0, 2 * Math.PI); g.fillStyle = col; g.fill(); g.stroke();
    } else {
      const a = p.heading * Math.PI / 180, s = 9;   // an arrow pointing the way the car goes (screen y runs down)
      const pt = (f, r) => [x + Math.sin(a) * f * s + Math.cos(a) * r * s, y - Math.cos(a) * f * s + Math.sin(a) * r * s];
      g.beginPath();
      g.moveTo(...pt(1.2, 0)); g.lineTo(...pt(-0.8, 0.7)); g.lineTo(...pt(-0.4, 0)); g.lineTo(...pt(-0.8, -0.7)); g.closePath();
      g.fillStyle = col; g.fill(); g.stroke();
    }
    if (isPick) {
      g.strokeStyle = S.chasers.follow === p.id ? '#4fc3ff' : '#fff';
      g.lineWidth = 1.8; g.beginPath(); g.arc(x, y, 14, 0, 2 * Math.PI); g.stroke();
    }
    const sp = units === 'mph' ? p.speed * 2.23694 : p.speed * 3.6;
    const pr = p.probe;
    const wTag = pr && isPick ? ` · Wind ${Math.round(pr.wind * 2.23694)} G ${Math.round(pr.gust * 2.23694)} mph` : '';
    const label = p.name + (p.foot ? ' (on foot)' : p.riding ? ' (passenger)' : map.scale > 4 && sp >= 1 ? ` · ${Math.round(sp)} ${units}` : '') + wTag;
    g.lineWidth = 3; g.strokeStyle = 'rgba(0,0,0,.75)'; g.strokeText(label, x + 12, y);
    g.fillStyle = isPick ? '#9be2ff' : '#fff'; g.fillText(label, x + 12, y);
  }
  if (sel) {
    const pr = sel.probe, c = sel.color || [220, 60, 60];
    const spMph = Math.round(sel.speed * 2.23694), spMs = sel.speed.toFixed(1);
    const lines = [
      `${sel.name}  (${sel.foot ? 'On foot' : sel.riding ? 'Passenger' : (sel.kind || 'suv').toUpperCase()})`,
      `Vehicle: ${spMph} mph (${spMs} m/s) · Hdg ${Math.round(sel.heading)}°`,
    ];
    if (pr) {
      const wMph = Math.round(pr.wind * 2.23694), gMph = Math.round(pr.gust * 2.23694);
      const card = CHASER_COMPASS[Math.round(((pr.dir % 360) + 360) % 360 / 22.5) % 16];
      lines.push(`Probe 10m Wind: ${wMph} mph (${pr.wind.toFixed(1)} m/s) from ${pr.dir}° (${card})`);
      lines.push(`Probe 3s Gust:  ${gMph} mph (${pr.gust.toFixed(1)} m/s)`);
      if (pr.t !== null && pr.t !== undefined) {
        const tf = (pr.t * 9 / 5 + 32).toFixed(1), tdf = pr.td !== null && pr.td !== undefined ? (pr.td * 9 / 5 + 32).toFixed(1) : '–';
        lines.push(`T / Td: ${tf}°F / ${tdf}°F (${pr.t.toFixed(1)}°C / ${pr.td !== null && pr.td !== undefined ? pr.td.toFixed(1) + '°C' : '–'})` + (pr.p ? ` · ${pr.p.toFixed(1)} hPa` : ''));
      }
    } else {
      lines.push('Probe Wind: waiting for model air sample…');
    }
    lines.push(S.chasers.follow === sel.id ? 'Following chaser · click again to stop following' : 'Click chaser again to follow · click map to close');
    g.font = '12px Segoe UI';
    const pad = 10, lh = 17, wBox = Math.max(...lines.map(s => g.measureText(s).width)) + pad * 2 + 8, hBox = lines.length * lh + pad * 2 - 2;
    const bx = 14, by = m.H - hBox - 14;
    g.fillStyle = 'rgba(10, 15, 22, 0.88)';
    g.strokeStyle = `rgb(${c[0]},${c[1]},${c[2]})`;
    g.lineWidth = 1.5;
    g.beginPath();
    if (g.roundRect) g.roundRect(bx, by, wBox, hBox, 8); else g.rect(bx, by, wBox, hBox);
    g.fill(); g.stroke();
    lines.forEach((ln, idx) => {
      g.font = idx === 0 ? '700 12.5px Segoe UI' : idx === lines.length - 1 ? '11px Segoe UI' : '600 12px Segoe UI';
      g.fillStyle = idx === 0 ? '#fff' : idx === 2 || idx === 3 ? '#7ce0ff' : idx === lines.length - 1 ? '#8fa0b0' : '#dce6f0';
      g.fillText(ln, bx + pad + 4, by + pad + idx * lh + 6);
    });
  }
  g.restore();
}

async function onMapClick(x, y, e) {
  if ($('showChasers').checked && S.tool === 'pan') {      // a chaser: centre on them, a second click follows
    const p = chaserAt(x, y);
    if (p) {
      const C = S.chasers;
      if (C.follow === p.id) C.follow = null;
      else if (C.pick === p.id) C.follow = p.id;
      C.pick = p.id;
      map.center(...chaserNow(p));
      return;
    }
    S.chasers.follow = null; S.chasers.pick = null;
  }
  if (S.tool === 'tornado') { await placeZoomAt(x, y, e); return; }
  if (S.tool === 'front') { Fronts.addPoint(x, y); return; }
  if (S.tool === 'tclow') { try { await Trop.place(x, y); } catch (e) { notify('Surface low: ' + e.message); } return; }
  if (S.tool === 'ignite') { try { await WildTab.place(x, y); } catch (e) { notify('Wildfire: ' + e.message); } map.redraw(); return; }
  if (S.tool === 'pan') {
    const st = Metar.hit(x, y);
    if (st) { Metar.card(st.icao); return; }
    Trop.card(Trop.hit(x, y));
    return;
  }
  if (S.tool === 'synsnd') { Syn.soundingAt(x, y); return; }
  if (S.tool === 'sndsite') {
    const s = stationNear(x, y);
    if (s) { pickStation(s.id); $('sfNote').textContent = `${s.id}, ${s.name}. Now press Get this sounding.`; setTool('pan'); }
    return;
  }
  if (S.tool === 'move') { await addNestAt(x, y); return; }
  if (S.tool === 'pocket') { await placePocket(x, y); return; }
  if (S.tool === 'domshape') { (S.shapeDraft = S.shapeDraft || []).push([x, y]); map.redraw(); return; }
  if (S.tool === 'storm') {
    const st = stormForm(x * 1000, y * 1000);
    const a = runActive() && S.run.start_area;          // a fixed-size domain takes storms only inside it
    if (a && (st.x < a[0] || st.x > a[2] || st.y < a[1] || st.y > a[3]) &&
        !await ask('Place a storm outside the domain?\n\nThis run has a fixed-size domain: storms start only inside the dotted box. It shifts to take ' +
                 'one outside it only if its storms still fit (the Log says if not).', 'Try anyway')) return;
    if (runActive()) { try { await api('/api/run/storm', st); } catch (e) { notify('Place a cell: ' + e.message); } }
    else { S.setup.storms.push(st); renderLists(); }
  } else if (S.tool === 'nudger') {
    if (!runActive()) { notify('Nudgers go at the storms of a running run.'); return; }
    await api('/api/run/nudger', { ...nudgerForm(), target: { x: x * 1000, y: y * 1000 } });
    setTool('pan');
  } else if (S.tool === 'radar') {
    let best = null, bd = 1e9;
    const want = +$('radarKind').value;
    for (const s of S.sites) { const d = Math.hypot(s.x - x, s.y - y); if (d < bd && siteOfKind(s, want)) { bd = d; best = s; } }
    if (!best || bd > 150) { notify(`No ${want === 3 ? 'TDWR' : want === 4 ? 'international radar' : 'WSR-88D'} within 150 km of that point.`); return; }
    await addRadar(best);
  } else if (S.tool === 'dow') {
    setTool('pan');
    await deployDow(x, y);
  } else if (S.tool === 'center') {
    if (runActive()) { notify('Stop the run before moving the map.'); return; }
    const [lat, lon] = map.inv(x, y);
    $('lat0').value = lat.toFixed(2); $('lon0').value = lon.toFixed(2);
    readSetupFromForm(); await recenterSetup(); setTool('pan');
  }
  map.redraw();
}

// a new map center for the next run (none is running): the map moves there, and an ended run's
// frames, drawn around its own center, leave the map (reloadMap)
async function recenterSetup() {
  const r = S.run;
  if (r && (r.proj.lat0 !== S.setup.map.lat0 || r.proj.lon0 !== S.setup.map.lon0)) {
    S.detached = true; S.frames = []; S.lastFrameCount = -1;
    map.setRaster(null); map.setPPI(null); S.rasterInfo = null; S.ppiInfo = null;
    $('rpTime').textContent = ''; $('rpSlider').max = 0;
  } else if (r) S.detached = false;             // back at the run's own place: its frames again
  // Ground height and hemisphere at the new centre.
  if (S.snd && (S.snd.lat0 !== S.setup.map.lat0 || S.snd.lon0 !== S.setup.map.lon0))
    await loadSounding(S.setup.sounding);
  S.centered = false; S.mapKey = ''; await reloadMap();
  if ($('sndSource').value === 'fetch') fetchStations();                        // the nearest ones to the new centre
  showFrame();                                  // the sea temperature map: again for the new place
}

// the tornado zoom by a click on a storm: its inner (finest) box at the size set beside the tool (each detail keeps its
// own, remembered on this browser), snapped onto the storm's rotation within ~12 km (tornado.CLICK_SNAP_KM)
const ZOOM_BOX_USUAL = { lite: 20, medium: 14, high: 10, high100: 9, high83: 8, ultra67: 6.5, ultra62: 6, ultra: 6,
                        extreme: 4, pc10: 2, pc1: 0.3 };
const ZOOM_CLICK_SNAP_KM = 12;
function zoomBoxFor(det) {
  let v = null;
  try { v = parseFloat(localStorage.getItem('tzBox.' + det)); } catch (e) { v = null; }
  return Number.isFinite(v) && v > 0 ? v : (ZOOM_BOX_USUAL[det] || 6);
}
function showZoomBox() { $('tornadoBoxKm').value = zoomBoxFor($('tornadoDetail').value); }
function saveZoomBox() {
  const v = Math.min(60, Math.max(0.05, parseFloat($('tornadoBoxKm').value) || zoomBoxFor($('tornadoDetail').value)));
  $('tornadoBoxKm').value = v;
  try { localStorage.setItem('tzBox.' + $('tornadoDetail').value, String(v)); } catch (e) { /* private window: this page only */ }
}
// ＋ keep ticked and zooms running: the new one goes beside them (engine.tornado_box add)
const zoomAdding = () => $('tornadoAdd').checked && !!(S.run && (S.run.tornadoes || []).length);
async function placeZoomAt(x, y, e) {
  setTool('pan');
  if (!runActive()) { notify('The tornado zoom works on a running model: start a run first.'); return; }
  const det = $('tornadoDetail').value;
  const size = Math.min(60, Math.max(0.05, parseFloat($('tornadoBoxKm').value) || zoomBoxFor(det)));
  if (!await pcConfirm(det, size)) return;
  // where the preview showed it (map.zoomAim, for this spot): sent as it is, so it lands there; Shift: at the click
  let px = x, py = y, snap = ZOOM_CLICK_SNAP_KM;
  const a = aimFor(x, y);
  if (e && e.shiftKey) snap = 0;
  else if (a) { px = a.x; py = a.y; snap = 0; }
  map.zoomAim = null;
  zoomPending(px, py, size, 'placing…');
  try { await api('/api/run/tornado', { x: px, y: py, size_km: size, detail: det, snap_km: snap, add: zoomAdding(), ...coreAsk() }); }
  catch (e2) { S.zoomPending = null; notify('Tornado zoom: ' + e2.message); }
  zoomSoon();
}

// ---- the tornado zoom on the map (3.4.4): the aim under the cursor, dragging a running zoom, the box shown at once
// The aim: where a click would put the zoom, asked of the run (engine.tornado_aim: the rotation near the ground
// nearest the cursor, else its low-level mesocyclone) once the cursor rests ZOOM_AIM_MS, drawn by the map as the
// box it will be.  A click there sends that point, so the zoom goes where it was shown.
const ZOOM_AIM_MS = 90, ZOOM_DRAG_SNAP_KM = 3;
let aimTimer = 0, aimSeq = 0;
function zoomAimAsk(x, y, snapKm, cb) {
  clearTimeout(aimTimer);
  aimTimer = setTimeout(async () => {
    const seq = ++aimSeq;
    let a;
    try { a = await getJSON(`/api/run/tornado/aim?x=${x.toFixed(3)}&y=${y.toFixed(3)}&snap=${snapKm}`); } catch (e) { return; }
    if (seq !== aimSeq) return;
    cb({ ...a, from: [x, y], snap: snapKm, at: performance.now() });
  }, ZOOM_AIM_MS);
}
function zoomAimHover(x, y, shift) {
  if (!runActive() || shift) { clearTimeout(aimTimer); return; }
  zoomAimAsk(x, y, ZOOM_CLICK_SNAP_KM, a => { map.zoomAim = a; map.redraw(); });
}
// the aim for a click at (x, y), if it was asked for that spot (within ~10 px) in the last 10 s
function aimFor(x, y, a = map.zoomAim) {
  return a && a.kind && Math.hypot(a.from[0] - x, a.from[1] - y) * map.scale < 10 && performance.now() - a.at < 10000 ? a : null;
}
// the box drawn where it is going until the run shows it there (S.zoomPending, drawTornadoZoom), and the run's state
// read again at once and shortly after instead of at the next second's poll
function zoomPending(x, y, size, label, id = null) {
  S.zoomPending = { x, y, size, label, id, at: performance.now() };
  map.redraw();
}
function zoomSoon() { poll(); setTimeout(poll, 350); setTimeout(poll, 900); }
// a running zoom under (x, y) km: anywhere in its box with the Tornado zoom or Move tool, on its handle (the circle at
// its centre) when panning, so a drag across the map still pans
function zoomHit(x, y) {
  if (!runActive() || S.detached || shownBoxes(S.run).past || !['pan', 'tornado', 'move'].includes(S.tool)) return null;
  const list = S.run.tornadoes || (S.run.tornado ? [S.run.tornado] : []);
  for (const z of list) {
    if (!z.box) continue;
    const near = Math.hypot(z.x / 1000 - x, z.y / 1000 - y) * map.scale < 12;
    const inBox = x * 1000 >= z.box[0] && x * 1000 <= z.box[2] && y * 1000 >= z.box[1] && y * 1000 <= z.box[3];
    if (near || (S.tool !== 'pan' && inBox)) return z;
  }
  return null;
}
// dragging it: its box follows the mouse, onto the rotation nearest where it is (ZOOM_DRAG_SNAP_KM: the aim, shown),
// dropped there (POST /api/run/tornado/move: its levels moved keeping what they resolved, not rebuilt); Shift: exactly
// where it is let go.  Let go without moving, with the Tornado zoom tool: a click there.
function zoomGrab(x, y, z) {
  const w = (z.box[2] - z.box[0]) / 1000, h = (z.box[3] - z.box[1]) / 1000;
  const cx = z.x / 1000, cy = z.y / 1000, tool = S.tool;
  let moved = false, shift = false, aim = null;
  const at = (a, b) => ({ x: cx + a - x, y: cy + b - y });
  const onKey = e => { shift = e.shiftKey; };
  window.addEventListener('keydown', onKey); window.addEventListener('keyup', onKey);
  const ghost = () => {
    const c = aim && !shift && aim.kind ? { x: aim.x, y: aim.y } : last;
    S.moveGhost = { x0: c.x - w / 2, y0: c.y - h / 2, x1: c.x + w / 2, y1: c.y + h / 2,
      label: `tornado zoom #${z.id}` + (shift ? ': here (no snap)' : aim && aim.kind === 'vortex' ? `: onto rotation ${aim.val}/s`
        : aim && aim.kind === 'meso' ? ': onto the low-level mesocyclone' : ': here') };
    map.redraw();
  };
  let last = { x: cx, y: cy };
  return {
    move(a, b) {
      if (Math.hypot(a - x, b - y) * map.scale > 4) moved = true;
      if (!moved) return;
      last = at(a, b);
      if (aim && Math.hypot(aim.from[0] - last.x, aim.from[1] - last.y) * map.scale > 10) aim = null;
      const want = last;
      zoomAimAsk(want.x, want.y, ZOOM_DRAG_SNAP_KM, r => { if (want === last) { aim = r; ghost(); } });
      ghost();
    },
    async end(a, b) {
      window.removeEventListener('keydown', onKey); window.removeEventListener('keyup', onKey);
      clearTimeout(aimTimer);
      S.moveGhost = null;
      if (!moved) { map.redraw(); if (tool === 'tornado') await placeZoomAt(a, b); return; }
      last = at(a, b);
      const ok = aim && !shift && aim.kind && Math.hypot(aim.from[0] - last.x, aim.from[1] - last.y) * map.scale < 10;
      const c = ok ? { x: aim.x, y: aim.y } : last;
      zoomPending(c.x, c.y, w, 'moving…', z.id);
      // no aim back yet for the drop point: the server looks there itself (unless Shift)
      const snap = ok || shift ? 0 : ZOOM_DRAG_SNAP_KM;
      try { await api('/api/run/tornado/move', { id: z.id, x: c.x, y: c.y, snap_km: snap }); }
      catch (e) { S.zoomPending = null; notify('Tornado zoom: ' + e.message); }
      zoomSoon();
    },
  };
}

async function onZoneDrawn(x0, y0, x1, y1) {
  if (S.tool === 'fire') { await setFireArea([x0 * 1000, y0 * 1000, x1 * 1000, y1 * 1000]); setTool('pan'); return; }
  if (S.tool === 'volume') { setTool('pan'); Vol.open([x0, y0, x1, y1]); return; }
  if (S.tool === 'tornado') {
    setTool('pan');
    if (!runActive()) { notify('The tornado zoom works on a running model: start a run first.'); return; }
    // any size: the server keeps it to 0.05-60 km and what the card holds (it says so in the Log when a level won't fit)
    const size = Math.min(60, Math.max(0.05, Math.max(Math.abs(x1 - x0), Math.abs(y1 - y0))));
    const det = $('tornadoDetail').value;
    if (!await pcConfirm(det, size)) return;
    try { await api('/api/run/tornado', { x: (x0 + x1) / 2, y: (y0 + y1) / 2, size_km: size, detail: det, add: zoomAdding(), ...coreAsk() }); }
    catch (e) { notify('Tornado zoom: ' + e.message); }
    return;
  }
  const z = { x0: x0 * 1000, y0: y0 * 1000, x1: x1 * 1000, y1: y1 * 1000, rate: +$('zoneRate').value,
    spacing: +$('zoneSpacing').value * 1000, t_start: +$('zoneStart').value * 60, t_end: +$('zoneEnd').value * 60 };
  if (runActive()) {
    z.t_start += S.run.t; z.t_end += S.run.t;
    await api('/api/run/zone', z);
  } else { S.setup.zones.push(z); renderLists(); }
  setTool('pan');
}

const WARN_STYLE = { SPS: ['#ffe4b5', 2, 1], SVR: ['#ffff00', 2, 1], SVRC: ['#ffff00', 3, 2], SVRD: ['#ffff00', 3, 3],
  TOR: ['#ff0000', 2, 1], TORR: ['#ff00ff', 3, 2], TORP: ['#ff00ff', 3, 3], TORE: ['#ff00ff', 4, 3] };
function drawWarnings(g, m, list) {
  const order = { SPS: 0, SVR: 1, TOR: 2 };
  for (const w of list.filter(w => w.active).sort((a, b) => order[a.kind] - order[b.kind])) {
    const [col, wd, cs] = WARN_STYLE[w.code] || WARN_STYLE.SVR;
    const pts = w.poly.map(([x, y]) => m.toScreen(x, y));
    g.save(); g.lineJoin = 'round';
    for (const [c, lw] of [['#000', wd + 2 * cs], [col, wd]]) {
      g.strokeStyle = c; g.lineWidth = lw; g.beginPath();
      pts.forEach(([x, y], i) => i ? g.lineTo(x, y) : g.moveTo(x, y)); g.closePath(); g.stroke();
    }
    g.fillStyle = col; g.font = 'bold 11px Segoe UI';
    g.fillText(w.code, pts[1][0] + 4, pts[1][1]); g.restore();
  }
}

// hodograph brush strokes (boundaries.WindBrush): world-metre paths with their wind change
function brushList() { return (S.setup.wind_brushes = S.setup.wind_brushes || []); }

async function onBrushPainted(path) {
  brushList().push({ points: path.map(([x, y]) => [x * 1000, y * 1000]), radius: +$('brSize').value * 1000,
    back: +$('brBack').value, add: +$('brAdd').value, depth: +$('brDepth').value });
  await pushBrushes();
}

async function pushBrushes() {
  if (runActive()) {
    try { await api('/api/run/brushes', { brushes: brushList() }); }
    catch (e) { notify('Could not change the winds: ' + e.message); }
  }
  renderBrushes(); map.redraw();
}

function renderBrushes() {
  const el = $('brushList');
  if (!el) return;
  el.innerHTML = brushList().map((b, i) => `<div class="item"><div>Stroke ${i + 1} <span class="meta">${b.back > 0 ? 'backed ' + +b.back + '°' : b.back < 0 ? 'veered ' + -b.back + '°' : 'same direction'}` +
    `, ${b.add >= 0 ? '+' : ''}${esc(b.add)} m/s below ${esc(b.depth)} m, ${2 * b.radius / 1000} km wide</span></div>` +
    `<button data-brush="${i}" title="Remove this stroke">${ico('x')}</button></div>`).join('');
}

function drawBrushes(g, m) {
  const list = (runActive() && S.run.settings && S.run.settings.wind_brushes) || S.setup.wind_brushes || [];
  for (const b of list) {
    const pts = b.points.map(([x, y]) => m.toScreen(x / 1000, y / 1000));
    const wpx = Math.max(4, 2 * b.radius / 1000 * m.scale);
    g.save(); g.lineCap = 'round'; g.lineJoin = 'round';
    for (const [f, a] of [[1, 0.10], [0.6, 0.14], [0.3, 0.18]]) {            // feathered toward the edge
      g.strokeStyle = `rgba(167,139,250,${a})`; g.lineWidth = wpx * f;
      g.beginPath(); pts.forEach(([x, y], i) => i ? g.lineTo(x, y) : g.moveTo(x, y)); g.stroke();
    }
    g.restore();
  }
}

// sounding pockets (pockets.py): other soundings eased into the run's over a radius
function pocketList() { return (S.setup.sounding_pockets = S.setup.sounding_pockets || []); }

function fillPocketList(filter) {
  const sel = $('pkList');
  if (!sel) return;
  const cur = sel.value;
  sel.innerHTML = '';
  sel.add(new Option('The sounding loaded above (with its changes)', '__current__'));
  const f = (filter || '').toLowerCase();
  let group = null, og = null, n = 0;
  for (const it of S.soundingFiles) {
    if (f && !(it.name.toLowerCase().includes(f) || it.group.toLowerCase().includes(f))) continue;
    if (it.group !== group) { group = it.group; og = document.createElement('optgroup'); og.label = group; sel.appendChild(og); }
    og.appendChild(new Option(it.name, it.path));
    if (++n > 1500) break;
  }
  sel.value = [...sel.options].some(o => o.value === cur) ? cur : '__current__';
}

async function placePocket(x, y) {
  const sel = $('pkList'), v = sel.value || '__current__';
  let spec, title;
  if (v === '__current__') {
    if (!S.setup.sounding) { notify('Load a sounding first.'); return; }
    spec = JSON.parse(JSON.stringify(S.setup.sounding));
    title = (S.snd && S.snd.sounding && S.snd.sounding.title) || 'sounding';
  } else {
    spec = { file: v };
    title = sel.options[sel.selectedIndex].text;
  }
  pocketList().push({ x_km: +x.toFixed(2), y_km: +y.toFixed(2), radius_km: Math.max(10, +$('pkRadius').value || 60),
    sounding: spec, title });
  await pushPockets();
}

async function pushPockets() {
  if (runActive()) {
    try { await api('/api/run/pockets', { pockets: pocketList() }); }
    catch (e) { notify('Could not change the sounding pockets: ' + e.message); }
  }
  renderPockets(); map.redraw();
}

function renderPockets() {
  const el = $('pocketList');
  if (!el) return;
  el.innerHTML = pocketList().map((p, i) => `<div class="item"><div>${esc(p.title || 'Sounding')} <span class="meta">at ` +
    `${Math.round(p.x_km)}, ${Math.round(p.y_km)} km, ${esc(p.radius_km)} km radius</span></div>` +
    `<button data-pocket="${i}" title="Remove this pocket">${ico('x')}</button></div>`).join('');
}

function drawPockets(g, m) {
  const list = (runActive() && S.run.settings && S.run.settings.sounding_pockets) || S.setup.sounding_pockets || [];
  for (const p of list) {
    const [cx, cy] = m.toScreen(p.x_km, p.y_km), r = p.radius_km * m.scale;
    g.save();
    g.fillStyle = 'rgba(56,189,248,0.07)';
    g.beginPath(); g.arc(cx, cy, r, 0, 2 * Math.PI); g.fill();
    g.strokeStyle = 'rgba(56,189,248,0.75)'; g.lineWidth = 1.5; g.setLineDash([6, 5]);
    g.beginPath(); g.arc(cx, cy, r, 0, 2 * Math.PI); g.stroke();
    g.setLineDash([]); g.strokeStyle = 'rgba(56,189,248,0.9)';
    g.beginPath(); g.arc(cx, cy, 0.35 * r, 0, 2 * Math.PI); g.stroke();
    g.font = 'bold 11px Segoe UI'; g.fillStyle = '#e0f2fe'; g.strokeStyle = '#000'; g.lineWidth = 3;
    const label = (p.title || 'Sounding').slice(0, 40);
    g.strokeText(label, cx + 5, cy - 5); g.fillText(label, cx + 5, cy - 5);
    g.fillStyle = 'rgba(56,189,248,0.95)'; g.fillRect(cx - 3, cy - 3, 6, 6);
    g.restore();
  }
}

// the storm firing area (sim._start_box): for the next run, and for the running one at once
async function setFireArea(box) {
  S.setup.fire_area = box;
  if (runActive()) {
    try { await api('/api/run/fire_area', { box }); } catch (e) { notify('Could not change the firing area: ' + e.message); }
  }
  showFireNote(); map.redraw();
}

function showFireNote() {
  const fa = S.setup.fire_area;
  $('fireNote').textContent = fa ? `New storms fire only inside the orange area (${Math.round(Math.abs(fa[2] - fa[0]) / 1000)} x ` +
    `${Math.round(Math.abs(fa[3] - fa[1]) / 1000)} km).` : 'No firing area: storms can fire anywhere.';
  $('synDomainNote').textContent = fa ? `Storm domain: ${Math.round(Math.abs(fa[2] - fa[0]) / 1000)} x ` +
    `${Math.round(Math.abs(fa[3] - fa[1]) / 1000)} km (orange box). New storms form only inside it.` : 'No storm domain: storms form anywhere the weather allows.';
}

function onHover(x, y) {
  if (S.tool === 'front') Fronts.hover(x, y);
  let txt = `x ${x.toFixed(1)}  y ${y.toFixed(1)} km`;
  if (map.proj) { const [lat, lon] = map.inv(x, y); txt += `\n${lat.toFixed(3)}°, ${lon.toFixed(3)}°`; }
  const v = valueAt(x, y), site = S.tool === 'sndsite' && stationNear(x, y);
  if (v) txt += `\n${v}`;
  if (site) txt += `\n${site.id} ${site.name}`;
  $('readout').textContent = txt;
}

function valueAt(x, y) {
  if (S.ppiInfo) {
    const m = S.ppiInfo.meta, dx = x - m.x / 1000, dy = y - m.y / 1000;
    const r = Math.hypot(dx, dy) / Math.cos(m.elev * Math.PI / 180);
    const gi = Math.floor((r - m.first / 1000) / (m.gate / 1000) + 0.5);
    let az = Math.atan2(dx, dy) * 57.29578 + (m.conv || 0); if (az < 0) az += 360;
    const ri = Math.floor(az / (360 / m.nrad)) % m.nrad;
    if (gi < 0 || gi >= m.ngate) return null;
    const c = S.ppiInfo.codes[ri * m.ngate + gi];
    return `${m.icao} ${S.product}: ${c ? ((c - m.offset) / m.scale).toFixed(1) : 'no echo'}   az ${az.toFixed(1)}° rng ${r.toFixed(1)} km`;
  }
  if (S.rasterInfo) {
    // the nests come after their parents (finer cells, drawn on top): the last one under the cursor is the finest
    for (const p of [...S.rasterInfo.patches].reverse()) {
      if (x < p.x0 || x >= p.x1 || y < p.y0 || y >= p.y1) continue;
      const i = Math.floor((x - p.x0) / (p.x1 - p.x0) * p.nx), j = Math.floor((y - p.y0) / (p.y1 - p.y0) * p.ny);
      const c = p.codes[j * p.nx + i], swath = ['owtrack', 'uhtrack', 'windtrack', 'vorttrack'].includes(S.rasterInfo.header.product);
      // a swath's tiles lie over each other, a grid spacing each: where this one is empty, the one under it
      if (!c && swath) continue;
      if (S.rasterInfo.header.asinh && S.product !== 'vorttrack') {
        if (!c) return 'no data';
        return Colors.owText(Colors.codeValue(c, S.rasterInfo.scale, S.rasterInfo.offset, S.rasterInfo.header.asinh),
          p.dx || (p.x1 - p.x0) / p.nx * 1000);
      }
      const units = S.rasterInfo.header.codec[2];
      if (!c) return 'no data';
      const v = Colors.codeValue(c, S.rasterInfo.scale, S.rasterInfo.offset, S.rasterInfo.header.asinh);
      return `${(S.product === 'rain' ? Colors.rainMm(v) : v).toFixed(['vort', 'conv', 'vorttrack'].includes(S.product) ? 4 : 1)} ${units}` +
        (swath ? `\n${fmtM(p.dx)} m grid` : '');
    }
  }
  return null;
}

// a Doppler on Wheels parked at (x, y) km: scanning now in a run (else the next run's), its spot into GR2Analyst's list
async function deployDow(x, y) {
  const [lat, lon] = map.inv(x, y);
  const icao = $('dowId').value;
  const r = { icao, kind: 'dow', lat: +lat.toFixed(5), lon: +lon.toFixed(5), gate: +$('dowGate').value,
    dealias: $('radarDealias').checked, floor: +$('radarFloor').value, noise: $('radarNoise').checked,
    clear_air: Math.max(0, Math.min(3, +$('radarClearAir').value || 0)), export: true, x: x * 1000, y: y * 1000 };
  if (runActive()) await api('/api/run/radar', r);
  S.setup.radars = S.setup.radars.filter(q => q.icao !== icao).concat([r]);
  renderLists(); fillRadarSelect();
  S.radar = icao;
  map.redraw();
  if (!$('dowGr2').checked) return;
  const hint = $('toolhint');
  hint.textContent = `${icao}: waiting for the Windows permission prompt (GR2Analyst's site list)...`;
  hint.classList.remove('hidden');
  try {
    const d = await getJSON('/api/gr2/dow', { icao, lat: r.lat, lon: r.lon });
    hint.textContent = d.written
      ? `${icao} is in GR2Analyst's list at ${r.lat.toFixed(3)}, ${r.lon.toFixed(3)}` + (d.gr2_running ? ': restart GR2Analyst to see it there' : '')
      : `${icao}: GR2Analyst's site list was not changed (permission declined?)`;
  } catch (e) { hint.textContent = `${icao}: GR2Analyst's site list: ` + e.message; }
  setTimeout(() => { if (S.tool === 'pan') hint.classList.add('hidden'); }, 12000);
}

// a radar site simulated from now on, as the Radar tab's form has it; one added during a run stays for the next run too
async function addRadar(site) {
  const legacy = $('radarEra').value === 'legacy' && site.type === 1;        // a 1990s WSR-88D (radar.LEGACY_VCPS)
  const vcp = +$('radarVcp').value, old = vcp === 11 || vcp === 21;           // (the form's VCPs are of its own kind and era)
  const r = { icao: site.icao, kind: site.type === 3 ? 'tdwr' : site.type === 5 ? 'cband' : legacy ? 'legacy' : 'wsr88d',
    vcp: old && !legacy ? 212 : vcp, sails: legacy ? 0 : +$('radarSails').value,
    dealias: $('radarDealias').checked, volume_min: +$('radarVolume').value, floor: +$('radarFloor').value,
    noise: $('radarNoise').checked, clear_air: Math.max(0, Math.min(3, +$('radarClearAir').value || 0)), export: true };
  if (runActive()) await api('/api/run/radar', r);
  S.setup.radars = S.setup.radars.filter(q => q.icao !== r.icao).concat([r]);
  renderLists(); fillRadarSelect();
  S.radar = r.icao;
}

async function removeRadar(icao) {
  if (runActive()) await api('/api/run/radar/remove', { icao });
  S.setup.radars = S.setup.radars.filter(r => r.icao !== icao);       // the next run's too
  renderLists(); fillRadarSelect();
}

// the GR2Analyst section's own radar controls: what is simulated now, and the nearest sites to add or switch to
function gr2Radars(run, radars) {
  $('gr2RadarsHead').textContent = run ? 'Radars in this run' : 'Radars in the next run';
  const p = run && (run.patches || [])[0];
  const cx = p ? (p.x0 + p.x1) / 2000 : 0, cy = p ? (p.y0 + p.y1) / 2000 : 0;       // km
  const far = (x, y) => Math.round(Math.hypot(x - cx, y - cy));
  setHTML('gr2RadarList', radars.map(r => {
    const s = S.sites.find(q => q.icao === r.icao), d = r.kind === 'dow' && r.x !== undefined ? far(r.x / 1000, r.y / 1000) : s ? far(s.x, s.y) : null;
    return `<div class="item"><div><b>${esc(r.icao)}</b> <span class="meta">${s ? esc(s.name || '') + ' · ' : ''}${d === null ? '' : d + ' km away'}` +
      `${r.volumes !== undefined ? ' · ' + esc(r.volumes) + ' volumes' : ''}</span></div><button data-radar="${esc(r.icao)}">Remove</button></div>`;
  }).join('') || '<div class="hint">None: GR2Analyst has nothing to poll. Add one below.</div>');
  const sel = $('gr2Site');
  if (document.activeElement === sel) return;                          // (the list stays put while it is open)
  const was = sel.value, on = new Set(radars.map(r => r.icao));
  const near = S.sites.map(s => ({ s, d: far(s.x, s.y) })).filter(q => !on.has(q.s.icao)).sort((a, b) => a.d - b.d).slice(0, 40);
  setHTML('gr2Site', near.map(({ s, d }) => `<option value="${esc(s.icao)}">${esc(s.icao)} · ${esc(s.name || '')}${s.type === 3 ? ' (TDWR)' : ''} · ${d} km</option>`).join(''));
  if (near.some(q => q.s.icao === was)) sel.value = was;
}

async function gr2Change(only) {
  const site = S.sites.find(s => s.icao === $('gr2Site').value);
  if (!site) return;
  const run = runActive(), others = (run ? S.run.radars : S.setup.radars).map(r => r.icao).filter(i => i !== site.icao);
  $('gr2Add').disabled = $('gr2Switch').disabled = true;
  try {
    await addRadar(site);
    if (only) for (const icao of others) await removeRadar(icao);
    $('gr2RadarNote').textContent = run
      ? `${site.icao} is scanning. In GR2Analyst, pick ${site.icao}: its first volume comes when this scan is done, and its loop starts from now.`
      : `${site.icao} will be in the next run.`;
  } catch (e) { $('gr2RadarNote').textContent = `${site.icao}: ` + e.message; }
  $('gr2Add').disabled = $('gr2Switch').disabled = false;
}

// ------------------------------------------------------------------ lists / log
// the Radar tab's era: a 1990s WSR-88D scans VCP 11 or 21 without SAILS (TDWRs and international radars have none)
function radarEraUI() {
  const wsr = $('radarKind').value === '1', legacy = wsr && $('radarEra').value === 'legacy';
  $('radarEra').disabled = !wsr;
  const vcps = legacy ? [[11, '11 (severe, 5 min)'], [21, '21 (6 min)']] : [[212, '212'], [12, '12'], [215, '215'], [35, '35']];
  const sel = $('radarVcp'), was = +sel.value;
  sel.innerHTML = vcps.map(([v, t]) => `<option value="${v}">${t}</option>`).join('');
  if (vcps.some(([v]) => v === was)) sel.value = was;
  $('radarSails').disabled = legacy;
}

function renderLists() {
  const run = runActive() ? S.run : null;
  const radars = run ? run.radars : S.setup.radars;
  const every = r => { const m = r.volume_min ?? 2.5; return m > 0 ? ` · every ${m < 1 ? Math.round(m * 60) + ' s' : +m + ' min'}` : ''; };
  setHTML('radarList', radars.map(r => `<div class="item"><div><b>${esc(r.icao)}</b> <span class="meta">` +
    (r.kind === 'dow' ? `DOW, X band, ${esc(r.gate || 75)} m gates at ${(+r.lat).toFixed(3)}, ${(+r.lon).toFixed(3)}`
      : `${r.kind === 'legacy' ? '1990s, ' : ''}VCP ${esc(r.vcp)}${r.sails && r.kind !== 'legacy' ? ' SAILS×' + esc(r.sails) : ''}${every(r)}`) +
    `${r.dealias === false ? ' · aliased' : ''}` +
    `${r.noise === false ? ' · clean' : ''}` +
    `${r.volumes !== undefined ? ' · ' + esc(r.volumes) + ' volumes' : ''}</span></div>` +
    `<button data-radar="${esc(r.icao)}">${r.kind === 'dow' ? 'Pick up' : 'Remove'}</button></div>`).join('') || '<div class="hint">No radars yet.</div>');
  gr2Radars(run, radars);
  const starts = run ? (run.starts || []).filter(s => s.why !== 'tower' && s.why !== 'thermal' && s.why !== 'latch') : S.setup.storms;   // not the satellites
  const zones = run ? (run.zones || []) : S.setup.zones;
  setHTML('stormList',
    starts.map((s, i) => `<div class="item"><div>Storm ${esc(s.id || i + 1)} <span class="meta">${esc(s.why || (s.kind === 'tendency' ? 'tendency nudging' : s.kind))} at ${(s.x / 1000).toFixed(0)}, ` +
      `${(s.y / 1000).toFixed(0)} km${s.t0 !== undefined ? ', +' + fmtDur(s.t0) : ''}` +
      `${s.waiting ? ' · waiting for GPU memory' : ''}</span></div>` +
      (run ? '' : `<button data-storm="${i}">Remove</button>`) + '</div>').join('') +
    zones.map((z, i) => `<div class="item"><div>Zone ${esc(z.id || i + 1)} <span class="meta">${esc(z.rate)}/h, ` +
      `${((z.x1 - z.x0) / 1000).toFixed(0)}×${((z.y1 - z.y0) / 1000).toFixed(0)} km</span></div>` +
      `<button data-zone="${run ? z.id : i}">Remove</button></div>`).join('') +
    // a run's patches (not a fixed domain's): one in the wrong place can be deleted with its storms
    (run && !run.fixed_cells ? (run.patches || []).map(p => `<div class="item"><div>Patch ${p.id} <span class="meta">` +
      `${p.nx}×${p.ny} cells, ${((p.x1 - p.x0) / 1000).toFixed(0)}×${((p.y1 - p.y0) / 1000).toFixed(0)} km` +
      `${p.held < 0 ? ' · locked' : p.held > 0 ? ` · held ${Math.ceil(p.held / 60)} min` : ''}</span></div>` +
      (p.held ? `<button data-release="${p.id}" title="Follow its storms again now">Follow</button>` : '') +
      `<button data-patch="${p.id}">Delete</button></div>`).join('') : ''));
  // nudger cells: the scheduled ones (the setup's, or the run's), then those this run has sent
  const plans = run ? (run.nudger_plans || []) : (S.setup.nudgers || []);
  const side = a => !+a ? 'into the updraft' : `${Math.abs(a)} km ${a > 0 ? 'ahead of' : 'behind'} it`;
  const sent = S.run && !S.detached ? (S.run.nudgers || []) : [];
  setHTML('nudgerList',
    plans.map((n, i) => `<div class="item"><div>Nudger at +${esc(n.at_min)} min <span class="meta">meets the strongest ` +
      `storm ${esc(n.lead_min ?? 20)} min later, ${side(n.aim_km)} (${esc(n.motion || 'mean')})${n.sent ? ' · sent' : ''}</span></div>` +
      (n.sent ? '' : `<button data-ndplan="${run ? n.id : i}">Remove</button>`) + '</div>').join('') +
    sent.map(n => `<div class="item"><div>Nudger #${n.id} <span class="meta">at storm ${n.target}, sent +${fmtDur(n.sent)}, ` +
      `meets +${fmtDur(n.meet)} · ${n.status}` + (n.closest != null ? ` · closest ${(n.closest / 1000).toFixed(1)} km at ` +
      `+${fmtDur(n.closest_t)}` : '') + '</span></div></div>').join(''));
  Fronts.render();
  showFireNote();
  renderBrushes();
  renderPockets();
}

// a line icon from the set at the top of index.html
const ico = name => `<svg class="ico" aria-hidden="true"><use href="#i-${name}"/></svg>`;

function setHTML(id, html) {
  const el = $(id);
  if (el._last !== html) { el.innerHTML = html; el._last = html; }
}

function fillRadarSelect() {
  const sel = $('radarSel');
  const radars = (S.run && !S.detached ? S.run.radars : S.setup.radars).map(r => r.icao);
  // the last radar picked, if this run has it: a radar of an earlier run would select nothing
  const cur = radars.includes(S.radar) ? S.radar : radars[0];
  if ([...sel.options].map(o => o.value).join() !== radars.join()) {
    sel.innerHTML = '';
    for (const r of radars) sel.add(new Option(r, r));
  }
  if (cur) sel.value = cur;
  S.radar = sel.value || null;
}

function renderLog(events) {
  const el = $('log');
  const html = events.slice().reverse().map(e => `<div class="ev-${esc(e.kind)}">+${fmtDur(e.t)}  ${esc(e.kind)}: ${esc(e.text)}</div>`).join('');
  if (el._last !== html) { el.innerHTML = html; el._last = html; }
}

// ------------------------------------------------------------------ bindings
// light (default) or dark: the header's theme button, remembered in this browser
function applyTheme(dark) {
  if (dark) document.documentElement.setAttribute('data-theme', 'dark');
  else document.documentElement.removeAttribute('data-theme');
  const b = $('themeToggle');
  if (b) { b.innerHTML = ico(dark ? 'sun' : 'moon'); b.title = dark ? 'Light mode' : 'Dark mode'; }
  try { localStorage.setItem('arht-theme', dark ? 'dark' : 'light'); } catch (e) { /* private window */ }
  if (typeof map !== 'undefined' && map && map.redraw) map.redraw();
}

// The setup panel folds down to its rail of tabs, which leaves the map the room.  Every load starts folded (index.html).
// It moves on one clock: `edge` is how far the panel is out and `rows` how far its settings are in, both 0..1, so a
// click on the way turns it round where it is.  `parts` are the elements that move, each with its style at (edge, rows).
const FOLD = { open: false, edge: 0, rows: 0, raf: 0, tab: null, parts: [], openMs: 460, foldMs: 220 };
const panelFolded = () => !FOLD.open;
const easeOut = t => 1 - Math.pow(1 - Math.min(1, Math.max(0, t)), 3.2);

function foldParts(tab) {
  const root = document.documentElement, panel = $('panel'), rail = panel.querySelector('.rail'), dock = panel.querySelector('.dock');
  const header = document.querySelector('.hd-left'), buttons = [...rail.querySelectorAll('button')], main = panel.parentElement;
  const middle = el => { const r = el.getBoundingClientRect(); return r.top + r.height / 2; };
  const layout = state => {
    if (state) root.setAttribute('data-panel', state); else root.removeAttribute('data-panel');
    const m = main.getBoundingClientRect(), d = dock.getBoundingClientRect();
    return { panel: panel.offsetWidth, rail: rail.offsetWidth, header: header.offsetWidth, map: $('mapwrap').clientWidth, icons: buttons.map(b => middle(b.firstElementChild)),
      dock: { left: d.left - m.left, bottom: m.bottom - d.bottom, width: d.width, height: d.height } };
  };
  const shut = layout('folded'), open = layout('');
  const card = shut.dock.height > 0;                                    // during a run there is none: the dock comes out with the panel
  if (!card) shut.dock = { ...open.dock, left: open.dock.left - (open.panel - shut.panel) };
  const px = (a, b, t) => a + (b - a) * t + 'px';
  const from = middle(rail.querySelector('button.on').firstElementChild), rows = [...tab.children].flatMap(el => el.matches('.sub.on') ? [...el.children] : el)
    .filter(el => el.offsetHeight).map(el => ({ el, away: Math.min(innerHeight, Math.abs(middle(el) - from)) }));
  const far = Math.max(1, ...rows.map(r => r.away));
  const mainWidth = $('panelMain').offsetWidth;
  root.setAttribute('data-panel', 'moving');
  FOLD.travel = open.panel - shut.panel;
  return [
    [panel, e => ({ width: px(shut.panel, open.panel, e) })],
    [rail, e => ({ flexBasis: px(shut.rail, open.rail, e), width: px(shut.rail, open.rail, e) })],
    [header, e => ({ flexBasis: px(shut.header, open.header, e), width: px(shut.header, open.header, e) })],
    [$('panelMain'), () => ({ flexBasis: mainWidth + 'px', paddingBottom: open.dock.height + 'px' })],
    [$('map'), e => ({ width: shut.map + 'px', left: px(0, -FOLD.travel, e) })],   // full width, the panel over it: no redraw on the way
    [dock, e => ({ ...Object.fromEntries(Object.keys(open.dock).map(k => [k, px(shut.dock[k], open.dock[k], e)])), padding: `12px ${px(12, 16, e)}`,
      borderRadius: card ? px(14, 0, e) : 0, background: `color-mix(in srgb, var(--side) ${e * 100}%, var(--glass))` })],
    [dock.querySelector('.dock-row'), (e, r) => ({ opacity: r })],
    ...buttons.map((b, i) => [b, e => ({ transform: `translateY(${px(shut.icons[i] - open.icons[i], 0, e)})` })]),
    ...[...rail.querySelectorAll('button span, .rail-group')].map(el => [el, (e, r) => ({ opacity: r })]),
    // the settings: the nearer to the clicked icon, the sooner
    ...rows.map(({ el, away }) => [el, (e, r) => { const t = easeOut((r - .12 - .43 * away / far) / .45); return { opacity: t, transform: `translateX(${-28 * (1 - t)}px)` }; }]),
  ];
}
function foldFrame() { for (const [el, at] of FOLD.parts) Object.assign(el.style, at(FOLD.edge, FOLD.rows)); }
function foldRelease() {
  for (const [el, at] of FOLD.parts) for (const k in at(0, 0)) el.style[k] = '';
  FOLD.parts = [];
}
// the map's box gets narrower or wider on its left: the same place stays at the same spot on the screen
function foldMap(by) { map.cx += by / 2 / map.scale; map._draw(); }

function foldPanel(on) {
  const tab = document.querySelector('.panel-main > .tab.on'), moving = FOLD.raf !== 0;
  if (panelFolded() === on && !(moving && tab !== FOLD.tab)) return;
  cancelAnimationFrame(FOLD.raf);
  FOLD.open = !on; FOLD.tab = tab;
  const b = $('panelToggle');
  b.setAttribute('aria-expanded', String(!on));
  b.title = (on ? 'Show' : 'Fold') + ' the setup panel (Ctrl+B)';
  foldRelease();
  FOLD.parts = foldParts(tab);
  foldFrame();
  if (!moving && on) foldMap(-FOLD.travel);
  const { edge, rows } = FOLD, to = on ? 0 : 1, ms = matchMedia('(prefers-reduced-motion: reduce)').matches ? 0 : on ? FOLD.foldMs : FOLD.openMs;
  let start = 0;
  const step = now => {
    start ||= now;
    const t = ms ? Math.min(1, (now - start) / ms) : 1;
    FOLD.edge = edge + (to - edge) * easeOut(on ? t : t * 1.7);
    FOLD.rows = rows + (to - rows) * t;
    if (t < 1) { foldFrame(); FOLD.raf = requestAnimationFrame(step); return; }
    FOLD.raf = 0;
    foldRelease();
    if (on) document.documentElement.setAttribute('data-panel', 'folded'); else document.documentElement.removeAttribute('data-panel');
    if (!on) foldMap(FOLD.travel);
  };
  if (ms) FOLD.raf = requestAnimationFrame(step); else step(1);
}

function bindUI() {
  applyTheme(document.documentElement.getAttribute('data-theme') === 'dark');
  $('themeToggle').onclick = () => {                              // fades from one to the other
    const flip = () => applyTheme(document.documentElement.getAttribute('data-theme') !== 'dark');
    if (document.startViewTransition && !calm()) document.startViewTransition(flip); else flip();
  };
  $('libScan').onclick = () => libraryCall('/api/library/scan', $('libScan').textContent.startsWith('Stop') ? { stop: true } : {});
  $('libRefresh').onclick = () => libraryCall('/api/library/refresh', {});
  $('libAdd').onclick = async () => {
    const path = $('libPath').value.trim();
    if (!path) return;
    await libraryCall('/api/library/folder', { path });
    $('libPath').value = '';
  };
  $('libBrowse').onclick = async () => {
    const d = await getJSON('/api/library/browse', {});         // the system's folder dialog
    if (d.path) { $('libPath').value = d.path; $('libAdd').onclick(); }
  };
  $('libFolders').addEventListener('click', e => {
    const b = e.target.closest('button[data-libremove]');
    if (b) libraryCall('/api/library/folder', { path: b.dataset.libremove, remove: true });
  });
  $('libOpenSnd').onchange = async e => { await importFiles('sounding', [...e.target.files]); e.target.value = ''; };
  $('libOpenPal').onchange = async e => { await importFiles('palette', [...e.target.files]); e.target.value = ''; };
  $('sndOpen').onchange = async e => {
    const got = await importFiles('sounding', [...e.target.files]);
    e.target.value = '';
    if (got.length) { $('sndFilter').value = ''; fillSoundingList(''); $('sndList').value = got[0].path; await loadSounding({ file: got[0].path }); }
  };
  $('palOpen').onchange = async e => {
    const got = await importFiles('palette', [...e.target.files]);
    e.target.value = '';
    const fit = got.find(g => [...$('palette').options].some(o => o.value === g.path));
    if (fit) { $('palette').value = fit.path; showFrame(); }
  };
  for (const id of ['olOn', 'olTowers', 'olMergers', 'olRate', 'olArea', 'olStart', 'olEnd', 'olPush', 'olRadius', 'olTexture']) $(id).onchange = onAutoChange;
  $('panelToggle').onclick = () => foldPanel(!panelFolded());
  document.querySelectorAll('.tabs button').forEach(b => b.onclick = e => {
    // a click by hand on the open tab folds the panel; the page's own links to a tab always open it
    if (e.isTrusted && b.classList.contains('on')) { foldPanel(!panelFolded()); return; }
    document.querySelectorAll('.tabs button').forEach(x => x.classList.toggle('on', x === b));
    document.querySelectorAll('.tab').forEach(t => t.classList.toggle('on', t.id === 'tab-' + b.dataset.tab));
    foldPanel(false);
  });
  $('sndSource').onchange = () => {
    const v = $('sndSource').value;
    $('sndLibrary').classList.toggle('hidden', v !== 'library');
    $('sndPaste').classList.toggle('hidden', v !== 'paste');
    $('sndFetch').classList.toggle('hidden', v !== 'fetch');
    if (v === 'fetch') fetchStations();
    $('sndWK').classList.toggle('hidden', v !== 'wk');
  };
  SndEdit.init();
  Presets.init();
  Trop.init();
  WildTab.init();
  Metar.init();
  Vol.init();
  $('saveSetup').onclick = () => Presets.save(false);
  $('resetSetup').onclick = resetSetup;
  $('drylineDay').onclick = drylineDay;
  makeCollapsible();
  $('setupSummary').addEventListener('click', e => {
    const a = e.target.closest('[data-go]');
    if (a) document.querySelector(`.tabs button[data-tab="${a.dataset.go}"]`).click();
  });
  $('showPresets').onclick = () => document.querySelector('.tabs button[data-tab="files"]').click();
  $('sndEdit').onclick = () => SndEdit.open();
  SkewTLabView.init();
  $('sndSkewtLab').onclick = () => SkewTLabView.open();
  $('skewt').ondblclick = () => SndEdit.open();
  $('sndFilter').oninput = () => fillSoundingList($('sndFilter').value);
  $('sndList').onchange = () => loadSounding({ file: $('sndList').value });
  $('sndParse').onclick = () => loadSounding({ text: $('sndText').value });
  $('sfHour').innerHTML = Array.from({ length: 24 }, (_, h) => `<option value="${h}">${String(h).padStart(2, '0')}</option>`).join('');
  $('sfSource').onchange = () => {
    showForecastRun();
    fetchStations();
  };
  $('sfRunKind').onchange = () => showForecastRun();
  $('sfRunDate').onchange = $('sfRunHour').onchange = $('sfFh').oninput = () => showForecastRun(false);
  $('sfStation').onkeydown = e => {               // Enter after a name takes the list's first
    if (e.key !== 'Enter') return;
    if (!$('sfList').value && $('sfList').options.length) pickStation($('sfList').options[0].value); else $('sfGo').click();
  };
  $('sfStation').oninput = () => listStations($('sfStation').value);
  $('sfList').onchange = () => pickStation($('sfList').value);
  $('sfList').ondblclick = () => $('sfGo').click();
  $('sfDate').onchange = () => listStations();
  $('sfMap').onclick = showStationsOnMap;
  $('sfGo').onclick = fetchSounding;
  $('wkApply').onclick = () => loadSounding({ analytic: { theta_sfc: +$('wkTh').value, qv0: +$('wkQv').value,
    shear: +$('wkShear').value, hodograph: $('wkHodo').value } });
  $('persist').oninput = () => { $('persistVal').textContent = (+$('persist').value).toFixed(2); };
  $('optSteady').addEventListener('change', showHeatHint);
  $('heatHours').addEventListener('input', showHeatHint);
  $('heatHours').onchange = $('heatFlux').onchange =
  $('mixOn').onchange = $('mixDepth').onchange = $('mixHeat').onchange = $('windScale').onchange =
    $('iceCap').onchange = $('lljSpeed').onchange = $('lljHeight').onchange =
    $('moistDtd').onchange = $('moistDepth').onchange = $('capCin').onchange = $('capBase').onchange =
    $('midRh').onchange = $('midBottom').onchange = $('midTop').onchange =
    $('aloftSpeed').onchange = $('aloftBase').onchange = () => loadSounding(S.setup.sounding);
  // the Atmosphere tab's own sub-tabs: Sounding / Advanced
  document.querySelectorAll('.subtabs button').forEach(b => b.onclick = () => {
    b.parentElement.querySelectorAll('button').forEach(x => x.classList.toggle('on', x === b));
    document.querySelectorAll('#tab-atmos .sub').forEach(s => s.classList.toggle('on', s.id === 'sub-' + b.dataset.sub));
  });
  $('pickCenter').onclick = () => setTool('center');
  $('toolStorm').onclick = () => setTool('storm');
  $('toolZone').onclick = () => setTool('zone');
  $('toolFire').onclick = () => setTool('fire');
  $('toolVolume').onclick = () => setTool('volume');
  $('toolTornado').onclick = () => setTool('tornado');
  $('toolAuto').onclick = () => $('tornadoAuto').click();
  $('zoomPanelX').onclick = () => $('zoomPanel').classList.add('hidden');
  $('toolMove').onclick = () => setTool('move');
  $('toolRuler').onclick = () => { $('toolRuler').blur(); setTool('ruler'); };
  $('tornadoView').onclick = () => Vol.openTornado();
  // the drop-down panels (the fields, Layers, the colors): one open at a time, closed by a
  // click elsewhere or Escape
  // Keep settings within the map, including after a DPI change or a new zoom row.
  function fitMapTools() {
    const wrap=$('mapwrap'), bounds=wrap.getBoundingClientRect();
    $('panel').style.setProperty('--mapBottom', wrap.closest('main').getBoundingClientRect().bottom-bounds.bottom+'px');   // the launch card's
    for (const panel of document.querySelectorAll('.pop.open > .pop-panel')) {
      const anchor=panel.parentElement.getBoundingClientRect();
      panel.style.left='0px';
      const space=$('replay').getBoundingClientRect().top-anchor.bottom-14;
      panel.style.setProperty('--popHeight', Math.max(60,space)+'px');
      const rect=panel.getBoundingClientRect();
      const left=Math.max(bounds.left+8,Math.min(rect.left,bounds.right-8-rect.width));
      panel.style.left=(left-rect.left)+'px';
    }
  }
  const toolObserver = new ResizeObserver(fitMapTools);
  toolObserver.observe($('mapwrap'));
  const closePops = except => document.querySelectorAll('.pop.open').forEach(p => { if (p !== except) setPop(p, false); });
  for (const pop of document.querySelectorAll('.pop')) {
    pop.querySelector('.pop-btn').addEventListener('click', e => {
      e.stopPropagation();
      closePops(pop);
      setPop(pop, !pop.classList.contains('open'));
      fitMapTools();
    });
  }
  document.addEventListener('click', e => { if (!e.target.closest('.pop')) closePops(null); });
  document.addEventListener('keydown', e => { if (e.key === 'Escape') closePops(null); });
  $('tornadoRemove').onclick = async () => {
    Vol.closeTornado();
    if (runActive()) { try { await api('/api/run/tornado/remove', {}); } catch (e) { notify(e.message); } }
  };
  $('toolBrush').onclick = () => { map.brushKm = +$('brSize').value; setTool('brush'); };
  $('brSize').onchange = () => { map.brushKm = +$('brSize').value; };
  $('brClear').onclick = () => { S.setup.wind_brushes = []; pushBrushes(); };
  $('toolPocket').onclick = () => setTool('pocket');
  $('pkFilter').oninput = () => fillPocketList($('pkFilter').value);
  $('pkClear').onclick = () => { S.setup.sounding_pockets = []; pushPockets(); };
  $('pocketList').addEventListener('click', e => {
    const b = e.target.closest('button[data-pocket]');
    if (b) { pocketList().splice(+b.dataset.pocket, 1); pushPockets(); }
  });
  $('brushList').addEventListener('click', e => {
    const b = e.target.closest('button[data-brush]');
    if (b) { brushList().splice(+b.dataset.brush, 1); pushBrushes(); }
  });
  $('fireClear').onclick = () => setFireArea(null);
  $('synDomainTool').onclick = () => setTool('fire');
  $('synDomainClear').onclick = () => setFireArea(null);
  $('ndSend').onclick = async () => {
    if (!runActive()) { notify('Nudgers go at the storms of a running run: start one, or schedule a nudger in the setup.'); return; }
    if ($('ndTarget').value === 'click') { setTool('nudger'); return; }
    await api('/api/run/nudger', { ...nudgerForm(), target: 'strongest' });
  };
  $('ndPlan').onclick = async () => {
    const n = { ...nudgerForm(), at_min: Math.max(0, +$('ndAt').value || 0) };
    if (runActive()) await api('/api/run/nudger/plan', n);
    else { S.setup.nudgers.push(n); renderLists(); }
  };
  $('toolRadar').onclick = () => setTool('radar');
  $('toolDow').onclick = () => setTool('dow');
  // the phone remote (remote.py): its switch, PINs and addresses
  const rmShow = d => { $('rmOn').checked = !!d.on; $('rmWatch').value = d.watch_pin; $('rmControl').value = d.control_pin;
    $('rmUrl').textContent = (d.urls || []).join('  or  '); };
  const rmSave = async extra => {
    try { rmShow(await getJSON('/api/remote/config', Object.assign({ on: $('rmOn').checked, watch_pin: $('rmWatch').value,
      control_pin: $('rmControl').value }, extra || {}))); } catch (e) { notify('Phone remote: ' + e.message); }
  };
  fetch('/api/remote/config').then(r => r.json()).then(rmShow).catch(() => {});
  $('rmOn').onchange = () => rmSave();
  $('rmWatch').onchange = $('rmControl').onchange = () => rmSave();
  $('rmNew').onclick = () => rmSave({ new_pins: true });
  $('toolLoop').onclick = () => LoopMaker.open(S.detached ? null : (S.run && S.run.run_id));
  $('toolSurvey').onclick = () => Survey.open(S.detached ? null : (S.run && S.run.run_id));
  $('lat0').onchange = $('lon0').onchange = async () => { readSetupFromForm(); if (!runActive()) await recenterSetup(); };
  $('domainMode').onchange = $('domainSize').oninput = $('domainMax').oninput = $('grid').onchange = showDomain;
  $('domainSizeY').oninput = $('domainShape').onchange = $('domainStill').onchange = showDomain;
  $('domainSize').addEventListener('change', () => { $('domainSize').value = domainKm(); showDomain(); });
  for (const id of ['domainStill', 'domainMode', 'domainSize', 'domainSizeY', 'domainShape']) $(id).addEventListener('input', () => map.redraw());
  $('toolDomShape').onclick = () => { S.shapeDraft = []; setTool('domshape'); };
  $('refineRatio').onchange = () => $('refineRow').classList.toggle('hidden', !(+$('refineRatio').value));
  $('tornadoDetail').onchange = () => { showZoomBox(); changeZoomDetail(); if ($('tornadoAuto').checked) sendAutoZoom(); };   // a running zoom switches in place
  $('tornadoBoxKm').onchange = saveZoomBox;
  showZoomBox();
  $('tornadoAuto').onchange = $('tornadoAutoSens').onchange = $('tornadoAutoMax').onchange = sendAutoZoom;
  $('tornadoAutoBuild').onchange = $('tornadoAutoFrom').onchange = sendAutoZoom;
  initZoomMirror();
  for (const id of ['stOn', 'stSpeed', 'stMaxDetail', 'stMinDetail', 'stStorms', 'stRegrid']) $(id).onchange = sendSpeedTarget;
  $('rtOn').onchange = sendRealtime;
  $('profileRun').onclick = async () => {
    if (!runActive()) { notify('Profile a running run: start one first.'); return; }
    try { await api('/api/run/profile', { seconds: 60 }); } catch (e) { notify('Profile: ' + e.message); }
  };
  $('raOn').onchange = $('raLead').onchange = sendRunAhead;
  if ($('gpuMax')) $('gpuMax').onchange = sendGpu;
  $('rtMode').onchange = $('rtFast').onchange = () => { if ($('rtOn').checked) sendRealtime(); else if (S.setup) S.setup.realtime_chase = realtimeAsk(); };
  // one control: with the speed target on, the setup's speed cap is its target too (a running run's live cap is
  // turned into its target by the run itself: sim.py "speed")
  for (const id of ['speed', 'speedCustom']) {
    $(id).addEventListener('change', () => {
      if ($('rtOn').checked) {                 // a cap other than 1x: not real time any more (the run says so too)
        const v0 = $('speed').value === 'custom' ? +($('speedCustom').value || 0) : +$('speed').value;
        if (v0 !== 1) { $('rtOn').checked = false; if (S.setup) S.setup.realtime_chase = realtimeAsk(); }
        else if ($('rtMode').value === 'paced') { $('rtMode').value = 'realtime'; if (S.setup) S.setup.realtime_chase = realtimeAsk(); }
      }
      if (!$('stOn').checked) return;
      const v = $('speed').value === 'custom' ? +($('speedCustom').value || 0) : +$('speed').value;
      if (!(v > 0)) return;
      const sv = String(v);
      if (![...$('stSpeed').options].some(o => o.value === sv)) $('stSpeed').add(new Option(`${v}×`, sv));
      $('stSpeed').value = sv;
      sendSpeedTarget();
    });
  }
  for (const [id, f] of [['regridCoarser', 2], ['regridFiner', -2]]) {
    $(id).onclick = async () => {
      if (!runActive()) { notify('The grid changes during a run: start one first.'); return; }
      if (f < 0 && !await ask('Make the grid of this run 2× finer now?\n\nAbout 8× the work and 4× the GPU memory for the patches.', 'Make it finer')) return;
      try { await api('/api/run/regrid', { factor: f }); } catch (e) { notify('Grid: ' + e.message); }
    };
  }
  $('stormPatches').onchange = async () => {      // the next run starts with it too; a running one switches now
    if (S.setup) S.setup.domain = { ...(S.setup.domain || {}), storm_patches: $('stormPatches').checked };
    if (runActive()) { try { await api('/api/run/storm_patches', { on: $('stormPatches').checked }); } catch (e) { notify('Storm-sized patches: ' + e.message); } }
  };
  $('overlapNests').onchange = async () => {        // the next run starts with it too; a running one switches now
    S.setup.engine = { ...(S.setup.engine || {}), overlap_nests: $('overlapNests').checked };
    if (runActive()) { try { await api('/api/run/overlap', { on: $('overlapNests').checked }); } catch (e) { notify('Overlap nests: ' + e.message); } }
  };
  $('tornadoCore').onchange = $('tornadoCoreKm').onchange = async () => {   // the running zoom's vortex core
    const tz = S.run && S.run.tornado, a = coreAsk();
    $('tornadoCoreKm').value = a.core_km;                 // (as it is used: within its limits)
    syncZoomMirror();
    if ($('tornadoAuto').checked) sendAutoZoom();         // (and that of the zooms it puts on from now on)
    if (!runActive() || !tz) return;
    try { await api('/api/run/tornado/core', { on: a.core, dx: a.core_dx, km: a.core_km }); }
    catch (e) { notify('Vortex core: ' + e.message); }
  };
  $('terrainKind').onchange = showTerrain;
  $('stormKind').onchange = showStormKind;
  showStormKind();
  $('newRun').onclick = async () => {
    readSetupFromForm();
    if (Syn.eraError()) { notify(Syn.eraError()); return; }
    delete S.setup.recentred_from;
    if (!runActive() || await ask('Stop the current run and start a new one?', 'Start a new run')) {
      try { await recentreOnStorms(); } catch (e) { console.warn('recentre', e); }
    } else return;
    const s = S.setup;
    if (!(s.storms || []).length && !(s.zones || []).length && !(s.boundaries || []).length && !s.auto_storms.on &&
        !(s.synoptic && s.synoptic.on) && !WildTab.starts(s)) {
      // the viewer only computes the air around storms: an empty run shows nothing
      if (await ask('Start one storm at the map center?\n\nThis run has no cells, initiation zones, fronts or auto outbreak yet, so the map would stay empty. ' +
                    'Cancel starts the run empty; you can place storms later.', 'Start one storm')) {
        s.storms = [stormForm(0, 0)];
        renderLists();
      }
    }
    if (s.domain.mode === 'fixed' && (s.storms || []).length > 1) {
      // the first storm places the domain; one too far from it for both to fit does not start
      const xs = s.storms.map(q => q.x / 1000), ys = s.storms.map(q => q.y / 1000);
      const span = Math.max(Math.max(...xs) - Math.min(...xs), Math.max(...ys) - Math.min(...ys));
      if (span > s.domain.size_km - 60 && !await ask(`Start with storms that do not fit?\n\nThese storms are up to ${span.toFixed(0)} km apart, too far for ` +
          `the fixed ${s.domain.size_km} km domain to hold them all: the ones that do not fit will not start.`, 'Start anyway')) return;
    }
    S.launching = true;
    lastState = ++stateSeq;
    runControls(S.run);
    setStatus('building','Launching');
    try {
      await getJSON('/api/run/new', { settings: S.setup, start: true });
      foldPanel(true);
      S.run = null; S.frames = []; S.lastFrameCount = -1; S.live = true; S.detached = false;
      map.setRaster(null); map.setPPI(null);
      setStatus('building','Building');
    } catch (e) { notify('Could not start: ' + e.message); }
    S.launching = false;
    runControls(S.run);
    poll();
  };
  $('btnPause').onclick = async () => {
    if (!S.run) return;
    $('btnPause').disabled = true;
    try { await api(S.run.status === 'paused' ? '/api/run/resume' : '/api/run/pause', {}); }
    catch(e) { notify(e.message); }
    poll();
  };
  $('btnStop').onclick = async () => {
    const id = S.run?.run_id;
    if (!id || S.stopId || S.launching || !await ask('Stop this run?\n\nSaved frames and Level II files will be kept.', 'Stop run')) return;
    try { await requestStop(id); }
    catch(e) { notify('Could not stop this run. ' + e.message); }
  };
  const applySpeedLimit = async (selEl, custEl, picked) => {
    const isCust = selEl.value === 'custom';
    if (custEl) custEl.classList.toggle('hidden', !isCust);
    if (isCust && custEl && (picked || !(+custEl.value > 0))) { custEl.focus(); return; }      // nothing typed yet: the limit stays
    const lim = isCust ? Math.max(0, +(custEl && custEl.value) || 0) : Math.max(0, +selEl.value || 0);
    if (S.setup) S.setup.speed_limit = lim;
    const otherSel = selEl === $('speed') ? $('liveSpeed') : $('speed');
    const otherCust = custEl === $('speedCustom') ? $('liveSpeedCustom') : $('speedCustom');
    if (otherSel) otherSel.value = selEl.value;
    if (otherCust) { otherCust.value = custEl ? custEl.value : ''; otherCust.classList.toggle('hidden', !isCust); }
    if (S.run) await api('/api/run/speed', { limit: lim });
  };
  $('speed').onchange = () => applySpeedLimit($('speed'), $('speedCustom'), true);
  if ($('speedCustom')) $('speedCustom').onchange = $('speedCustom').oninput = () => applySpeedLimit($('speed'), $('speedCustom'));
  if ($('liveSpeed')) $('liveSpeed').onchange = () => applySpeedLimit($('liveSpeed'), $('liveSpeedCustom'), true);
  if ($('liveSpeedCustom')) $('liveSpeedCustom').onchange = $('liveSpeedCustom').oninput = () => applySpeedLimit($('liveSpeed'), $('liveSpeedCustom'));
  $('gridMotion').onchange = () => { showGridMotion(); applyGridMotion(); };
  for (const id of ['gridU', 'gridV', 'gridFollowMin']) $(id).onchange = applyGridMotion;
  $('windFrame').onchange = showFrame;
  $('radarSel').onchange = () => { S.radar = $('radarSel').value; showFrame(); };
  $('palette').onchange = () => {
    const fam = Colors.PRODUCT_PALETTE[S.product];
    if ((Colors.BUILTIN_PALETTES[fam] || []).length) { try { localStorage.setItem('pal.' + fam, $('palette').value); } catch (e) { /* not kept */ } }
    showOwRange();
    showFrame();
  };
  { let v = 0.1; try { v = localStorage.getItem('ow.max') || v; } catch (e) { /* private window */ } setOwRange(v, false); }
  $('owMax').onchange = () => { setOwRange($('owMax').value); showFrame(); };
  $('smooth').onchange = () => {
    if (map.raster) map.raster.smooth = $('smooth').checked;
    if (map.ppi) { map.ppi.smooth = $('smooth').checked; map._ppiCache = null; }
    map.redraw();
  };
  $('showPatches').onchange = () => map.redraw();
  $('showCounties').onchange = () => { map.showCounties = $('showCounties').checked; map.redraw(); };
  {
    let b = 'plain';
    try { b = localStorage.getItem('arht.basemap') || 'plain'; } catch (e) { /* private window */ }
    if (![...$('basemap').options].some(o => o.value === b)) b = 'plain';
    $('basemap').value = b; map.setBase(b);
    $('basemap').onchange = () => {
      map.setBase($('basemap').value);
      try { localStorage.setItem('arht.basemap', $('basemap').value); } catch (e) { /* private window */ }
      if (window.volBaseChanged) window.volBaseChanged($('basemap').value);
    };
  }
  $('showTorTracks').onchange = () => map.redraw();
  $('showWarnings').onchange = () => map.redraw();
  $('showChasers').onchange = () => { if (!$('showChasers').checked) { S.chasers.list = []; S.chasers.follow = null; } map.redraw(); pollChasers(); };
  $('showStarts').onchange = () => map.redraw();
  // the world radars into GR2Analyst's own site list (gr2sites.py): one Windows permission prompt
  const gr2Note = d => { $('gr2SitesNote').textContent = !d.found ? 'GR2Analyst was not found on this PC.'
    : d.missing ? `${d.missing} of ${d.world} world radars are not in GR2Analyst's site list yet.`
    : `All ${d.world} world radars are in GR2Analyst's site list (restart GR2Analyst if it was open).`; };
  getJSON('/api/gr2/sites', {}).then(gr2Note).catch(() => {});
  $('gr2Add').onclick = () => gr2Change(false);
  $('gr2Switch').onclick = () => gr2Change(true);
  $('gr2Share').onchange = async () => {
    const on = $('gr2Share').checked;
    try { showPollLinks(await getJSON('/api/share', { on })); } catch (e) { $('gr2Share').checked = !on; notify('Sharing: ' + e.message); }
  };
  $('gr2Sites').onclick = async () => {
    $('gr2SitesNote').textContent = 'Waiting for the Windows permission prompt...';
    try { gr2Note(await getJSON('/api/gr2/sites', { install: true })); }
    catch (e) { $('gr2SitesNote').textContent = 'Could not add them: ' + e.message; }
  };
  $('radarKind').onchange = () => { radarEraUI(); map.redraw(); };
  $('radarEra').onchange = radarEraUI;
  radarEraUI();
  $('rpSlider').oninput = () => { S.live = false; $('rpLive').classList.remove('on'); S.frameIdx = +$('rpSlider').value; showFrame(); };
  $('rpPrev').onclick = () => step(-1);
  $('rpNext').onclick = () => step(1);
  $('rpLive').onclick = () => { goLive(); S.frameIdx = S.frames.length - 1; $('rpSlider').value = S.frameIdx; showFrame(); };
  $('rpPlay').onclick = togglePlay;
  document.addEventListener('keydown', e => {
    if (document.querySelector('.modal:not(.hidden)')) return;      // a window is open: the page's keys wait
    if (e.code === 'KeyB' && e.ctrlKey && !e.shiftKey && !e.altKey) { e.preventDefault(); foldPanel(!panelFolded()); return; }
    if (['INPUT', 'TEXTAREA', 'SELECT'].includes(e.target.tagName)) return;
    if (e.code === 'Space' && !e.target.closest('button, a, summary, h3.fold')) { e.preventDefault(); togglePlay(); }
    if (e.code === 'ArrowLeft') step(-1);
    if (e.code === 'ArrowRight') step(1);
    if (e.code === 'Escape' && !(S.tool === 'ruler' && map.rulerClear())) setTool('pan');   // the ruler: clears first
    if (e.code === 'KeyR' && !e.ctrlKey && !e.metaKey && !e.altKey && !e.repeat) setTool('ruler');
    if (S.tool === 'ruler' && e.code === 'Backspace') { e.preventDefault(); map.rulerUndo(); }
    if (S.tool === 'ruler' && (e.code === 'Enter' || e.code === 'NumpadEnter')) { e.preventDefault(); map.rulerFinish(); }
    if ((e.code === 'Enter' || e.code === 'NumpadEnter') && S.tool === 'front') Fronts.finish();
    if ((e.code === 'Enter' || e.code === 'NumpadEnter') && S.tool === 'domshape') finishDomainShape();
  });
  document.body.addEventListener('click', async e => {
    const b = e.target.closest('button');
    if (!b) return;
    if (b.dataset.radar) {
      await removeRadar(b.dataset.radar);
    } else if (b.dataset.storm !== undefined) {
      S.setup.storms.splice(+b.dataset.storm, 1); renderLists(); map.redraw();
    } else if (b.dataset.ndplan !== undefined) {
      if (runActive()) await api('/api/run/nudger/remove', { id: +b.dataset.ndplan });
      else { S.setup.nudgers.splice(+b.dataset.ndplan, 1); renderLists(); }
    } else if (b.dataset.patch !== undefined) {
      if (runActive() && await ask(`Delete patch ${b.dataset.patch} and the storms in it?`, 'Delete patch'))
        await api('/api/run/patch/remove', { id: +b.dataset.patch });
    } else if (b.dataset.release !== undefined) {
      if (runActive()) await api('/api/run/patch/release', { id: +b.dataset.release });
    } else if (b.dataset.zone !== undefined) {
      if (runActive()) await api('/api/run/zone/remove', { id: +b.dataset.zone });
      else { S.setup.zones.splice(+b.dataset.zone, 1); renderLists(); map.redraw(); }
    }
  });
  fillPaletteSelect();
}

function step(d) {
  if (!S.frames.length) return;
  S.live = false; $('rpLive').classList.remove('on');
  const i = S.frameIdx < 0 ? S.frames.length - 1 : S.frameIdx;
  S.frameIdx = Math.max(0, Math.min(S.frames.length - 1, i + d));
  $('rpSlider').value = S.frameIdx;
  showFrame();
}

function goLive() {
  if (S.playing) togglePlay();
  S.live = true; $('rpLive').classList.add('on');
}

let playSeq = 0;                                // one loop at a time: an older one stops itself
function togglePlay() {
  S.playing = !S.playing;
  const seq = ++playSeq;
  $('rpPlay').innerHTML = ico(S.playing ? 'pause' : 'play');
  if (S.playing) {
    S.live = false; $('rpLive').classList.remove('on');
    const tick = async () => {
      if (!S.playing || seq !== playSeq) return;
      if (S.frameIdx >= S.frames.length - 1) S.frameIdx = 0; else S.frameIdx++;
      $('rpSlider').value = S.frameIdx;
      await showFrame();
      setTimeout(tick, 250);
    };
    tick();
  }
}

boot().catch(e => {
  setStatus('error', 'Load failed');
  $('perf').textContent = 'Reload to retry. ' + e.message;
  console.error(e);
});
