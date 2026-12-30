'use strict';
// Winter mode and wildfires on the main page (winter.py, fire.py): the Snow and Fire tabs, its one-click setups, the tool that
// lights a fire, and the map's picture of the lake, the burnt ground and the flames at the frame shown.
const WildTab = (() => {
  const num = (id, lo, hi, d) => { const v = parseFloat($(id).value); return isFinite(v) ? Math.min(hi, Math.max(lo, v)) : d; };
  // the lakes offered: the map's centre, the wind along the lake (from), the domain that holds it and its lee shore
  const LAKES = { ontario: { at: [43.62, -77.2], wind: 275, km: 400 }, erie: { at: [42.35, -80.6], wind: 245, km: 460 } };
  const F = { ver: -1, grid: null, d: null, busy: false, at: 0, run: null, pic: null, picKey: '' };

  function apply(s) {
    const D = (S.defaults && S.defaults.settings) || {}, w = { ...(D.winter || {}), ...(s.winter || {}) }, f = { ...(D.fire || {}), ...(s.fire || {}) };
    $('winOn').checked = !!w.on; $('winKind').value = w.kind === 'blizzard' ? 'blizzard' : 'lake';
    $('winLakeC').value = w.lake_c ?? 5; $('winLen').value = w.length_km ?? 160; $('winWid').value = w.width_km ?? 60;
    $('winPack').value = w.snowpack_cm ?? 5; $('winFall').value = w.snowfall ?? 2.5; $('winDomain').value = w.domain_km ?? 240;
    if (w.lake !== 'real') $('winLake').value = 'ideal';
    else if ($('winLake').value === 'ideal') $('winLake').value = Math.abs((s.map || {}).lat0 - LAKES.erie.at[0]) < 0.6 ? 'erie' : 'ontario';
    $('fireOn').checked = !!f.on; $('fireHeat').checked = f.heat !== false; $('fireCure').value = f.curing ?? 95;
    $('fireSpot').checked = f.spotting !== false; $('fireCrown').checked = !!f.crown; $('fireFuel').value = Math.min(13, Math.max(0, Math.round(+f.fuel) || 0));
    s.fire = f;
    show(); render();
  }
  const winter = () => ({ on: $('winOn').checked, kind: $('winKind').value, lake: $('winLake').value === 'ideal' ? 'ideal' : 'real',
    lake_c: num('winLakeC', 0, 25, 5), length_km: num('winLen', 10, 600, 160), width_km: num('winWid', 5, 400, 60),
    angle: windDir(), snowpack_cm: num('winPack', 0, 100, 5), snowfall: num('winFall', 0, 15, 2.5), domain_km: num('winDomain', 48, 800, 240) });
  const fire = () => ({ ...(S.setup.fire || {}), on: $('fireOn').checked, heat: $('fireHeat').checked, curing: num('fireCure', 20, 100, 95),
    spotting: $('fireSpot').checked, crown: $('fireCrown').checked, fuel: +$('fireFuel').value,
    ignitions: (S.setup.fire || {}).ignitions || [] });
  const windDir = () => (LAKES[$('winLake').value] || { wind: 270 }).wind;

  function show() {
    const lake = $('winKind').value === 'lake';
    $('winLakeBox').classList.toggle('hidden', !lake); $('winBlizBox').classList.toggle('hidden', lake);
    $('winIdeal').classList.toggle('hidden', $('winLake').value !== 'ideal');
  }
  // a run of its own: the grid still on the ground, the built-in core, nothing that starts storms
  function clean(grid, every) {
    $('hurOn').checked = false; $('envSource').value = 'sounding'; $('envSource').dispatchEvent(new Event('change'));
    $('terrainKind').value = ''; showTerrain();
    $('physSuite').value = ''; showSuite(); $('optCor').checked = false; $('optDrag').checked = true;
    $('grid').value = grid; $('gridMotion').value = 'none'; showGridMotion(); $('frameEvery').value = every;
    $('optSteady').checked = true; $('olOn').checked = false;
    Object.assign(S.setup, { storms: [], zones: [], boundaries: [], cyclones: [], fire_area: null, wind_brushes: [], sounding_pockets: [], nudgers: [] });
    clearSoundingMods();
  }
  async function snow(kind) {
    clean('1km', '120');
    $('winOn').checked = true; $('fireOn').checked = false; $('winKind').value = kind;
    const L = kind === 'lake' ? LAKES[$('winLake').value] : null;
    if (L) { $('grid').value = '2km'; $('winDomain').value = L.km; $('lat0').value = L.at[0]; $('lon0').value = L.at[1]; } else $('winDomain').value = kind === 'lake' ? 240 : 160;
    if (kind === 'lake') $('winLakeC').value = 8;
    show(); readSetupFromForm(); showDomain();
    if (L && !runActive()) await recenterSetup();
    await loadSounding({ wild: kind === 'lake' ? { kind, t_sfc: -11, rh: 0.85, wind_dir: windDir() } : { kind } });
    pick(kind === 'lake' ? 'snow' : 'vis');
  }
  // 500 m: a plume narrower than a cell cannot rise as one
  function fireRun(km, fuel) {
    clean('500m', '60');
    $('winOn').checked = false; $('fireOn').checked = true; $('fireFuel').value = fuel;
    $('domainMode').value = 'fixed'; $('domainShape').value = 'rect'; $('domainSize').value = km; $('domainSizeY').value = km;
    readSetupFromForm(); showDomain();
  }
  async function fireWeather() {
    fireRun(80, 0);
    if ($('fireShift').checked) {
      // a dry front from the north-west over the fire about 35 minutes in
      const at = +$('fireShiftMin').value || 35, v = 14, hd = 120 * Math.PI / 180, n = [Math.sin(hd), Math.cos(hd)], a = [-n[1], n[0]], d = v * 60 * at;
      const c = [-15000 - n[0] * d, -n[1] * d];
      S.setup.boundaries = [{ kind: 'cold', points: [[c[0] - a[0] * 90000, c[1] - a[1] * 90000], [c[0] + a[0] * 90000, c[1] + a[1] * 90000]],
                              init_rate: 0, speed: v, heading: 120, dq: 0 }];
    }
    S.setup.fire = { ...fire(), on: true, ignitions: [{ x: -15000, y: 0, at_min: 5 }] };
    await loadSounding({ wild: { kind: 'fire' } });
    pick('wspd'); renderLists();
  }
  async function pyro(crown) {
    $('fireHeat').checked = $('fireSpot').checked = true; $('fireCrown').checked = !!crown;
    if (crown) { $('lat0').value = 44.0; $('lon0').value = -103.75; }         // the Black Hills: mostly conifers
    fireRun(64, crown ? 0 : 6);
    if (crown && !runActive()) await recenterSetup();
    // a line across the sounding's low-level wind (from 240 deg), its middle 12 km upwind of the map's
    const a = 240 * Math.PI / 180, u = [Math.sin(a), Math.cos(a)];
    S.setup.fire = { ...fire(), ignitions: [-3, -2, -1, 0, 1, 2, 3].map(i => ({ x: Math.round(12000 * u[0] - 700 * i * u[1]), y: Math.round(12000 * u[1] + 700 * i * u[0]), at_min: 1 })) };
    await loadSounding({ wild: { kind: 'pyrocu' }, title: crown ? 'Crown fire: conifers, hot and dry under moist middle levels' : 'Pyrocumulus: hot and dry under moist middle levels' });
    pick('wmax'); renderLists();
  }
  function pick(p) { setProduct(p); render(); map.redraw(); }

  async function place(x, y) {
    if (runActive()) await api('/api/run/ignite', { x: x * 1000, y: y * 1000 });
    else {
      S.setup.fire = { ...fire(), on: true }; S.setup.fire.ignitions = [...S.setup.fire.ignitions, { x: x * 1000, y: y * 1000, at_min: num('fireAt', 0, 600, 5) }];
      $('fireOn').checked = true; render();
    }
  }
  function render() {
    const L = ((S.setup || {}).fire || {}).ignitions || [];
    setHTML('fireList', L.map((g, i) => `<div class="item"><div>Fire ${i + 1} <span class="meta">at ${(g.x / 1000).toFixed(0)}, ${(g.y / 1000).toFixed(0)} km, +${esc(g.at_min || 0)} min</span></div><button data-fireremove="${i}" title="Remove">✕</button></div>`).join(''));
  }

  // ---------------------------------------------------------------- the running fire, at the frame shown
  const shownTime = () => { const f = S.frames[S.frameIdx]; return f && typeof f === 'object' ? f.t : typeof f === 'number' ? f : S.run ? S.run.t : 0; };
  async function onPoll() {
    const r = S.run, info = $('fireInfo');
    if (!r || !r.wild || !r.wild.fire) { if (F.d) { F.d = F.grid = null; F.ver = -1; map.redraw(); } if (info) info.textContent = ''; return; }
    if (F.run !== r.run_id) { F.run = r.run_id; F.ver = -1; F.grid = null; }
    const t = shownTime();
    if (F.busy) return;
    F.busy = true;
    try {
      const d = (await getJSON(`/api/c/wild?x=0&y=0&v=${F.ver}${t !== undefined ? `&t=${t}` : ''}`)).fire;
      if (d) {
        F.d = d; F.ver = d.ver;
        if (d.grid) { const b = atob(d.grid.arr), a = new Uint16Array(b.length / 2); for (let i = 0; i < a.length; i++) a[i] = b.charCodeAt(2 * i) | b.charCodeAt(2 * i + 1) << 8; F.grid = { ...d.grid, a, cell: d.cell }; F.picKey = ''; }
        if (info) info.textContent = d.t > 0 && !d.area_ha ? 'Lit, not spreading yet' : d.t > 0 ? `${d.area_ha >= 100 ? (d.area_ha / 100).toFixed(1) + ' km²' : d.area_ha.toFixed(0) + ' ha'} burnt by now · head ${(d.ros * 3.6).toFixed(1)} km/h, flames ${d.flame_m.toFixed(0)} m · ` +
          `wind there ${d.wind.toFixed(0)} m/s from ${d.wdir.toFixed(0)}° · fuel ${d.mc.toFixed(1)}% moist · heat ${d.gw.toFixed(d.gw < 10 ? 1 : 0)} GW · ${d.embers} lit by embers` + (d.crown_ha ? ` · crowns: ${d.crown.toFixed(0)}% of the front, ${d.crown_ha >= 100 ? (d.crown_ha / 100).toFixed(1) + ' km²' : d.crown_ha.toFixed(0) + ' ha'} so far` : '') + (d.out ? ' · burnt out' : '') + (d.shift ? ` · wind shift at +${Math.round(d.shift.t / 60)} min` : '') + (d.full ? ' · at the largest area the model holds: it stops there' : '') : '';
        map.redraw();
      }
    } catch (e) { /* the next poll */ }
    F.busy = false;
  }
  function picture(t) {
    const g = F.grid, key = `${F.ver}/${Math.round(t / 10)}`;
    if (key === F.picKey) return F.pic;
    const c = F.pic || (F.pic = document.createElement('canvas'));
    c.width = g.nx; c.height = g.ny;
    const x = c.getContext('2d'), im = x.createImageData(g.nx, g.ny);
    for (let j = 0; j < g.ny; j++) for (let i = 0; i < g.nx; i++) {
      const v = g.a[j * g.nx + i], o = 4 * ((g.ny - 1 - j) * g.nx + i);
      if (!v) continue;
      const age = t - g.t0 - (v - 1) * g.tick;
      if (age < 0) continue;
      const k = age < 90 ? [255, 190, 60, 255] : age < 300 ? [225, 80, 25, 245] : [45, 30, 28, 205];
      for (let q = 0; q < 4; q++) im.data[o + q] = k[q];
    }
    x.putImageData(im, 0, 0); F.picKey = key;
    return c;
  }
  function draw(g, m) {
    const live = runActive(), s = live ? S.run.settings : S.setup, w = (s || {}).winter || {}, now = !!(S.run && S.run.wild);
    const at = (x, y) => m.toScreen(x / 1000, y / 1000);
    if (w.on && w.kind === 'lake' && w.lake !== 'real') {
      const a = (w.angle || 0) * Math.PI / 180, L = w.length_km / 2, B = w.width_km / 2, [cx, cy] = m.toScreen(Math.sin(a) * L / 2, Math.cos(a) * L / 2);
      g.beginPath(); g.ellipse(cx, cy, L * m.scale, B * m.scale, a - Math.PI / 2, 0, 2 * Math.PI);
      g.fillStyle = 'rgba(40,110,200,0.12)'; g.fill(); g.strokeStyle = '#69b4ff'; g.lineWidth = 1.5; g.stroke();
      g.fillStyle = '#a8d4ff'; g.font = '11px sans-serif'; g.fillText(`Lake ${w.lake_c} °C`, cx - 26, cy + 4);
    }
    if (!live && w.on) { const h = w.domain_km / 2, [x0, y0] = m.toScreen(-h, h), [x1, y1] = m.toScreen(h, -h); g.setLineDash([5, 5]); g.strokeStyle = '#8fb'; g.strokeRect(x0, y0, x1 - x0, y1 - y0); g.setLineDash([]); }
    if (!live) for (const q of ((s || {}).fire || {}).on ? s.fire.ignitions || [] : []) flame(g, ...at(q.x, q.y));
    if (!now || !F.d || !F.grid) return;
    const G = F.grid, t = F.d.t, [x0, y0] = at(G.x0, G.y0 + G.ny * G.cell), [x1, y1] = at(G.x0 + G.nx * G.cell, G.y0);
    if (x1 - x0 < 10) { flame(g, (x0 + x1) / 2, (y0 + y1) / 2); }
    g.imageSmoothingEnabled = false; g.drawImage(picture(t), x0, y0, x1 - x0, y1 - y0);
  }
  function flame(g, x, y) {
    g.beginPath(); g.moveTo(x, y - 11); g.quadraticCurveTo(x + 9, y, x, y + 6); g.quadraticCurveTo(x - 9, y, x, y - 11);
    g.fillStyle = '#ff7a1f'; g.fill(); g.strokeStyle = '#200'; g.lineWidth = 1; g.stroke();
  }
  function init() {
    $('winSetup').onclick = () => snow($('winKind').value).catch(e => notify('Winter mode: ' + e.message));
    $('fireSetup').onclick = () => fireWeather().catch(e => notify('Fire weather: ' + e.message));
    $('crownSetup').onclick = () => pyro(true).catch(e => notify('Crown fire: ' + e.message));
    $('pyroSetup').onclick = () => pyro().catch(e => notify('Pyrocumulus: ' + e.message));
    for (const id of ['winKind', 'winLake']) $(id).onchange = show;
    for (const id of ['winOn', 'winKind', 'winLake', 'winLen', 'winWid', 'winDomain', 'winLakeC', 'fireOn']) $(id).addEventListener('change', () => { if (S.setup) { S.setup.winter = winter(); S.setup.fire = fire(); } map.redraw(); });
    $('toolIgnite').onclick = () => setTool('ignite');
    $('fireList').addEventListener('click', e => { const b = e.target.closest('button[data-fireremove]'); if (b) { S.setup.fire.ignitions.splice(+b.dataset.fireremove, 1); render(); map.redraw(); } });
    $('winTry').onclick = () => window.open('/chase?scene=snow'); $('fireTry').onclick = () => window.open('/chase?scene=fire');
  }
  const starts = s => !!((s.winter || {}).on || ((s.fire || {}).on && (s.fire.ignitions || []).length));
  return { init, apply, winter, fire, place, draw, onPoll, render, starts };
})();
