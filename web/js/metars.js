'use strict';
// Simulated METARs (arhtmodelviewer/metars.py) on the map: a station plot at each real ASOS site near the run
// (wind barb, temperature red, dewpoint green, gust orange, weather blue), the observation of the frame shown
// (the latest while live).  Click a station: its METAR decoded, the run's peak gust there and its last hours.
const Metar = (() => {
  let data = null;             // { t, stations } of the time loaded
  let key = '';                // run, version and time of what is loaded / loading
  let busy = false;
  let open = null;             // the icao whose card is open
  const KT = 0.514444;

  function frameT() {
    const fr = S.frames.length ? S.frames[S.frameIdx < 0 ? S.frames.length - 1 : Math.min(S.frameIdx, S.frames.length - 1)] : null;
    return fr && !S.live ? fr.t : null;
  }
  function on() { return $('showMetars').checked && S.run && S.run.metars_version; }

  async function load() {
    if (!on() || busy) return;
    const t = frameT();
    const k = `${S.run.run_id}/${S.run.metars_version}/${t === null ? 'live' : Math.floor(t / 600)}`;
    if (k === key) return;
    busy = true;
    try {
      data = await getJSON('/api/metars' + (t === null ? '' : `?t=${t}`));
      key = k;
      map.redraw();
      if (open) card(open, true);
    } catch (e) { /* the next poll tries again */ }
    busy = false;
  }

  const fmtT = (c, us) => Math.round(us ? c * 9 / 5 + 32 : c);

  // the barb: staff toward where the wind comes from, feathers on its clockwise side
  function barb(g, x, y, dir, kt) {
    if (kt < 1) {
      g.beginPath(); g.arc(x, y, 4.5, 0, 7); g.stroke();
      return;
    }
    const a = dir * Math.PI / 180;
    const ux = Math.sin(a), uy = -Math.cos(a);            // along the staff (screen: y down)
    const px = -uy, py = ux;                              // clockwise of it
    const F = 11, foot = 8;                               // foot: the free staff next to the station
    // what it carries, from the staff's end in; the staff grows outward to hold it (as metars._marks)
    const marks = [];
    let left = Math.round(kt / 5) * 5, d = 0;
    while (left >= 50) { marks.push([d, 50]); d += 8; left -= 50; }
    if (marks.length) d += 1.5;
    while (left >= 10) { marks.push([d, 10]); d += 4.2; left -= 10; }
    if (left >= 5) marks.push([d || 4.2, 5]);
    const last = marks[marks.length - 1];
    const L = Math.max(22, foot + (last ? last[0] + (last[1] === 50 ? 6 : 0) : 0));
    const fx = 0.42 * ux + 0.91 * px, fy = 0.42 * uy + 0.91 * py;
    g.beginPath(); g.moveTo(x, y); g.lineTo(x + ux * L, y + uy * L);
    const tris = [];
    for (const [down, v] of marks) {
      const bx = x + ux * (L - down), by = y + uy * (L - down), f = v === 10 ? F : 0.55 * F;
      if (v === 50) tris.push([bx, by, bx - ux * 6, by - uy * 6, bx + px * F + ux * 1.5, by + py * F + uy * 1.5]);
      else { g.moveTo(bx, by); g.lineTo(bx + fx * f, by + fy * f); }
    }
    g.stroke();
    for (const t of tris) {
      g.beginPath(); g.moveTo(t[0], t[1]); g.lineTo(t[2], t[3]); g.lineTo(t[4], t[5]); g.closePath(); g.fill();
    }
  }

  // a station's wind for its barb: as observed, or less the storm motion while the wind map is storm-relative (none
  // while that map has no storm motion)
  function barbWind(s) {
    if (S.product !== 'wspd' || $('windFrame').value !== 'storm') return s;
    const sm = S.rasterInfo && S.rasterInfo.header.storm_motion;
    if (!sm) return null;
    // the station's direction is from true north, the storm motion along the map's grid: turned by the angle between them
    const p = map.proj, turn = p.n * (map.inv(s.x / 1000, s.y / 1000)[1] - p.lon0) * Math.PI / 180;
    const a = s.dir * Math.PI / 180, b = Math.atan2(-sm.u, -sm.v) + turn, c = Math.hypot(sm.u, sm.v) / KT;
    const x = s.kt * Math.sin(a) - c * Math.sin(b), y = s.kt * Math.cos(a) - c * Math.cos(b);     // toward where it comes from
    return { dir: Math.atan2(x, y) * 180 / Math.PI, kt: Math.hypot(x, y) };
  }

  function draw(g, m) {
    if (!on()) return;
    load();
    if (!data || !data.stations.length) return;
    const W = g.canvas.width, H = g.canvas.height;
    // thin the plots out when zoomed out: one per ~46 px cell, stations in or near storms first
    const taken = new Set();
    const list = data.stations.slice().sort((a, b) => (b.wx ? 1 : 0) - (a.wx ? 1 : 0) || b.kt - a.kt);
    g.save();
    g.lineCap = 'round'; g.lineJoin = 'round';
    g.font = 'bold 11px Segoe UI'; g.textBaseline = 'middle';
    for (const s of list) {
      const [x, y] = m.toScreen(s.x / 1000, s.y / 1000);
      if (x < -30 || y < -30 || x > W + 30 || y > H + 30) continue;
      if (s.net && m.scale < 1.2) continue;             // (the mesonets' from about the zoom where they fit)
      const cell = Math.floor(x / 46) + ',' + Math.floor(y / 46);
      if (taken.has(cell)) continue;
      taken.add(cell);
      s._sx = x; s._sy = y;
      const w = barbWind(s);
      g.strokeStyle = 'rgba(0,0,0,.75)'; g.fillStyle = 'rgba(0,0,0,.75)'; g.lineWidth = 3.6;
      if (w) barb(g, x, y, w.dir, w.kt);
      g.strokeStyle = '#fff'; g.fillStyle = '#fff'; g.lineWidth = 1.5;
      if (w) barb(g, x, y, w.dir, w.kt);
      g.beginPath(); g.arc(x, y, 2.6, 0, 7); g.fill();
      const txt = (str, tx, ty, col, align) => {
        g.textAlign = align;
        g.lineWidth = 3; g.strokeStyle = 'rgba(0,0,0,.8)'; g.strokeText(str, tx, ty);
        g.fillStyle = col; g.fillText(str, tx, ty);
      };
      txt(fmtT(s.t_c, s.us), x - 7, y - 9, '#ff6b6b', 'right');
      txt(fmtT(s.td_c, s.us), x - 7, y + 9, '#5ee07a', 'right');
      if (s.gust) txt('G' + s.gust, x + 8, y + 9, '#ffbe3c', 'left');
      if (s.wx) txt(s.wx.split(' ')[0], x - 7, y + 22, '#7cc8ff', 'right');
    }
    g.restore();
  }

  function hit(x, y) {
    if (!on() || !data) return null;
    const [px, py] = map.toScreen(x, y);
    let best = null, bd = 20;            // the whole plot: the station, its barb's foot and the numbers left of it
    for (const s of data.stations) {
      if (s._sx === undefined) continue;
      const d = Math.hypot(s._sx - 6 - px, s._sy - py);
      if (d < bd) { bd = d; best = s; }
    }
    return best;
  }

  const kt2 = kt => `${Math.round(kt)} kt · ${Math.round(kt * 1.15078)} mph`;
  const temp = c => `${Math.round(c * 9 / 5 + 32)}°F · ${c.toFixed(1)}°C`;
  const COVER = { FEW: 'few', SCT: 'scattered', BKN: 'broken', OVC: 'overcast' };

  async function card(icao, quiet) {
    const el = $('metarCard');
    if (!icao) { el.classList.add('hidden'); open = null; return; }
    const t = frameT();
    let d;
    try { d = await getJSON(`/api/metar?icao=${icao}` + (t === null ? '' : `&t=${t}`)); } catch (e) {
      if (!quiet) { el.classList.add('hidden'); open = null; }
      return;
    }
    open = icao;
    const o = d.latest;
    const when = ms => new Date(ms).toISOString().slice(11, 16) + 'Z';
    const at = tt => when(d.start_ms + tt * 1000);
    const row = (a, b) => `<div class="cyc-row"><span>${a}</span><span>${b}</span></div>`;
    const sky = o.sky.length ? o.sky.map(([c, f]) => `${COVER[c]} ${Math.round(f / 100) * 100} ft`).join(', ') : 'clear below 12,000 ft';
    const wind = o.kt === 0 && !o.gust ? 'calm' : `${String(o.dir).padStart(3, '0')}° at ${kt2(o.kt)}` + (o.gust ? `, gusting ${o.gust} kt` : '');
    const hist = d.history.map(h => `<tr><td>${at(h.t)}</td><td>${h.kt === 0 && !h.gust ? 'calm' : String(h.dir).padStart(3, '0') + '/' + h.kt + (h.gust ? 'G' + h.gust : '')}</td>` +
      `<td>${Math.round(h.peak10)}</td><td>${fmtT(h.t_c, d.us)}/${fmtT(h.td_c, d.us)}</td><td>${h.slp.toFixed(1)}</td><td>${h.wx || ''}</td></tr>`).join('');
    $('metarCard').innerHTML = `<div class="cyc-head"><span class="cyc-badge" style="background:#7cc8ff">${d.net ? 'MESONET' : 'METAR'}</span>
      ${d.icao} <span class="metar-name">${d.name}</span><button class="cyc-x" title="Close">✕</button></div>
      <div class="metar-raw">${o.metar}</div>
      ${row('Observed', at(o.t) + (o.in_storm ? ' · in the storm grid' : ' · environment'))}
      ${row('Wind (2-min mean)', wind)}
      ${row('Peak gust, last 10 min', `${kt2(o.peak10)} from ${String(o.peak10_dir).padStart(3, '0')}°`)}
      ${row('Peak gust, last hour', `${kt2(o.pk[0])} at ${at(o.pk[2])}`)}
      ${row('<b>Max gust this run</b>', `<b>${kt2(d.best[0])}</b> from ${String(d.best[1]).padStart(3, '0')}° at ${at(d.best[2])}`)}
      ${row('Temperature', temp(o.t_c))}
      ${row('Dewpoint', temp(o.td_c) + ` · RH ${o.rh}%`)}
      ${row('Sea-level pressure', `${o.slp.toFixed(1)} hPa · altimeter ${o.alt.toFixed(2)} inHg`)}
      ${d.net ? '' : row('Visibility', `${o.vis >= 10 ? '10+' : o.vis.toFixed(2).replace(/\.?0+$/, '')} mi`)}
      ${d.net ? '' : row('Weather', o.wx || 'none')}
      ${d.net ? row('Network', d.net) : row('Sky (ceilometer)', sky)}
      ${o.tops_ft ? row('Cloud tops overhead', `${Math.round(o.tops_ft / 1000)},000 ft`) : ''}
      ${o.dbz !== null && o.dbz > 5 ? row('Reflectivity overhead', `${o.dbz.toFixed(0)} dBZ · ${o.rate.toFixed(1)} mm/h`) : ''}
      ${row('Rain, last hour / run', `${o.p1h.toFixed(2)} in / ${o.ptot.toFixed(2)} in`)}
      ${o.tor_km !== null && o.tor_km < 60 ? row('Nearest tornado', `${o.tor_km.toFixed(1)} km`) : ''}
      ${row('Elevation', `${Math.round(d.elev)} m (the model ground is ${Math.round(d.model_ground)} m)`)}
      <table class="metar-hist"><tr><th>Time</th><th>Wind</th><th>Pk</th><th>${d.us ? '°F' : '°C'}</th><th>SLP</th><th>Wx</th></tr>${hist}</table>`;
    const s = data && data.stations.find(q => q.icao === icao);
    if (s && s._sx !== undefined && !quiet) {
      el.style.left = Math.max(8, Math.min(s._sx + 22, el.parentElement.clientWidth - 400)) + 'px';
    }
    el.classList.remove('hidden');
    if (s && s._sy !== undefined && !quiet)      // (its height is known once shown)
      el.style.top = Math.max(8, Math.min(Math.max(s._sy - 40, 60), el.parentElement.clientHeight - el.offsetHeight - 8)) + 'px';
  }

  function onPoll() { if (on()) load(); }

  function init() {
    $('showMetars').onchange = () => { key = ''; if (!$('showMetars').checked) card(null); map.redraw(); };
    $('metarCard').addEventListener('click', e => { if (e.target.closest('.cyc-x')) card(null); });
  }

  return { init, draw, hit, card, onPoll, barbWind };
})();
window.Metar = Metar;
