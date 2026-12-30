'use strict';
// The performance recorder's page side (arhtmodelviewer/perfrec.py writes the files and reads them back): every frame's
// time, what the page did in the long ones, and once a second how the picture was drawn.  Menu, Display: Performance
// recording, or /chase?record=1; only on the PC running the model, and sent only there.
//
// Off it does nothing: game.js asks PerfRec.on twice a frame, and the functions watched below are wrapped only while it
// is on (the originals are put back after).  On, a frame costs a few additions; a second, one small record.
//
// A second:  { k:'s', t (its first frame's start, ms since 1970), f: [every frame's length, 0.1 ms], cpu: [mean, most ms of
// the page's own frame code], over (ms: what counts as long), slow: [[number in f, code ms, {what: ms}, [what happened]]],
// did: {what: ms in the whole second}, and what game.js's sample() says }.  No names, no chat: numbers and fixed words.
const PerfRec = (() => {
  const SECOND = 1000, SEND = 2000, BEAT = 10000, KEEP = 900;      // KEEP: records held while the server does not answer
  const SLOW_MAX = 40, LONG = 34;
  let env = null, pg = '', id = null, dir = '', mb = 0, seq = 0, rt = 0, lost = 0;
  let out = [], waiting = null, busy = false, timer = 0, sentAt = 0;
  let undo = [], loaf = null, gcReg = null, was = '', hidAt = 0;
  // the frame and the second being added up.  An interval's notes are those from one frame's start to the next's
  let last = 0, began = 0, code = 0, cutN = 0, parts = {}, marks = [], sec = null, cap = 0;
  const clock = () => performance.timeOrigin + performance.now();
  const r1 = v => Math.round(v * 10) / 10;
  const push = d => { out.push(d); if (out.length > KEEP) { lost += out.length - KEEP; out.splice(0, out.length - KEEP); } };

  // ---------------------------------------------------------------- a frame
  // cut: game.js's camera cuts { n, reason } (a respawn, a view switch, a changed setting ...)
  function frame(now, cut) {
    const t0 = performance.now();
    if (cut && cut.n !== cutN) { cutN = cut.n; mark(`cut: ${cut.reason}`); }
    if (last && now > last) {
      const ms = now - last;
      if (!sec) sec = { t: performance.timeOrigin + last, t0: last, f: [], c: 0, cm: 0, slow: [], w: {} };
      sec.f.push(Math.round(ms * 10)); sec.c += code; if (code > sec.cm) sec.cm = code;
      for (const k in parts) sec.w[k] = (sec.w[k] || 0) + parts[k];
      if (ms > over() && sec.slow.length < SLOW_MAX) {
        const p = {};
        for (const k in parts) if (parts[k] >= 1) p[k] = r1(parts[k]);
        sec.slow.push([sec.f.length - 1, r1(code), p, marks.slice()]);
      }
      if (now - sec.t0 >= SECOND) close();
    }
    last = now; code = 0; parts = {}; if (marks.length) marks = [];
    began = t0;
  }
  const done = () => { if (began) { code = performance.now() - began; began = 0; } };
  // over the screen's 30 a second, or over the frame limit in force by a third (a 30 fps cap's frames are not stutters)
  const over = () => Math.max(LONG, cap > 0 ? 1350 / cap : 0);
  // mark('gc'): something happened; note('map', 3.2): it took this long
  const mark = what => { if (marks.length < 8 && !marks.includes(what)) marks.push(String(what).slice(0, 40)); };
  const note = (what, ms) => { parts[what] = (parts[what] || 0) + ms; };

  function close() {
    const s = sec; sec = null;
    if (!s || !s.f.length) return;
    const d = { k: 's', t: Math.round(s.t), f: s.f, cpu: [r1(s.c / s.f.length), r1(s.cm)], over: r1(over()) };
    if (s.slow.length) d.slow = s.slow;
    const w = {};
    for (const k in s.w) if (s.w[k] >= 1) w[k] = r1(s.w[k]);
    if (Object.keys(w).length) d.did = w;
    const m = performance.memory;                     // (Chrome: rounded, and new only every 20 minutes or so)
    if (m) d.heap = Math.round(m.usedJSHeapSize / 1048576);
    try {
      const { set, ...now } = env.sample() || {};
      for (const k in now) if (now[k] !== undefined && now[k] !== null) d[k] = typeof now[k] === 'number' ? Math.round(now[k] * 1000) / 1000 : now[k];
      cap = +now.cap || 0;
      const j = JSON.stringify(set || {});
      if (j !== was) { was = j; push({ k: 'set', t: d.t, ...set }); }
    } catch (e) { d.bad = 1; }
    push(d);
  }

  // ---------------------------------------------------------------- what is watched while it is on
  function wrap(o, name, what) {
    const f = o && o[name];
    if (typeof f !== 'function') return;
    const own = Object.prototype.hasOwnProperty.call(o, name);
    const g = function (...a) { const t = performance.now(); try { return f.apply(this, a); } finally { note(what, performance.now() - t); } };
    o[name] = g;
    if (o[name] === g) undo.push(() => { if (o[name] === g) { if (own) o[name] = f; else delete o[name]; } });
  }
  function on(target, type, f) { target.addEventListener(type, f); undo.push(() => target.removeEventListener(type, f)); }
  function watch() {
    const { render: R, world: W, gl, view } = env;
    wrap(R, 'setVolume', 'volume'); wrap(R, 'setFar', 'far'); wrap(R, 'setRoads', 'roads'); wrap(R, 'setBuildings', 'buildings');
    wrap(R, 'setTrees', 'trees'); wrap(R, 'setLamps', 'lamps'); wrap(W, 'update', 'map'); wrap(W, 'start', 'map');
    const G = gl && gl();
    for (const n of ['compileShader', 'linkProgram', 'getProgramParameter', 'getShaderParameter']) wrap(G, n, 'shader');
    for (const n of ['texImage3D', 'texSubImage3D']) wrap(G, n, 'tex3d');
    for (const n of ['texImage2D', 'texSubImage2D', 'generateMipmap']) wrap(G, n, 'tex2d');
    wrap(G, 'bufferData', 'buffers');
    on(window, 'resize', () => mark('resize'));
    on(document, 'visibilitychange', () => (document.visibilityState === 'hidden' ? hidden() : shown()));
    on(window, 'pagehide', () => { close(); send(true); });
    if (view) on(view, 'webglcontextlost', () => { push({ k: 'ev', t: clock(), e: 'context lost' }); });
    // the browser's own account of frames over 50 ms: which of the page's scripts ran, and for how long (Chrome)
    const types = typeof PerformanceObserver === 'function' ? PerformanceObserver.supportedEntryTypes || [] : [];
    const type = ['long-animation-frame', 'longtask'].find(t => types.includes(t));
    if (type) {
      loaf = new PerformanceObserver(l => { for (const e of l.getEntries()) long(e); });
      loaf.observe({ type });
    }
    // a throwaway object's end tells that the browser has just cleared out memory; the next one waits for the next time
    if (typeof FinalizationRegistry === 'function') {
      const reg = gcReg = new FinalizationRegistry(() => { if (gcReg !== reg) return; mark('gc'); reg.register({}, 0); });
      reg.register({}, 0);
    }
  }
  function long(e) {
    if (document.hidden) return;
    const S = (e.scripts || []).map(s => [`${s.sourceFunctionName || String(s.invokerType || '')} ${String(s.sourceURL || '').split(/[?#]/)[0].split('/').pop()}`.trim(), Math.round(s.duration)]);
    push({ k: 'long', t: performance.timeOrigin + e.startTime, ms: Math.round(e.duration), block: Math.round(e.blockingDuration || 0),
           scripts: S.sort((a, b) => b[1] - a[1]).slice(0, 3) });
  }
  function hidden() { if (hidAt) return; close(); last = 0; hidAt = performance.now(); push({ k: 'hid', t: clock() }); send(true, true); }
  function shown() { if (!hidAt) return; push({ k: 'vis', t: clock(), ms: Math.round(performance.now() - hidAt) }); hidAt = 0; last = 0; }

  // ---------------------------------------------------------------- to the server
  // One batch at a time, kept until it is answered and numbered, so one sent twice is written once.  leaving: the page may
  // be gone before an answer; what is not on its way yet goes by beacon
  const post = (what, body, keep) => fetch(`/api/perf/${what}`, { method: 'POST', keepalive: keep, headers: { 'Content-Type': 'application/json' }, body: typeof body === 'string' ? body : JSON.stringify(body) })
    .then(r => { if (!r.ok) throw Error(String(r.status)); return r.json(); });
  function batch(bye) {
    const b = { id, pg, n: ++seq, rt: r1(rt), lost, lines: out.splice(0, 300) };   // (at most: the server takes no more than 512 KB at once)
    if (bye) b.bye = 1;
    lost = 0;
    return b;
  }
  const text = b => { b.sent = clock(); return JSON.stringify(b); };
  function send(leaving, stays) {
    if (!api.on) return null;
    if (leaving) {
      const b = batch(!stays), s = text(b);
      if (!(navigator.sendBeacon && navigator.sendBeacon('/api/perf/add', s))) { out = b.lines.concat(out); lost += b.lost; }
      return null;
    }
    if (busy || (!waiting && !out.length && performance.now() - sentAt < BEAT)) return null;
    waiting = waiting || batch();
    busy = true; sentAt = performance.now();
    const t = sentAt, s = text(waiting), mine = id;
    return post('add', s, s.length < 60000).then(d => {
      if (id !== mine) return;
      rt = performance.now() - t; waiting = null; mb = d.mb || 0;
      if (!d.on) { off(); env.say?.('The performance recording has ended (its size limit, or stopped elsewhere)', 5000); }
    }).catch(() => { /* the server is starting again, say: the same batch the next time */ }).finally(() => { busy = false; });
  }

  // ---------------------------------------------------------------- on and off
  // e: { sample() -> this second's numbers, start() -> the start's, render, world, gl(), view, say, changed(on) }
  function init(e) { env = e; }
  async function start() {
    if (api.on || !env) return api.on;
    const d = await post('start', {});
    if (api.on) return true;
    id = d.id; dir = d.dir; pg = Math.random().toString(36).slice(2, 8);
    seq = lost = rt = 0; out = []; waiting = null; busy = false; was = ''; hidAt = 0;
    last = began = code = cap = 0; parts = {}; marks = []; sec = null; sentAt = performance.now();
    api.on = true;
    let more = {};
    try { more = env.start?.() || {}; } catch (e) { /* (less in the first line) */ }
    push({ k: 'start', t: clock(), ...more });
    watch();
    if (document.visibilityState === 'hidden') hidden();
    timer = setInterval(() => send(), SEND);
    env.changed?.(true);
    return true;
  }
  function off() {
    if (!api.on) return;
    api.on = false;
    clearInterval(timer);
    for (const f of undo.reverse()) f();
    undo = []; loaf?.disconnect(); loaf = gcReg = null; sec = null; out = []; waiting = null;
    env.changed?.(false);
  }
  async function stop() {
    if (!api.on) return;
    close();
    push({ k: 'end', t: clock() });
    const rest = waiting ? [waiting] : [], mine = id;
    while (out.length) rest.push(batch());
    off();
    for (const b of rest) await post('add', text(b)).catch(() => {});
    await post('stop', { id: mine }).catch(() => {});
  }
  const api = { on: false, init, start, stop, frame, done, mark, note, info: () => ({ on: api.on, id, dir, mb }), _send: send };
  return api;
})();
if (typeof module !== 'undefined') module.exports = PerfRec; else window.PerfRec = PerfRec;
