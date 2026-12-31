'use strict';
// (3.4.11) Menu, Bug report: one web page (.html) with a picture of the view and what helps to find a fault, shown as it
// will be, then saved on this PC.  Nothing is sent anywhere.
//
// What goes in is an ALLOWLIST: every line is made here from a number, a yes or no, or a word from a fixed list, so chat,
// players' names, addresses, join links, tokens and folder names have no way in.  Nothing is copied and then cleaned.
// The one text from outside is the graphics card's name, kept to the characters such names are made of.
// Page errors keep the script, the line and those words that are in WORDS; any other word (it could be a name or a
// folder) becomes "…" and any number "#".
const BugReport = (() => {
  const VERSION = '3.5.4.10';                       // (tests/bugreport.cjs: the same as CHANGELOG.md's first line)
  const KEEP = 20, PNG_MAX = 6e6;                   // errors kept; bytes of picture above which it is a JPEG
  const WORDS = new Set((`a an and are argument arguments array as assignment at attribute audio be bigint bind bloom boolean buffer bytes call called
    cannot canvas car cars chase clear cloud clouds code compile compiled complete connection const context convert could create data debris decal declaration
    decode defined delete depth divide draw driver dust empty enough error errors exceeded exceeds expected extension failed far fetch file float for format fragment
    framebuffer from function gl gpu grid ground has height hooks identifier image in incomplete index init initialization input instance integer invalid is it iterable
    json length light limit link linked load loaded loading location lost main map maximum memory missing mix model motion must native nests network no not null number object
    of off on only operation or out output packet power precision predicted program programs promise properties property radio rain range reached read reading redeclared
    redefinition rejected render replay request reset resolve resource response return roads sampler script setting shader shaders sharing size size_ snow sound source stack stalled star
    status storm string supported surface syntax target targets temporal terrain texture textures the their this timed timeout to token too type undefined
    undeclared unexpected uniform uniforms units unknown unsupported update valid value variable vertex volume warm-up warning was weather webgl webgl2 when width wind with
    without worker wrong zero typeerror referenceerror rangeerror syntaxerror evalerror urierror aggregateerror domexception aborterror networkerror notfounderror notsupportederror
    invalidstateerror quotaexceedederror securityerror dataerror timeouterror compile_error link_error out_of_memory invalid_operation invalid_enum invalid_value context_lost_webgl`).split(/\s+/).filter(Boolean));
  const num = (v, d = 0) => (typeof v === 'number' && Number.isFinite(v) ? +v.toFixed(d) : null);
  const word = (v, list) => (list.includes(v) ? v : null);

  // ---- page errors, as they come (from this script's load on)
  const errs = [];
  const scripts = () => new Set(typeof document === 'undefined' ? [] : [...document.scripts].map(s => { try { return new URL(s.src).pathname.replace(/^\/static\/js\//, ''); } catch (e) { return ''; } }).filter(Boolean).concat('chase/weatherworker.js', 'chase/world/world.js'));
  function words(text) {
    // whole runs without a space, so that no part of a name, a path or an address is taken for a word
    const out = String(text).slice(0, 600).split(/\s+/).filter(Boolean).map(t => {
      const m = /^[("'`\[]*([A-Za-z][A-Za-z0-9_-]*)[)"'`\].,;:!?]*$/.exec(t);
      if (m && WORDS.has(m[1].toLowerCase())) return m[1].toLowerCase() + (/:$/.test(t) ? ':' : '');
      return /^[-+]?[\d.,:]+$/.test(t) ? '#' : '…';
    });
    return out.filter((w, i) => w !== '…' || out[i - 1] !== '…').slice(0, 40).join(' ');
  }
  // the first of our own scripts in a stack or a file name: 'chase/game.js:120:8', or null
  function place(text, known = scripts()) {
    for (const m of String(text || '').matchAll(/\/static\/js\/([a-z0-9/_-]+\.js)(?:\?[^\s:)]*)?:(\d{1,6})(?::(\d{1,6}))?/g))
      if (known.has(m[1]) && m[1] !== 'chase/bugreport.js') return `${m[1]}:${+m[2]}${m[3] ? ':' + +m[3] : ''}`;
    return null;
  }
  function note(kind, text, where) {
    const e = { kind, text: words(text), where: where || null, at: Math.round((typeof performance === 'undefined' ? 0 : performance.now()) / 1000), n: 1 };
    const was = errs.find(o => o.kind === e.kind && o.text === e.text && o.where === e.where);
    if (was) { was.n++; was.at = e.at; return; }
    errs.push(e); if (errs.length > KEEP) errs.shift();
  }
  function watch() {
    const flat = a => a.map(v => (v instanceof Error ? `${v.name}: ${v.message}` : typeof v === 'string' ? v : '')).join(' ');
    window.addEventListener('error', e => { if (e.message) note('error', e.message, place(e.error && e.error.stack) || place(`${e.filename}:${e.lineno}:${e.colno}`)); });
    window.addEventListener('unhandledrejection', e => { const r = e.reason; note('promise', r instanceof Error ? `${r.name}: ${r.message}` : typeof r === 'string' ? r : '', place(r && r.stack)); });
    for (const k of ['error', 'warn']) {
      const was = console[k].bind(console);
      console[k] = (...a) => { try { const e = a.find(v => v instanceof Error); note(k === 'warn' ? 'warning' : 'error', flat(a), place(e && e.stack) || place(new Error().stack)); } catch (x) { /* (never in the way) */ } was(...a); };
    }
  }

  // ---- what is read: src = { st: Chase.st, vis0: the settings' defaults, options: { key: its choices }, gl, render: Render, ... }
  // the setting's value: a number, a yes or no, or one of its own choices in the menu; anything else only 'other'
  function settings(vis, vis0, options) {
    const out = [];
    for (const k of Object.keys(vis0 || {})) {
      if (k === 'mmSite') continue;                 // (a place)
      const v = vis ? vis[k] : undefined, ch = [...((options && options[k]) || []), typeof vis0[k] === 'string' ? vis0[k] : null].filter(x => x !== null);
      const s = typeof v === 'boolean' ? (v ? 'yes' : 'no') : typeof v === 'number' ? num(v, 3) : ch.includes(v) ? v : 'other';
      const d = typeof vis0[k] === 'boolean' ? (vis0[k] ? 'yes' : 'no') : vis0[k];
      out.push([k, String(s) + (String(s) === String(d) ? '' : '  (changed)')]);
    }
    return out;
  }
  function browser(ua) {
    const s = String(ua), m = /\bEdg\/(\d+)/.exec(s) || /\bFirefox\/(\d+)/.exec(s) || /\bChrome\/(\d+)/.exec(s) || /\bVersion\/(\d+).*Safari/.exec(s);
    const name = !m ? 'other' : /^Edg/.test(m[0]) ? 'Edge' : /^Fire/.test(m[0]) ? 'Firefox' : /^Chrome/.test(m[0]) ? 'Chrome or alike' : 'Safari';
    return `${name}${m ? ' ' + +m[1] : ''} on ${/Windows/.test(s) ? 'Windows' : /Mac OS/.test(s) ? 'macOS' : /Android/.test(s) ? 'Android' : /Linux/.test(s) ? 'Linux' : 'another system'}`;
  }
  // (only what a graphics driver's own string looks like: known makers, its plain characters)
  function card(name) {
    const s = String(name || '').slice(0, 160);
    return /nvidia|geforce|amd|radeon|intel|apple|qualcomm|adreno|mali|microsoft|swiftshader|llvmpipe|mesa/i.test(s) && /^[\w (),.+\-\/\[\]]*$/.test(s.replace(/\((R|TM)\)|®|™/g, '').replace('ANGLE Metal Renderer: ', '')) && !/[a-z]:[\\/]|users|home/i.test(s) ? s : 'not told';
  }
  function facts(src) {
    const { st = {}, render: R, gl, vis0, options, ua, view, dpr } = src, run = st.run || {}, S = [];
    const when = t => { const d = new Date(t); return typeof t === 'number' && Number.isFinite(d.getTime()) ? d.toISOString().slice(0, 16).replace('T', ' ') + ' UTC' : null; };
    S.push(['Game', [['Version', VERSION], ['Report made', when(src.now)], ['Model time', when(run.model_ms) || 'no run'], ['Time into the run', num(run.t) === null ? null : `${num(run.t)} s`],
      ['Run', word(run.status, ['none', 'building the weather', 'building', 'ready', 'waiting', 'running', 'paused', 'stopping', 'stopped', 'error'])],
      ['Watching or driving', st.started ? (st.spec ? 'watching' : 'driving') : 'start panel'], ['Host or friend', src.host ? 'this PC runs the model' : 'joined another PC']]]);
    const G = [];
    if (gl) {
      const x = gl.getExtension('WEBGL_debug_renderer_info');
      G.push(['Graphics card', card(gl.getParameter(x ? x.UNMASKED_RENDERER_WEBGL : gl.RENDERER))], ['Texture units', num(gl.getParameter(gl.MAX_TEXTURE_IMAGE_UNITS))], ['Largest texture', num(gl.getParameter(gl.MAX_TEXTURE_SIZE))],
        ['Draw targets', num(gl.getParameter(gl.MAX_DRAW_BUFFERS))], ['Side by side shader compiling', gl.getExtension('KHR_parallel_shader_compile') ? 'yes' : 'no'], ['Graphics lost', gl.isContextLost() || st.glLost ? 'yes' : 'no'], ['WebGL error code', num(gl.getError())]);
    } else G.push(['Graphics card', 'no WebGL2 picture']);
    G.push(['Browser', browser(ua)], ['Picture size', view ? `${num(view.width)} x ${num(view.height)}` : null], ['Pixels per point', num(dpr, 2)], ['Frames a second', num(st.fps, 1)]);
    const ask = f => { try { return f(); } catch (e) { return null; } }, t = R && R.temporalStats && ask(() => R.temporalStats()), ms = R && R.gpuMs && ask(() => R.gpuMs()), log = R && R.startLog && ask(() => R.startLog());
    G.push(['GPU time of a frame', num(ms, 2) ? `${num(ms, 2)} ms` : null]);
    const d = R && R.drawn && ask(() => R.drawn());
    if (d) G.push(['GPU timer', d.timer === true ? 'yes' : 'no'], ['GPU timer\'s own last reading', d.timer === true && num(d.timerMs, 2) ? `${num(d.timerMs, 2)} ms` : null], ['Time between frames', num(d.frameMs, 1) ? `${num(d.frameMs, 1)} ms` : null],
      ['Drawn inside at', num(d.w) ? `${num(d.w)} x ${num(d.h)}` : null], ['Render scale now', num(d.scale, 3)], ['Raindrops and hail drawn', num(d.drops)], ['Fine grids shown', num(d.nests)], ['Nearest tornado', num(d.tornadoKm, 1) === null ? 'none' : `${num(d.tornadoKm, 1)} km`]);
    if (t) G.push(['Temporal clouds running', t.active ? 'yes' : 'no'], ['Temporal clouds switched on by themselves', st.tcHelp === true ? 'yes' : 'no'], ['Temporal clouds gave up', t.fallback ? 'yes' : 'no'], ['Cloud picture size', num(t.lw) ? `${num(t.lw)} x ${num(t.lh)}` : null], ['Temporal clouds say', t.reason ? words(t.reason) : null]);
    if (log) for (const [k, label] of [['temporalLinked', 'temporal clouds compiled'], ['temporalWarm', 'temporal clouds ready'], ['clearAirWarm', 'clear air ready'], ['main', 'main clouds compiled'], ['ready', 'all ready']])
      if (num(log[k]) !== null) G.push([`Start: ${label}`, `${(log[k] / 1000).toFixed(1)} s`]);
    S.push(['Graphics', G]);
    S.push(['Settings', settings(st.vis, vis0, options)]);
    S.push(['Page errors since the page was opened', errs.length ? errs.map(e => [`${e.at} s, ${e.kind}${e.n > 1 ? ` (${e.n} times)` : ''}`, `${e.text || '…'}${e.where ? '  at ' + e.where : ''}`]) : [['None', '']]]);
    return S.map(([h, rows]) => [h, rows.filter(r => r[1] !== null)]);
  }

  // ---- the file: a page on its own, no script, nothing loaded from anywhere (its own rule says so to the browser)
  const esc = s => String(s).replace(/[&<>"'`]/g, c => `&#${c.charCodeAt(0)};`);
  function html(sections, picture) {
    const pic = /^data:image\/(png|jpeg);base64,[A-Za-z0-9+/=]+$/.test(picture || '') ? picture : null;
    return `<!doctype html><html lang="en"><head><meta charset="utf-8"><meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src data:; style-src 'unsafe-inline'">
<title>SUSWRF bug report</title><style>body{font:15px/1.45 'Segoe UI',system-ui,sans-serif;margin:24px auto;max-width:1100px;padding:0 16px;color:#1b232c;background:#fff}img{max-width:100%;border:1px solid #ccc}
h2{font-size:17px;margin:24px 0 6px}table{border-collapse:collapse;width:100%}td{border-top:1px solid #ddd;padding:4px 10px 4px 0;vertical-align:top;overflow-wrap:anywhere}td:first-child{width:40%;color:#56616d}</style></head><body>
<h1>SUSWRF bug report</h1><p>Made on the player's own PC and sent nowhere by the game. It holds the picture and the lines below, nothing else.</p>
${pic ? `<img alt="The view when the report was made" src="${pic}">` : '<p>No picture: the 3-D view was not running.</p>'}
${sections.map(([h, rows]) => `<h2>${esc(h)}</h2><table>${rows.map(([a, b]) => `<tr><td>${esc(a)}</td><td>${esc(b)}</td></tr>`).join('')}</table>`).join('\n')}
</body></html>`;
  }
  const fileName = now => `suswrf-bug-report-${new Date(now).toISOString().slice(0, 16).replace(/[-:]/g, '').replace('T', '-')}.html`;

  // the 3-D view alone: the HUD (names, chat, messages) is another canvas and never read.  Cars' decals are players' own
  // images, so they are left out of the frames before (ten: Off blends each frame with the last)
  async function picture(view, R) {
    if (!view || !R || !R.hideDecals || !R.frames) return null;
    const n0 = R.frames(), t0 = Date.now();
    R.hideDecals(true);
    try {
      while (R.frames() < n0 + 11) { if (Date.now() - t0 > 4000) return null; await new Promise(r => setTimeout(r, 15)); }
      const c = document.createElement('canvas'); c.width = view.width; c.height = view.height;
      const g = c.getContext('2d'); g.fillStyle = '#0a0e13'; g.fillRect(0, 0, c.width, c.height); g.drawImage(view, 0, 0);
      const png = c.toDataURL('image/png');
      return png.length * 0.75 <= PNG_MAX ? png : c.toDataURL('image/jpeg', 0.93);
    } finally { R.hideDecals(false); }
  }

  // ---- the dialog: the file itself, shown; Save writes that very text
  function show(text, name) {
    const d = document.createElement('dialog'); d.id = 'bugDialog'; d.setAttribute('aria-label', 'Bug report');
    const p = document.createElement('p'), f = document.createElement('iframe'), row = document.createElement('div'), save = document.createElement('button'), no = document.createElement('button');
    p.textContent = 'This is everything the file will hold. Nothing is uploaded: Save puts one file in your downloads folder, and you decide who gets it. Look at the picture too before you share it.';
    f.setAttribute('sandbox', ''); f.title = 'What the file holds'; f.srcdoc = text;
    save.type = no.type = 'button'; save.textContent = 'Save the file'; save.id = 'bugSave'; no.textContent = 'Close';
    row.append(save, no); d.append(p, f, row); document.body.append(d);
    d.addEventListener('close', () => d.remove());
    d.addEventListener('keydown', e => e.stopPropagation());        // (Esc closes this, not the menu; no driving keys)
    no.onclick = () => d.close();
    save.onclick = () => {
      const a = document.createElement('a'), u = URL.createObjectURL(new Blob([text], { type: 'text/html' }));
      a.href = u; a.download = name; a.click(); setTimeout(() => URL.revokeObjectURL(u), 5000);
      save.textContent = 'Saved'; save.disabled = true;
    };
    d.showModal();
  }
  let busy = false;
  // src: () => what facts() reads (game.js)
  async function open(src) {
    if (busy || document.getElementById('bugDialog')) return;
    busy = true;
    try {
      const s = src(), pic = await picture(s.started ? s.view : null, s.render).catch(() => null);
      show(html(facts({ ...s, now: Date.now() }), pic), fileName(Date.now()));
    } finally { busy = false; }
  }
  if (typeof window !== 'undefined' && window.addEventListener && typeof document !== 'undefined') watch();
  return { VERSION, open, _test: { words, place, note, errs, facts, html, card, browser, settings, fileName } };
})();
if (typeof window !== 'undefined') window.BugReport = BugReport;
if (typeof module !== 'undefined') module.exports = BugReport;
