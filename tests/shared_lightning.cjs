// The two pages of tests/shared_lightning.py: headless Edge over the DevTools protocol, a process a player.  Every
// flash a page shows is logged as Lightning.step takes it up, and checked against the other page's and the host's list.
const fs = require('node:fs'), path = require('node:path'), { spawn, spawnSync } = require('node:child_process');
const opt = JSON.parse(process.argv[2]), T0 = Date.now(), procs = [], results = [], only = opt.only ? opt.only.split(',') : null;
const sleep = ms => new Promise(r => setTimeout(r, ms)), log = (...a) => console.log(((Date.now() - T0) / 1000).toFixed(1).padStart(6), ...a);
const kill = p => (process.platform === 'win32' ? spawnSync('taskkill', ['/T', '/F', '/PID', String(p.pid)], { stdio: 'ignore' }) : p.kill('SIGKILL'));
const check = (name, ok, d) => { results.push({ name, ok: !!ok, ...d }); log(ok ? 'PASS' : 'FAIL', name, JSON.stringify(d || {})); };

// in the page.  wall: ms on this PC's own clock (both pages run on it): the true start, whatever each page thinks the host's clock is
const PAGE = `(()=>{ const T=window.__sl={log:[],errors:[],seen:new Set()};
  addEventListener('error',e=>T.errors.push(String(e.message))); addEventListener('unhandledrejection',e=>T.errors.push('promise '+(e.reason&&e.reason.message||e.reason)));
  const h=s=>{let v=2166136261;for(let i=0;i<s.length;i++)v=Math.imul(v^s.charCodeAt(i),16777619);return v>>>0;};
  T.hook=()=>{ const was=Lightning.step; Lightning.step=function(now,car,...a){ const r=was.call(this,now,car,...a);
    for(const f of Lightning.state.flashes){ const k=f.id===undefined?f:f.id; if(T.seen.has(k))continue; T.seen.add(k);
      const air=f.air&&h(JSON.stringify(f.air.paths.map(p=>[p.pts.map(q=>q.map(v=>Math.round(v))),p.tb.map(v=>Math.round(v))])));
      // (a channel to the ground: its lowest part, heights over the page's own ground; each page cuts its top at its own cloud base)
      const gz=f.gz||0, ch=f.ch&&h(JSON.stringify(f.ch.pts.slice(-10).map(q=>[Math.round(q[0]),Math.round(q[1]),Math.round(q[2]-gz)])));
      T.log.push({id:f.id,seed:f.seed,x:Math.round(f.x),y:Math.round(f.y),cg:!!f.cg,kind:f.air?(f.air.crawl?'crawl':'bolt'):f.cg?'cg':'glow',air:air||0,ch:ch||0,
        strokes:h(f.strokes.map(v=>v.toFixed(2)).join()),wall:performance.timeOrigin+f.t0,host:Net.st.offset===null?null:f.t0/1000+Net.st.offset,late:now-f.t0,car:[car[0],car[1]]}); }
    return r; }; };
  T.put=(x,y)=>{Chase.st.car.reset(x,y,0);return 1;};
  T.sirens=(x,y)=>Sirens.state.near.filter(q=>Math.hypot(q.x-x,q.y-y)<4000).map(q=>({id:q.id,x:q.x,y:q.y,ph:q.ph,tune:q.tune,on:!!q.on,pole:q.pole?[q.pole.x,q.pole.y]:null}));
})();`;

class Cdp {
  constructor(url) { this.n = 0; this.wait = new Map(); this.on = () => {}; this.ws = new WebSocket(url); this.ready = new Promise((r, j) => { this.ws.onopen = r; this.ws.onerror = j; });
    this.ws.onmessage = e => { const d = JSON.parse(e.data); if (!d.id) return this.on(d); const w = this.wait.get(d.id); this.wait.delete(d.id); d.error ? w[1](new Error(d.error.message)) : w[0](d.result); };
    this.ws.onclose = () => { for (const w of this.wait.values()) w[1](new Error('the browser connection closed')); this.wait.clear(); }; }
  send(method, params = {}) { const id = ++this.n; return new Promise((r, j) => { this.wait.set(id, [r, j]); this.ws.send(JSON.stringify({ id, method, params })); }); }
}
class Player {
  constructor(name, port) { this.name = name; this.port = port; this.exc = []; }
  async open(url, vis = {}) {
    const prof = path.join(opt.profiles, this.name); fs.mkdirSync(prof, { recursive: true });
    this.proc = spawn(opt.browser, [...(process.platform === 'darwin' ? ['--headless=new', '--use-angle=metal', '--use-mock-keychain'] : ['--headless']), '--edge-skip-compat-layer-relaunch', '--no-first-run', '--no-default-browser-check', '--disable-background-networking', '--disable-extensions', '--disable-sync', '--disable-component-update',
      '--disable-features=msEntityExtraction,EntityExtraction,msEdgeEntityExtraction', '--mute-audio', '--autoplay-policy=no-user-gesture-required', '--disable-background-timer-throttling', '--disable-renderer-backgrounding', '--disable-backgrounding-occluded-windows',
      `--host-resolver-rules=MAP ${opt.friend} 127.0.0.1, MAP * ~NOTFOUND , EXCLUDE 127.0.0.1`, '--window-size=960,540', `--remote-debugging-port=${this.port}`, '--remote-debugging-address=127.0.0.1', '--remote-allow-origins=*', `--user-data-dir=${prof}`, 'about:blank'], { stdio: 'ignore' });
    procs.push(this.proc);
    let list = null;
    for (let i = 0; i < 75 && !list; i++) { await sleep(200); try { list = (await (await fetch(`http://127.0.0.1:${this.port}/json/list`)).json()).filter(t => t.type === 'page'); if (!list.length) list = null; } catch { /* starting */ } }
    if (!list) throw new Error(this.name + ': no browser');
    this.c = new Cdp(list[0].webSocketDebuggerUrl); await this.c.ready;
    this.c.on = m => { if (m.method === 'Runtime.exceptionThrown') this.exc.push((m.params.exceptionDetails.exception?.description || m.params.exceptionDetails.text).slice(0, 400)); };
    await this.c.send('Runtime.enable'); await this.c.send('Page.enable');
    const v = { map: 'basic', base: 'plain', dynRes: 'off', trees: 'off', vol: 0.5, lightning: 'on', ltgIntensity: 1, ltgCloud: 'normal', temporal: 'off', ...vis };
    await this.c.send('Page.addScriptToEvaluateOnNewDocument', { source: `if(location.port){localStorage.setItem('chase.vis',${JSON.stringify(JSON.stringify(v))});localStorage.setItem('chase.name','${this.name}');localStorage.setItem('chase.role','drive');localStorage.setItem('chase.gpuTold','x');${PAGE}}` });
    await this.c.send('Page.navigate', { url });
  }
  async eval(src) { const r = await this.c.send('Runtime.evaluate', { expression: src, awaitPromise: true, returnByValue: true }); if (r.exceptionDetails) throw new Error(this.name + ': ' + (r.exceptionDetails.exception?.description || r.exceptionDetails.text)); return r.result.value; }
  async until(src, ms, what = src) { const t = Date.now(); for (;;) { let v = null; try { v = await this.eval(src); } catch (e) { if (/connection/.test(e.message)) throw e; } if (v) return v; if (Date.now() - t > ms) throw new Error(`${this.name}: timeout waiting for ${what}; start message: ${await this.eval(`document.getElementById('startMsg').textContent`).catch(() => '')}`); await sleep(100); } }
  async start(x, y) {
    await this.until(`!!(window.Render&&Render.gl&&Render.gl()&&document.readyState==='complete'&&!document.getElementById('go').disabled)`, 90000, 'init');
    await this.eval(`__sl.hook(),document.getElementById('go').click()`);
    this.clicks = 1; for (let i = 0; i < 100 && this.clicks < 3; i++) { await sleep(100); if (await this.eval(`Chase.st.started`)) break; if (/No run/.test(await this.eval(`document.getElementById('startMsg').textContent`))) { this.clicks++; await this.eval(`document.getElementById('go').click()`); await sleep(1500); } }
    await this.until(`Chase.st.spawned&&Net.st.joined&&Net.st.offset!==null`, 60000, 'driving'); await this.eval(`__sl.put(${x},${y})`);
    log(this.name, 'driving', await this.eval(`JSON.stringify({local:Net.local,transport:Net.st.transport,fps:Math.round(Chase.st.fps)})`));
  }
  vis(o) { return this.eval(`Object.assign(Chase.st.vis,${JSON.stringify(o)}),1`); }
}

(async () => {
  const U = `http://127.0.0.1:${opt.port}`, [X, Y] = opt.storm;
  // the host's own list: asked for here all along (the box round the storm, which holds every flash in it)
  const truth = new Map(); let polling = true, skew = null, best = Infinity;
  (async () => { while (polling) { try { const a = Date.now(), k = v => (v / 1000).toFixed(2), d = await (await fetch(`${U}/api/c/lightning?feed=1&x0=${k(X - 9e4)}&y0=${k(Y - 9e4)}&x1=${k(X + 9e4)}&y1=${k(Y + 9e4)}`)).json(), b = Date.now();
    if (b - a <= best) { best = b - a; skew = (a + b) / 2 - d.now * 1000; }
    for (const e of d.flashes) if (!truth.has(e[0])) truth.set(e[0], { id: e[0], ts: e[1], x: e[2], y: e[3], cg: !!e[6], u: e[7], seed: e[8], lv: e[9], ep: d.ep, heard: b }); } catch (e) { log('poll', e.message); } await sleep(700); } })();
  const ctl = body => fetch(`${U}/api/replay/control`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) }).then(r => r.json());
  const h = new Player('host', opt.port + 1), f = new Player('friend', opt.port + 2);
  // [from, to) by the PC's clock: what each page showed and what the host drew
  const med = a => { a = [...a].sort((x, y) => x - y); return a.length ? a[a.length >> 1] : null; }, rnd = v => v === null ? null : +v.toFixed(1);
  async function compare(name, t0, t1, { kH = 1, kF = 1, min = 0.97, need = 5 } = {}) {
    const inT = e => e.wall >= t0 && e.wall < t1, L = [], fac = k => 0.35 + 0.65 * k;
    for (const p of [h, f]) L.push(new Map((await p.eval(`__sl.log`)).filter(inT).map(e => [e.id, e])));
    const [A, B] = L, due = k => [...truth.values()].filter(e => { const w = e.ts * 1000 + skew; return w >= t0 && w < t1 && e.u < fac(k) && Math.hypot(e.x - X, e.y - Y) < 70000; });
    const both = [...A.keys()].filter(i => i !== undefined && B.has(i)), dt = both.map(i => Math.abs(A.get(i).wall - B.get(i).wall)), dh = both.map(i => Math.abs(A.get(i).host - B.get(i).host) * 1000);
    const low = Math.min(kH, kF), lowDue = due(low), miss = p => k => due(k).filter(e => !p.has(e.id)).length, bad = k => both.filter(i => A.get(i)[k] !== B.get(i)[k]);
    const air = both.filter(i => A.get(i).air && B.get(i).air), d = { host: A.size, friend: B.size, both: both.length, drawnByHost: lowDue.length, shareBoth: lowDue.length ? +(lowDue.filter(e => A.has(e.id) && B.has(e.id)).length / lowDue.length).toFixed(3) : null,
      missedHost: miss(A)(kH), missedFriend: miss(B)(kF), placeDiffers: both.filter(i => ['x', 'y', 'seed', 'cg'].some(k => A.get(i)[k] !== B.get(i)[k])).length, strokesDiffer: bad('strokes').length,
      ground: both.filter(i => A.get(i).ch).length, groundDiffer: bad('ch').length, air: air.length, airDiffer: air.filter(i => A.get(i).air !== B.get(i).air).length,
      airOnOnePage: both.filter(i => !A.get(i).air !== !B.get(i).air).length, startMs: { median: rnd(med(dt)), max: rnd(dt.length ? Math.max(...dt) : null) }, hostClockMs: { median: rnd(med(dh)), max: rnd(dh.length ? Math.max(...dh) : null) },
      takenUpLateMs: { host: rnd(med([...A.values()].map(e => e.late))), friend: rnd(med([...B.values()].map(e => e.late))) } };
    const strokes = both.filter(i => !A.get(i).air !== !B.get(i).air);                    // (a channel hidden from one page only glows there: other strokes)
    check(name, both.length >= need && d.shareBoth >= min && !d.placeDiffers && !d.groundDiffer && !d.airDiffer && d.strokesDiffer <= strokes.length && d.startMs.median < 80 && d.startMs.max < 400, d);
    return { A, B };
  }
  const window_ = async s => { await sleep(300); const a = Date.now(); await sleep(s * 1000); const b = Date.now(); await sleep(700); return [a, b]; };
  const want = n => !only || only.includes(n);
  let rc = 0;
  try {
    await ctl({ paused: false, speed: 1, seek: 3500 });
    await h.open(`${U}/chase`); await h.start(X - 9000, Y);
    const code = await h.eval(`Net.host(true).then(d=>d.code)`);
    await h.until(`__sl.log.length>3`, 15000, 'the host\'s first flashes');
    // the friend comes in while the storm is flashing
    await f.open(`http://${opt.friend}:${opt.port}/chase?join=1&code=${code}`); await f.start(X - 5000, Y + 3000);
    const tj = Date.now(); await f.until(`__sl.log.length>0`, 15000, 'the friend\'s first flash'); log('friend\'s first flash after', Date.now() - tj, 'ms');
    await sleep(2500);
    check('the friend\'s first click joins', f.clicks === 1, { clicks: f.clicks });
    check('the friend is another computer to both sides', await f.eval(`Net.local===false&&fetch('/api/c/lightning?feed=1&x0=0&y0=0&x1=1&y1=1').then(r=>r.status===403)`));
    check('towns with the token, none without', await f.eval(`Promise.all([fetch('/api/cities?lat0=35&lon0=-97&minpop=500',{headers:ChaseAuth()}).then(r=>r.status),fetch('/api/cities?lat0=35&lon0=-97&minpop=500').then(r=>r.status)]).then(a=>a[0]===200&&a[1]===403)`));
    if (want('live')) await compare('1x, just joined', ...await window_(18));
    if (want('pause')) { await ctl({ paused: true }); await compare('paused', ...await window_(8), { need: 2 }); await ctl({ paused: false }); }
    if (want('seek')) {
      const w0 = Date.now(); await ctl({ seek: 3000 }); const w1 = Date.now(); await sleep(6500);
      const L = await Promise.all([h, f].map(p => p.eval(`__sl.log.filter(e=>e.wall>=${w1}&&e.wall<${w1 + 6000})`))), I = L.map(l => new Set(l.map(e => e.id)));
      const old = Math.max(...[...truth.values()].filter(e => e.heard < w0).map(e => e.id));
      log('6 s after a seek:', JSON.stringify({ host: I[0].size, friend: I[1].size, both: [...I[0]].filter(i => I[1].has(i)).length, fromBeforeTheSeek: I.map(s => [...s].filter(i => i <= old).length) }));
      await compare('after a seek', ...await window_(12), { need: 3 });
    }
    if (want('fast')) { await ctl({ seek: 3300, speed: 10 }); await sleep(6000); await compare('10x', ...await window_(12)); await ctl({ speed: 1, seek: 3500 }); await sleep(5000); }
    if (want('settings')) {
      const kind = (m, k) => [...m.values()].filter(e => k.includes(e.kind)).map(e => e.id);
      await f.vis({ ltgIntensity: 0.4, ltgCloud: 'off' }); let r = await compare('friend at 40 %, glow only', ...await window_(15), { kF: 0.4, need: 3 });
      check('the friend\'s are among the host\'s', [...r.B.keys()].every(i => r.A.has(i)) && r.B.size < r.A.size && !kind(r.B, ['bolt', 'crawl']).length, { host: r.A.size, friend: r.B.size, channels: kind(r.B, ['bolt', 'crawl']).length });
      await f.vis({ ltgIntensity: 1, ltgCloud: 'normal' }); await h.vis({ ltgIntensity: 2.5, ltgCloud: 'more' }); r = await compare('host at 250 %, Frequent', ...await window_(15), { kH: 2.5 });
      const lv1 = kind(r.B, ['bolt', 'crawl']), gone = lv1.filter(i => r.A.has(i) && !r.A.get(i).air);
      check('Normal\'s channels are among Frequent\'s', [...r.B.keys()].every(i => r.A.has(i)) && r.B.size < r.A.size && gone.length <= Math.max(1, 0.2 * lv1.length), { host: r.A.size, friend: r.B.size, normal: lv1.length, frequent: kind(r.A, ['bolt', 'crawl']).length, hiddenFromTheHost: gone.length });
      await h.vis({ ltgIntensity: 1, ltgCloud: 'normal' });
    }
    if (want('sirens')) {
      const [tx, ty] = opt.town, both = src => Promise.all([h, f].map(p => p.eval(src)));
      await ctl({ paused: true, speed: 1, seek: opt.warnT0 + 60 }); await Promise.all([h.eval(`__sl.put(${tx + 300},${ty})`), f.eval(`__sl.put(${tx + 1500},${ty + 900})`)]); await sleep(4000);
      const got = (await both(`__sl.sirens(${tx},${ty})`)).map(l => l.sort((a, b) => a.id < b.id ? -1 : 1)), [A, B] = got;
      const pole = A.map((q, i) => q.pole && B[i] && B[i].pole ? Math.hypot(q.pole[0] - B[i].pole[0], q.pole[1] - B[i].pole[1]) : null).filter(v => v !== null);
      check('the same siren stations', A.length > 3 && A.length === B.length && A.every((q, i) => q.id === B[i].id && q.x === B[i].x && q.y === B[i].y && q.ph === B[i].ph && q.tune === B[i].tune), { stations: A.length, friend: B.length, polesUpOnBoth: pole.length, polesFurthestApartM: pole.length ? Math.round(Math.max(...pole)) : null });
      // both pages sampled together: which stations sound.  They follow the run's state, which each page asks for
      // every 4 s on its own clock (game.js setInterval(poll, 4000)): so up to 4 s apart round a change, and no more
      async function watch(name, secs, want) {
        const S = [], end = Date.now() + secs * 1000;
        while (Date.now() < end) { S.push(await both(`(l=>({on:l.filter(q=>q.on).map(q=>q.id).sort().join(';'),n:l.filter(q=>q.on).length,t:Chase.st.run.t,voices:Sirens.state.heard.length,w:Date.now()}))(__sl.sirens(${tx},${ty}))`)); await sleep(150); }
        let run = 0, worst = 0, prev = null; for (const [a, b] of S) { if (a.on !== b.on) { run = prev === null ? 0 : run + a.w - prev; worst = Math.max(worst, run, 150); } else run = 0; prev = a.w; }
        const last = S[S.length - 1], first = S[0];
        check('sirens: ' + name, want(first, last) && last[0].on === last[1].on && worst < 4500, { samples: S.length, together: S.filter(([a, b]) => a.on === b.on).length, longestApartMs: Math.round(worst), onAtStart: first.map(v => v.n), onAtEnd: last.map(v => v.n), of: A.length, voices: last.map(v => v.voices), t: last.map(v => Math.round(v.t)) });
      }
      const some = v => v.every(q => q.n > 0 && q.n < A.length), none = v => v.every(q => q.n === 0), T = opt.warnT0;
      await ctl({ paused: false, seek: T + 60 }); await sleep(2500); await watch('sounding, the edge of the warning through the town', 4, (a, b) => some(a) && some(b));
      await ctl({ paused: true }); await sleep(100); await watch('paused, silent', 4, (a, b) => none(b));
      await ctl({ paused: false }); await watch('going on', 4, (a, b) => some(b));
      await ctl({ seek: T + 174 }); await watch('the end of the 3 minutes', 11, (a, b) => none(b));
      await ctl({ seek: T + 294 }); await watch('a seek, and on again', 11, (a, b) => some(b));
      await ctl({ seek: T - 60 }); await watch('a seek to before the warning', 4, (a, b) => none(b));
      await ctl({ seek: T + 200, speed: 10 }); await watch('10x: on throughout', 5, (a, b) => some(b)); await ctl({ speed: 1 });
    }
    { const q = await Promise.all([h, f].map(p => p.eval(`({shared:Lightning.state.shared,ep:Lightning.state.ep,due:(Lightning.state.due||[]).length})`))); check('both on the shared feed, one stretch', q.every(v => v.shared === true) && q[0].ep === q[1].ep && q[0].ep !== undefined, { host: q[0], friend: q[1] }); }
    for (const p of [h, f]) { const e = await p.eval(`({e:__sl.errors,none:__sl.log.filter(x=>x.id===undefined||x.seed===undefined).length,n:__sl.log.length,err:Lightning.state.err,fps:Math.round(Chase.st.fps)})`); check(p.name + ': no page errors', !e.e.length && !p.exc.length && !e.none, { ...e, exc: p.exc.slice(0, 5) }); }
  } catch (e) { rc = 1; log('FAILED', e.stack); }
  polling = false; if (results.some(r => !r.ok)) rc = 1;
  fs.writeFileSync(path.join(opt.out, 'shared.json'), JSON.stringify({ seconds: (Date.now() - T0) / 1000, results, truth: truth.size }, null, 1));
  log(`shared_lightning: ${results.filter(r => r.ok).length} passed, ${results.filter(r => !r.ok).length} failed`);
  for (const p of procs) kill(p);
  process.exit(rc);
})();
