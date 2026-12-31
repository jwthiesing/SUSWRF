// The driver of tests/temporal_sessions.py: headless Edge pages over the DevTools protocol, one process a player.
const fs = require('node:fs'), path = require('node:path'), { spawn, spawnSync } = require('node:child_process');
const opt = JSON.parse(process.argv[2]), T0 = Date.now(), procs = [];
const sleep = ms => new Promise(r => setTimeout(r, ms));
const kill = p => (process.platform === 'win32' ? spawnSync('taskkill', ['/T', '/F', '/PID', String(p.pid)], { stdio: 'ignore' }) : p.kill('SIGKILL'));
const log = (...a) => console.log(((Date.now() - T0) / 1000).toFixed(1).padStart(6), ...a);
const report = { scenario: opt.scenario, run: opt.run, temporal: opt.temporal, started: new Date().toISOString(), steps: [] };
const step = (name, d) => { report.steps.push({ name, s: +((Date.now() - T0) / 1000).toFixed(1), ...d }); log(name, JSON.stringify(d).slice(0, 1500)); };
const PAGE = fs.readFileSync(path.join(__dirname, 'temporal_sessions_page.js'), 'utf8');

class Cdp {
  constructor(url) { this.n = 0; this.wait = new Map(); this.on = () => {}; this.ws = new WebSocket(url);
    this.ready = new Promise((r, j) => { this.ws.onopen = r; this.ws.onerror = j; });
    this.ws.onmessage = e => { const d = JSON.parse(e.data); if (d.id) { const w = this.wait.get(d.id); this.wait.delete(d.id); d.error ? w[1](new Error(d.error.message)) : w[0](d.result); } else this.on(d); };
    this.ws.onclose = () => { this.closed = true; for (const w of this.wait.values()) w[1](new Error('the browser connection closed')); this.wait.clear(); }; }
  send(method, params = {}) { if (this.closed) return Promise.reject(new Error('the browser connection is closed')); const id = ++this.n; return new Promise((r, j) => { this.wait.set(id, [r, j]); this.ws.send(JSON.stringify({ id, method, params })); }); }
}
class Player {
  constructor(name, port) { this.name = name; this.port = port; this.console = []; }
  async open(url, { vis = {}, role = 'drive', size = [1280, 720], kind = 'suv' } = {}) {
    const prof = path.join(opt.profiles, this.name); fs.mkdirSync(prof, { recursive: true });
    let list = null;
    for (let go = 0; go < 3 && !list; go++) {     // (Edge does not always open its port the first time)
    if (go) { log(this.name, 'browser started again'); kill(this.proc); await sleep(1500); }
    this.proc = spawn(opt.browser, [...(process.platform === 'darwin' ? ['--headless=new', '--use-angle=metal', '--use-mock-keychain'] : ['--headless']), '--edge-skip-compat-layer-relaunch', '--no-first-run', '--no-default-browser-check', '--disable-background-networking', '--disable-extensions', '--disable-sync', '--disable-component-update', '--disable-features=msEntityExtraction,EntityExtraction,msEdgeEntityExtraction',
      '--mute-audio', '--autoplay-policy=no-user-gesture-required', '--disable-background-timer-throttling', '--disable-renderer-backgrounding', '--disable-backgrounding-occluded-windows',
      '--enable-precise-memory-info', '--host-resolver-rules=MAP * ~NOTFOUND , EXCLUDE 127.0.0.1', `--window-size=${size}`, `--remote-debugging-port=${this.port}`, '--remote-debugging-address=127.0.0.1',
      '--remote-allow-origins=*', `--user-data-dir=${prof}`, 'about:blank'], { stdio: 'ignore' });
    procs.push(this.proc); this.proc.on('exit', (c, sig) => { if (!report.seconds) { report.steps.push({ name: 'browser exit', player: this.name, code: c, sig }); log(this.name, 'BROWSER EXITED', c, sig); } });
    for (let i = 0; i < 50 && !list; i++) { await sleep(200); try { list = (await (await fetch(`http://127.0.0.1:${this.port}/json/list`)).json()).filter(t => t.type === 'page'); if (!list.length) list = null; } catch { /* starting */ } }
    }
    if (!list) throw new Error(this.name + ': no browser');
    const c = this.c = new Cdp(list[0].webSocketDebuggerUrl); await c.ready;
    c.on = m => {
      if (m.method === 'Runtime.exceptionThrown') this.console.push('EXC ' + (m.params.exceptionDetails.exception?.description || m.params.exceptionDetails.text).slice(0, 400));
      if (m.method === 'Runtime.consoleAPICalled' && ['error', 'warning', 'info'].includes(m.params.type)) this.console.push(m.params.type + ' ' + m.params.args.map(a => a.value ?? a.description ?? '').join(' ').slice(0, 300));
    };
    await c.send('Runtime.enable'); await c.send('Page.enable');
    await c.send('Emulation.setDeviceMetricsOverride', { width: size[0], height: size[1], deviceScaleFactor: 1, mobile: false });
    const v = { map: 'basic', base: 'plain', dynRes: 'off', vol: 0, lightning: 'off', temporal: opt.temporal, temporalDiag: true, ...vis };
    await c.send('Page.addScriptToEvaluateOnNewDocument', { source: `if(location.port){localStorage.setItem('chase.vis',${JSON.stringify(JSON.stringify(v))});localStorage.setItem('chase.name','${this.name}');localStorage.setItem('chase.kind','${kind}');localStorage.setItem('chase.role','${role}');localStorage.setItem('chase.spawn','close');localStorage.setItem('chase.gpuTold','x');}\n` + PAGE });
    await c.send('Page.navigate', { url });
    const b = this.b = new Cdp((await (await fetch(`http://127.0.0.1:${this.port}/json/version`)).json()).webSocketDebuggerUrl); await b.ready;
  }
  async eval(src, ms = 25000) {
    let timer; const late = new Promise((_, j) => { timer = setTimeout(async () => {        // the page hung: where
      let where = 'no answer from the debugger either';
      const got = new Promise(r => { const was = this.c.on; this.c.on = m => { was(m); if (m.method === 'Debugger.paused') r(m.params.callFrames.slice(0, 8).map(f => `${f.functionName}@${f.url.split('/').pop()}:${f.location.lineNumber + 1}`).join(' < ')); }; });
      this.c.send('Debugger.enable').catch(() => {}); this.c.send('Debugger.pause').catch(() => {});
      where = await Promise.race([got, sleep(3000).then(() => where)]); this.c.send('Debugger.resume').catch(() => {});
      j(new Error(`${this.name}: no answer in ${ms} ms to ${src.slice(0, 80)} -- ${where}`)); }, ms); });
    const r = await Promise.race([this.c.send('Runtime.evaluate', { expression: src, awaitPromise: true, returnByValue: true }), late]).finally(() => clearTimeout(timer));
    if (r.exceptionDetails) throw new Error(this.name + ': ' + (r.exceptionDetails.exception?.description || r.exceptionDetails.text)); return r.result.value; }
  async until(src, ms = 30000, what = src) { const t = Date.now(); for (;;) { let v = null; try { v = await this.eval(src); } catch (e) { if (Date.now() - t > ms || /connection/.test(e.message)) throw e; } if (v) return v; if (Date.now() - t > ms) throw new Error(`${this.name}: timeout waiting for ${what}`); await sleep(100); } }
  async start() {
    await this.until(`!!(window.Render && Render.gl && Render.gl() && document.readyState==='complete' && !document.getElementById('go').disabled)`, 90000, 'init');   // (the button waits for the shaders)
    await this.eval(`document.getElementById('go').click()`);
    await this.until(`Chase.st.started`, 20000);
    await this.until(`__ts.vols.length>=2 && !Chase.st.noStorm`, 40000, 'first volume');
    await this.until(`(()=>{const t=Render.temporalStats();return Chase.st.vis.temporal==='off'||(t&&t.active)})()`, 60000, 'temporal active');
    log(this.name, 'active'); this.gpuName = await this.eval(`(()=>{const g=Render.gl(),e=g.getExtension('WEBGL_debug_renderer_info');return g.getParameter(e?e.UNMASKED_RENDERER_WEBGL:g.RENDERER)})()`);
    log(this.name, 'started', this.gpuName);
  }
  async snap(name, o = {}) {                      // a temporal frame beside the native one; o.png: saved
    const r = await this.eval(`__ts.capture(${JSON.stringify({ png: !!o.png, seq: o.seq || 0 })})`);
    if (r.png) { ['temporal', 'native'].forEach((k, i) => fs.writeFileSync(path.join(opt.out, `${name}_${k}.png`), Buffer.from(r.png[i].split(',')[1], 'base64'))); }
    delete r.png; return r;
  }
  shot(name) { return this.c.send('Page.captureScreenshot', { format: 'png' }).then(r => fs.writeFileSync(path.join(opt.out, name + '.png'), Buffer.from(r.data, 'base64'))); }
  key(code, down = true) { return this.eval(`Chase.st.keys.${down ? 'add' : 'delete'}('${code}')`); }
  press(code, key = '') { return this.eval(`window.dispatchEvent(new KeyboardEvent('keydown',{code:'${code}',key:'${key}',bubbles:true})),window.dispatchEvent(new KeyboardEvent('keyup',{code:'${code}',key:'${key}',bubbles:true})),1`); }
  resets(clear = true) { return this.eval(`(()=>{const r=__ts.resets.filter(x=>!x.after);${clear ? '__ts.resets=[];' : ''}return r})()`); }
  async gpuMB() {                                  // this browser's GPU process: dedicated video memory (Windows counter)
    if (process.platform !== 'win32') return null;
    const p = (await this.b.send('SystemInfo.getProcessInfo')).processInfo.find(x => x.type === 'GPU'); if (!p) return null;
    const r = spawnSync('powershell', ['-NoProfile', '-Command', `(Get-Counter '\\GPU Process Memory(pid_${p.id}_*)\\Dedicated Usage' -ErrorAction SilentlyContinue).CounterSamples | Measure-Object CookedValue -Sum | % Sum`], { encoding: 'utf8' });
    return +(+r.stdout.trim() / 1048576).toFixed(1);
  }
  async health() { const h = await this.eval(`({errors:__ts.errors,gl:__ts.glErrors.slice(0,10),glN:__ts.glErrors.length,lost:__ts.lost,jumps:__ts.jumps,frames:__ts.frames,fps:+Chase.st.fps.toFixed(1),temporal:(t=>t&&{active:t.active,fallback:t.fallback,reason:t.reason,resets:t.resets,accept:t.accept,lw:t.lw,lh:t.lh})(Render.temporalStats())})`);
    return { ...h, unresetJumps: h.jumps.filter(j => !j.reset), jumps: h.jumps.length, console: [...new Set(this.console)].filter(m => !/404|NAME_NOT_RESOLVED/.test(m)).slice(0, 25) }; }
}
const ctl = (p, body) => p.eval(`ChaseReplay.control(${JSON.stringify(body)}).then(()=>ChaseReplay.st.rp)`);
const near = (p, km, up = -0.25) => p.eval(`__ts.near(${km},${up})`);
const stormView = p => p.eval(`(()=>{const T=Chase.tornadoes(),c=Chase.st.car;return {tor:T.map(t=>({id:t.id,x:t.x,y:t.y,ef:t.ef})),car:c.p,head:Render.head()&&{t:Render.head().t,n:(Render.head().insets||[]).length}}})()`);
const med = a => { a = a.filter(Number.isFinite).sort((x, y) => x - y); return a.length ? a[a.length >> 1] : null; };

const scenarios = {
  async replay() {
    const p = new Player('host', opt.port + 1);
    await p.open(`http://127.0.0.1:${opt.port}/chase`); await ctl(p, { paused: true, seek: 4300 }).catch(() => {}); await p.start();
    await ctl(p, { paused: true, seek: 4300 }); await sleep(2500); step('near', await near(p, 9)); await sleep(4500);
    step('scene', await stormView(p)); await p.resets();
    // paused: converged, and the picture stays the same from frame to frame
    const a = await p.snap('paused', { png: true }); await sleep(800);
    const s = await p.snap('paused_seq', { seq: 40 });
    step('paused', { ...a, frameToFrame: { mae: med(s.seq.map(x => x.mae)), over: med(s.seq.map(x => x.over)), minSsim: Math.min(...s.seq.map(x => x.ssim)) }, resets: await p.resets() });
    for (const age of [1, 2, 4, 8, 16, 40]) {        // converging after a reset
      await p.eval(`Render.resetTemporal('test'),__ts.f0=__ts.frames,1`);
      const r = await p.eval(`(async()=>{const f=__ts.frames;return __ts.capture({when:()=>__ts.frames>=f+${age}})})()`);
      step('converge', { age, hist: r.hist });
    }
    await p.resets();
    for (const speed of [0.1, 1, 8, 60]) {
      await ctl(p, { seek: speed >= 60 ? 3900 : 4200, paused: false, speed }); await sleep(speed >= 60 ? 3500 : 5000); await p.resets(); const v0 = await p.eval(`__ts.vols.length`);
      const e = [], t0 = await p.eval(`ChaseReplay.st.rp.t`);
      for (let i = 0; i < 4; i++) { e.push(await p.snap(`speed_${speed}_${i}`, { png: i === 3 })); await sleep(speed >= 60 ? 700 : 400); }
      const q = await p.eval(`({t:ChaseReplay.st.rp.t,paused:ChaseReplay.st.rp.paused,vols:__ts.vols.slice(${v0})})`);
      step('speed', { speed, from: t0, to: q.t, paused: q.paused, volumes: q.vols.length, blendMs: q.vols.map(v => v.ms), hist: e.map(x => x.hist), fresh: e.map(x => x.fresh), resets: await p.resets() });
    }
    step('health', await p.health());
    return [p];
  },
  async probe() {
    const p = new Player('host', opt.port + 1);
    await p.open(`http://127.0.0.1:${opt.port}/chase`); await p.start();
    const d = () => p.eval(`(()=>{const s=Chase.st;return {rp:ChaseReplay.st.rp,vols:__ts.vols.slice(-3),volErr:s.volErr,noStorm:s.noStorm,box:s.box,car:s.car.p,head:Render.head()&&Render.head().t,frames:__ts.frames,err:__ts.errors,tor:Chase.tornadoes().length,view:__ts.view,hidden:document.hidden,volBusy:s.volBusy,run:s.run&&s.run.status}})()`);
    step('a', await d()); await ctl(p, { paused: true, seek: 4300 }); await sleep(3000); step('near', await near(p, 9)); await sleep(1500); step('b', await d()); await sleep(3000); step('c', await d()); await p.shot('probe');
    step('health', await p.health());
  },
  async seek() {
    const p = new Player('host', opt.port + 1);
    await p.open(`http://127.0.0.1:${opt.port}/chase`); await p.start();
    await ctl(p, { paused: false, speed: 1, seek: 4100 }); await sleep(2500); step('near', await near(p, 9)); await sleep(3500); await p.resets();
    const seeks = [['forward 10 s', { step: 10 }], ['forward 60 s', { step: 60 }], ['back 60 s', { step: -60 }], ['forward 400 s', { seek: 4560 }], ['back 600 s', { seek: 3960 }]];
    for (const paused of [false, true]) for (const [what, body] of seeks) {
      await ctl(p, { paused, speed: 1 }); await sleep(2200); await p.resets(); const v0 = await p.eval(`__ts.vols.length`), f0 = await p.eval(`__ts.frames`);
      const done = ctl(p, body); await done; const f1 = await p.eval(`__ts.frames`);
      await p.until(`__ts.vols.length>${v0}`, 6000, 'a volume after the seek').catch(e => log(String(e)));
      const vol = await p.eval(`__ts.vols.slice(${v0})[0]`);
      const c = []; for (const wait of [0, 250, 400]) { await sleep(wait); c.push(await p.snap(`seek_${paused ? 'paused' : 'play'}_${what.replace(/\W+/g, '_')}_${c.length}`, { png: c.length === 0 })); }
      await sleep(1500); c.push(await p.snap('x'));
      const vols = await p.eval(`__ts.vols.slice(${v0})`);
      step('seek', { paused, what, askedAt: f0, answered: f1, vols, resets: await p.resets(), hist: c.map(x => x.hist), fresh: c.map(x => x.fresh) });
    }
    step('health', await p.health());
    return [p];
  },
  async loop() {
    const p = new Player('host', opt.port + 1);
    await p.open(`http://127.0.0.1:${opt.port}/chase`); await p.start();
    await ctl(p, { paused: false, speed: 1, seek: 4400 }); await sleep(2500); step('near', await near(p, 9)); await sleep(2000);
    for (const speed of [1, 60]) {
      const end = await p.eval(`ChaseReplay.st.rp.t1`);
      await ctl(p, { paused: false, speed, loop: true, seek: end - (speed === 1 ? 6 : 420) }); await sleep(2500); await p.resets(); const v0 = await p.eval(`__ts.vols.length`);
      await p.until(`ChaseReplay.st.rp.t<${end}-600`, 15000, 'the loop'); await sleep(300);
      const c = [await p.snap(`loop_${speed}`, { png: true })]; await sleep(2500); c.push(await p.snap('x'));
      step('loop', { speed, vols: await p.eval(`__ts.vols.slice(${v0})`), resets: await p.resets(), hist: c.map(x => x.hist), fresh: c.map(x => x.fresh) });
    }
    // speed changes while playing, and play again from the end
    await ctl(p, { loop: false, seek: 4200, speed: 1 }); await sleep(3000); await p.resets();
    for (const s of [8, 60, 0.1, 1]) { await ctl(p, { speed: s }); await sleep(700); }
    step('speed changes', { resets: await p.resets() });
    await ctl(p, { seek: 4726, speed: 1 }); await sleep(9500); const atEnd = await p.eval(`ChaseReplay.st.rp`); await p.resets();
    await ctl(p, { paused: false }); await sleep(3000);
    step('end, then play again', { atEnd: { t: atEnd.t, paused: atEnd.paused }, now: await p.eval(`ChaseReplay.st.rp.t`), resets: await p.resets() });
    step('health', await p.health());
    return [p];
  },
  async warm() {                                 // the players' shader caches filled, one profile at a time
    for (const [i, n] of ['host', 'join1', 'join2'].entries()) { const p = new Player(n, opt.port + 1 + i); await p.open(`http://127.0.0.1:${opt.port}/chase`); await p.start(); await sleep(500); await p.b.send('Browser.close').catch(() => {}); await sleep(800); }
  },
  async cars() {                                 // a car weaving close ahead against the clouds; seeks as a joined page sees them
    const h = new Player('host', opt.port + 1), j = new Player('join1', opt.port + 2);
    await h.open(`http://127.0.0.1:${opt.port}/chase`); await h.start(); await ctl(h, { paused: false, speed: 1, seek: 4150 }); await sleep(2500); step('near', await near(h, 9));
    const code = await h.eval(`Net.host(true).then(d=>d.code)`);
    await j.open(`http://127.0.0.1:${opt.port}/chase?join=1&code=${code}`, { kind: 'truck' }); await j.start();
    await h.eval(`setInterval(()=>{const c=Chase.st.car;Chase.st.keys[c.speed<24?'add':'delete']('KeyW')},100)`); await sleep(3500);
    await j.until(`(Chase.st.lastOthers||[]).length>=1`); await j.eval(`__ts.pace(12)`); await sleep(1500);
    const cams = ['chase', 'hood', 'driver']; await h.eval(`Chase.st.cam.pitch=-0.25,1`);
    for (const cam of cams) {
      if (cam !== 'chase') { await h.press('KeyC', 'c'); await j.eval(`__ts.pace(7, 1.8)`); } await sleep(900); await h.resets(); const e = [];
      for (let i = 0; i < 6; i++) { e.push(await h.snap(`car_${cam}_${i}`, { png: true })); await sleep(330); }
      step('car ahead', { cam, speed: await h.eval(`Chase.st.car.speed`), where: await h.eval(`(()=>{const c=Chase.st.car,o=Chase.st.lastOthers[0];return [o.p[0]-c.p[0],o.p[1]-c.p[1],c.yaw]})()`), hist: e.map(x => x.hist), fresh: e.map(x => x.fresh), car: e.map(x => x.car), carFresh: e.map(x => x.carFresh), rect: e.map(x => x.rect), resets: await h.resets() });
    }
    await h.press('KeyC', 'c');
    // ride along with the other car, and back
    await h.eval(`document.getElementById('menuBtn').click(),1`); await h.eval(`[...document.querySelectorAll('[data-tab="tabMulti"]')].forEach(b=>b.click()),1`); await sleep(700); await h.resets();
    await j.eval(`clearInterval(__ts.pacer),Chase.st.keys.add('KeyW'),1`);
    const ride = await h.eval(`(b=>b?(b.click(),b.textContent):null)([...document.querySelectorAll('#multi button')].find(b=>/^Ride/.test(b.textContent)))`); await sleep(500);
    const rs = await h.snap('ride', { png: true }); step('ride along', { button: ride, riding: await h.eval(`Chase.st.riding`), snap: rs, resets: await h.resets() });
    await h.press('KeyF', 'f'); await sleep(500); step('got out', { riding: await h.eval(`Chase.st.riding`), foot: await h.eval(`!!Chase.st.foot`), resets: await h.resets() });
    // the joined page's camera jumping with what it watches by under 200 m: that very frame beside the native one
    await j.eval(`Chase.st.keys.delete('KeyW'),1`); await h.eval(`document.getElementById('menuX').click(),1`);
    // seeks by the host, on the joined page
    for (const [what, body] of [['forward 10 s', { step: 10 }], ['forward 60 s', { step: 60 }], ['forward 300 s', { step: 300 }], ['back 200 s', { step: -200 }], ['paused forward 60 s', { step: 60, paused: true }], ['paused forward 6 s', { step: 6 }]]) {
      await j.resets(); await j.eval(`__ts.vols=[],1`); const f = await j.eval(`__ts.frames`); await ctl(h, body); await sleep(3800); const s = await j.snap('x');
      step('host seeks, joined page', { what, frame: f, vols: await j.eval(`__ts.vols`), resets: await j.resets(), armed: await j.eval(`Chase.st.seekAt||0`), hist: s.hist, fresh: s.fresh });
    }
    step('health host', await h.health()); step('health join1', await j.health());
  },
  async clock() {                                // the storm's shown time against the replay's: slow, paused, after a paused seek
    const p = new Player('host', opt.port + 1);
    await p.open(`http://127.0.0.1:${opt.port}/chase`); await p.start(); await ctl(p, { paused: false, speed: 1, seek: 4100 }); await sleep(2500); step('near', await near(p, 9)); await sleep(5000); step('startup resets', { all: (await p.eval(`__ts.resets.filter(x=>!x.after)`)).map(x => x.why) });
    const run = async (name, ms) => { const r = await p.eval(`(async()=>{const o=[],t0=performance.now();while(performance.now()-t0<${ms}){o.push([+((performance.now()-t0)/1000).toFixed(1),+(Render.motion().shown).toFixed(1),+(ChaseReplay.st.rp.t).toFixed(1),+Render.motion().f.toFixed(2)]);await new Promise(r=>setTimeout(r,1000))}return o})()`, ms + 25000); step(name, { 's, shown, replay, blend': r }); };
    await run('playing 1x', 5000); await ctl(p, { paused: true }); await run('paused', 9000);
    await ctl(p, { step: 60 }); await run('paused, +60 s', 11000);
    const s = await p.snap('paused_late', { seq: 30, png: true }); step('stable', { mae: med(s.seq.map(x => x.mae)), over: Math.max(...s.seq.map(x => x.over)), ref: s.ref });
    if (opt.temporal === 'balanced') { await ctl(p, { paused: false, speed: 0.1 }); await run('playing 0.1x', 16000); }
    step('health', await p.health());
  },
  async pause() {                                // pause and resume at 1x and 60x: does the storm's shown time leap?
    const p = new Player('host', opt.port + 1);
    await p.open(`http://127.0.0.1:${opt.port}/chase`); await p.start(); await ctl(p, { paused: false, speed: 1, seek: 3900 }); await sleep(2500); step('near', await near(p, 9)); await sleep(5000);
    for (const speed of [1, 60]) {
      await ctl(p, { speed }); await sleep(speed > 1 ? 4000 : 1000);
      const r = await p.eval(`(async()=>{const o=[],t0=performance.now();let big=0,last=null,was=0;while(performance.now()-t0<9000){const m=Render.motion();const T=performance.now()-t0;if(last!==null&&was>5500&&was<6700)big=Math.max(big,m.shown-last);last=m.shown;was=T;if(o.length<=T/500)o.push([+(T/1000).toFixed(1),+m.shown.toFixed(1),+ChaseReplay.st.rp.t.toFixed(1),+m.f.toFixed(2)]);if(T>1000&&!window.__p1){window.__p1=1;fetch('/api/replay/control',{method:'POST',headers:{'Content-Type':'application/json'},body:'{"paused":true}'})}if(T>6000&&!window.__p2){window.__p2=1;fetch('/api/replay/control',{method:'POST',headers:{'Content-Type':'application/json'},body:'{"paused":false}'})}await new Promise(r=>requestAnimationFrame(r))}window.__p1=window.__p2=0;return {largestStepNearResume:+big.toFixed(2),o}})()`, 34000);
      step('pause at 1 s, resume at 6 s', { speed, ...r });
    }
    step('health', await p.health());
  },
  async watchjump() {                            // a watched car that moves 60 / 150 m at once: the spectator's frame of the jump
    const h = new Player('host', opt.port + 1), w = new Player('join2', opt.port + 3);
    await h.open(`http://127.0.0.1:${opt.port}/chase`); await h.start(); await ctl(h, { paused: false, speed: 1, seek: 4150 }); await sleep(2500); step('near', await near(h, 9));
    const code = await h.eval(`Net.host(true).then(d=>d.code)`);
    await w.open(`http://127.0.0.1:${opt.port}/chase?join=1&code=${code}`, { role: 'spectate' }); await w.start(); await sleep(3500); await w.eval(`Chase.st.cam.pitch=-0.25,1`); await sleep(500);
    for (const d of [30, 60, 100, 150, 190, 60, 150]) {
      await w.resets(); await w.eval(`__ts.jumps=[],1`);
      const cap = w.eval(`__ts.capture({png:true,when:()=>__ts.moved>12})`); await sleep(100);
      await h.eval(`(()=>{const c=Chase.st.car;c.reset(c.p[0]+${d},c.p[1],c.yaw);return 1})()`);
      let r = null; try { r = await cap; } catch (e) { r = { error: String(e).slice(0, 120) }; }
      if (r.png) { ['temporal', 'native'].forEach((k, i) => fs.writeFileSync(path.join(opt.out, `jump_${d}_${k}.png`), Buffer.from(r.png[i].split(',')[1], 'base64'))); delete r.png; }
      step('watched car jumps', { d, ...r, jumps: await w.eval(`__ts.jumps`), resets: await w.resets() }); await sleep(900);
    }
    step('health', await w.health());
  },
  async mp() {
    const h = new Player('host', opt.port + 1), j = new Player('join1', opt.port + 2), w = new Player('join2', opt.port + 3), all = [h, j, w];
    await h.open(`http://127.0.0.1:${opt.port}/chase`, { size: [1280, 720] }); await h.start(); await ctl(h, { paused: false, speed: 1, seek: 4150 }); await sleep(2500); step('near', await near(h, 9));
    const code = await h.eval(`Net.host(true).then(d=>d.code)`); await sleep(1500);
    await h.eval(`Chase.st.spawned`); await h.key('KeyW'); await sleep(2500); await h.resets();
    // joining mid-session
    await j.open(`http://127.0.0.1:${opt.port}/chase?join=1&code=${code}`, { kind: 'truck', size: [1280, 720] }); await j.start();
    await h.until(`(Chase.st.lastOthers||[]).length>=1`, 15000, 'the joined car');
    step('joined', { net: await j.eval(`({local:Net.local,joined:Net.st.joined,transport:Net.st.transport})`), hostResets: await h.resets() });
    // side by side: the joined car ahead of the host's, both driving
    const place = d => j.eval(`(()=>{const o=Chase.st.lastOthers[0],q=o.q,yaw=Math.atan2(2*(q[3]*q[2]+q[0]*q[1]),1-2*(q[1]*q[1]+q[2]*q[2]));Chase.st.car.reset(o.p[0]+${d}*Math.cos(yaw)-3.5*Math.sin(yaw),o.p[1]+${d}*Math.sin(yaw)+3.5*Math.cos(yaw),yaw);Chase.st.car.v[0]=o.v[0];Chase.st.car.v[1]=o.v[1];Chase.camCut('test place');return 1})()`);
    await j.until(`(Chase.st.lastOthers||[]).length>=1`); await place(18); await j.key('KeyW'); await sleep(1500); await j.resets(); await h.resets();
    for (let i = 0; i < 5; i++) {
      const [a, b] = await Promise.all([h.snap(`mp_host_${i}`, { png: true }), j.snap(`mp_join_${i}`, { png: i === 4 })]);
      step('driving', { i, host: a, join: b, v: await h.eval(`[Chase.st.car.speed,Chase.st.lastOthers[0].v]`) }); if (i === 2) await place(14); await sleep(500);
    }
    await h.shot('mp_host_hud'); step('driving resets', { host: await h.resets(), join: await j.resets() });
    // a third page: a spectator, watching one and then the other
    await w.open(`http://127.0.0.1:${opt.port}/chase?join=1&code=${code}`, { role: 'spectate' }); await w.start(); await sleep(1500);
    step('spectator in', { spec: await w.eval(`({mode:Chase.st.spec.mode,name:Chase.st.spec.name,target:Chase.st.spec.target})`), resets: await w.resets() });
    for (const [what, code2] of [['next chaser', 'Period'], ['next chaser', 'Period'], ['camera', 'KeyC'], ['camera', 'KeyC'], ['camera', 'KeyC'], ['camera', 'KeyC'], ['next chaser', 'Period']]) {
      const f = await w.eval(`__ts.frames`); await w.press(code2, code2 === 'Period' ? '.' : 'c'); await sleep(350);
      const a = await w.snap(`spec_${report.steps.length}`, { png: true });
      step('spectate: ' + what, { frame: f, spec: await w.eval(`({mode:Chase.st.spec.mode,name:Chase.st.spec.name,cam:Chase.st.cam.mode})`), resets: await w.resets(), snap: a }); await sleep(400);
    }
    // the watched one teleports, then leaves
    await w.until(`Chase.st.spec.mode==='follow'`, 3000).catch(() => {});
    const tgt = await w.eval(`Chase.st.spec.name`), T = tgt === 'join1' ? j : h; await w.resets();
    for (const d of [60, 150, 3000]) { await T.eval(`(()=>{const c=Chase.st.car;c.reset(c.p[0]+${d},c.p[1],c.yaw);return 1})()`); await sleep(900); step('watched car moved', { m: d, target: tgt, resets: await w.resets(), jumps: await w.eval(`__ts.jumps.splice(0)`) }); }
    await place(18); await sleep(800);
    await h.resets(); await w.resets();
    if (tgt !== 'join1') { await w.press('Period', '.'); await sleep(500); await w.resets(); }
    await j.eval(`fetch('/api/c/leave',{method:'POST',headers:ChaseAuth()}).then(()=>1)`); await j.c.send('Page.navigate', { url: 'about:blank' }); await sleep(1800);
    step('watched one left', { spec: await w.eval(`({mode:Chase.st.spec.mode,name:Chase.st.spec.name})`), watcher: await w.resets(), host: await h.resets(), others: await h.eval(`Chase.st.lastOthers.length`), snap: await h.snap('mp_after_leave', { png: true }) });
    // host: spectating, and driving again
    await h.eval(`document.getElementById('menuBtn').click(),1`); await h.eval(`[...document.querySelectorAll('[data-tab="tabMulti"]')].forEach(b=>b.click()),1`); await sleep(700);
    for (const n of ['Spectate', 'Start driving']) { await h.resets(); const ok = await h.eval(`(b=>b?(b.click(),b.textContent):null)(document.getElementById('roleBtn'))`); await sleep(1500); step('host: ' + n, { button: ok, role: await h.eval(`Chase.st.role`), resets: await h.resets() }); }
    for (const p of [h, w]) step('health ' + p.name, await p.health()); step('health join1', { console: [...new Set(j.console)].slice(0, 20) });
    return all;
  },
};
Object.assign(scenarios, require('./temporal_sessions_life.cjs')({ Player, sleep, step, ctl, near, opt, med, log, report }));

(async () => {
  let rc = 0;
  try { await scenarios[opt.scenario](); } catch (e) { rc = 1; report.error = String(e.stack || e); log('FAILED', report.error); }
  report.seconds = (Date.now() - T0) / 1000;
  fs.writeFileSync(path.join(opt.out, `${opt.scenario}.json`), JSON.stringify(report, null, 1));
  for (const p of procs) kill(p);
  process.exit(rc);
})();
