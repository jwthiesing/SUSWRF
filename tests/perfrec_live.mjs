// The performance recorder in the real page (heavy: a storm, and headless Chrome drawing it; about 3 minutes).  A Mac with Chrome:
//   node tests/perfrec_live.mjs [metal|cpu] [seconds recorded, 60]
// Starts a server of its own (port 8981), grows a storm, drives with the recorder off, then on, kills the browser without
// a goodbye, and prints the frame rates of both and what the reader says.
import { spawn, spawnSync } from 'node:child_process'; import fs from 'node:fs'; import os from 'node:os'; import path from 'node:path'; import { fileURLToPath } from 'node:url';
const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..'), backend = process.argv[2] || 'metal', secs = +process.argv[3] || 60, port = 8981, url = `http://127.0.0.1:${port}`;
const PY = path.join(ROOT, 'runtime/venv/bin/python'), sleep = ms => new Promise(r => setTimeout(r, ms)), dir = fs.mkdtempSync(path.join(os.tmpdir(), 'perfrec-'));
const chrome = '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome', dp = 9400 + Math.floor(Math.random() * 400);
const ask = async (p, body) => { const r = await fetch(url + p, { ...(body ? { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) } : {}), signal: AbortSignal.timeout(60000) }); return r.json(); };
const until = async (what, f, ms) => { for (const t0 = Date.now(); Date.now() - t0 < ms; await sleep(400)) { try { const v = await f(); if (v) return v; } catch { /* not yet */ } } throw Error('waited too long: ' + what); };
const log = fs.openSync(path.join(dir, 'server.log'), 'w');
const srv = spawn(PY, ['-m', 'arhtmodelviewer', 'serve', String(port), '--no-browser', '--backend', backend], { cwd: ROOT, detached: true, stdio: ['ignore', log, log], env: { ...process.env, ARHT_MEMORY_GUARD: '1', ARHTMODELVIEWER_NO_UPDATE: '1' } });
let br = null, id = null;
try {
  const d = await until('the server', () => ask('/api/defaults'), 90000), s = d.settings;
  Object.assign(s, { grid: '1km', storms: [{ x: 0, y: 0, t0_min: 0 }], domain: { mode: 'fixed', size_km: 64, size_km_y: 64, storm_patches: true } });
  await ask('/api/run/new', { settings: s });
  await until('the storm', async () => ((await ask('/api/state')).t || 0) > 900, 240000);
  await ask('/api/run/realtime', { on: true });
  br = spawn(chrome, ['--headless=new', '--use-angle=metal', '--mute-audio', '--use-mock-keychain', '--password-store=basic', '--no-first-run', '--disable-background-networking', '--window-size=1920,1080', '--force-device-scale-factor=1', `--user-data-dir=${dir}/chrome`, `--remote-debugging-port=${dp}`, 'about:blank'], { stdio: 'ignore' });
  const t = await until('Chrome', async () => (await (await fetch(`http://127.0.0.1:${dp}/json`)).json()).find(x => x.type === 'page'), 20000);
  const ws = new WebSocket(t.webSocketDebuggerUrl); await new Promise(r => { ws.onopen = r; });
  let n = 0; const wait = {}, errors = [];
  ws.onmessage = m => { const q = JSON.parse(m.data); if (q.id) wait[q.id]?.(q.result || q.error); else if (q.method === 'Runtime.exceptionThrown') errors.push(String(q.params.exceptionDetails.exception?.description || q.params.exceptionDetails.text).slice(0, 300)); };
  const cdp = (method, params = {}) => Promise.race([new Promise(r => { wait[++n] = r; ws.send(JSON.stringify({ id: n, method, params })); }), sleep(90000).then(() => { throw Error('no answer: ' + method); })]);
  const ev = async e => { const r = await cdp('Runtime.evaluate', { expression: e, awaitPromise: true, returnByValue: true }); if (r.exceptionDetails) throw Error(JSON.stringify(r.exceptionDetails).slice(0, 400)); return r.result?.value; };
  await cdp('Runtime.enable'); await cdp('Page.enable'); await cdp('Page.navigate', { url: `${url}/chase` });
  await until('the start panel', () => ev(`(()=>{const b=document.getElementById('go');return !!(b&&b.onclick&&!b.disabled)})()`), 90000);
  await ev(`document.getElementById('go').click()`);
  await until('driving', () => ev(`document.getElementById('start').offsetParent===null`), 90000);
  await sleep(15000);
  const M = ms => ev(`new Promise(r=>{const T=[],s=performance.now();let l=0;const f=n=>{if(l)T.push(n-l);l=n;if(performance.now()-s<${ms})requestAnimationFrame(f);else{T.sort((a,b)=>a-b);r({fps:+(1000*T.length/T.reduce((a,b)=>a+b)).toFixed(1),p50:T[T.length>>1],p99:T[T.length*.99|0],max:T.at(-1)})}};requestAnimationFrame(f)})`);
  const sw = v => ev(`(()=>{const s=document.getElementById('perfRec');s.value='${v}';s.onchange();})()`), isOn = v => until(`the recorder ${v}`, () => ev(`PerfRec.on===${v}`), 10000);
  console.log('row shown:', await ev(`!document.getElementById('perfRecRow').classList.contains('hidden')`), ' off by default:', await ev('!PerfRec.on'));
  // off, on, off, on: the storm and the Mac's heat drift, so one pair would not tell
  for (let i = 0; i < 2; i++) { console.log('off', await M(10000)); await sw('on'); await isOn(true); console.log('on ', await M(10000)); if (!i) { await sw('off'); await isOn(false); } }
  id = await ev('PerfRec.info().id'); await sleep(Math.max(0, secs - 10) * 1000);
  console.log('page errors:', errors);
  br.kill('SIGKILL'); br = null; await sleep(3000);
} finally {
  if (br) br.kill('SIGKILL');
  try { process.kill(-srv.pid, 'SIGTERM'); } catch { /* gone */ }
  await sleep(4000); try { process.kill(-srv.pid, 'SIGKILL'); } catch { /* gone */ }
  console.log('server log:', path.join(dir, 'server.log'));
}
if (id) spawnSync(PY, ['-m', 'arhtmodelviewer.perfrec', id], { cwd: ROOT, stdio: 'inherit' });
