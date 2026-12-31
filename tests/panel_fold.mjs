// The main page's setup panel in a fresh headless browser: folded on every load, opening from the clicked icon, turning
// round on the way, with the map and the launch card steady.  No model run.   node tests/panel_fold.mjs [shots folder]
import { spawn } from 'node:child_process'; import fs from 'node:fs'; import os from 'node:os'; import path from 'node:path'; import { fileURLToPath } from 'node:url';
const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..'), SHOTS = process.argv[2], P = 8873, C = 8874, U = `http://127.0.0.1:${P}/`;
const EXE = ['C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe', 'C:/Program Files/Google/Chrome/Application/chrome.exe'].find(fs.existsSync);
const FOLDED = 49;                      // the 48 px rail and the panel's edge
const wait = ms => new Promise(r => setTimeout(r, ms)), tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'fold'));
let bad = 0; const check = (name, ok, d = '') => { if (!ok) bad++; console.log(ok ? 'PASS' : 'FAIL', name, d); };
const srv = spawn(path.join(ROOT, 'runtime/venv/Scripts/python.exe'), ['-B', '-m', 'arhtmodelviewer', 'serve', String(P), '--no-browser', '--child'], { cwd: ROOT, env: { ...process.env, ARHT_MEMORY_GUARD: '1', PYTHONUTF8: '1' }, stdio: 'ignore' });
const br = spawn(EXE, ['--headless=new', '--edge-skip-compat-layer-relaunch', '--no-first-run', '--disable-extensions', '--window-size=1600,900', `--remote-debugging-port=${C}`, `--user-data-dir=${tmp}`, 'about:blank'], { stdio: 'ignore' });
try {
  for (let i = 0; i < 200; i++) { try { if ((await fetch(U + 'api/state')).ok) break; } catch { } await wait(200); }
  let page; for (let i = 0; i < 80 && !page; i++) { try { page = (await (await fetch(`http://127.0.0.1:${C}/json`)).json()).find(p => p.type === 'page'); } catch { } await wait(150); }
  const ws = new WebSocket(page.webSocketDebuggerUrl); await new Promise(r => ws.onopen = r);
  let id = 0; const pend = new Map(), thrown = [];
  ws.onmessage = m => { const d = JSON.parse(m.data); if (d.id) { pend.get(d.id)(d); pend.delete(d.id); } else if (d.method === 'Runtime.exceptionThrown') thrown.push(d.params.exceptionDetails.exception?.description?.slice(0, 200)); };
  const cmd = (method, params = {}) => new Promise(r => { pend.set(++id, r); ws.send(JSON.stringify({ id, method, params })); });
  const ev = async s => { const r = (await cmd('Runtime.evaluate', { expression: `(async()=>{${s}})()`, awaitPromise: true, returnByValue: true })).result; if (r.exceptionDetails) throw Error(r.exceptionDetails.exception.description); return r.result.value; };
  await cmd('Runtime.enable'); await cmd('Page.enable'); await cmd('Emulation.setDeviceMetricsOverride', { width: 1600, height: 900, deviceScaleFactor: 1, mobile: false });
  const load = async () => {
    await cmd('Page.navigate', { url: U });
    for (let i = 0; i < 100; i++) { try { if (await ev(`return document.readyState==='complete'&&!document.querySelector('#newRun').disabled`)) break; } catch { } await wait(150); }
    await wait(500);
    await ev(`window.tick=()=>new Promise(requestAnimationFrame);window.wait=ms=>new Promise(r=>setTimeout(r,ms));window.box=s=>document.querySelector(s).getBoundingClientRect();
      window.FOLDED=49;window.width=()=>Math.round(box('#panel').width);window.place=()=>map.toScreen(0,0)[0]+box('#map').left;window.tab=()=>document.querySelector('.panel-main > .tab.on').id;
      window.layout=()=>[...document.querySelectorAll('#panel,.rail,.rail button,.dock,.dock button,.panel-main > .tab.on,.panel-main > .tab.on *,#map,.hd-left')].map(e=>{const r=e.getBoundingClientRect();return [r.left,r.top,r.width,r.height].map(Math.round).join()}).join('|')`);
  };
  const click = async s => { const [x, y] = await ev(`const r=box('${s}');return [r.left+r.width/2,r.top+r.height/2]`); for (const type of ['mousePressed', 'mouseReleased']) await cmd('Input.dispatchMouseEvent', { type, x, y, button: 'left', clickCount: 1 }); };
  const shot = async n => { if (SHOTS) { fs.mkdirSync(SHOTS, { recursive: true }); fs.writeFileSync(path.join(SHOTS, n + '.png'), Buffer.from((await cmd('Page.captureScreenshot')).result.data, 'base64')); } };
  const icon = t => `.rail button[data-tab=${t}]`;

  await load(); check('starts folded', await ev('return width()') === FOLDED); await shot('start');
  const before = await ev('return layout()');
  // every frame of an opening: the map's middle, the launch button, the first and the last setting on screen
  await ev(`window.seen=[];(async()=>{while(window.seen){const b=box('#newRun'),rows=document.querySelectorAll('#sub-snd > h3');seen.push([place(),b.left,b.top,b.width,width(),+getComputedStyle(rows[0]).opacity,+getComputedStyle(rows[rows.length-1]).opacity]);await tick()}})()`);
  await click(icon('atmos')); await wait(900);
  const seen = await ev('const s=window.seen;window.seen=null;return s'), moving = seen.filter(f => f[4] > FOLDED && f[4] < 440);
  check('a click on an icon opens it, in steps', await ev('return width()') === 440 && moving.length > 5, `${moving.length} frames on the way`);
  check('the settings near the icon come first', seen.some(f => f[5] - f[6] > .5) && !seen.some(f => f[4] > FOLDED && f[6] - f[5] > .01));
  check('the map stays where it is', Math.max(...seen.map(f => Math.abs(f[0] - seen[0][0]))) < 1.5);
  check('the launch button is always there', seen.every(f => f[3] > 250 && f[2] < 900)); await shot('open');
  await click(icon('atmos')); await wait(500); check('the same icon folds it, back as it was', await ev('return layout()') === before);
  await click(icon('radars')); await wait(800); check('another icon opens its own settings', await ev(`return width()===440&&tab()==='tab-radars'`));
  await click('#panelToggle'); await wait(500); check('the panel button folds it', await ev('return width()') === FOLDED);

  const turn = await ev(`foldPanel(false);await wait(110);const a=width();foldPanel(true);await tick();await tick();const b=width();await wait(500);return [a,b,width()]`);
  check('a click on the way turns it round where it is', turn[0] > 60 && turn[1] > 60 && turn[1] <= turn[0] + 12 && turn[2] === FOLDED, turn.join(' > '));
  const swap = await ev(`foldPanel(false);await wait(150);document.querySelector('${icon('domain')}').click();await wait(700);const a=layout();document.documentElement.setAttribute('data-panel','folded');document.documentElement.removeAttribute('data-panel');return width()===440&&tab()==='tab-domain'&&a===layout()&&[...document.querySelectorAll('.tab *')].every(e=>!e.style.opacity)`);
  check('another icon on the way: that one, with nothing left half shown', swap);
  const all = await ev(`const bad=[];for(const b of document.querySelectorAll('.rail button')){foldPanel(true);await wait(20);b.click();await wait(560);if(width()!==440||tab()!=='tab-'+b.dataset.tab||document.querySelector('.tab.on').querySelector('[style*=opacity]'))bad.push(b.dataset.tab)}return bad`);
  check('every icon opens', all.length === 0, all.join());
  check('scrolled settings stay scrolled while it folds and after', await ev(`document.querySelector('${icon('atmos')}').click();await wait(700);const t=document.querySelector('#tab-atmos');t.scrollTop=150;const a=t.scrollTop;foldPanel(true);await tick();await tick();const b=t.scrollTop;await wait(400);foldPanel(false);await wait(700);return a>0&&b===a&&t.scrollTop===a`));
  await load(); check('left open, it starts folded again', await ev('return width()') === FOLDED);
  await ev(`window.kept=runControls;runControls=()=>{};document.documentElement.setAttribute('data-running','')`); await ev(`foldPanel(false);await wait(700)`);
  check('during a run it opens, and folds with no launch card', await ev(`const o=width()===440&&box('#newRun').height>0;foldPanel(true);await wait(500);return o&&width()===FOLDED&&box('#newRun').height===0`));
  await ev(`runControls=kept;document.documentElement.removeAttribute('data-running')`);
  await cmd('Emulation.setEmulatedMedia', { features: [{ name: 'prefers-reduced-motion', value: 'reduce' }] });
  check('reduced motion: at once, both ways', await ev(`const p=place();foldPanel(false);const a=width();const q=place();foldPanel(true);return a===440&&width()===FOLDED&&Math.abs(p-q)<1.5&&Math.abs(place()-p)<1.5`));
  await cmd('Emulation.setEmulatedMedia', { features: [] });
  await cmd('Emulation.setDeviceMetricsOverride', { width: 1000, height: 640, deviceScaleFactor: 1, mobile: false }); await wait(200);
  check('a small window', await ev(`const f=layout();foldPanel(false);await wait(700);const o=width()===396;foldPanel(true);await wait(500);return o&&layout()===f`));
  if (process.env.RADAR) console.log('full-screen radar', await ev(`const nrad=720,ngate=1832,codes=new Uint8Array(nrad*ngate).fill(120),lut=new Uint8Array(1024).fill(200);const d=map._draw.bind(map);let n=0,ms=0;map._draw=()=>{const t=performance.now();d();n++;ms=Math.max(ms,performance.now()-t)};
    map.setPPI({codes,lut,smooth:true,meta:{x:0,y:0,nrad,ngate,first:2000,gate:250,elev:.5,conv:0}});await wait(200);const was=ms;n=0;ms=0;const f=[];let last=0,on=true;const w=t=>{if(last)f.push(t-last);last=t;if(on)requestAnimationFrame(w)};requestAnimationFrame(w);foldPanel(false);await wait(700);on=false;f.sort((a,b)=>a-b);return JSON.stringify({oneDrawMs:Math.round(was),drawsWhileOpening:n,frames:f.length,medianMs:+f[f.length>>1].toFixed(1),worstMs:+f.at(-1).toFixed(1)})`));
  check('no errors on the page', thrown.length === 0, thrown.join());
} finally { srv.kill(); br.kill(); await wait(600); try { fs.rmSync(tmp, { recursive: true, force: true }); } catch { } }
process.exit(bad ? 1 : 0);
