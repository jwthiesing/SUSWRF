// The real chase page (test drive, no model) in a fresh headless Edge: the start's progress text, then the bug report from
// the menu with secrets planted.  GPU: run through the lock.   node startup_page.mjs <patch folder> <out folder> [temporal] [python]
import { spawn, spawnSync } from 'node:child_process'; import fs from 'node:fs'; import path from 'node:path'; import os from 'node:os';
const ROOT = path.resolve(process.argv[2]), OUT = path.resolve(process.argv[3]), MODE = process.argv[4] || 'balanced', PY = process.argv[5] || path.join(ROOT, 'runtime/venv/Scripts/python.exe'), P = 8871, C = 8872, U = `http://127.0.0.1:${P}`;
fs.mkdirSync(OUT, { recursive: true }); const wait = ms => new Promise(r => setTimeout(r, ms)), tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'startup')), dl = path.join(tmp, 'dl'); fs.mkdirSync(dl);
const srv = spawn(PY, ['-B', '-m', 'arhtmodelviewer', 'serve', String(P), '--no-browser', '--child'], { cwd: ROOT, env: { ...process.env, ARHT_MEMORY_GUARD: '1', PYTHONUTF8: '1' }, stdio: ['ignore', fs.openSync(path.join(OUT, 'server.log'), 'w'), fs.openSync(path.join(OUT, 'server.err'), 'w')] });
let edge, bad = 0; const check = (n, ok, d = '') => { if (!ok) bad++; console.log(ok ? 'PASS' : 'FAIL', n, d); };
try {
  for (let i = 0; i < 150; i++) { try { if ((await fetch(U + '/api/state')).status) break; } catch { } await wait(300); }
  edge = spawn('C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe', ['--headless', '--edge-skip-compat-layer-relaunch', '--no-first-run', '--disable-background-networking', '--disable-extensions', '--disable-sync', '--mute-audio', '--disable-component-update',
    '--host-resolver-rules=MAP * ~NOTFOUND , EXCLUDE 127.0.0.1', '--window-size=1296,808', `--remote-debugging-port=${C}`, '--remote-allow-origins=*', `--user-data-dir=${tmp}/edge`, 'about:blank'], { stdio: 'ignore' });
  let pg; for (let i = 0; i < 80 && !pg; i++) { try { pg = (await (await fetch(`http://127.0.0.1:${C}/json`)).json()).find(p => p.type === 'page'); } catch { } await wait(200); }
  const ws = new WebSocket(pg.webSocketDebuggerUrl); await new Promise(r => ws.onopen = r);
  let id = 0; const pend = new Map(), exc = [], req = [], warn = [];
  ws.onmessage = m => { const d = JSON.parse(m.data); if (d.id) { pend.get(d.id)(d); pend.delete(d.id); } else if (d.method === 'Runtime.exceptionThrown') exc.push(d.params.exceptionDetails.exception?.description?.slice(0, 300));
    else if (d.method === 'Runtime.consoleAPICalled' && /warn|error/.test(d.params.type)) warn.push(d.params.args.map(a => a.value || a.description).join(' ').slice(0, 200));
    else if (d.method === 'Network.requestWillBeSent') req.push([d.params.request.method, d.params.request.url.replace(U, ''), (d.params.request.postData || '').length]); };
  const cmd = (method, params = {}) => new Promise(r => { pend.set(++id, r); ws.send(JSON.stringify({ id, method, params })); });
  const ev = async e => { const r = await cmd('Runtime.evaluate', { expression: e, awaitPromise: true, returnByValue: true }); if (r.result.exceptionDetails) throw Error(r.result.exceptionDetails.exception?.description); return r.result.result.value; };
  const until = async (e, s) => { const t = Date.now(); while (Date.now() - t < s * 1000) { try { if (await ev(e)) return true; } catch { } await wait(100); } check('waited for ' + e, false); return false; };
  const shot = async n => fs.writeFileSync(path.join(OUT, n), Buffer.from((await cmd('Page.captureScreenshot', { format: 'png' })).result.data, 'base64'));
  await cmd('Runtime.enable'); await cmd('Page.enable'); await cmd('Network.enable'); await cmd('Browser.setDownloadBehavior', { behavior: 'allow', downloadPath: dl });
  const S = { name: 'Zebulon Quartz', chat: 'meet me at the old barn', token: 'tok_9f3ab77c21e0d4', ip: '192.168.77.231', dir: 'C:\\Users\\marguerite\\runs' };
  await cmd('Page.addScriptToEvaluateOnNewDocument', { source: `if(location.port){localStorage.setItem('chase.vis',JSON.stringify({map:'basic',base:'plain',temporal:'${MODE}'}));localStorage.setItem('chase.name','${S.name}');
    const T0=performance.now();window.SAID=[];setInterval(()=>{const e=document.getElementById('startMsg');if(e&&e.textContent!==(SAID.at(-1)||[])[1])SAID.push([Math.round(performance.now()-T0),e.textContent]);},20);}` });
  await cmd('Page.navigate', { url: U + '/chase?td=600' });
  await until("typeof SAID!=='undefined'&&SAID.some(s=>/ of /.test(s[1]))", 60); await shot('progress.png');
  await until("document.readyState==='complete'&&!document.getElementById('go').disabled&&Render.gl()", 150);
  const said = await ev('SAID'), counts = said.map(s => s[1].match(/(\d+) of (\d+)/)).filter(Boolean).map(m => [+m[1], +m[2]]);
  console.log('said', JSON.stringify(said)); check('progress shown, never going back', counts.length > 1 && counts.every((c, i) => c[0] <= c[1] && (!i || c[0] >= counts[i - 1][0])), JSON.stringify(counts.at(-1)));
  await ev("document.getElementById('go').click()"); await until('Chase.st.spawned&&Render.frames()>60', 90);
  // the main program is still being made now: a photo (P) and a switch to Off must not stop the game
  if (MODE !== 'off') {
    const r = await ev(`(async()=>{const was=Render.mainReady();let worst=0,last=performance.now(),go=true;const f=()=>{const n=performance.now();worst=Math.max(worst,n-last);last=n;if(go)requestAnimationFrame(f)};requestAnimationFrame(f);
      dispatchEvent(new KeyboardEvent('keydown',{code:'KeyP',key:'p',bubbles:true}));await new Promise(r=>setTimeout(r,1500));Chase.st.vis.temporal='off';await new Promise(r=>setTimeout(r,1500));const mid=Render.mainReady();
      const t=Date.now();while(!Render.mainReady()&&Date.now()-t<90000)await new Promise(r=>setTimeout(r,200));await new Promise(r=>setTimeout(r,1500));const off=!Render.temporalStats()?.active;Chase.st.vis.temporal='${MODE}';await new Promise(r=>setTimeout(r,1000));go=false;
      return {was,mid,worst:Math.round(worst),off,back:!!Render.temporalStats()?.active,main:Render.startLog().main}})()`);
    check('a photo and Off while the main program is being made: no stop, and Off once it is there', r.worst < 1500 && r.off && r.back, JSON.stringify(r));
  }
  await ev(`(async()=>{const S=${JSON.stringify(S)};Net.sendChat(S.chat);console.warn('Could not join '+S.name+' at '+S.ip,S.token,S.dir);console.error(new Error(S.dir+' '+S.token));setTimeout(()=>{throw new TypeError(S.name+' is not defined '+S.dir)});Promise.reject(new Error(S.token));
    const c=document.createElement('canvas');c.width=c.height=256;const g=c.getContext('2d');g.fillStyle='#ff00ff';g.fillRect(0,0,256,256);Render.setDecal(c);Chase.st.cam.look=1.3;Chase.st.cam.lookHeld=true;})()`);
  await wait(2500);
  const pink = "(()=>{const v=document.getElementById('view'),c=document.createElement('canvas');c.width=v.width;c.height=v.height;const g=c.getContext('2d');g.drawImage(v,0,0);return PINK(g.getImageData(0,0,c.width,c.height).data)})()";
  await ev('window.PINK=d=>{let n=0;for(let i=0;i<d.length;i+=4)if(d[i]>d[i+1]*2+30&&d[i+2]>d[i+1]*2+30)n++;return n}');
  const before = await ev(pink); await shot('game.png');
  await ev("document.getElementById('menuBtn').click()"); await wait(400); await shot('menu.png');
  const r0 = req.length; await ev("document.getElementById('bugReport').click()"); await until("document.querySelector('#bugDialog iframe')", 15); await wait(800); await shot('dialog.png');
  const text = await ev("document.querySelector('#bugDialog iframe').srcdoc"), body = text.replace(/data:image[^"]*/, ''), low = body.toLowerCase();
  for (const w of ['zebulon', 'quartz', 'barn', 'meet', 'tok_', '9f3ab', '192', '77.231', 'marguerite', 'users', '127.0.0.1', String(P), 'http:', 'https:']) check(`"${w}" is not in the file`, !low.includes(w));
  const tok = await ev('Net.st.token'); check('the real token is not in the file', !tok || !text.includes(tok), tok ? '(there is one)' : '(none)');
  check('it has the card, a picture and the planted errors', /GeForce|Radeon|Intel/.test(body) && /data:image\/(png|jpeg)/.test(text) && /typeerror/.test(body), `${Math.round(text.length / 1024)} KB`);
  const img = text.match(/src="(data:image[^"]*)"/); if (img) fs.writeFileSync(path.join(OUT, 'report_picture.' + (img[1].startsWith('data:image/png') ? 'png' : 'jpg')), Buffer.from(img[1].split(',')[1], 'base64'));
  const after = img && await ev(`(async()=>{const i=new Image();i.src=document.querySelector('#bugDialog iframe').srcdoc.match(/src="(data:image[^"]*)"/)[1];await i.decode();const c=document.createElement('canvas');c.width=i.width;c.height=i.height;const g=c.getContext('2d');g.drawImage(i,0,0);const d=g.getImageData(0,0,c.width,c.height).data;let lit=0;for(let k=0;k<d.length;k+=4)if(d[k]+d[k+1]+d[k+2]>90)lit++;return [PINK(d),lit/(d.length/4)]})()`);
  check('the decal (a player\'s image) is on the screen but not in the picture', before > 50 && after && after[0] < before / 20, `${before} -> ${after && after[0]} pixels`); check('the picture is not black', after && after[1] > 0.3, after && after[1].toFixed(2));
  await ev("document.getElementById('bugSave').click()"); let f = []; for (let i = 0; i < 40 && !(f = fs.readdirSync(dl).filter(n => n.endsWith('.html'))).length; i++) await wait(150);
  check('one file saved, the very text shown', f.length === 1 && fs.readFileSync(path.join(dl, f[0]), 'utf8') === text, f[0]); if (f[0]) fs.copyFileSync(path.join(dl, f[0]), path.join(OUT, f[0]));
  const posts = req.slice(r0).filter(r => r[0] !== 'GET' && !/^\/api\/c\/sync/.test(r[1]) || r[2] > 5000); check('no upload meanwhile', !posts.length, JSON.stringify(posts));
  console.log('exceptions', JSON.stringify(exc)); console.log('warnings', JSON.stringify(warn)); console.log('start log', JSON.stringify(await ev('Render.startLog()')));
  await Promise.race([cmd('Browser.close'), wait(3000)]);
} catch (e) { bad++; console.log('FAILED', e); } finally {
  for (const p of [edge, srv]) if (p?.pid) spawnSync('taskkill', ['/T', '/F', '/PID', String(p.pid)]);
  await wait(500); try { fs.rmSync(tmp, { recursive: true, force: true }); } catch { }
}
console.log(bad ? `startup_page: ${bad} FAILED` : 'startup_page: all passed'); process.exit(bad ? 1 : 0);
