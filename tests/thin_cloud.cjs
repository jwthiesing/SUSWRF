// Thin cloud through the temporal clouds' resolve (chase/cloudtemporal.js), as shipped, in a headless browser (software
// GL): wisps that only some of the rays meet keep the strength they have on average, and go when they are gone.
//   node tests/thin_cloud.cjs [--browser path] [--src a cloudtemporal.js]
'use strict';
const assert = require('node:assert/strict');
const fs = require('fs'), path = require('path'), os = require('os'), { spawnSync } = require('child_process');
const A = process.argv.slice(2), arg = (k, d) => A.includes(k) ? A[A.indexOf(k) + 1] : d;
const exe = arg('--browser', ['C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe', 'C:/Program Files/Google/Chrome/Application/chrome.exe',
  '/usr/bin/chromium', '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome'].find(f => fs.existsSync(f)));
if (!exe) { console.log('SKIP thin cloud: no browser'); process.exit(0); }
const code = f => fs.readFileSync(f, 'utf8'), W = path.join(__dirname, '../web/js/chase');

function page() {
  const N = 48, out = {};
  const gl = document.createElement('canvas').getContext('webgl2');
  gl.getExtension('EXT_color_buffer_float');
  const ctx = CloudTemporal.create(gl);
  if (!ctx || ctx.supported === false) throw Error('unsupported: ' + (ctx && ctx.reason));
  // a camera at the origin looking along +y, 60 degrees wide: rd for ndc (x, y) is (x t, 1, y t); clip w = y
  const t = Math.tan(Math.PI / 6), n = 0.01, f = 100, a = (f + n) / (f - n), b = -2 * f * n / (f - n);
  const VP = (ex) => [1 / t, 0, 0, 0, 0, 0, a, 1, 0, 1 / t, 0, 0, -ex / t, 0, b, 0];
  const inv = (ex) => [t, 0, 0, 0, 0, 0, t, 0, ex / b, 0, 0, 1 / b, -a * ex / b, 1, 0, -a / b];
  const tex = (ifmt, w, h) => { const x = gl.createTexture(); gl.bindTexture(gl.TEXTURE_2D, x); gl.texStorage2D(gl.TEXTURE_2D, 1, ifmt, w, h);
    for (const p of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER]) gl.texParameteri(gl.TEXTURE_2D, p, gl.NEAREST); return x; };
  const gb = tex(gl.RGBA16F, N, N);
  let seed = 7; const rnd = () => { seed = (seed + 0x6D2B79F5) | 0; let q = Math.imul(seed ^ seed >>> 15, 1 | seed); q = q + Math.imul(q ^ q >>> 7, 61 | q) ^ q; return ((q ^ q >>> 14) >>> 0) / 4294967296; };
  // op: how much the wisp hides on average, hit: the share of the rays that meet it; the mean hidden from frame `from` on
  function run({ op, hit, frames = 160, from = 60, until = 1e9, react = 0, walk = 0, mode = 'balanced' }) {
    const P = CloudTemporal.PRESETS[mode], [lw, lh] = CloudTemporal.lowSize(N, N, P.scale);
    ctx.release(); ctx.frameTargets(N, N, lw, lh); ctx.invalidate();
    const c = new Float32Array(lw * lh * 4), d = new Float32Array(lw * lh * 4), px = new Float32Array(N * N * 4), T0 = 0.5, by = [];
    let s = 0, k = 0;
    for (let i = 0; i < frames; i++) {
      for (let q = 0; q < lw * lh; q++) {
        const o = i < until && rnd() < hit ? op / hit : 0;
        c.set([o * 0.6, o * 0.6, o * 0.6, 1 - o], 4 * q); d.set([o ? T0 : 1e4, o ? T0 : 1e4, react, 1e4], 4 * q);
      }
      for (const [x, v] of [[ctx.loTex0, c], [ctx.loTex1, d]]) { gl.bindTexture(gl.TEXTURE_2D, x); gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, lw, lh, gl.RGBA, gl.FLOAT, v); }
      const ex = walk * i, px0 = walk * Math.max(i - 1, 0);
      const r = ctx.resolve({ gbDist: gb, prevVP: VP(px0), invVP: inv(ex), eye: [ex, 0, 0], prevEye: [px0, 0, 0], W: N, H: N, lw, lh,
                              jitter: CloudTemporal.jitter(i, P.phases), plan: { ...P, reset: i === 0 }, motion: null });
      gl.readPixels(0, 0, N, N, gl.RGBA, gl.FLOAT, px);
      let m = 0, w = 0;
      for (let y = 8; y < N - 8; y++) for (let x = 8; x < N - 8; x++) { m += 1 - px[4 * (y * N + x) + 3]; w++; }
      by.push(m / w); if (i >= from && i < until) { s += m / w; k++; }
    }
    return { share: +(s / k / op).toFixed(3), by };
  }
  for (const mode of ['performance', 'balanced', 'quality', 'ultra'])
    out[mode] = [[0.1, 1], [0.1, 0.5], [0.1, 0.25], [0.05, 0.1]].map(([op, hit]) => run({ op, hit, mode }).share);
  out.tornado = [[0.1, 0.25], [0.05, 0.1]].map(([op, hit]) => run({ op, hit, react: 0.3 }).share);   // (a tornado's fine nests: render.js cloudLoSource)
  out.walking = [[0.1, 0.25], [0.05, 0.1]].map(([op, hit]) => run({ op, hit, walk: 0.002 }).share);
  out.thick = [run({ op: 0.9, hit: 1 }).share, run({ op: 0.7, hit: 0.8 }).share];
  const left = o => { const r = run({ ...o, until: 100, frames: 160 }); return [5, 15, 30, 50].map(k => +(r.by[100 + k] / r.by[99]).toFixed(3)); };
  out.gone = left({ op: 0.1, hit: 1 }); out.goneThick = left({ op: 0.9, hit: 1 });
  out.err = gl.getError();
  return out;
}

const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'thin-'));
try {
  const html = `<!doctype html><body><script>${code(path.join(W, 'cloudmotion.js'))}</script><script>${code(arg('--src', path.join(W, 'cloudtemporal.js')))}</script>
<script>let r; try { r = (${page})(); } catch (e) { r = { error: String(e && e.stack || e) }; } document.body.innerHTML = '<pre>@@' + JSON.stringify(r).replace(/</g, ' ') + '@@</pre>';</script>`;
  fs.writeFileSync(path.join(dir, 'p.html'), html);
  const p = spawnSync(exe, ['--headless=new', '--no-first-run', '--use-mock-keychain', '--password-store=basic', '--user-data-dir=' + path.join(dir, 'u'),
    '--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--dump-dom', 'file://' + path.join(dir, 'p.html')], { encoding: 'utf8', timeout: 110000, maxBuffer: 1 << 26 });
  const m = /@@(.*?)@@<\/pre>/.exec(p.stdout || '');
  assert(m, 'the page gave nothing: ' + String(p.error || p.stderr).slice(-400));
  const r = JSON.parse(m[1].replace(/&gt;/g, '>').replace(/&amp;/g, '&'));
  console.log(JSON.stringify(r));
  assert(!r.error && r.err === 0, r.error || 'a GL error');
  for (const k of ['performance', 'balanced', 'quality', 'ultra', 'tornado', 'walking', 'thick'])
    r[k].forEach((v, i) => assert(v > 0.85 && v < 1.2, `${k} ${i}: a wisp shown at ${v} of its strength`));
  assert(r.gone[2] < 0.15 && r.gone[3] < 0.05, 'a wisp that is gone stays: ' + r.gone);
  assert(r.goneThick[0] < 0.15, 'thick cloud that is gone stays: ' + r.goneThick);
  console.log('PASS thin cloud keeps its strength');
} finally { fs.rmSync(dir, { recursive: true, force: true }); }
