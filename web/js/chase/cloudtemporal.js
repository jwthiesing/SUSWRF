'use strict';
// SUSWRF 3.4.8 -- temporal cloud reconstruction core (agent I2).
// Reduced-resolution cloud march -> full-resolution reconstruction with genuine temporal reprojection:
//   * pure policy (node-testable): modes, presets, cloud-scale choice, jitter / march seed, reset and reactive
//     bookkeeping, Automatic scale with hysteresis, VRAM accounting;
//   * WebGL2 resources: low-res MRT target, full-res ping-pong history,
//     the TAAU resolve (edge-aware gather + reprojection + history validation + variance clip), debug views and a
//     non-blocking acceptance readback.
// Units: every distance in the shaders is in BOX units along the normalised box-space ray (as gb.dist and the cloud
// march).  Jitter is in LOW-RES pixel units: the low-res march adds plan.jitterNdc to P[8], P[9] of its projection,
// which puts low-res texel t's sample at (t + 0.5 + jitter) / (lw, lh) in unjittered uv.  The resolve must be given
// UNJITTERED invVP / prevVP.
// Browser: global CloudTemporal.  Node: module.exports (tests use the pure functions).
const CloudTemporal = (() => {
  // ------------------------------------------------------------------------------------------------ policy (pure)
  const MODES = ['off', 'performance', 'balanced', 'quality', 'ultra', 'auto'];
  const CLOUD_SCALES = [0.5, 0.6, 0.67, 0.75, 0.85, 1];
  const AUTO_LADDER = [0.5, 0.6, 0.67, 0.75, 0.85];
  // loadLevel 0..4 -> highest ladder index Automatic may use (Simulation Priority floor L2 -> 0.67).
  const LOAD_CAP = [4, 3, 2, 1, 0];
  // scale: low-res fraction of the internal size per axis.  alphaMin: steady-state weight of the current frame.
  // clipGamma: variance-clip box half-width in sigmas; clipReact: its factor at reactive 1 (tighter clip, history kept).
  // reactiveGain/reactiveMax: reactive r moves alpha toward reactiveMax by min(1, gain*r); reactive alone never pushes
  // alpha above reactiveMax (tornado detail keeps accumulating; the clip prevents smearing).
  // motionGain: extra current weight at large screen motion.  maxAge: frames of accumulation counted.
  // phases: Halton(2,3) jitter cycle.  sigma: Gaussian sample-weight sigma (low-res texels).
  const PRESETS = {
    performance: { scale: 0.5,  alphaMin: 0.07, clipGamma: 1.00, clipReact: 0.55, reactiveMax: 0.30, reactiveGain: 0.60, motionGain: 0.25, maxAge: 15, phases: 16, sigma: 0.55 },
    balanced:    { scale: 0.67, alphaMin: 0.08, clipGamma: 1.10, clipReact: 0.55, reactiveMax: 0.35, reactiveGain: 0.65, motionGain: 0.25, maxAge: 15, phases: 16, sigma: 0.52 },
    quality:     { scale: 0.75, alphaMin: 0.09, clipGamma: 1.20, clipReact: 0.60, reactiveMax: 0.35, reactiveGain: 0.70, motionGain: 0.20, maxAge: 15, phases: 8,  sigma: 0.50 },
    ultra:       { scale: 0.85, alphaMin: 0.10, clipGamma: 1.25, clipReact: 0.60, reactiveMax: 0.40, reactiveGain: 0.75, motionGain: 0.20, maxAge: 15, phases: 8,  sigma: 0.48 },
    auto:        { scale: 0.67, alphaMin: 0.08, clipGamma: 1.10, clipReact: 0.55, reactiveMax: 0.35, reactiveGain: 0.65, motionGain: 0.25, maxAge: 15, phases: 16, sigma: 0.52 }
  };
  // Debug views (view.temporalDebug), the values of the HUD's select.
  const DEBUG = { off: 0, depth: 1, motion: 2, valid: 3, rejected: 4, confidence: 5, current: 6, resolved: 7 };
  const RESET_EYE_M = 200, RESET_ROT_DEG = 25, RESET_FOV = 0.08, RESET_GAP_MS = 1000, LOG_N = 12;

  const clamp = (x, a, b) => x < a ? a : x > b ? b : x;
  function normMode(m) { return MODES.includes(m) ? m : 'off'; }
  function snapScale(x) {
    let best = CLOUD_SCALES[0];
    for (const s of CLOUD_SCALES) if (Math.abs(s - x) < Math.abs(best - x)) best = s;
    return best;
  }
  // Preset parameters for a mode; Automatic takes the fixed preset whose scale is nearest to its current scale.
  function params(mode, scale) {
    if (mode !== 'auto') return PRESETS[mode] || PRESETS.balanced;
    let best = PRESETS.balanced;
    for (const k of ['performance', 'balanced', 'quality', 'ultra'])
      if (Math.abs(PRESETS[k].scale - scale) < Math.abs(best.scale - scale)) best = PRESETS[k];
    return best;
  }
  // Cloud scale for a mode.  override: 'mode'/undefined or a number (snapped to CLOUD_SCALES).
  // autoState: the step state, its .auto, or {scale}.
  function scaleFor(mode, override, autoState) {
    mode = normMode(mode);
    if (mode === 'off') return 1;
    const o = typeof override === 'string' && override !== 'mode' ? +override : override;
    if (typeof o === 'number' && Number.isFinite(o) && o > 0) return snapScale(o);
    if (mode === 'auto') {
      const a = autoState && (autoState.auto || autoState);
      if (a && Number.isFinite(a.scale)) return a.scale;
      if (a && Number.isInteger(a.idx)) return AUTO_LADDER[clamp(a.idx, 0, AUTO_LADDER.length - 1)];
      return PRESETS.auto.scale;
    }
    return PRESETS[mode].scale;
  }
  function halton(i, b) { let f = 1, r = 0; while (i > 0) { f /= b; r += f * (i % b); i = Math.floor(i / b); } return r; }
  // Subpixel jitter in low-res pixel units, [-0.5, 0.5).  Halton(2,3), index from 1 (never the corner), n phases.
  function jitter(i, n) {
    n = n > 0 ? n | 0 : 16;
    const k = ((i % n) + n) % n + 1;
    return [halton(k, 2) - 0.5, halton(k, 3) - 0.5];
  }
  // March-start seed in [0,1): R1 golden-ratio sequence (never repeats); the march adds it to a per-pixel hash
  // in the march, which decorrelates pixels and stratifies each pixel over time.
  function seed(i) { const x = 0.5 + (i % 1e7) * 0.6180339887498949; return x - Math.floor(x); }
  function jitterNdc(j, lw, lh) { return [2 * j[0] / lw, 2 * j[1] / lh]; }
  function lowSize(W, H, s) { return [Math.max(1, Math.round(W * s)), Math.max(1, Math.round(H * s))]; }

  // Bytes of GPU memory this module allocates at (W,H) output and (lw,lh) low-res.
  function vramBreakdown(W, H, lw, lh, debug) {
    const lo = lw * lh * 16;            // 2 x RGBA16F (cur0, cur1)
    const history = W * H * 32;         // 2 ping-pong x (RGBA16F col + RGBA16F aux)
    const dbg = debug ? W * H * 4 : 0;  // RGBA8, only while a debug view is on
    const stats = 16 * 16 * 4 + 16 * 16 * 4; // RGBA8 reduction target + pack buffer
    const dummies = 4 + 3;              // 1x1 2-D RGBA8 + 1x1x1 3-D RGB8
    return { lo, history, debug: dbg, stats: stats + dummies, total: lo + history + dbg + stats + dummies };
  }
  function vramBytes(W, H, lw, lh, debug) { return vramBreakdown(W, H, lw, lh, debug).total; }

  function createState() {
    return {
      frame: 0, started: false, active: false, mode: null, scale: 0, W: 0, H: 0, lw: 0, lh: 0,
      camCutN: null, boxKey: null, ctxGen: null, gfx: null, eye: null, dir: null, fov: null, now: null,
      react: 0, reactPrev: [], xfPrev: 0, resets: 0, reactiveEvents: 0, counts: {}, log: [], lastReset: null,
      auto: { idx: null, scale: null, ema: null, lastChange: -1e9, goodSince: null, badSince: null, settleUntil: 0, changes: 0, reason: '' }
    };
  }
  function note(state, kind, reason, now) {
    state.counts[reason] = (state.counts[reason] || 0) + 1;
    state.log.push({ kind, reason, frame: state.frame, t: now });
    if (state.log.length > LOG_N) state.log.shift();
  }
  const len3 = v => Math.hypot(v[0], v[1], v[2]);
  function dirOf(info) {
    let d = info.dir;
    if (!d && info.eye && info.tgt) d = [info.tgt[0] - info.eye[0], info.tgt[1] - info.eye[1], info.tgt[2] - info.eye[2]];
    if (!d) return null;
    const l = len3(d);
    return l > 0 && Number.isFinite(l) ? [d[0] / l, d[1] / l, d[2] / l] : null;
  }

  // Automatic cloud scale.  gpuMs: whole-frame GPU ms (null when no timer); budgetMs: frame budget; loadLevel 0..4.
  // Down after 0.5 s over 1.08 x budget (two steps over 2.2 x), up after 2.5 s under 0.72 x budget (twice as long after each
  // step up that did not last 8 s, 5 minutes at the most), at most one change per 2 s; the load cap
  // (Simulation Priority / higher levels -> lower scale) applies at the next allowed change.
  function autoScale(state, gpuMs, budgetMs, loadLevel, now) {
    const a = state.auto || state;
    if (now === undefined) now = typeof performance !== 'undefined' ? performance.now() : Date.now();
    const cap = LOAD_CAP[clamp(Math.round(+loadLevel || 0), 0, 4)];
    const budget = budgetMs > 0 ? budgetMs : 16.67;
    if (a.idx === null || a.idx === undefined) {
      a.idx = Math.min(2, cap); a.scale = AUTO_LADDER[a.idx]; a.lastChange = now; a.settleUntil = now + 400;
      a.ema = null; a.goodSince = a.badSince = null; a.reason = 'start';
      return { scale: a.scale, idx: a.idx, changed: true, reason: 'start' };
    }
    if (Number.isFinite(gpuMs) && gpuMs > 0 && now >= a.settleUntil) a.ema = a.ema === null ? gpuMs : a.ema + 0.15 * (gpuMs - a.ema);
    if (a.wait > 2500 && a.up === a.lastChange && now - a.up > 30000) a.wait = 2500;       // (a step up that lasted: the load is gone)
    let want = a.idx, why = '';
    if (a.idx > cap) { want = cap; why = 'load'; }
    else if (a.ema !== null) {
      if (a.ema > 1.08 * budget) {
        a.goodSince = null; if (a.badSince === null) a.badSince = now;
        if (now - a.badSince >= 500) { want = a.idx - (a.ema > 2.2 * budget ? 2 : 1); why = 'gpu'; }
      } else if (a.ema < 0.72 * budget) {
        a.badSince = null; if (a.goodSince === null) a.goodSince = now;
        if (now - a.goodSince >= (a.wait || 2500)) { want = a.idx + 1; why = 'headroom'; }
      } else a.goodSince = a.badSince = null;
    }
    want = clamp(want, 0, cap);
    let changed = false;
    if (want !== a.idx && now - a.lastChange >= 2000) {
      if (why === 'headroom') a.up = now;
      else if (why === 'gpu' && now - a.up < 8000) a.wait = Math.min(300000, 2 * (a.wait || 2500));
      a.idx = want; a.scale = AUTO_LADDER[want]; a.lastChange = now; a.settleUntil = now + 400;
      a.ema = null; a.goodSince = a.badSince = null; a.changes++; a.reason = why; changed = true;
    }
    return { scale: a.scale, idx: a.idx, changed, reason: changed ? why : '' };
  }

  // One frame of policy.  info (all optional except W,H):
  //  now (ms), W, H (internal output size), mode, cloudScale ('mode'|number), supported (bool),
  //  camCut {n, reason}, eye [m], dir [unit] or tgt [m], fov (deg), box (array, any units) or boxKey,
  //  volumeReset (bool: hard volume replace), contextGen (int), gfx (bool), targetsFresh (bool),
  //  resetReason (string: Render.resetTemporal), gpuMs, budgetMs, loadLevel, diag (bool),
  //  reactive {flash 0..1, light bool, mix bool, xfade 0..1, nest bool|0..1, far bool, global 0..1}
  function step(state, info) {
    info = info || {};
    const now = Number.isFinite(info.now) ? info.now : (typeof performance !== 'undefined' ? performance.now() : Date.now());
    const mode = normMode(info.mode);
    state.frame++;
    const W = Math.max(1, info.W | 0), H = Math.max(1, info.H | 0);
    if (mode === 'off' || info.supported === false) {
      state.active = false; state.now = now;
      return { active: false, mode, scale: 1, lw: W, lh: H, W, H, jitter: [0, 0], jitterNdc: [0, 0], seed: 0, frame: state.frame,
               reset: true, reasons: [], reactiveReasons: [], alphaMin: 1, reactiveGlobal: 0 };
    }
    if (mode === 'auto') autoScale(state, info.gpuMs, info.budgetMs, info.loadLevel, now);
    const scale = scaleFor(mode, info.cloudScale, state);
    const [lw, lh] = lowSize(W, H, scale);
    const p = params(mode, scale);
    const reasons = [];
    const R = r => { if (!reasons.includes(r)) reasons.push(r); };
    if (!state.started) R('init');
    else {
      if (!state.active) R('enable');
      else if (mode !== state.mode) R('mode');
      if (W !== state.W || H !== state.H) R('resize');
      if (state.now !== null && now - state.now > RESET_GAP_MS) R('stall');
    }
    const boxKey = info.boxKey !== undefined ? String(info.boxKey) : info.box ? Array.from(info.box).join(',') : null;
    if (state.started && boxKey !== null && state.boxKey !== null && boxKey !== state.boxKey) R('recentre');
    if (info.volumeReset) R('volume');
    if (info.camCut && Number.isFinite(info.camCut.n)) {
      if (state.camCutN !== null && info.camCut.n !== state.camCutN) R('camcut:' + (info.camCut.reason || '?'));
      state.camCutN = info.camCut.n;
    }
    if (info.contextGen !== undefined && state.ctxGen !== null && info.contextGen !== state.ctxGen) R('context');
    if (info.gfx !== undefined && state.gfx !== null && !!info.gfx !== state.gfx) R('gfx');
    if (info.targetsFresh) R('targets');
    if (info.resetReason) R(String(info.resetReason));
    const dir = dirOf(info);
    if (info.eye && state.eye) {
      const d = len3([info.eye[0] - state.eye[0], info.eye[1] - state.eye[1], info.eye[2] - state.eye[2]]);
      if (!(d <= RESET_EYE_M)) R('eye-jump');
    }
    if (dir && state.dir) {
      const c = clamp(dir[0] * state.dir[0] + dir[1] * state.dir[1] + dir[2] * state.dir[2], -1, 1);
      if (Math.acos(c) * 180 / Math.PI > RESET_ROT_DEG) R('rotate');
    }
    if (Number.isFinite(info.fov) && Number.isFinite(state.fov) && state.fov > 0 && Math.abs(info.fov / state.fov - 1) > RESET_FOV) R('fov');

    // Reactive (partial, history kept but weighted down).  Held with decay over ~2 frames.
    const rx = info.reactive || {}, rr = [];
    let r = 0;
    const add = (name, v) => { if (v > 0) { r = Math.max(r, v); rr.push(name); } };
    add('flash', clamp(+rx.flash || 0, 0, 1));
    add('light', rx.light ? 0.35 : 0);
    // a crossfade without the wind: by how fast it changes the picture (|d xfade| per frame), not by how much of it is
    // left -- a slow (tens of s) blend needs no extra current weight; its first frame shows the old picture unchanged
    const xf = clamp(+rx.xfade || 0, 0, 1), dxf = state.xfPrev > 0 && xf > 0 ? Math.abs(xf - state.xfPrev) : 0;
    state.xfPrev = xf;
    // (the history is at full size: another march scale changes only what is added to it)
    if (state.started && scale !== state.scale) note(state, 'scale', 'scale', now);
    add('xfade', clamp(10 * dxf, 0, 0.5));
    add('mix', rx.mix ? 0.1 : 0);
    add('nest', rx.nest ? 0.15 * (rx.nest === true ? 1 : clamp(+rx.nest, 0, 1)) : 0);
    add('far', rx.far ? 0.1 : 0);
    add('global', clamp(+rx.global || 0, 0, 1));
    state.react = Math.max(r, state.react * 0.5);
    if (state.react < 0.01) state.react = 0;
    for (const n of rr) if (!state.reactPrev.includes(n)) { state.reactiveEvents++; note(state, 'reactive', n, now); }
    state.reactPrev = rr;

    const reset = reasons.length > 0;
    if (reset) { state.resets++; for (const x of reasons) note(state, 'reset', x, now); state.lastReset = { reasons: reasons.slice(), t: now, frame: state.frame }; }
    Object.assign(state, { started: true, active: true, mode, scale, W, H, lw, lh, now, boxKey: boxKey ?? state.boxKey,
      ctxGen: info.contextGen !== undefined ? info.contextGen : state.ctxGen, gfx: info.gfx !== undefined ? !!info.gfx : state.gfx,
      eye: info.eye ? [info.eye[0], info.eye[1], info.eye[2]] : state.eye, dir: dir || state.dir,
      fov: Number.isFinite(info.fov) ? info.fov : state.fov });
    const j = jitter(state.frame, p.phases);
    return {
      active: true, mode, scale, lw, lh, W, H, frame: state.frame, phase: state.frame % p.phases,
      jitter: j, jitterNdc: jitterNdc(j, lw, lh), seed: seed(state.frame),
      reset, reasons, reactiveReasons: rr, reactiveGlobal: state.react,
      alphaMin: p.alphaMin, clipGamma: p.clipGamma, clipReact: p.clipReact, reactiveGain: p.reactiveGain, reactiveMax: p.reactiveMax, motionGain: p.motionGain,
      maxAge: p.maxAge, sigma: p.sigma, diag: !!info.diag
    };
  }
  // HUD-ready summary of the policy state (field names as I3's diagnostics read them).
  function summary(state) {
    return { active: state.active, mode: state.mode, scale: state.scale, lw: state.lw, lh: state.lh, W: state.W, H: state.H,
             resets: state.resets, reactiveEvents: state.reactiveEvents, counts: Object.assign({}, state.counts),
             reasons: state.log.map(e => (e.kind === 'reset' ? '' : '~') + e.reason), lastReset: state.lastReset,
             autoScale: state.auto.scale, autoChanges: state.auto.changes, autoReason: state.auto.reason };
  }

  // ------------------------------------------------------------------------------------------------ GLSL
  const VS = `#version 300 es
  out vec2 ndc;
  void main() {
    vec2 p = vec2(float((gl_VertexID << 1) & 2), float(gl_VertexID & 2));
    ndc = p * 2.0 - 1.0; gl_Position = vec4(ndc, 0.0, 1.0);
  }`;
  // History acceptance reduction into 16 x 16 (diagnostics only).
  const STATS_FS = `#version 300 es
  precision highp float; precision highp int; precision highp sampler2D;
  uniform sampler2D uAux, uCol; uniform ivec2 uFull; uniform float uMaxAge;
  out vec4 o;
  void main() {
    vec2 q = floor(gl_FragCoord.xy), tile = vec2(uFull) / 16.0;
    vec4 s = vec4(0.0);
    for (int y = 0; y < 8; y++) for (int x = 0; x < 8; x++) {
      ivec2 p = min(ivec2((q + (vec2(x, y) + 0.5) / 8.0) * tile), uFull - 1);
      vec4 a = texelFetch(uAux, p, 0); float T = texelFetch(uCol, p, 0).a;
      float ag = floor(a.g);
      s += vec4(ag >= 2.0 ? 1.0 : 0.0, clamp(ag / uMaxAge, 0.0, 1.0), clamp(a.b, 0.0, 1.0), T < 0.98 ? 1.0 : 0.0);
    }
    o = s / 64.0;
  }`;
  const CM_STUB = `
  vec3 cmMotion(vec3 P) { return vec3(0.0); }
  float cmReactive(vec3 P) { return 0.0; }`;
  // Resolve: units 0 cur0, 1 cur1, 2 gbDist, 3 histCol, 4 histAux; CloudMotion at 6..10 (reserved 6..13).
  // Low-res sample classes (fix round 1): each sample stops at its own ray's full-res pixel depth (render.js), so a
  // sample is GEOMETRY-stopped when its tStop equals |gb.dist| at its own full-res pixel, SKY when tStop is the 1e4
  // sentinel, and TERRAIN (coarse heightfield / ground plane, not in the G-buffer) otherwise.
  function resolveFS(cm) {
    return `#version 300 es
  precision highp float; precision highp int; precision highp sampler2D; precision highp sampler3D;
  in vec2 ndc;
  uniform sampler2D uCur0, uCur1, uGbDist, uHistCol, uHistAux;
  uniform mat4 uInvVP, uPrevVP;
  uniform vec3 uEye, uPrevEye;
  uniform vec2 uFull, uLo, uJit;
  uniform int uReset, uDebug, uMotionOn;
  uniform float uAlphaMin, uClipGamma, uClipReact, uReactGain, uReactMax, uMotionGain, uMaxAge, uSigma, uReactGlobal;
  uniform float uDepthTol, uAbsTol, uFarT, cmStep;
  layout(location = 0) out vec4 oCol;
  layout(location = 1) out vec4 oAux;
  layout(location = 2) out vec4 oDbg;
  ${cm}
  const float SKY_T = 5.0e3;   // tStop at or above this: the 1e4 sky sentinel
  float lum(vec3 c) { return dot(c, vec3(0.2126, 0.7152, 0.0722)); }
  vec3 toYCoCg(vec3 c) { return vec3(dot(c, vec3(0.25, 0.5, 0.25)), dot(c, vec3(0.5, 0.0, -0.5)), dot(c, vec3(-0.25, 0.5, -0.25))); }
  vec3 fromYCoCg(vec3 y) { return vec3(y.x + y.y - y.z, y.x + y.z, y.x - y.y - y.z); }
  // Clip space: HDR compressed by 1/(1+L) (so the sun-lit rims do not dominate the moments), YCoCg, plus T.
  vec4 toClip(vec4 s) { vec3 c = max(s.rgb, 0.0); return vec4(toYCoCg(c / (1.0 + lum(c))), s.a); }
  vec4 fromClip(vec4 s) { vec3 c = max(fromYCoCg(s.rgb), 0.0); return vec4(c / max(1.0 - lum(c), 1e-3), s.a); }
  bool fin4(vec4 v) { return all(lessThan(abs(v), vec4(6.0e4))); }   // false for NaN / Inf / overflow
  vec4 sane(vec4 v) { return fin4(v) ? vec4(max(v.rgb, 0.0), clamp(v.a, 0.0, 1.0)) : vec4(0.0, 0.0, 0.0, 1.0); }
  vec4 histCR(vec2 uv) {   // 5-tap Catmull-Rom (corners dropped), renormalised
    vec2 sp = uv * uFull, tp = floor(sp - 0.5) + 0.5, f = sp - tp;
    vec2 w0 = f * (-0.5 + f * (1.0 - 0.5 * f)), w1 = 1.0 + f * f * (-2.5 + 1.5 * f);
    vec2 w2 = f * (0.5 + f * (2.0 - 1.5 * f)), w3 = f * f * (-0.5 + 0.5 * f);
    vec2 w12 = w1 + w2, c12 = (tp + w2 / w12) / uFull, c0 = (tp - 1.0) / uFull, c3 = (tp + 2.0) / uFull;
    vec4 r = textureLod(uHistCol, vec2(c12.x, c0.y), 0.0) * (w12.x * w0.y)
           + textureLod(uHistCol, vec2(c0.x, c12.y), 0.0) * (w0.x * w12.y)
           + textureLod(uHistCol, c12, 0.0) * (w12.x * w12.y)
           + textureLod(uHistCol, vec2(c3.x, c12.y), 0.0) * (w3.x * w12.y)
           + textureLod(uHistCol, vec2(c12.x, c3.y), 0.0) * (w12.x * w3.y);
    float ws = w12.x * w0.y + w0.x * w12.y + w12.x * w12.y + w3.x * w12.y + w12.x * w3.y;
    vec4 h = r / max(ws, 1e-4);
    return fin4(h) ? h : textureLod(uHistCol, uv, 0.0);
  }
  vec3 show(vec4 s) { vec3 c = s.rgb + s.a * vec3(0.55, 0.60, 0.70); return pow(c / (1.0 + c), vec3(1.0 / 2.2)); }
  void main() {
    vec2 uv = ndc * 0.5 + 0.5;
    ivec2 fp = ivec2(gl_FragCoord.xy), fullMax = ivec2(uFull) - 1;
    float pd = abs(texelFetch(uGbDist, fp, 0).r);
    if (!(pd < 1e30)) pd = 0.0;
    vec4 qa = uInvVP * vec4(ndc, -1.0, 1.0), qb = uInvVP * vec4(ndc, 1.0, 1.0);
    vec3 rd = normalize(qb.xyz / qb.w - qa.xyz / qa.w);

    // ---- TAAU gather, pass 1: the 3x3 current low-res samples, their jitter weights and classes
    vec2 lp = uv * uLo - 0.5;
    // Gather around the closest actual ray. The jitter can move that ray across a texel boundary.
    ivec2 c0 = ivec2(floor(lp - uJit + 0.5)), loMax = ivec2(uLo) - 1;
    float i2s = 1.0 / (2.0 * uSigma * uSigma);
    vec4 S0[9], S1[9]; float WG[9]; int CL[9];   // CL: 0 sky, 1 geometry, 2 terrain
    float wSky = 0.0, wTer = 0.0, bestTer = -1.0, tsRef = 1e4; vec2 spRef = lp + 0.5;
    for (int k = 0; k < 9; k++) {
      ivec2 t = clamp(c0 + ivec2(k % 3 - 1, k / 3 - 1), ivec2(0), loMax);
      vec4 s0 = sane(texelFetch(uCur0, t, 0)), s1 = texelFetch(uCur1, t, 0);
      if (!fin4(s1)) s1 = vec4(1e4, 1e4, 0.0, 1e4);
      vec2 sp = vec2(t) + 0.5 + uJit;                  // the sample's ray, low-res pixel units
      // the full-res pixel it goes through: the jitter's, or the row the march aimed it at (render.js: aim, in s1.b)
      vec2 px = floor(sp / uLo * uFull);
      float aim = floor(0.5 * s1.b); s1.b -= 2.0 * aim;
      if (aim > 0.0) px.y = ceil(float(t.y) / uLo.y * uFull.y - 0.5) + aim - 1.0;
      vec2 sc = (px + 0.5) / uFull * uLo;
      float ts = s1.a, gs = abs(texelFetch(uGbDist, clamp(ivec2(px), ivec2(0), fullMax), 0).r);
      int cl = ts >= SKY_T ? 0 : (gs > 0.0 && abs(ts - gs) <= 0.02 * gs + uAbsTol) ? 1 : 2;
      // a ray into the open sky is where the jitter put it, one that ended on something at that centre (render.js)
      vec2 d = (cl == 0 ? sp : sc) - 0.5 - lp;
      float wg = exp(-dot(d, d) * i2s);
      d = sc - 0.5 - lp;
      // class vote: the vertically closest samples decide (a horizon is mostly horizontal)
      float wv = exp(-(d.x * d.x * 0.89 + d.y * d.y * 3.125));   // sigma 0.75 across, 0.4 up/down (low-res texels)
      if (cl == 0) wSky += wv;
      if (cl == 2) { wTer += wv; if (wg > bestTer) { bestTer = wg; tsRef = ts; spRef = sc; } }
      S0[k] = s0; S1[k] = s1; WG[k] = wg; CL[k] = cl;
    }
    // The ground's distance on this pixel's own ray, not on the nearest sample's: near the horizon a fraction of a
    // pixel is kilometres. Taken from the sample, it jumped with the jitter between the ground before the storm and
    // the ground beyond it, and one row of the horizon flashed. The ground is taken as level between the two rays.
    if (bestTer >= 0.0) {
      vec2 nr = spRef / uLo * 2.0 - 1.0;
      vec4 ra = uInvVP * vec4(nr, -1.0, 1.0), rb = uInvVP * vec4(nr, 1.0, 1.0);
      float down = normalize(rb.xyz / rb.w - ra.xyz / ra.w).z * tsRef;
      if (down < 0.0) tsRef = rd.z < 0.0 ? min(down / rd.z, 0.9 * SKY_T) : 0.9 * SKY_T;
    }
    // A pixel with no G-buffer surface (pd == 0) is sky or coarse terrain.  Its class (fix round 2): the share of
    // terrain votes, smoothed over frames in history (pTer, packed in aux.y's fraction) with hysteresis on the
    // previous class (sign of aux.x), so it does not follow the jitter phase.  Terrain-stopped and sky samples are
    // never averaged together.  The prior is read where the pixel's direction was (horizon: far, little parallax).
    float pPrev = -1.0; bool prevTer = false;
    if (uReset == 0 && pd == 0.0) {
      vec4 pq = uPrevVP * vec4(rd, 0.0);
      vec2 u0 = pq.w > 1e-7 ? pq.xy / pq.w * 0.5 + 0.5 : vec2(-1.0);
      if (all(greaterThanEqual(u0, vec2(0.0))) && all(lessThanEqual(u0, vec2(1.0)))) {
        vec4 h0 = texelFetch(uHistAux, clamp(ivec2(u0 * uFull), ivec2(0), fullMax), 0);
        if (fin4(h0) && h0.a == 0.0 && h0.y >= 1.0) { pPrev = clamp(fract(h0.y) / 0.9, 0.0, 1.0); prevTer = h0.x < 0.0; }
      }
    }
    float vs = wSky + wTer, pTer = vs > 1e-4 ? wTer / vs : max(pPrev, 0.0);
    if (pPrev >= 0.0 && vs > 1e-4) pTer = mix(pPrev, pTer, 0.2);
    bool terPix = pd == 0.0 && (pPrev >= 0.0 ? (prevTer ? pTer > 0.35 : pTer > 0.65) : pTer > 0.5);
    bool skyPix = !terPix;
    // ---- pass 2: depth-consistency weights against the pixel's own stop
    float wsum = 0.0, mw = 0.0, sw = 0.0, invT = 0.0, tFr = 0.0, react = 0.0, bestE = 1e9;
    float bestWeight = -1.0, cloudW = 0.0;
    vec4 acc = vec4(0.0), m1 = vec4(0.0), m2 = vec4(0.0), bestS = vec4(0.0, 0.0, 0.0, 1.0), bestD = vec4(1e4);
    for (int k = 0; k < 9; k++) {
      float ts = S1[k].a, e;
      if (pd > 0.0) {                         // surface pixel: samples that stopped at (about) the same depth
        e = abs(ts - pd) / max(pd * uDepthTol, uAbsTol);
      } else if (CL[k] == 1) e = 2e3;         // sky / terrain pixel: prefer either open class to foreground
      else if (skyPix) e = CL[k] == 0 ? 0.0 : 1e3;
      else e = CL[k] == 0 ? 1e3 : abs(log(max(ts, 1e-7) / max(tsRef, 1e-7))) / 0.1;
      float wd = e < 5.0 ? exp(-e * e) : 0.0;
      if (e < bestE || (e == bestE && WG[k] > bestWeight)) {
        bestE = e; bestWeight = WG[k]; bestS = S0[k]; bestD = S1[k];
      }
      float w = WG[k] * wd;
      wsum += w; acc += S0[k] * w; sw = max(sw, w);
      // Empty rays contribute to colour/transmission but have no cloud position. Their sky
      // sentinel otherwise pushes a thin funnel's inferred depth backwards as jitter moves.
      float wc = w * (1.0 - S0[k].a);
      cloudW += wc;
      invT += wc / max(S1[k].r, 1e-6);
      tFr += wc * min(S1[k].g, S1[k].r);
      react += wc * clamp(S1[k].b, 0.0, 1.0);
      vec4 x = toClip(S0[k]); m1 += x * wd; m2 += x * x * wd; mw += wd;
    }
    // how far this frame's samples speak for this pixel: the far ground's only as they meet it at its own distance
    float own = terPix ? smoothstep(0.0, 0.6, wsum) : 1.0;
    // The far ground when neither they nor the history do (below): the rays that go farther cross the same cloud and
    // more.  Of theirs the part before this ground, their cloud taken as even about its mean distance
    vec4 past = vec4(0.0); float pastW = 0.0;
    if (own < 1.0) for (int k = 0; k < 9; k++) {
      if (CL[k] == 1 || S1[k].a <= tsRef) continue;
      float t1 = S1[k].r, t0 = clamp(S1[k].g, 0.25 * t1, 0.75 * t1);
      float f = clamp((tsRef - t0) / max(2.0 * (t1 - t0), 1e-6), 0.0, 1.0);
      past += vec4(S0[k].rgb * f, 1.0 - (1.0 - S0[k].a) * f) * WG[k]; pastW += WG[k];
    }
    vec4 cur; float tRep, curR;
    bool noCur = wsum <= 1e-4;                // no consistent current sample: history first (see the blend)
    if (!noCur) {
      cur = acc / wsum;
      tRep = cloudW > 1e-4 ? cloudW / max(invT, 1e-12) : (pd > 0.0 ? pd : skyPix ? 1e4 : tsRef);
      tFr = cloudW > 1e-4 ? tFr / cloudW : tRep;
      curR = react / max(cloudW, 1e-4);
    }
    else {
      // best-matching sample; a surface nearer than everything that sample saw (a wire against the sky) has
      // nothing in front of it
      cur = (pd > 0.0 && bestD.a > pd && pd < bestD.g) ? vec4(0.0, 0.0, 0.0, 1.0) : bestS;
      tRep = pd > 0.0 ? min(bestD.r, pd) : bestD.r; tFr = min(bestD.g, tRep); curR = clamp(bestD.b, 0.0, 1.0);
    }
    cur = sane(cur);
    // Thin cloud is stepped over by many of the rays: a frame in which all of them here did has no distance for it. The one
    // it had is kept while the history still shows it -- else it is looked for as if it were infinitely far, and the next
    // ray that meets it finds a history of another depth and drops it
    if (cloudW <= 1e-4 && skyPix && pd == 0.0 && uReset == 0) {
      ivec2 hp = clamp(ivec2(uv * uFull), ivec2(0), fullMax);
      vec4 h0 = texelFetch(uHistAux, hp, 0);
      if (fin4(h0) && h0.a == 0.0 && h0.x > 0.0 && h0.x < uFarT && texelFetch(uHistCol, hp, 0).a < 0.99) { tRep = h0.x; tFr = min(tFr, tRep); }
    }
    if (!(tRep > 0.0 && tRep < 6.0e4)) tRep = 1e4;
    if (mw < 1e-4) { vec4 x = toClip(cur); m1 = x; m2 = x * x; mw = 1.0; }

    // ---- reprojection: P = eye + rd*tRep, Pprev = P - cmMotion(P)
    bool inf = tRep > uFarT;
    bool useG = pd > 0.0 && tRep >= 0.5 * pd;          // medium close to the surface: reproject the surface point
    vec3 P = uEye + rd * min(tRep, uFarT), Pp = P;
    vec4 pc;
    float cmR = 0.0;
    if (useG) {
      Pp = uEye + rd * pd; pc = uPrevVP * vec4(Pp, 1.0);
      if (uMotionOn == 1) cmR = cmReactive(P);
    } else if (inf) pc = uPrevVP * vec4(rd, 0.0);
    else {
      if (uMotionOn == 1) {
        vec3 D = cmMotion(P);
        if (all(lessThan(abs(D), vec3(1.0)))) Pp = P - D;
        cmR = cmReactive(P);
        // (its masks are soft over 80 m and more: a step of a few metres reads the same)
        if (length(P - Pp) > 15.0 * cmStep) cmR = max(cmR, cmReactive(Pp));
      }
      pc = uPrevVP * vec4(Pp, 1.0);
    }
    vec2 uvPrev = pc.w > 1e-7 ? pc.xy / pc.w * 0.5 + 0.5 : vec2(-1.0);
    vec2 vel = (uv - uvPrev) * uFull;
    bool offs = pc.w <= 1e-7 || any(lessThan(uvPrev, vec2(0.0))) || any(greaterThan(uvPrev, vec2(1.0))) || !(abs(vel.x) < 1e6);
    float r = clamp(max(max(curR, cmR), uReactGlobal), 0.0, 1.0);

    // ---- history fetch and validation
    int rej = 0;  // 0 accepted, 1 reset, 2 off-screen, 3 disocclusion, 4 depth, 5 transmittance
    vec4 hist = cur, hAux = vec4(0.0);
    float conf = 1.0;
    if (uReset == 1) rej = 1;
    else if (offs) rej = 2;
    else {
      hist = sane(histCR(uvPrev));
      hAux = texelFetch(uHistAux, clamp(ivec2(uvPrev * uFull), ivec2(0), fullMax), 0);
      if (!fin4(hAux)) rej = 3;
      float hf = hAux.a;
      if (rej == 0) {
        if (pd > 0.0) {
          if (!(hf > 0.0)) rej = 3;                                   // newly occluded (was sky behind)
          else if (useG) {
            float ex = length(Pp - uPrevEye);
            if (abs(hf - ex) > max(ex * 0.08, 2.0 * uAbsTol)) rej = 3;
          } else if (abs(hf - pd) > 0.3 * pd + 2.0 * uAbsTol) rej = 3;
        } else if (hf > 0.0) rej = 3;                                 // disoccluded: history stopped on geometry
        else if ((hAux.x < 0.0) != terPix) rej = 3;                   // history of the other class (sky / terrain)
      }
      if (rej == 0 && !useG && !noCur) {                              // representative depth consistency
        float hT = abs(hAux.r);
        float op = min(1.0 - cur.a, 1.0 - hist.a);
        if (op > 0.05) {
          bool hInf = hT > uFarT;
          if (inf != hInf) conf = 0.0;
          else if (!inf) {
            float ex = length(Pp - uPrevEye);
            float rel = abs(hT - ex) / max(ex, 1e-6);
            bool layered = tFr < 0.7 * tRep;
            conf = 1.0 - smoothstep(layered ? 0.5 : 0.25, layered ? 1.2 : 0.6, rel);
          }
          if (conf <= 0.0) rej = 4;
        }
      }
    }
    // ---- variance clip in YCoCg + T against the current neighbourhood; tighter where reactive (tornado, flash):
    // the history is kept but held close to what this frame shows, instead of being thrown away
    vec4 mu = m1 / mw, sig = sqrt(max(m2 / mw - mu * mu, 0.0));
    float g = uClipGamma * mix(1.0, uClipReact, r);
    vec4 cc = toClip(cur);
    vec4 lo = min(mu - g * sig, cc), hi = max(mu + g * sig, cc);
    vec4 ctr = 0.5 * (lo + hi), ext = 0.5 * (hi - lo) + vec4(1e-3, 5e-4, 5e-4, 2e-3);
    vec4 hc = toClip(hist);
    // Thin cloud (wisps, a weak funnel) that this frame's nine rays stepped over is no proof it is gone: held to them it
    // was wiped by every frame that missed it and came back at the blend's few per cent, so one that a ray in four meets
    // showed at half its strength, one in ten at a fifth. It fades by the blend alone, and comes by it: held to the frames
    // that meet it only, it would be too strong (not through a flash)
    float opM = max(1.0 - hist.a, 1.0 - mu.w);
    ext += (1.0 - smoothstep(0.25, 0.6, opM)) * (1.0 - smoothstep(0.4, 0.6, uReactGlobal)) * vec4(max(abs(hc.xyz), abs(mu.xyz)), opM);
    vec4 v = hc - ctr, u = abs(v / ext);
    float m = max(max(u.x, u.y), max(u.z, u.w));
    // (a flash lights all of it at once: there the old light may not be kept, or the far ground stays a dark line)
    float take = max(own, smoothstep(0.4, 0.6, uReactGlobal));
    vec4 histC = (m > 1.0 && !noCur) ? mix(hist, sane(fromClip(ctr + v / m)), take) : hist;
    if (rej == 0 && !noCur && own > 0.9 && abs(hist.a - cur.a) > 0.6 && m > 2.0) rej = 5;   // gross transmittance mismatch

    // ---- blend weight
    bool ok = rej == 0;
    if (pastW > 1e-4) cur = mix(cur, sane(past / pastW), (1.0 - own) * (ok ? smoothstep(0.4, 0.6, uReactGlobal) : 1.0));
    // Consume confidence at a silhouette with no matching sample. Infinite reuse here
    // previously left stale cloud fragments on narrow foreground edges.  (The far ground has no such edge: there the
    // jitter only has yet to come round to this pixel's own distance.)
    float age = ok ? min(floor(hAux.g) + (noCur ? (terPix ? 0.0 : -2.0) : 1.0), uMaxAge) : 1.0;
    if (!(age >= 1.0)) age = 1.0;
    float a = max(uAlphaMin, 1.0 / age);
    if (a < uReactMax) a = mix(a, uReactMax, clamp(uReactGain * r, 0.0, 1.0));   // reactive alone: a <= uReactMax
    a = a + (1.0 - a) * uMotionGain * smoothstep(2.0, 64.0, length(vel));
    a *= mix(0.6, 1.0, clamp(sw, 0.0, 1.0));               // pixel far from any current sample: trust history more
    a = clamp(a, 0.5 * uAlphaMin, 1.0) * take;
    a = 1.0 - (1.0 - a) * conf;
    // (nor may it hold the light of before a flash)
    if (noCur && ok) a = max(age > 1.0 || terPix ? 0.0 : 0.5, uReactMax * smoothstep(0.4, 0.6, uReactGlobal));
    // (the far ground takes a flash's light whole: the signal lasts a frame or two, and what a pixel without a sample of
    // its own kept of the dark then stayed for the whole flash, a dark line along the horizon)
    if (terPix && ok) a = max(a, smoothstep(0.6, 0.9, uReactGlobal));
    if (!ok) a = 1.0;
    vec4 res = sane(mix(histC, cur, a));
    oCol = res;
    // aux: x = tRep, NEGATIVE for a pd == 0 pixel the resolve put in the terrain class (render.js surface pass);
    //      y = age (integer) + 0.9 * pTer (pd == 0 pixels; 0 otherwise); z = reactive; w = |gb.dist| (0: no surface)
    float tOut = min(tRep, 6.0e4);
    oAux = vec4(terPix ? -tOut : tOut, age + (pd == 0.0 ? 0.9 * clamp(pTer, 0.0, 1.0) : 0.0), r, pd);

    // ---- debug views (into the debug target; the composite shows it when tDebug > 0)
    if (uDebug == 0) { oDbg = vec4(0.0); return; }
    vec3 dc = vec3(0.0);
    float L = lum(show(res));
    if (uDebug == 1) dc = inf ? vec3(0.15, 0.25, 0.6) : vec3(1.0 - clamp(log2(1.0 + tRep / 0.004) / 10.0, 0.0, 1.0));
    else if (uDebug == 2) dc = offs ? vec3(1.0, 0.0, 1.0) : vec3(0.5 + 0.5 * clamp(vel / 16.0, -1.0, 1.0), clamp(length(vel) / 64.0, 0.0, 1.0));
    else if (uDebug == 3) dc = ok ? vec3(0.1, 0.4 + 0.6 * L, 0.1) : vec3(0.3 * L);
    else if (uDebug == 4) dc = rej == 0 ? (noCur ? vec3(0.0, 1.0, 1.0) : vec3(0.3 * L)) : rej == 1 ? vec3(0.2, 0.2, 1.0)
                             : rej == 2 ? vec3(1.0, 1.0, 0.0) : rej == 3 ? vec3(1.0, 0.0, 1.0) : rej == 4 ? vec3(1.0, 0.5, 0.0) : vec3(1.0, 0.0, 0.0);
    else if (uDebug == 5) dc = vec3(r, age / uMaxAge, conf * age / uMaxAge);
    else if (uDebug == 6) dc = show(cur);
    else dc = show(res);
    oDbg = vec4(dc, 1.0);
  }`;
  }

  // ------------------------------------------------------------------------------------------------ GL (browser)
  // (fix round 3) in two halves so the driver can compile in the background (KHR_parallel_shader_compile): start
  // compiles and links without asking for any status; finish (once done) checks it and reads the uniforms
  function compileStart(gl, vsSrc, fsSrc) {
    const sh = (type, src) => { const s = gl.createShader(type); gl.shaderSource(s, src); gl.compileShader(s); return s; };
    const v = sh(gl.VERTEX_SHADER, vsSrc), f = sh(gl.FRAGMENT_SHADER, fsSrc), p = gl.createProgram();
    gl.attachShader(p, v); gl.attachShader(p, f); gl.linkProgram(p);
    return { p, v, f };
  }
  const compileDone = (gl, h, ext) => !ext || !!gl.getProgramParameter(h.p, ext.COMPLETION_STATUS_KHR);
  function compileFinish(gl, h) {
    const { p, v, f } = h;
    if (!gl.getProgramParameter(p, gl.LINK_STATUS) && !gl.isContextLost()) {
      const log = [v, f].map(s => gl.getShaderParameter(s, gl.COMPILE_STATUS) ? '' : gl.getShaderInfoLog(s)).join('') || gl.getProgramInfoLog(p);
      gl.deleteShader(v); gl.deleteShader(f); gl.deleteProgram(p); throw new Error(log || 'link failed');
    }
    gl.deleteShader(v); gl.deleteShader(f);
    const u = {}, n = gl.getProgramParameter(p, gl.ACTIVE_UNIFORMS), samplers = [];
    for (let i = 0; i < n; i++) {
      const a = gl.getActiveUniform(p, i), name = a.name.replace(/\[0\]$/, '');
      u[name] = gl.getUniformLocation(p, a.name);
      if ([gl.SAMPLER_2D, gl.SAMPLER_3D].includes(a.type)) samplers.push({ name, type: a.type });
    }
    return { p, u, samplers };
  }
  const compile = (gl, vsSrc, fsSrc) => compileFinish(gl, compileStart(gl, vsSrc, fsSrc));

  function precheck(gl) {
    if (!gl || typeof WebGL2RenderingContext === 'undefined' || !(gl instanceof WebGL2RenderingContext))
      return { supported: false, reason: 'WebGL2 not available' };
    if (gl.isContextLost()) return { supported: false, reason: 'context lost' };
    if (!gl.getExtension('EXT_color_buffer_float')) return { supported: false, reason: 'EXT_color_buffer_float missing' };
    if (gl.getParameter(gl.MAX_DRAW_BUFFERS) < 3) return { supported: false, reason: 'MAX_DRAW_BUFFERS < 3' };
    if (gl.getParameter(gl.MAX_TEXTURE_IMAGE_UNITS) < 16) return { supported: false, reason: 'MAX_TEXTURE_IMAGE_UNITS < 16' };
    return null;
  }
  const failed = e => ({ supported: false, reason: 'init: ' + (e && e.message ? e.message : e) });
  const cmOf = () => typeof CloudMotion !== 'undefined' && CloudMotion && typeof CloudMotion.GLSL === 'string' ? CloudMotion : null;
  const resolveSrc = CM => resolveFS(CM ? CM.GLSL.replace(/^\s*#version[^\n]*\n/, '') : CM_STUB);

  // synchronous (a one-time stall): as before; render.js uses createAsync on the first temporal frame
  function create(gl) {
    try { return precheck(gl) || createCtx(gl); } catch (e) { return failed(e); }
  }
  // (fix round 3) the programs compiled in the background where KHR_parallel_shader_compile is there: returns
  // { poll() } -- null while compiling, then the ctx (or { supported: false, reason }), the same object every call after
  function createAsync(gl) {
    let out = null;
    try { out = precheck(gl); } catch (e) { out = failed(e); }
    if (out) return { poll: () => out, parallel: false };
    const ext = gl.getExtension('KHR_parallel_shader_compile'), CM = cmOf();
    const j = { stats: null, res: null, stub: null, statsP: null, resP: null, motionError: CM ? '' : 'CloudMotion not loaded' };
    try {
      j.stats = compileStart(gl, VS, STATS_FS);
      if (CM) j.res = compileStart(gl, VS, resolveSrc(CM)); else j.stub = compileStart(gl, VS, resolveSrc(null));
    } catch (e) { out = failed(e); }
    return {
      parallel: !!ext,
      poll() {
        if (out) return out;
        try {
          for (const h of [j.stats, j.res, j.stub]) if (h && !compileDone(gl, h, ext)) return null;
          if (!j.statsP) j.statsP = compileFinish(gl, j.stats);
          if (!j.resP && j.res) {
            const h = j.res; j.res = null;
            try { j.resP = { prog: compileFinish(gl, h), motion: true }; }
            catch (e) {
              j.motionError = String(e && e.message ? e.message : e);
              if (typeof console !== 'undefined') console.warn('CloudTemporal: CloudMotion GLSL rejected, zero motion:', j.motionError);
              j.stub = compileStart(gl, VS, resolveSrc(null));
              return null;
            }
          }
          if (!j.resP && j.stub) j.resP = { prog: compileFinish(gl, j.stub), motion: false };
          out = createCtx(gl, { statsP: j.statsP, res: j.resP.prog, motionGLSL: j.resP.motion, motionError: j.motionError });
        } catch (e) { out = failed(e); }
        return out;
      }
    };
  }

  function createCtx(gl, pre) {
    const CM = cmOf();
    let motionGLSL = false, motionError = '', statsP, res;
    if (pre) ({ statsP, res, motionGLSL, motionError } = pre);
    else {
      statsP = compile(gl, VS, STATS_FS);
      if (CM) {
        try { res = compile(gl, VS, resolveSrc(CM)); motionGLSL = true; }
        catch (e) { motionError = String(e && e.message ? e.message : e); if (typeof console !== 'undefined') console.warn('CloudTemporal: CloudMotion GLSL rejected, zero motion:', motionError); }
      } else motionError = 'CloudMotion not loaded';
      if (!res) res = compile(gl, VS, resolveSrc(null));
    }
    const vao = gl.createVertexArray();

    // Dummy textures so every sampler of the resolve program is complete and type-matched every draw.
    const dummy2D = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, dummy2D);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, 1, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE, new Uint8Array([0, 0, 0, 255]));
    const dummy3D = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_3D, dummy3D);
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
    gl.texImage3D(gl.TEXTURE_3D, 0, gl.RGB8, 1, 1, 1, 0, gl.RGB, gl.UNSIGNED_BYTE, new Uint8Array([128, 128, 128]));
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 4);
    gl.texParameteri(gl.TEXTURE_3D, gl.TEXTURE_MIN_FILTER, gl.NEAREST); gl.texParameteri(gl.TEXTURE_3D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
    gl.bindTexture(gl.TEXTURE_3D, null); gl.bindTexture(gl.TEXTURE_2D, null);

    // Fixed units for the resolve program; motion samplers in CloudMotion.SAMPLERS order from 6 (as bind() uses).
    const OWN = ['uCur0', 'uCur1', 'uGbDist', 'uHistCol', 'uHistAux'];
    const order = CM && Array.isArray(CM.SAMPLERS) ? CM.SAMPLERS : [];
    const extra = res.samplers.filter(s => !OWN.includes(s.name))
      .sort((a, b) => (order.indexOf(a.name) + 1 || 99) - (order.indexOf(b.name) + 1 || 99) || (a.name < b.name ? -1 : 1));
    const extraUnits = extra.map((s, i) => ({ unit: 6 + i, type: s.type }));
    if (6 + extra.length > 14) throw new Error('resolve needs ' + (6 + extra.length) + ' texture units');
    gl.useProgram(res.p);
    OWN.forEach((n, i) => { if (res.u[n]) gl.uniform1i(res.u[n], i); });
    extra.forEach((s, i) => gl.uniform1i(res.u[s.name], 6 + i));
    gl.useProgram(statsP.p); gl.uniform1i(statsP.u.uAux, 0); gl.uniform1i(statsP.u.uCol, 1);
    gl.useProgram(null);

    const ctx = { supported: true, auxClass: true, motionGLSL, motionError, unitsUsed: 6 + extra.length,
                  loFbo: null, loTex0: null, loTex1: null, loDepthTex: null };
    let key = '', T = null, cur = 0, hasHist = false, fresh = true, dbgOn = false, lastEye = null;
    const ST0 = () => ({ pbo: null, sync: null, fbo: null, tex: null, last: 0, accept: null, conf: null, reactive: null, cloud: null, at: 0, reads: 0 });
    let st = ST0(), lastPlan = null, lastDebug = 0, frames = 0;

    function tex2D(ifmt, w, h, filter) {
      const t = gl.createTexture();
      gl.bindTexture(gl.TEXTURE_2D, t);
      gl.texStorage2D(gl.TEXTURE_2D, 1, ifmt, w, h);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, filter); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, filter);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
      return t;
    }
    // first: the attachment of the first texture (1 for the low-res march: render.js cloudLoSource, its output 0 is empty)
    function fbo(texs, first = 0) {
      const f = gl.createFramebuffer();
      gl.bindFramebuffer(gl.FRAMEBUFFER, f);
      texs.forEach((t, i) => gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0 + first + i, gl.TEXTURE_2D, t, 0));
      gl.drawBuffers([...Array(first).fill(gl.NONE), ...texs.map((t, i) => gl.COLOR_ATTACHMENT0 + first + i)]);
      const s = gl.checkFramebufferStatus(gl.FRAMEBUFFER);
      if (s !== gl.FRAMEBUFFER_COMPLETE) throw new Error('framebuffer incomplete 0x' + s.toString(16));
      return f;
    }
    function freeStats() {
      if (st.sync) gl.deleteSync(st.sync);
      if (st.fbo) gl.deleteFramebuffer(st.fbo);
      if (st.tex) gl.deleteTexture(st.tex);
      if (st.pbo) gl.deleteBuffer(st.pbo);
      st = ST0();
    }
    function freeTargets() {
      if (T) {
        for (const t of [T.lo0, T.lo1, T.h[0].col, T.h[0].aux, T.h[1].col, T.h[1].aux, T.dbg]) if (t) gl.deleteTexture(t);
        for (const f of [T.loF, T.h[0].f, T.h[1].f]) if (f) gl.deleteFramebuffer(f);
      }
      T = null; key = ''; ctx.loFbo = ctx.loTex0 = ctx.loTex1 = ctx.loDepthTex = null; dbgOn = false;
      hasHist = false; fresh = true;
    }
    // Size-keyed allocation; returns true when (re)allocated (history invalid).  Also recreates the targets after
    // release().  On failure: ctx.supported = false, ctx.reason set, nothing allocated (the caller must fall back).
    ctx.frameTargets = function (W, H, lw, lh) {
      const k = W + 'x' + H + '/' + lw + 'x' + lh;
      if (k === key && T) return false;
      const full = !T || T.W !== W || T.H !== H;       // only the march's scale changed: the history stays
      const prevFb = gl.getParameter(gl.FRAMEBUFFER_BINDING), prevTex = gl.getParameter(gl.TEXTURE_BINDING_2D);
      if (full) freeTargets();
      else { gl.deleteTexture(T.lo0); gl.deleteTexture(T.lo1); gl.deleteFramebuffer(T.loF); T.lo0 = T.lo1 = T.loF = null; }
      try {
        const lo0 = tex2D(gl.RGBA16F, lw, lh, gl.LINEAR);
        const lo1 = tex2D(gl.RGBA16F, lw, lh, gl.NEAREST);
        if (full) T = { W, H, h: [0, 1].map(() => ({ col: tex2D(gl.RGBA16F, W, H, gl.LINEAR), aux: tex2D(gl.RGBA16F, W, H, gl.NEAREST) })), dbg: null };
        Object.assign(T, { lw, lh, lo0, lo1 });
        T.loF = fbo([lo0, lo1], 1);
        if (full) T.h.forEach(x => { x.f = fbo([x.col, x.aux]); });
        key = k; ctx.loFbo = T.loF; ctx.loTex0 = lo0; ctx.loTex1 = lo1;
      } catch (e) {
        freeTargets(); ctx.supported = false; ctx.reason = 'targets: ' + (e && e.message ? e.message : e);
      }
      gl.bindFramebuffer(gl.FRAMEBUFFER, prevFb); gl.bindTexture(gl.TEXTURE_2D, prevTex);
      if (full) cur = 0;
      return full;
    };
    function setDebug(on) {
      if (!T || on === dbgOn) return;
      if (on) T.dbg = tex2D(gl.RGBA8, T.W, T.H, gl.NEAREST);
      for (const x of T.h) {
        gl.bindFramebuffer(gl.FRAMEBUFFER, x.f);
        gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT2, gl.TEXTURE_2D, on ? T.dbg : null, 0);
        gl.drawBuffers(on ? [gl.COLOR_ATTACHMENT0, gl.COLOR_ATTACHMENT1, gl.COLOR_ATTACHMENT2] : [gl.COLOR_ATTACHMENT0, gl.COLOR_ATTACHMENT1]);
      }
      if (!on && T.dbg) { gl.deleteTexture(T.dbg); T.dbg = null; }
      dbgOn = on;
    }
    function fsDraw() {
      gl.disable(gl.BLEND); gl.disable(gl.DEPTH_TEST); gl.disable(gl.SCISSOR_TEST); gl.disable(gl.CULL_FACE);
      gl.bindVertexArray(vao); gl.drawArrays(gl.TRIANGLES, 0, 3); gl.bindVertexArray(null);
    }
    function bindTex(unit, target, t) { gl.activeTexture(gl.TEXTURE0 + unit); gl.bindTexture(target, t); }

    // DEPRECATED (fix round 1): the conservative downsample pass is gone; the low-res march reads the full-res
    // gb.dist at its own ray's pixel.  Kept for compatibility: it allocates and draws nothing and only points
    // ctx.loDepthTex at gb.dist, so a caller that still binds ctx.loDepthTex as the march's geoT gets the new behaviour.
    ctx.downsampleDepth = function (gbDistTex) { ctx.loDepthTex = gbDistTex || null; return ctx.loDepthTex; };

    // o: {cur0, cur1, gbDist, prevVP, invVP, eye, prevEye?, W, H, lw, lh, jitter, plan, debug, motion: {state}|null,
    //     kPerM?, diag?}.  Leaves its history FBO bound, the viewport at W x H, the null VAO, BLEND/DEPTH/SCISSOR/CULL
    //     disabled and TEXTURE0 active: the caller binds its own target next (render.js does).
    ctx.resolve = function (o) {
      if (!T || !ctx.supported || gl.isContextLost()) return null;
      const plan = o.plan || {}, W = o.W || T.W, H = o.H || T.H;
      const dbgCode = typeof o.debug === 'number' ? o.debug | 0 : (DEBUG[o.debug] || 0);
      setDebug(dbgCode > 0);
      const reset = !!plan.reset || !hasHist || fresh || !o.prevVP;
      const src = T.h[cur], dst = T.h[cur ^ 1];
      gl.bindFramebuffer(gl.FRAMEBUFFER, dst.f); gl.viewport(0, 0, W, H);
      gl.useProgram(res.p);
      const U = res.u, kPerM = o.kPerM > 0 ? o.kPerM : 2e-5, j = o.jitter || plan.jitter || [0, 0];
      bindTex(0, gl.TEXTURE_2D, o.cur0 || T.lo0); bindTex(1, gl.TEXTURE_2D, o.cur1 || T.lo1);
      bindTex(2, gl.TEXTURE_2D, o.gbDist); bindTex(3, gl.TEXTURE_2D, src.col); bindTex(4, gl.TEXTURE_2D, src.aux);
      for (const x of extraUnits) bindTex(x.unit, x.type === gl.SAMPLER_3D ? gl.TEXTURE_3D : gl.TEXTURE_2D, x.type === gl.SAMPLER_3D ? dummy3D : dummy2D);
      let motionOn = 0;
      if (motionGLSL && o.motion && !reset) {
        try { CM.bind(gl, res.p, 6, o.motion.state); motionOn = 1; }
        catch (e) { ctx.motionError = String(e && e.message ? e.message : e); }
      }
      gl.uniformMatrix4fv(U.uInvVP, false, o.invVP);
      gl.uniformMatrix4fv(U.uPrevVP, false, o.prevVP || o.invVP);
      gl.uniform3fv(U.uEye, o.eye);
      gl.uniform3fv(U.uPrevEye, o.prevEye || lastEye || o.eye);
      gl.uniform2f(U.uFull, W, H); gl.uniform2f(U.uLo, o.lw || T.lw, o.lh || T.lh); gl.uniform2f(U.uJit, j[0], j[1]);
      gl.uniform1i(U.uReset, reset ? 1 : 0); gl.uniform1i(U.uDebug, dbgCode); gl.uniform1i(U.uMotionOn, motionOn);
      const P0 = PRESETS.balanced;
      gl.uniform1f(U.uAlphaMin, plan.alphaMin || P0.alphaMin); gl.uniform1f(U.uClipGamma, plan.clipGamma || P0.clipGamma);
      gl.uniform1f(U.uClipReact, plan.clipReact || P0.clipReact);
      gl.uniform1f(U.uReactGain, plan.reactiveGain ?? P0.reactiveGain); gl.uniform1f(U.uReactMax, plan.reactiveMax || P0.reactiveMax);
      gl.uniform1f(U.uMotionGain, plan.motionGain ?? P0.motionGain);
      gl.uniform1f(U.uMaxAge, plan.maxAge || P0.maxAge); gl.uniform1f(U.uSigma, plan.sigma || P0.sigma);
      gl.uniform1f(U.uReactGlobal, plan.reactiveGlobal || 0);
      gl.uniform1f(U.uDepthTol, 0.12); gl.uniform1f(U.cmStep, kPerM); gl.uniform1f(U.uAbsTol, 5 * kPerM); gl.uniform1f(U.uFarT, 40.0);
      fsDraw();
      gl.activeTexture(gl.TEXTURE0);
      cur ^= 1; hasHist = true; fresh = false;
      lastEye = o.eye; lastPlan = plan; lastDebug = dbgCode; frames++;
      ctx._diag = !!(o.diag || plan.diag);
      return { col: dst.col, aux: dst.aux, debugTex: dbgCode > 0 ? T.dbg : null, reset };
    };

    // Non-blocking acceptance readback (diag only): reduce, readPixels into a PBO, fence; poll on later frames.
    // Restores the framebuffer binding and viewport (it runs between passes that draw into the caller's target).
    ctx.endFrame = function (opt) {
      const diag = opt && opt.diag !== undefined ? !!opt.diag : ctx._diag;
      if (!T || gl.isContextLost()) return;
      const now = typeof performance !== 'undefined' ? performance.now() : Date.now();
      if (st.sync) {
        const r = gl.clientWaitSync(st.sync, 0, 0);
        if (r === gl.ALREADY_SIGNALED || r === gl.CONDITION_SATISFIED) {
          const buf = new Uint8Array(16 * 16 * 4);
          gl.bindBuffer(gl.PIXEL_PACK_BUFFER, st.pbo); gl.getBufferSubData(gl.PIXEL_PACK_BUFFER, 0, buf); gl.bindBuffer(gl.PIXEL_PACK_BUFFER, null);
          const sum = [0, 0, 0, 0];
          for (let i = 0; i < buf.length; i++) sum[i & 3] += buf[i];
          const n = 256 * 255;
          st.accept = sum[0] / n; st.conf = sum[1] / n; st.reactive = sum[2] / n; st.cloud = sum[3] / n; st.at = now; st.reads++;
          gl.deleteSync(st.sync); st.sync = null;
        } else if (r === gl.WAIT_FAILED) { gl.deleteSync(st.sync); st.sync = null; }
        return;
      }
      if (!diag || now - st.last < 250 || !hasHist) return;
      st.last = now;
      const fb = gl.getParameter(gl.FRAMEBUFFER_BINDING), vp = gl.getParameter(gl.VIEWPORT);
      if (!st.fbo) {
        st.tex = tex2D(gl.RGBA8, 16, 16, gl.NEAREST); st.fbo = fbo([st.tex]);
        st.pbo = gl.createBuffer(); gl.bindBuffer(gl.PIXEL_PACK_BUFFER, st.pbo);
        gl.bufferData(gl.PIXEL_PACK_BUFFER, 16 * 16 * 4, gl.STREAM_READ); gl.bindBuffer(gl.PIXEL_PACK_BUFFER, null);
      }
      gl.bindFramebuffer(gl.FRAMEBUFFER, st.fbo); gl.viewport(0, 0, 16, 16);
      gl.useProgram(statsP.p);
      gl.uniform2i(statsP.u.uFull, T.W, T.H); gl.uniform1f(statsP.u.uMaxAge, (lastPlan && lastPlan.maxAge) || 15);
      bindTex(0, gl.TEXTURE_2D, T.h[cur].aux); bindTex(1, gl.TEXTURE_2D, T.h[cur].col);
      fsDraw();
      gl.bindBuffer(gl.PIXEL_PACK_BUFFER, st.pbo);
      gl.readPixels(0, 0, 16, 16, gl.RGBA, gl.UNSIGNED_BYTE, 0);
      gl.bindBuffer(gl.PIXEL_PACK_BUFFER, null);
      st.sync = gl.fenceSync(gl.SYNC_GPU_COMMANDS_COMPLETE, 0);
      gl.flush();
      bindTex(0, gl.TEXTURE_2D, null); bindTex(1, gl.TEXTURE_2D, null); gl.activeTexture(gl.TEXTURE0);
      gl.bindFramebuffer(gl.FRAMEBUFFER, fb); gl.viewport(vp[0], vp[1], vp[2], vp[3]);
    };
    // Field names as game.js temporalDiagLines reads them (active, fallback, lw, lh, W, H, accept, weight, vramBytes).
    ctx.stats = function () {
      return { active: !!T && ctx.supported, fallback: ctx.supported ? '' : (ctx.reason || ''), supported: ctx.supported,
               W: T ? T.W : 0, H: T ? T.H : 0, lw: T ? T.lw : 0, lh: T ? T.lh : 0,
               accept: st.accept, confidence: st.conf, reactive: st.reactive, cloudCover: st.cloud, acceptAt: st.at,
               weight: lastPlan ? lastPlan.alphaMin : null, debug: lastDebug, frames,
               motion: ctx.motionGLSL, motionError: ctx.motionError || '',
               vramBytes: T ? vramBytes(T.W, T.H, T.lw, T.lh, dbgOn) : 0 };
    };
    ctx.invalidate = function () { hasHist = false; fresh = true; };
    // Frees every target and the stats objects (VRAM back to the shared GPU); programs stay.  The next
    // frameTargets() recreates the targets, and the first resolve after it is a reset.
    ctx.release = function () { freeTargets(); freeStats(); lastPlan = null; };
    ctx.dispose = function () {
      ctx.release();
      for (const p of [statsP.p, res.p]) gl.deleteProgram(p);
      gl.deleteTexture(dummy2D); gl.deleteTexture(dummy3D); gl.deleteVertexArray(vao);
      ctx.supported = false; ctx.reason = 'disposed';
      ctx.frameTargets = () => true;   // disposed: never allocates again (create() a new ctx instead)
    };
    return ctx;
  }

  // AUX_CLASS: the resolved aux carries the sky / terrain class of no-surface pixels in the sign of x (fix round 2)
  const AUX_CLASS = true;
  return { AUX_CLASS, MODES, PRESETS, CLOUD_SCALES, AUTO_LADDER, DEBUG, scaleFor, jitter, seed, jitterNdc, halton, lowSize,
           createState, step, summary, autoScale, vramBytes, vramBreakdown, create, createAsync,
           _src: { VS, STATS_FS, CM_STUB, resolveFS } };
})();
if (typeof module !== 'undefined') module.exports = CloudTemporal;

// ------------------------------------------------------------------------------------------------ node self check
if (typeof module !== 'undefined' && typeof require !== 'undefined' && require.main === module) {
  const C = CloudTemporal;
  let fails = 0, n = 0;
  const ok = (c, m) => { n++; if (!c) { fails++; console.log('FAIL ' + m); } else console.log('ok   ' + m); };
  ok(C.MODES.join() === 'off,performance,balanced,quality,ultra,auto', 'modes');
  ok(C.scaleFor('off') === 1 && C.scaleFor('performance') === 0.5 && C.scaleFor('balanced') === 0.67 &&
     C.scaleFor('quality') === 0.75 && C.scaleFor('ultra') === 0.85, 'preset scales');
  ok(C.scaleFor('ultra', 1) === 1 && C.scaleFor('quality', '0.6') === 0.6 && C.scaleFor('quality', 0.7) === 0.67 &&
     C.scaleFor('quality', 'mode') === 0.75, 'override snapped');
  ok(C.scaleFor('auto', 'mode', { scale: 0.6 }) === 0.6 && C.scaleFor('bogus') === 1, 'auto state / bogus mode');
  // jitter
  const js = Array.from({ length: 16 }, (_, i) => C.jitter(i, 16));
  ok(js.every(j => j[0] >= -0.5 && j[0] < 0.5 && j[1] >= -0.5 && j[1] < 0.5), 'jitter in [-0.5,0.5)');
  ok(new Set(js.map(j => j.join())).size === 16, '16 distinct jitter phases');
  const mx = js.reduce((a, j) => a + j[0], 0) / 16, my = js.reduce((a, j) => a + j[1], 0) / 16;
  ok(Math.abs(mx) < 0.05 && Math.abs(my) < 0.08, `jitter roughly centred (${mx.toFixed(3)}, ${my.toFixed(3)})`);
  const quad = [0, 0, 0, 0]; js.forEach(j => quad[(j[0] < 0 ? 0 : 1) + (j[1] < 0 ? 0 : 2)]++);
  ok(quad.every(q => q >= 3 && q <= 5), `jitter stratified: ${quad.join('/')} per quadrant`);
  const seeds = Array.from({ length: 1000 }, (_, i) => C.seed(i));
  ok(seeds.every(s => s >= 0 && s < 1), 'seed in [0,1)');
  const bins = new Array(10).fill(0); seeds.forEach(s => bins[Math.floor(s * 10)]++);
  ok(bins.every(b => b >= 95 && b <= 105), 'seed equidistributed (R1)');
  ok(new Set(seeds.map(s => s.toFixed(9))).size === 1000, 'seed does not repeat in 1000 frames');
  // step / resets
  const S = C.createState();
  const base = { now: 0, W: 1280, H: 720, mode: 'balanced', eye: [0, 0, 2], dir: [1, 0, 0], fov: 60, box: [0, 0, 100, 100], camCut: { n: 0, reason: '' }, contextGen: 0, gfx: true };
  let p = C.step(S, base);
  ok(p.active && p.reset && p.reasons.includes('init') && p.lw === 858 && p.lh === 482, 'init reset, low size 858x482');
  p = C.step(S, { ...base, now: 16, eye: [1, 0, 2] });
  ok(!p.reset && p.reasons.length === 0, 'steady frame: no reset');
  ok(Math.abs(p.jitterNdc[0] - 2 * p.jitter[0] / p.lw) < 1e-12, 'jitterNdc = 2*j/lw');
  p = C.step(S, { ...base, now: 32, eye: [300, 0, 2] }); ok(p.reset && p.reasons.includes('eye-jump'), 'eye jump > 200 m');
  p = C.step(S, { ...base, now: 48, eye: [300, 0, 2], dir: [Math.cos(0.6), Math.sin(0.6), 0] }); ok(p.reasons.includes('rotate'), 'rotation > 25 deg');
  p = C.step(S, { ...base, now: 64, eye: [300, 0, 2], dir: [Math.cos(0.6), Math.sin(0.6), 0], fov: 66 }); ok(p.reasons.join() === 'fov', 'fov > 8 %');
  const b2 = { ...base, eye: [300, 0, 2], dir: [Math.cos(0.6), Math.sin(0.6), 0], fov: 64 };
  p = C.step(S, { ...b2, now: 80, camCut: { n: 1, reason: 'teleport' } }); ok(p.reasons.join() === 'camcut:teleport', 'camCut');
  p = C.step(S, { ...b2, now: 96, camCut: { n: 1 }, box: [10, 0, 110, 100] }); ok(p.reasons.join() === 'recentre', 'recentre');
  const b3 = { ...b2, camCut: { n: 1 }, box: [10, 0, 110, 100] };
  p = C.step(S, { ...b3, now: 112, W: 1920, H: 1080 }); ok(p.reasons.join() === 'resize', 'resize');
  const b4 = { ...b3, W: 1920, H: 1080 };
  p = C.step(S, { ...b4, now: 128, cloudScale: 0.5 }); ok(!p.reset && p.lw === 960 && S.counts.scale === 1, 'scale change keeps the full-size history');
  p = C.step(S, { ...b4, now: 144, cloudScale: 0.5, mode: 'quality' }); ok(p.reasons.join() === 'mode', 'mode change');
  const b5 = { ...b4, cloudScale: 0.5, mode: 'quality' };
  p = C.step(S, { ...b5, now: 160, contextGen: 1, gfx: false }); ok(p.reasons.includes('context') && p.reasons.includes('gfx'), 'context + gfx');
  const b6 = { ...b5, contextGen: 1, gfx: false };
  p = C.step(S, { ...b6, now: 2000 }); ok(p.reasons.join() === 'stall', 'frame gap reset');
  p = C.step(S, { ...b6, now: 2016, volumeReset: true, resetReason: 'api' }); ok(p.reasons.join() === 'volume,api', 'volume + explicit reset');
  p = C.step(S, { ...b6, now: 2032, reactive: { flash: 0.9 } }); ok(!p.reset && p.reactiveGlobal === 0.9 && p.reactiveReasons.join() === 'flash', 'flash reactive');
  p = C.step(S, { ...b6, now: 2048 }); ok(Math.abs(p.reactiveGlobal - 0.45) < 1e-9, 'reactive decays (held 0.45)');
  p = C.step(S, { ...b6, now: 2064, reactive: { xfade: 1, nest: true } });
  ok(p.reactiveReasons.join() === 'nest' && p.reactiveMax === C.PRESETS.quality.reactiveMax, 'first crossfade frame: no xfade reactive (nest 0.15), plan carries reactiveMax');
  { // round 2: a crossfade's reactive follows its rate -- a 60 s blend stays ~0, a 300 ms blend is strong
    const X = C.createState(); let q, xs = [];
    for (let i = 0; i < 40; i++) { q = C.step(X, { ...base, now: 16 * i, reactive: { xfade: Math.max(0, 1 - i * 16.7 / 60000) } }); xs.push(q.reactiveGlobal); }
    ok(Math.max(...xs) < 0.01, 'slow (60 s) crossfade: reactive ' + Math.max(...xs).toFixed(4));
    const Y = C.createState(); xs = [];
    for (let i = 0; i < 12; i++) { q = C.step(Y, { ...base, now: 16 * i, reactive: { xfade: Math.max(0, 1 - i * 16.7 / 300) } }); xs.push(q.reactiveGlobal); }
    ok(xs[3] > 0.4, 'fast (300 ms) crossfade: reactive ' + xs[3].toFixed(3));
  }
  const off = C.step(S, { ...b6, now: 2080, mode: 'off' }); ok(!off.active, 'off -> inactive');
  p = C.step(S, { ...b6, now: 2096 }); ok(p.reasons.join() === 'enable', 'enable after off resets');
  const sm = C.summary(S);
  ok(sm.resets === S.resets && sm.reasons.length <= 12 && sm.reasons.includes('enable'), `summary: ${sm.resets} resets, last ${sm.reasons.slice(-3).join(' ')}`);
  const un = C.step(C.createState(), { ...base, supported: false }); ok(!un.active, 'unsupported -> inactive');
  // autoScale: hysteresis, never more than one change per 2 s
  const A = C.createState(); let changes = [], t = 0;
  C.autoScale(A, null, 16.67, 0, t);
  ok(A.auto.scale === 0.67, 'auto starts at 0.67');
  for (t = 16; t < 60000; t += 16) {          // noisy load hovering around the budget, with spikes
    const ms = 16.67 * (0.95 + 0.25 * Math.sin(t / 700) + 0.15 * Math.sin(t / 37));
    const r = C.autoScale(A, ms, 16.67, 0, t); if (r.changed) changes.push(t);
  }
  let minGap = 1e9; for (let i = 1; i < changes.length; i++) minGap = Math.min(minGap, changes[i] - changes[i - 1]);
  ok(changes.length === 0 || minGap >= 2000, `auto: ${changes.length} changes in 60 s, min gap ${changes.length > 1 ? minGap : '-'} ms`);
  const A2 = C.createState(); C.autoScale(A2, null, 16.67, 0, 0);
  for (t = 16; t < 20000; t += 16) C.autoScale(A2, 30, 16.67, 0, t);
  ok(A2.auto.scale === 0.5, 'auto: heavy GPU load -> 0.5');
  const A3 = C.createState(); C.autoScale(A3, null, 16.67, 0, 0);
  for (t = 16; t < 30000; t += 16) C.autoScale(A3, 6, 16.67, 0, t);
  ok(A3.auto.scale === 0.85, 'auto: headroom -> 0.85');
  for (; t < 40000; t += 16) C.autoScale(A3, 6, 33.3, 2, t);
  ok(A3.auto.scale === 0.67, 'auto: Simulation Priority (L2) caps at 0.67');
  for (; t < 50000; t += 16) C.autoScale(A3, 6, 33.3, 4, t);
  ok(A3.auto.scale === 0.5, 'auto: L4 caps at 0.5');
  const S2 = C.createState(); let resets = 0;
  for (t = 0; t < 30000; t += 16) { const q = C.step(S2, { ...base, now: t, mode: 'auto', gpuMs: 30, budgetMs: 16.67 }); } resets = S2.counts.scale || 0;
  ok(resets === 2 && S2.scale === 0.5, `auto via step: ${resets} scale resets to reach 0.5`);
  // VRAM
  const v = C.vramBreakdown(1920, 1080, 1286, 724);
  ok(v.history === 1920 * 1080 * 32 && v.lo === 1286 * 724 * 16 && v.total === C.vramBytes(1920, 1080, 1286, 724), 'vram accounting');
  ok(C.vramBytes(1920, 1080, 1286, 724, true) - v.total === 1920 * 1080 * 4, 'debug texture only counted when on');
  // GLSL source sanity (no GLSL compiler in node)
  const fs = C._src.resolveFS(C._src.CM_STUB);
  const bal = s => [...s].reduce((a, ch) => a + (ch === '{') - (ch === '}'), 0) === 0 && [...s].reduce((a, ch) => a + (ch === '(') - (ch === ')'), 0) === 0;
  ok([fs, C._src.STATS_FS, C._src.VS].every(bal), 'GLSL brackets balance');
  ok(C.AUX_CLASS === true && /terPix \? -tOut : tOut/.test(fs) && /abs\(hAux\.r\)/.test(fs) && /floor\(hAux\.g\)/.test(fs) && /floor\(a\.g\)/.test(C._src.STATS_FS),
     'round 2: aux.x sign = class, tRep read back with abs, integer age (pTer in its fraction)');
  ok(!/uLoDepth|DOWN_FS/.test(fs) && /uReactMax/.test(fs) && /uClipReact/.test(fs), 'fix round 1: no low-res depth input, reactive ceiling + reactive clip');
  ok(/layout\(location = 2\)/.test(fs) && !/gl_FragColor|texture2D/.test(fs), 'GLSL ES 3.00 outputs');
  let cm = null; try { cm = require('./cloudmotion.js'); } catch (e) { cm = null; }
  if (cm) ok(bal(C._src.resolveFS(cm.GLSL)) && cm.SAMPLERS.length + 6 <= 14, 'resolve with CloudMotion.GLSL: balanced, units <= 14');
  console.log(fails ? `${fails} of ${n} FAILED` : `all ${n} cloudtemporal checks passed`);
  process.exit(fails ? 1 : 0);
}
