'use strict';
// Chase mode's picture: the 3-D view's cloud renderer (volume.js's FS_CLOUD: the sunlit cloud and rain from the
// run's volume, the real land cover on the ground, its light volume) seen from a car, with the roads and the cars
// drawn first into a small geometry buffer (colour + distance) that the cloud's ray march stops at and lights --
// so they sit under the storm's shadow, fade into the rain and haze like the ground does.
// World positions are metres on the run's map plane; the volume's box is world km; its units: the longer side 2.
const Render = (() => {
  const L = () => Vol.lib;
  let gl = null, cv = null, cloudProg = null, lightProg = null, roadProg = null, meshProg = null, carProg = null, decalProg = null, vao = null;
  let noDecals = false, framesDrawn = 0;           // (3.4.11) the bug report's picture: without the players' own images
  const decalTexs = new Map();                     // 'me' or player id -> WebGLTexture
  let volTex = null, gndTex = null, noiseTex = null, lightTex = null, lightFbo = null, lightKey = '', loadSeq = 0;
  const insTex = [];
  // Blending between volumes: volA / insA / lightA hold the picture shown when the newest volume came in (a blend
  // under way included), volB / insB / lightB the newest; volTex / insTex / lightTex, which the cloud pass reads,
  // are mixed from them (mixProg) as the blend runs, so the storm moves smoothly instead of jumping each fetch.
  let volA = null, volB = null, lightA = null, lightB = null, mixProg = null, mixFbo = null;
  const insA = [], insB = [];
  const mixSt = { t0: 0, dur: 0, f: 1, at: 0, dirty: false, stage: 0, keep: false, fMain: 1, atMain: 0, fIns: 1, atIns: 0, insBlend: [false, false, false, false], lightB: -1,
                  tA: null, tAIns: null, tB: null, tPrev: null, tMain: null, tIns: null,
                  warp: false, insWarp: [false, false, false, false], insBoxA: [null, null, null, null],
                  wBoxA: [null, null, null, null], wBoxB: [null, null, null, null],     // where each nest's wind lies (m)
                  // the model time each blend's start was captured at, and how each nest's rotation travels (m/s)
                  tSrc: null, tSrcIns: [null, null, null, null], tWindIns: [null, null, null, null], tT: null, dimsA: null, dims: null, insVel: [[0, 0], [0, 0], [0, 0], [0, 0]] };
  // The start of a blend has nothing left to say from this fraction on. The next volume normally comes in at ~0.87
  // (game.js blends over 1.15 x the interval), so the picture is then the newest volume alone, and the next blend can
  // start from that volume itself instead of from a resampled, half-mixed copy of a copy.
  const SHARE_END = 0.8;
  const shareOf = f => Math.min(1, Math.max(0, f) / SHARE_END);
  // a blend may run on past its end, carried along the wind, by this much (x its length) while the next volume is late
  // (3.4.10) the temporal agent's changes, each off with false (0): Off's frame blend and output filter, the low-res ray
  // aimed at the horizon's row, the nests gliding between two of their blends, the vortex's travel from its centre
  const TX = { offBlend: true, edgeBloom: true, rowAim: true, glide: true, travel: true };
  const OVERRUN = 1.75;
  // (3.4.11) 1: the box's ragged detail goes over into a nest's (little or none) in even shares across the nest's outer 30 %, and
  // with a nest's blend when it comes or goes.  0: as 3.4.10, by the cell's size alone, in one frame
  const NEST_EASE = 1;
  // (3.4.11) 1: storm bases by the model's updraft under them and their height, and relief in their shade (baseSee; baseMap).  0: off
  // OFF in 3.4.11: it drew comb-like stripes in thin bases seen at a low angle (scene td_wedge; handoff/3411/cand)
  const BASE_TEX = 0;
  // (3.4.11) the diffuse light's shade by the tornado zoom's own cloud (MEDIA_GLSL nestShade); 0: as 3.4.10
  const NEST_LIT = 1;
  // (3.4.11) fine relief in the tornado zooms that turns with the vortex (FLOW_GLSL swirlShare); 0: none, as 3.4.10
  const SWIRL = 1;
  // the model's wind with each volume (header.wind): the box's and each nest's, for the start of the blend (A) and
  // the newest (B); hasWind: the shown volume came with it
  let windA = null, windB = null, hasWind = false;
  const wInsA = [], wInsB = [];
  const WARP_MAX = 240;                          // s of model time: a longer step between volumes just fades
  const SLAB_OFF = false;                        // (testing: a layer a pass everywhere, slabInit)
  const MIX_EVERY = 33;                          // ms between mixing passes (~30 a second at most)
  const MIX_MAIN = 125, MIX_INS = 50;            // ms: the storm's box, its nests (advance)
  let head = null, box = null, gMap = null, floatLinear = false, volData = null;
  let composeProg = null;
  const fadeTex = [];                            // spare targets for composeInto (setVolume)
  // the far cloud (setFar, FAR_GLSL): per tier the newest as it came (raw: the codes) and lit (B: the codes and their
  // light, farLightSource), the one shown when it came (A, lit), and the one read (tex), mixed from A and B; head:
  // the newest's header (box m), from: the older's box while blending into a moved one, key: what B was lit for
  const farV = [0, 1].map(() => ({ tex: null, A: null, B: null, raw: null, head: null, from: null, key: '', litAt: 0, t0: 0, dur: 0, f: 1, at: 0, dirty: false }));
  const FAR_MIX_EVERY = 250;                     // ms: they change slowly
  const FAR_RELIGHT = 20000;                     // ms: at most this often for the sun's own motion
  const gb ={ fbo: null, col: null, dist: null, light: null, depth: null, w: 0, h: 0 };
  const roads = { buf: null, vao: null, n: 0, origin: [0, 0] };
  const meshes = new Map();                      // car kind/colour -> { body, wheel }
  const partBufs = new WeakMap();                // a figure's part (its vertex data) -> its buffer
  let treeProg = null, precipProg = null, mergeProg = null, farLightProg = null;
  const trees = { mesh: null, near: 0, far: 0, inst: null, count: 0, nearCount: 0, origin: [0, 0], vao: null };
  // the buildings (scenery.js): chunks, each its own buffer; a new origin's set staged in a few MB a frame
  const blds = { live: new Map(), n: 0, origin: [0, 0], has: false, stage: null, seq: 0 };
  const I3 = new Float32Array([1, 0, 0, 0, 1, 0, 0, 0, 1]), BLD_FRAME_BYTES = 6 << 20;
  const lamps = { buf: null, vao: null, n: 0, origin: [0, 0] };
  let lampProg = null, boltProg = null, debrisProg = null, dustProg = null;
  const debris = { vao: null, inst: null, cube: 0, n: 0, origin: [0, 0] };
  const bolts = { vao: null, buf: null };
  // the power flashes (setPowerFlashes): src the caller's list copied (8 floats each: x, y, z m, I, r, g, b, radius
  // m); per frame (powerPrep) ord them brightest seen from the eye first, P / C / D the cloud pass's uniforms, T each
  // one's transmittance from the eye (haze, rain, terrain), amb their summed light round the eye, inst the glows'
  // instances (12 floats: box x, y, z, distance; core px, halo px, halo fade, 0; r, g, b, amplitude)
  // set: how many the cloud pass's uniforms hold now
  const PW_MAX = 16, PW_SKY = 4;
  const pw = { n: 0, src: new Float32Array(PW_MAX * 8), ord: new Int32Array(PW_MAX), sc: new Float32Array(PW_MAX),
               dk: new Float32Array(PW_MAX), T: new Float32Array(PW_MAX), P: new Float32Array(PW_MAX * 4),
               C: new Float32Array(PW_MAX * 3), D: new Float32Array(PW_SKY * 4), m: 0, amb: [0, 0, 0], set: 0,
               inst: new Float32Array(PW_MAX * 12), ni: 0, vao: null, buf: null, cap: 0, prog: null,
               // each one's reach into the cloud (km; powerflash.js sp), and the first PW_SKY's in the cloud pass's order
               sp: new Float32Array(PW_MAX), S: new Float32Array(PW_SKY) };

  // ---------------------------------------------------------------- shaders
  const ROAD_VS = `#version 300 es
  layout(location = 0) in vec3 p; layout(location = 1) in vec2 uv; layout(location = 2) in vec2 kp;
  uniform mat4 VP; uniform vec3 org; uniform float s;
  out vec3 wpos; out vec2 vuv; flat out vec2 vk; out vec2 wm;
  void main() {
    wpos = org + p * s; vuv = uv; vk = kp; wm = p.xy;
    gl_Position = VP * vec4(wpos, 1.0);
  }`;
  const ROAD_FS = `#version 300 es
  precision highp float;
  in vec3 wpos; in vec2 vuv; flat in vec2 vk; in vec2 wm;
  uniform vec3 eye, sunDir; uniform float wet, gfx;
  layout(location = 0) out vec4 o0; layout(location = 1) out vec4 o1; layout(location = 2) out vec4 o2;
  const float HALF[8] = float[8](5.6, 5.0, 4.4, 3.9, 3.5, 3.0, 3.1, 1.8);
  float h21(vec2 p) { p = fract(p * vec2(123.34, 456.21)); p += dot(p, p + 45.32); return fract(p.x * p.y); }
  float vn(vec2 p) { vec2 i = floor(p), f = fract(p); f = f * f * (3.0 - 2.0 * f);
    return mix(mix(h21(i), h21(i + vec2(1, 0)), f.x), mix(h21(i + vec2(0, 1)), h21(i + vec2(1, 1)), f.x), f.y); }
  float line(float x, float x0, float w, float aa) { return 1.0 - smoothstep(w * 0.5 - aa, w * 0.5 + aa, abs(x - x0)); }
  void main() {
    int k = int(vk.x + 0.5); bool paved = vk.y > 0.5;
    float u = vuv.x, v = vuv.y, au = abs(u);
    float hw = HALF[k], x = u * hw;
    float n1 = vn(wm * 0.7), n2 = vn(wm * 3.1), n3 = h21(floor(wm * 9.0));
    vec3 c; float lam = max(sunDir.z, 0.0);
    if (au > 1.0) {                                   // the banks: mown verge, a little darker in the ditch
      float t = clamp((au - 1.0) / 1.5, 0.0, 1.0);
      c = mix(vec3(0.33, 0.36, 0.20), vec3(0.27, 0.33, 0.17), n1) * (0.85 + 0.25 * n2) * mix(1.0, 0.85, t);
      lam *= 0.95;
    } else if (paved) {
      float aa = max(fwidth(x), 0.02), av = fwidth(v);
      float fade = 1.0 - smoothstep(0.08, 0.4, aa);      // far away: the paint fades instead of shimmering
      c = vec3(0.235, 0.235, 0.24) * (0.82 + 0.18 * n1 + 0.12 * (n3 - 0.5)) * mix(1.0, mix(0.6, 0.74, gfx), wet);
      c *= 1.0 - 0.08 * smoothstep(0.35, 0.0, abs(abs(x) - hw * 0.45)) ;   // the wheel tracks, worn darker
      vec3 W = vec3(0.86, 0.86, 0.84), Y = vec3(0.86, 0.70, 0.18);
      float pw = 0.0, py = 0.0;
      if (v >= 0.0) {
        if (k <= 4) pw = max(pw, line(abs(x), hw - 0.3, 0.13, aa));                           // white edges
        if (k <= 1) {                                                                           // a carriageway
          float dash = step(fract(v / 12.0), 0.25);
          pw = max(pw, dash * max(line(x, -hw / 3.0, 0.13, aa), line(x, hw / 3.0, 0.13, aa)));
        } else if (k <= 3) py = max(line(x, -0.13, 0.1, aa), line(x, 0.13, 0.1, aa));          // double yellow
        else if (k == 4) py = step(fract(v / 12.0), 0.25) * line(x, 0.0, 0.11, aa);           // dashed yellow
      }
      float wear = 0.75 + 0.25 * n2;
      c = mix(c, W * wear, pw * fade); c = mix(c, Y * wear, py * fade);
    } else {                                            // gravel: two wheel ruts, the crown between them
      c = mix(vec3(0.50, 0.44, 0.34), vec3(0.42, 0.36, 0.27), n1) * (0.85 + 0.3 * (n3 - 0.5));
      float rut = max(line(x, -0.85, 0.5, 0.15), line(x, 0.85, 0.5, 0.15));
      c *= 1.0 - 0.15 * rut;
      if (k == 7) c = mix(c, vec3(0.34, 0.37, 0.21), (1.0 - rut) * smoothstep(0.5, 0.2, abs(x)) * 0.7);
      c *= mix(1.0, 0.7, wet);
    }
    // wet, experimental graphics (the asphalt above a little less dark, the water doing the rest): standing water in
    // the low spots, the wheel ruts and along the edges, darker still; and the storm sky the wet mirrors (Fresnel:
    // faint looking down, strong at a glance), a rough film where the rain falls on it, sharp on a puddle. Stored as
    // extra albedo the cloud pass lights with the sky's light (what it reflects), the sun's share kept to the asphalt
    if (gfx > 0.5 && wet > 0.0) {
      float onRoad = 1.0 - step(1.0, au);
      vec3 V = normalize(eye - wpos);
      float fr = 0.04 + 0.96 * pow(1.0 - clamp(V.z, 0.0, 1.0), 5.0);
      float rutK = paved ? smoothstep(0.6, 0.0, abs(abs(x) - hw * 0.45)) : max(line(x, -0.85, 0.6, 0.2), line(x, 0.85, 0.6, 0.2));
      float m = vn(wm * 0.23 + 17.0) * 0.65 + vn(wm * 0.9) * 0.35 + 0.16 * rutK + 0.12 * smoothstep(0.75, 0.98, au) + (paved ? 0.0 : 0.08);
      float pe = max(fwidth(m), 0.015);
      float pud = smoothstep(0.68 - pe, 0.68 + pe, m) * smoothstep(0.25, 0.8, wet) * onRoad;
      vec3 lin = pow(c, vec3(2.2));
      lin *= mix(1.0, 0.55, pud);
      if (!paved) lin = mix(lin, vec3(0.05, 0.045, 0.035), 0.5 * pud);              // muddy water on gravel
      float L0 = dot(lin, vec3(0.3, 0.59, 0.11));
      float sh = min(fr * wet * mix(0.35 * (0.85 + 0.3 * n2), 1.0, pud), 0.6) * onRoad;
      lin += vec3(0.85, 0.9, 1.0) * sh * 0.8;
      lam *= L0 / max(dot(lin, vec3(0.3, 0.59, 0.11)), 1e-4);
      c = pow(lin, vec3(1.0 / 2.2));
    }
    o0 = vec4(c, lam);
    o1 = vec4(length(wpos - eye), 0.0, 0.0, 1.0);
    o2 = vec4(0.0);
  }`;
  // a street lamp's pool of light: a disc at its foot (radius r m) a little over the ground, its colour x intensity
  // added into the geometry buffer's light target where it lies over what was drawn (the cloud pass lights the
  // surfaces there with it)
  const LAMP_VS = `#version 300 es
  layout(location = 0) in vec4 pr; layout(location = 1) in vec4 ci;
  uniform mat4 VP; uniform vec3 org; uniform float s;
  out vec2 q; out vec3 lc;
  void main() {
    vec2 c = vec2(gl_VertexID == 1 || gl_VertexID == 2 || gl_VertexID == 4 ? 1.0 : -1.0, gl_VertexID >= 2 && gl_VertexID != 3 ? 1.0 : -1.0);
    q = c; lc = ci.rgb * ci.a;
    vec3 w = org + vec3(pr.xy + c * pr.w, pr.z) * s;
    gl_Position = VP * vec4(w, 1.0);
  }`;
  const LAMP_FS = `#version 300 es
  precision highp float;
  in vec2 q; in vec3 lc;
  layout(location = 2) out vec4 o2;
  void main() {
    float r2 = dot(q, q);
    if (r2 > 1.0) discard;
    float f = (1.0 - r2) * (1.0 - r2);
    o2 = vec4(lc * f, 0.0);
  }`;
  // lightning's channels (lightning.js bolts): ribbons facing the eye, a white core in a blue-white glow, added over
  // the finished picture where nothing drawn is nearer (the geometry pass's distance, as the rain)
  const BOLT_VS = `#version 300 es
  layout(location = 0) in vec4 pv; layout(location = 1) in float a;
  uniform mat4 VP;
  out float vv; out float va; out vec3 wpos;
  void main() { wpos = pv.xyz; vv = pv.w; va = a; gl_Position = VP * vec4(pv.xyz, 1.0); }`;
  const BOLT_FS = `#version 300 es
  precision highp float;
  in float vv; in float va; in vec3 wpos;
  uniform sampler2D geoT; uniform vec2 res; uniform vec3 eye;
  out vec4 frag;
  void main() {
    float g = abs(texture(geoT, gl_FragCoord.xy / res).r);
    if (g > 0.0 && g < length(wpos - eye)) discard;
    float f = 1.0 - vv * vv;
    frag = vec4(vec3(0.82, 0.88, 1.0) * va * f * f + vec3(1.0) * va * smoothstep(0.55, 0.95, f), 1.0);
  }`;
  // a power flash's glow (setPowerFlashes, drawPower): a screen-facing square sized in pixels (rad.x the hot core's
  // radius, rad.y the halo's), a white core in a wide blue-green halo, added over the finished picture.  pd: its
  // place (box coords) and distance from the eye (box units, as the geometry pass's); ca: its colour, amplitude
  // (the haze, the rain and the terrain between already taken); rad.z the halo's own fading with the distance.
  // Hidden as the geometry buffer has something nearer: the whole glow by five reads round its centre, the core
  // pixel by pixel
  const PWR_VS = `#version 300 es
  layout(location = 0) in vec4 pd; layout(location = 1) in vec4 rad; layout(location = 2) in vec4 ca;
  uniform mat4 VP; uniform vec2 res; uniform highp sampler2D geoT;
  out vec2 q; flat out vec4 vc; flat out vec3 vk;
  float seen(vec2 px) {
    float g = abs(texture(geoT, clamp(px, vec2(0.5), res - 0.5) / res).r);
    return g > 0.0 && g < pd.w * 0.995 ? 0.0 : 1.0;
  }
  void main() {
    vec2 c = vec2(gl_VertexID == 1 || gl_VertexID == 2 || gl_VertexID == 4 ? 1.0 : -1.0, gl_VertexID >= 2 && gl_VertexID != 3 ? 1.0 : -1.0);
    vec4 cl = VP * vec4(pd.xyz, 1.0);
    vc = vec4(0.0); vk = vec3(0.0); q = c;
    if (cl.w <= 1e-6) { gl_Position = vec4(2.0, 2.0, 2.0, 1.0); return; }   // behind the eye
    vec2 ndc = cl.xy / cl.w, px = (ndc * 0.5 + 0.5) * res;
    float o = max(rad.x * 0.7, 1.0);
    float vis = (seen(px) * 2.0 + seen(px + vec2(o, 0.0)) + seen(px - vec2(o, 0.0)) + seen(px + vec2(0.0, o)) + seen(px - vec2(0.0, o))) / 6.0;
    vc = vec4(ca.rgb, ca.a * vis);
    vk = vec3(rad.x / max(rad.y, 1.0), rad.z, pd.w);
    gl_Position = vec4(ndc + c * rad.y * 2.0 / res, 0.0, 1.0);
  }`;
  const PWR_FS = `#version 300 es
  precision highp float;
  in vec2 q; flat in vec4 vc; flat in vec3 vk;
  uniform highp sampler2D geoT; uniform vec2 res; uniform float dayK;
  out vec4 frag;
  void main() {
    float r = length(q);
    if (r >= 1.0 || vc.a <= 0.0) discard;
    float x = r / max(vk.x, 1e-3);
    float core = exp(-2.0 * x * x);
    float g = abs(texture(geoT, gl_FragCoord.xy / res).r);
    if (g > 0.0 && g < vk.z * 0.995) core = 0.0;
    float e = 1.0 - r * r;
    float halo = e * e * (0.18 + 0.55 * exp(-5.0 * r) + 0.9 * exp(-18.0 * r)) * vk.y;
    vec3 c = mix(vc.rgb, vec3(1.0), 0.8) * core * 1.6 * mix(1.0, 0.6, dayK) + vc.rgb * halo * 0.6 * mix(1.0, 0.25, dayK);
    frag = vec4(c * vc.a, 1.0);
  }`;
  // debris (damage.js): a unit box per piece, its place, turn (x, y, z angles), size and colour per instance, into
  // the geometry buffer like any mesh
  const DEBRIS_VS = `#version 300 es
  layout(location = 0) in vec3 p; layout(location = 1) in vec3 n;
  layout(location = 3) in vec3 ip; layout(location = 4) in vec3 ia; layout(location = 5) in vec3 isz; layout(location = 6) in vec3 ic;
  uniform mat4 VP; uniform vec3 org, eye; uniform float s, big;
  out vec3 wpos; out vec3 nw; out vec3 col;
  void main() {
    // (large in the picture: drawn by the near pass, NEAR_VS)
    if (big > 0.0 && max(isz.x, isz.y) * s > big * length(org + ip * s - eye)) { wpos = nw = col = vec3(0.0); gl_Position = vec4(2.0, 2.0, 2.0, 1.0); return; }
    float cx = cos(ia.x), sx = sin(ia.x), cy = cos(ia.y), sy = sin(ia.y), cz = cos(ia.z), sz = sin(ia.z);
    mat3 X = mat3(1.0, 0.0, 0.0, 0.0, cx, sx, 0.0, -sx, cx);
    mat3 Y = mat3(cy, 0.0, -sy, 0.0, 1.0, 0.0, sy, 0.0, cy);
    mat3 Z = mat3(cz, sz, 0.0, -sz, cz, 0.0, 0.0, 0.0, 1.0);
    mat3 R = Z * Y * X;
    wpos = org + (ip + R * (p * isz)) * s; nw = R * n; col = ic;
    gl_Position = VP * vec4(wpos, 1.0);
  }`;
  // (3.4.11) debris close by.  Each piece was one box, or one flat quad with no thickness, in one plain colour: fine at a few
  // pixels, a flat straight-edged panel once it fills part of the picture.  So those over NEAR.PX pixels long are drawn from
  // ready-made shapes instead: splintered boards, bent and torn sheets, chipped bricks, forked branches, leafy clumps, clods,
  // with their thickness, their two sides and their markings.  Same place, turn, size and colour: only the look differs.
  // The shapes (kind x 4 of each, V vertices) are in a texture the vertex shader reads, two texels a vertex: place in the
  // piece's own box (-0.5..0.5), material (+ 16: broken edge); normal, leaf corner 0-3.
  const NEAR = { PX: 20, KINDS: 8, TRIS: 80, V: 240 };
  const nearD = { ok: false, prog: null, tex: null, vao: null, buf: null, cap: 0, pack: new Float32Array(13 * 64) };
  function nearMeshes() {
    let sd = 1;
    const u = () => { sd = (Math.imul(sd, 1664525) + 1013904223) >>> 0; return sd / 4294967296; }, r = m => (u() - 0.5) * 2 * m;
    const out = new Float32Array(NEAR.KINDS * 4 * NEAR.V * 8);
    const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]], cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
    const unit = a => { const l = Math.hypot(...a) || 1; return [a[0] / l, a[1] / l, a[2] / l]; };
    let S, T;                                       // the shape's nominal size (m), its triangles
    const tri = (a, b, c, m, N, q) => { const n = unit(cross(sub(b, a), sub(c, a))); T.push([[a, b, c], m, N || [n, n, n], q || [0, 0, 0]]); };
    const quad = (a, b, c, d, m) => { tri(a, b, c, m); tri(a, c, d, m); };
    // a slab of nx x ny cells: rag(i, j) moves a rim point in, bend(x, y) lifts it, gone(i, j) a cell torn away
    function slab(nx, ny, mat, edge, rag, bend, gone, thick = 1) {
      const P = [], h = S[2] / 2 * thick;
      for (let i = 0; i <= nx; i++) { P.push([]); for (let j = 0; j <= ny; j++) {
        const o = i > 0 && i < nx && j > 0 && j < ny ? [r(0.15 * S[0] / nx), r(0.15 * S[1] / ny)] : rag(i, j);
        const x = (i / nx - 0.5) * S[0] + o[0], y = (j / ny - 0.5) * S[1] + o[1], z = bend(x / S[0], y / S[1]);
        P[i].push([[x, y, z + h], [x, y, z - h]]); } }
      const has = (i, j) => i >= 0 && j >= 0 && i < nx && j < ny && !(gone && gone(i, j));
      const side = (a, b) => quad(a[1], b[1], b[0], a[0], edge);
      for (let i = 0; i < nx; i++) for (let j = 0; j < ny; j++) if (has(i, j)) {
        const a = P[i][j], b = P[i + 1][j], c = P[i + 1][j + 1], d = P[i][j + 1];
        quad(a[0], b[0], c[0], d[0], mat); quad(d[1], c[1], b[1], a[1], mat);
        if (!has(i, j - 1)) side(a, b); if (!has(i + 1, j)) side(b, c); if (!has(i, j + 1)) side(c, d); if (!has(i - 1, j)) side(d, a);
      }
    }
    // a limb through the points p (each with its radius), k sides, shaded round
    function limb(p, k, mat, cap) {
      const ring = p.map(([c, w], i) => { const t = unit(sub(p[Math.min(p.length - 1, i + 1)][0], p[Math.max(0, i - 1)][0])), e = unit(cross(t, Math.abs(t[2]) < 0.8 ? [0, 0, 1] : [0, 1, 0])), f = cross(t, e);
        return Array.from({ length: k }, (_, j) => { const a = 6.2831853 * j / k, n = [0, 1, 2].map(q => Math.cos(a) * e[q] + Math.sin(a) * f[q]); return [n.map((v, q) => c[q] + v * w), n]; }); });
      for (let i = 0; i + 1 < p.length; i++) for (let j = 0; j < k; j++) {
        const a = ring[i][j], b = ring[i][(j + 1) % k], c = ring[i + 1][(j + 1) % k], d = ring[i + 1][j];
        tri(a[0], b[0], c[0], mat, [a[1], b[1], c[1]]); if (p[i + 1][1] > 0) tri(a[0], c[0], d[0], mat, [a[1], c[1], d[1]]);
      }
      if (cap) { const c = p[0][0].slice(); c[0] -= cap; for (let j = 0; j < k; j++) tri(ring[0][(j + 1) % k][0], ring[0][j][0], c, mat + 16); }
    }
    const none = () => 0;
    const MAKE = [
      v => { S = [0.45, 0.34, 0.025]; const c = 0.05 + 0.05 * u();         // shingle: curled, a corner or a tab torn off
        slab(4, 2, 0, 16, () => [r(0.022), r(0.018)], (x, y) => c * (2 * x * x + (v & 1 ? x * y : y * y)), (i, j) => v > 0 && i === (v === 3 ? 1 : 3) && j === (v & 1), 0.4); },
      v => { S = [2.5, 0.16, 0.05]; const c = r(0.05), k = [0.02, 0.24, 0.13, 0.3][v], e = [r(k), k, r(k) - 0.4 * k];       // board: splintered where it broke, sawn square or not at the other end
        slab(5, 2, 1, 17, (i, j) => i === 5 ? [e[(j + v) % 3] - k, 0] : i === 0 ? [v === 3 ? 0.12 * u() : 0, 0] : [0, r(0.004)], (x, y) => c * (4 * x * x + x * y)); },
      v => { S = [1.35, 0.72, 0.03]; const m = v < 2, c = [0.2, 0.32, 0.03, 0.05][v], f = r(0.2), w = r(0.25);          // sheet: metal (0, 1), bent and creased; board (2, 3), broken across
        slab(5, 2, m ? 2 : 3, m ? 18 : 19, (i, j) => m ? [r(0.05), r(0.025)] : i === 5 ? [-0.24 * u(), 0] : j === 2 && v === 3 ? [r(0.08), -0.12 * u()] : [0, 0],
          (x, y) => m ? c * (v ? Math.max(0, x - f) * 1.7 + w * x * y : 2.4 * x * x + 2 * w * x * y) : c * x * y * 2, (i, j) => v !== 0 && i === (v === 1 ? 0 : 4) && j === (v & 1), m ? 0.25 : 0.6); },
      v => { S = [0.52, 0.28, 0.14]; slab(3, 2, 4, 4, (i, j) => (i % 3 === 0) + (j % 2 === 0) > 1 ? [(i ? -1 : 1) * 0.1 * u(), (j ? -1 : 1) * 0.07 * u()] : [i % 3 ? 0 : r(0.035), j % 2 ? 0 : r(0.012)], none, (i, j) => v > 1 && i === 2 && j === (v & 1)); },
      v => { S = [1.9, 0.22, 0.18]; let y = 0, z = 0;                     // branch: crooked, tapering, twigs broken off short
        const w = [0.088, 0.072, 0.06, 0.044, 0.02], p = w.map((q, i) => { if (i) { y += r(0.06); z += r(0.05); } return [[(i / 4 - 0.5) * 1.84, y, z], q]; });
        limb(p, 5, 5, 0.07);
        for (let t = 0; t < 3; t++) { const i = t + 1, a = 6.28 * (u() + t / 3), L = 0.3 + 0.35 * u(), b = p[i][0], c = [b[0] + 0.55 * L, b[1] + 0.6 * L * Math.cos(a), b[2] + 0.6 * L * Math.sin(a)];
          limb([[b, 0.55 * p[i][1]], [c, 0.35 * p[i][1]], [[c[0] + 0.4 * L, c[1] + r(0.12), c[2] + r(0.12)], 0]], 3, 5); } },
      v => { S = [0.85, 0.65, 0.45];                                      // leafy clump: sprigs round a broken stem (the outline cut in NEAR_FS)
        limb([[[-0.48, 0, 0], 0.022], [[0.05, r(0.05), r(0.05)], 0.014], [[0.36, r(0.1), r(0.08)], 0]], 3, 5);
        while (T.length + 2 <= NEAR.TRIS) { const a = 6.2831853 * u(), ct = r(1), q = Math.sqrt(1 - ct * ct), R = 0.35 + 0.65 * u(), n = [q * Math.cos(a), q * Math.sin(a), ct], c = [n[0] * R * 0.38, n[1] * R * 0.29, n[2] * R * 0.2];
          const e = unit([n[0] + r(0.9), n[1] + r(0.9), n[2] + r(0.9)]), f = unit(cross(e, [r(1), r(1), r(1)])), L = 0.10 + 0.07 * u(), at = (i, j) => c.map((m, o) => m + (e[o] * i + f[o] * j * 0.75) * L);
          const A = at(-1, -1), B = at(1, -1), C = at(1, 1), D = at(-1, 1), g = unit(cross(e, f)), s = g[0] * n[0] + g[1] * n[1] + g[2] * n[2] < 0 ? -1 : 1, N = unit(n.map((m, o) => m + 0.8 * s * g[o]));
          tri(A, B, C, 6, [N, N, N], [0, 1, 2]); tri(A, C, D, 6, [N, N, N], [0, 2, 3]); } },
      v => { S = [0.34, 0.3, 0.22];                                       // clod: a lump
        const m = new Map(), at = n => { const k = n.map(q => q.toFixed(3)).join(); if (!m.has(k)) { const w = 0.72 + 0.36 * u(); m.set(k, n.map((q, i) => q * w * S[i] / 2)); } return m.get(k); };
        for (let o = 0; o < 8; o++) { const X = [o & 1 ? 1 : -1, 0, 0], Y = [0, o & 2 ? 1 : -1, 0], Z = [0, 0, o & 4 ? 1 : -1], h = (a, b) => unit(a.map((q, i) => q + b[i])), xy = h(X, Y), yz = h(Y, Z), zx = h(Z, X), odd = ((o & 1) + (o >> 1 & 1) + (o >> 2)) & 1;
          for (const f of [[X, xy, zx], [xy, Y, yz], [zx, yz, Z], [xy, yz, zx]]) { const [a, b, c] = odd ? f : [f[0], f[2], f[1]], A = at(a), B = at(b), C = at(c); tri(A, B, C, 7, [a, b, c].map((q, i) => { const g = unit(cross(sub(B, A), sub(C, A))); return unit(q.map((p, j) => p + 1.2 * g[j])); })); } } },
      v => { S = [0.4, 0.3, 0.012]; const c = 0.09 + 0.08 * u(), k = r(3);   // scrap: torn all round, curled
        slab(5, 2, 8, 24, () => [r(0.05), r(0.045)], (x, y) => c * (3 * x * x + Math.sin(5 * x + k) * y), (i, j) => v > 0 && i === (v & 1 ? 0 : 4) && j === (v >> 1), 0.5); },
    ];
    MAKE.forEach((make, k) => { for (let v = 0; v < 4; v++) {
      sd = 977 * (4 * k + v) + 5; u(); T = []; make(v);
      if (T.length > NEAR.TRIS) throw new Error('debris shape ' + k + ' has ' + T.length + ' triangles');
      T.forEach(([p, m, n, q], t) => { for (let i = 0; i < 3; i++) out.set([p[i][0] / S[0], p[i][1] / S[1], p[i][2] / S[2], m, ...n[i], q[i]], ((4 * k + v) * NEAR.V + 3 * t + i) * 8); });
    } });
    return out;                                     // (the rest of a row: all at one point, nothing drawn)
  }
  // rel: metres from the eye (the box's own units are too coarse for a piece's grain an arm's length away)
  const NEAR_OUT = `out vec3 rel; out vec3 nw; out vec3 lp; out vec2 leaf; flat out vec3 col; flat out vec3 dim; flat out float seed; flat out int mat;
  uniform highp sampler2D shapes; uniform vec3 eyeM; uniform vec4 VPe;
  void nearNone() { rel = nw = lp = col = dim = vec3(0.0); leaf = vec2(0.0); seed = 0.0; mat = 0; }
  // kind, f 0..1 (which shape, which markings), its turn, its place from the eye and its size (m), colour
  void nearVertex(int kind, float f, mat3 R, vec3 at, vec3 size, vec3 tint) {
    ivec2 t = ivec2(2 * gl_VertexID, 4 * kind + min(3, int(f * 4.0)));
    vec4 a = texelFetch(shapes, t, 0), b = texelFetch(shapes, t + ivec2(1, 0), 0);
    int q = int(b.w + 0.5);
    lp = a.xyz; mat = int(a.w + 0.5); leaf = vec2(q == 1 || q == 2 ? 1.0 : -1.0, q >= 2 ? 1.0 : -1.0);
    nw = R * b.xyz; rel = at + R * (lp * size); col = tint; dim = size; seed = fract(f * 57.31) * 40.0;
    gl_Position = VPe + VP * vec4(rel * s, 0.0);
  }`;
  const NEAR_VS = `#version 300 es
  precision highp float; precision highp int;
  layout(location = 3) in vec3 ip; layout(location = 4) in vec3 ia; layout(location = 5) in vec3 isz; layout(location = 6) in vec3 ic; layout(location = 7) in float ik;
  uniform mat4 VP; uniform vec3 org, eye; uniform float s, big;
  ${NEAR_OUT}
  void main() {
    nearNone();
    if (!(max(isz.x, isz.y) * s > big * length(org + ip * s - eye))) { gl_Position = vec4(2.0, 2.0, 2.0, 1.0); return; }
    float cx = cos(ia.x), sx = sin(ia.x), cy = cos(ia.y), sy = sin(ia.y), cz = cos(ia.z), sz = sin(ia.z);
    mat3 X = mat3(1.0, 0.0, 0.0, 0.0, cx, sx, 0.0, -sx, cx), Y = mat3(cy, 0.0, -sy, 0.0, 1.0, 0.0, sy, 0.0, cy), Z = mat3(cz, sz, 0.0, -sz, cz, 0.0, 0.0, 0.0, 1.0);
    nearVertex(int(ik), fract(ik), Z * Y * X, ip - eyeM, isz, ic);
  }`;
  // what it is made of, from its own colour: every pattern fades out before it is finer than a pixel
  const NEAR_FS = `#version 300 es
  precision highp float; precision highp int;
  in vec3 rel; in vec3 nw; in vec3 lp; in vec2 leaf; flat in vec3 col; flat in vec3 dim; flat in float seed; flat in int mat;
  uniform vec3 sunDir; uniform float s;
  layout(location = 0) out vec4 o0; layout(location = 1) out vec4 o1; layout(location = 2) out vec4 o2;
  float h2(vec2 p) { p = fract(p * vec2(0.1031, 0.1030)); p += dot(p, p.yx + 33.33); return fract((p.x + p.y) * p.x * 7.13 + p.y); }
  float vn(vec2 p) { vec2 i = floor(p), f = p - i; f *= f * (3.0 - 2.0 * f); return mix(mix(h2(i), h2(i + vec2(1.0, 0.0)), f.x), mix(h2(i + vec2(0.0, 1.0)), h2(i + 1.0), f.x), f.y); }
  float ns(vec2 p) { vec2 w = fwidth(p); return mix(vn(p + 100.0 + seed), 0.5, smoothstep(0.35, 1.0, max(w.x, w.y))) - 0.5; }     // -0.5..0.5
  void main() {
    vec3 n = normalize(nw), q = lp * dim, c = col, wood = vec3(0.60, 0.47, 0.32);
    int m = mat & 15; bool edge = mat > 15, top = lp.z > 0.0;
    float back = 0.0, blot = ns(q.xy * 5.0);
    // (along the grain, across it on the narrow sides)
    float grain = ns(vec2(q.x * 3.0, (q.y + q.z) * 90.0)) + 0.6 * ns(vec2(q.x * 1.3 + 7.0, (q.y + q.z) * 28.0));
    if (m == 6) {                                    // a sprig: a few leaves either side of its stalk
      float a = abs(leaf.y), w = leaf.x * 2.5 + 2.5 - a * 1.6, k = fract(w) - 0.45, tip = 1.0 - 0.55 * max(leaf.x, 0.0);
      if (a > 0.05 && (abs(k) > 0.36 * sqrt(max(0.0, 1.0 - pow(a / (0.95 * tip), 2.0))) || leaf.x > 0.92)) discard;
      if (dot(n, rel) > 0.0) n = -n;
      c *= 0.85 + 0.9 * h2(vec2(floor(w), leaf.y > 0.0 ? 3.0 : 9.0) + seed + floor(lp.xy * 3.0)) * 0.5; c = mix(c, c * vec3(1.25, 1.2, 0.8), 0.5 + blot); back = 0.35;
    } else if (m == 1) c = (edge ? mix(c, wood * 1.25, 0.6) : c) * (1.0 + 0.55 * grain + 0.25 * blot);
    else if (m == 2) {                               // sheet metal: ribs, scuffs and rust, bare grey underneath
      float rib = q.y * 62.8, fade = 1.0 - smoothstep(0.6, 2.0, fwidth(rib)), rust = smoothstep(0.14, 0.3, blot + 0.5 * ns(q.xy * 19.0));
      vec3 ty = normalize(cross(n, dFdx(rel) * dFdy(lp.y) - dFdy(rel) * dFdx(lp.y)) + 1e-9);
      if (!edge) n = normalize(n + ty * 0.45 * cos(rib) * fade);
      if (!top) c = mix(c, vec3(0.50, 0.51, 0.52), 0.75);
      c = mix(c * (1.0 + 0.3 * ns(vec2(q.x * 2.0, q.y * 70.0))), vec3(0.36, 0.22, 0.13), 0.7 * rust);
      if (edge) c *= 1.15;
    } else if (m == 3) {                             // sheathing: one side as it was painted, peeling; the other bare; layers at the edge
      vec3 bare = wood * (1.0 + 0.5 * grain);
      float peel = smoothstep(0.10, 0.16, blot + 0.4 * ns(q.xy * vec2(9.0, 40.0)));
      c = edge ? wood * (0.95 + 0.3 * sign(sin(lp.z * 18.0)) * (1.0 - smoothstep(0.8, 2.5, fwidth(lp.z * 18.0)))) : top ? mix(c * (1.0 + 0.15 * blot), bare, peel) : bare;
    } else if (m == 0) {                             // shingle: granules above, bare felt below
      float tab = abs(fract(lp.x * 3.0 + 0.5) - 0.5) / 3.0 * dim.x;
      c = edge ? c * 0.6 : top ? c * (1.0 + 0.7 * ns(q.xy * 230.0) + 0.35 * blot) * (lp.y < 0.05 ? mix(0.5, 1.0, smoothstep(0.003, 0.007 + fwidth(tab), tab)) : 0.85) : mix(c, vec3(0.16), 0.6) * (1.0 + 0.3 * blot);
    } else if (m == 4) c = mix(c, vec3(0.62, 0.60, 0.56), 0.6 * smoothstep(0.05, 0.2, blot)) * (1.0 + 0.5 * ns((q.xy + q.z) * 60.0));
    else if (m == 5) c = edge ? wood * (1.1 + 0.4 * ns(q.yz * 60.0)) : c * (1.0 + 0.8 * ns(vec2(q.x * 9.0, atan(n.z, n.y) * 4.0)) + 0.4 * blot);
    else if (m == 7) c *= 1.0 + 0.7 * ns((q.xy + q.z) * 40.0) + 0.5 * blot;
    else c *= (top ? 1.0 : 0.8) * (1.0 + 0.4 * blot + 0.3 * ns(q.xy * 50.0));
    float lam = dot(n, sunDir);
    lam = max(lam, -back * lam);                     // (the sun through a leaf)
    o0 = vec4(clamp(c, 0.0, 1.0) * (0.72 + 0.28 * n.z), max(lam, 0.0));
    o1 = vec4(length(rel) * s, 0.0, 0.0, 1.0);
    o2 = vec4(0.0);
  }`;
  // Which of the GPU's own small pieces (gdeb) are near: only the GPU knows, and 240 vertices for each of 12000 cost 0.6 ms a
  // frame, nearly all thrown away.  So first each near one in view writes its number at its own place in a small picture (the
  // nearest wins; the few others stay flat that frame), and the shapes are drawn for that picture's texels alone
  const PICK = { W: 64, H: 32 };
  const PICK_FS = `#version 300 es
  precision highp float;
  flat in float id; layout(location = 0) out vec4 o;
  void main() { o = vec4(id, 0.0, 0.0, 1.0); }`;
  function nearInit() {
    try {
      const W = NEAR.V * 2, H = NEAR.KINDS * 4;
      nearD.tex = gl.createTexture(); gl.bindTexture(gl.TEXTURE_2D, nearD.tex);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA32F, W, H, 0, gl.RGBA, gl.FLOAT, nearMeshes());
      texParams(gl.TEXTURE_2D, gl.NEAREST, gl.CLAMP_TO_EDGE); gl.bindTexture(gl.TEXTURE_2D, null);
      nearD.vao = gl.createVertexArray(); nearD.buf = gl.createBuffer();
      gl.bindVertexArray(nearD.vao); gl.bindBuffer(gl.ARRAY_BUFFER, nearD.buf);
      for (let i = 0; i < 5; i++) { gl.enableVertexAttribArray(3 + i); gl.vertexAttribPointer(3 + i, i < 4 ? 3 : 1, gl.FLOAT, false, 52, 12 * i); gl.vertexAttribDivisor(3 + i, 1); }
      nearD.ok = true;
    } catch (e) { console.warn('chase: debris close by stays plain boxes:', e.message); }
    gl.bindVertexArray(null);
  }
  // their two programs: compiled side by side with the clouds' (started first in init), waited for at its end
  const nearSources = () => [[NEAR_VS, NEAR_FS], [gdebVS('near'), NEAR_FS], [gdebVS('pick'), PICK_FS]];
  function nearStart() {                           // (prepare() has them under way already: taken from its pool)
    const [a, b, c] = nearSources().map(([v, f]) => { const h = boot.pool.get(v + f); boot.pool.delete(v + f); return h || programStart(v, f); });
    nearD.h = a; gdeb.h = [b, c];
  }
  function nearReady() {
    if (!nearD.ok) return;
    try { nearD.prog = programFinish(nearD.h); } catch (e) { nearD.ok = false; console.warn('chase: debris close by stays plain boxes:', e.message); }
    if (gdeb.ok) try {
      const [near, pick] = gdeb.h.map(programFinish);
      const t = gdeb.pickTex = gl.createTexture(), d = gl.createRenderbuffer();
      gl.bindTexture(gl.TEXTURE_2D, t); gl.texImage2D(gl.TEXTURE_2D, 0, gl.R32F, PICK.W, PICK.H, 0, gl.RED, gl.FLOAT, null); texParams(gl.TEXTURE_2D, gl.NEAREST, gl.CLAMP_TO_EDGE);
      gl.bindRenderbuffer(gl.RENDERBUFFER, d); gl.renderbufferStorage(gl.RENDERBUFFER, gl.DEPTH_COMPONENT24, PICK.W, PICK.H); gl.bindRenderbuffer(gl.RENDERBUFFER, null);
      gdeb.pickFbo = gl.createFramebuffer(); gl.bindFramebuffer(gl.FRAMEBUFFER, gdeb.pickFbo);
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, t, 0); gl.framebufferRenderbuffer(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.RENDERBUFFER, d);
      const st = gl.checkFramebufferStatus(gl.FRAMEBUFFER); gl.bindFramebuffer(gl.FRAMEBUFFER, null); gl.bindTexture(gl.TEXTURE_2D, null);
      if (st !== gl.FRAMEBUFFER_COMPLETE) throw new Error('no float target (' + st + ')');
      gdeb.pickProg = pick; gdeb.nearProg = near;
    } catch (e) { console.warn('chase: small debris close by stays flat:', e.message); }
    nearD.h = gdeb.h = null;
  }
  // a piece is near once its length over its distance passes this
  const nearBig = fov => NEAR.PX * 2 * Math.tan((fov || 1) / 2) / Math.max(1, gb.h || canvas.height);
  function nearUniforms(u, VP, eye, eyeM, unit) {
    const e = [...eye, 1];
    gl.uniform3f(u.eyeM, ...eyeM); gl.uniform4f(u.VPe, ...[0, 1, 2, 3].map(r => e.reduce((a, v, c) => a + VP[4 * c + r] * v, 0)));
    gl.activeTexture(gl.TEXTURE0 + unit); gl.bindTexture(gl.TEXTURE_2D, nearD.tex); gl.uniform1i(u.shapes, unit);
  }
  function nearDraw(G, VP, eye, sun, s, fov) {
    const u = nearD.prog.u, org = toBox(G, [debris.origin[0], debris.origin[1], 0]), eyeM = eye.map((v, i) => (v - org[i]) / s);
    // only those that may be: a little over the limit, which the two vertex shaders then hold to
    const I = debris.data, K = debris.look, lim = 0.81 * nearBig(fov) ** 2;
    let k = 0;
    for (let i = 0; i < debris.n; i++) {
      const m = 12 * i, x = I[m] - eyeM[0], y = I[m + 1] - eyeM[1], z = I[m + 2] - eyeM[2], L = Math.max(I[m + 6], I[m + 7]);
      if (L * L < lim * (x * x + y * y + z * z)) continue;
      if (13 * (k + 1) > nearD.pack.length) { const p = new Float32Array(2 * nearD.pack.length); p.set(nearD.pack); nearD.pack = p; }
      for (let j = 0; j < 12; j++) nearD.pack[13 * k + j] = I[m + j];
      nearD.pack[13 * k++ + 12] = K[i];
    }
    if (!k) return;
    gl.bindBuffer(gl.ARRAY_BUFFER, nearD.buf);
    if (nearD.cap < nearD.pack.length) { nearD.cap = nearD.pack.length; gl.bufferData(gl.ARRAY_BUFFER, nearD.cap * 4, gl.STREAM_DRAW); }
    gl.bufferSubData(gl.ARRAY_BUFFER, 0, nearD.pack, 0, 13 * k);
    gl.useProgram(nearD.prog); gl.disable(gl.CULL_FACE);
    gl.uniformMatrix4fv(u.VP, false, VP); gl.uniform3f(u.org, ...org); gl.uniform3f(u.eye, ...eye); gl.uniform3f(u.sunDir, ...sun);
    gl.uniform1f(u.s, s); gl.uniform1f(u.big, nearBig(fov));
    nearUniforms(u, VP, eye, eyeM, 1);
    gl.bindVertexArray(nearD.vao); gl.drawArraysInstanced(gl.TRIANGLES, 0, NEAR.V, k);
    gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_2D, null);
    gl.enable(gl.CULL_FACE);
  }
  // dust the model's wind raises (game.js dustView): soft brown puffs in a band over the ground round the eye,
  // blown with the wind, thinning with height, behind whatever is nearer (the geometry pass's distance)
  const DUST_VS = `#version 300 es
  uniform mat4 VP; uniform vec3 eye, right, upv, cameraM; uniform vec2 drift; uniform float s, t, cube, band, gz, k;
  out vec2 q; out float va; out float vd; out float soft;
  float h(float n) { return fract(sin(n) * 43758.5453); }
  void main() {
    float id = float(gl_InstanceID);
    vec3 r = vec3(h(id * 1.13 + 0.1), h(id * 2.71 + 0.3), h(id * 3.97 + 0.7));
    vec3 eyeM = cameraM;
    vec2 p0 = r.xy * cube + drift * (0.8 + 0.4 * h(id * 5.3)) + 3.0 * vec2(sin(t * 0.7 + id), cos(t * 0.5 + id * 1.3));
    vec2 rel = mod(p0 - eyeM.xy, cube) - 0.5 * cube;
    float z = gz + band * r.z * r.z + 1.0 * sin(t * 0.9 + id * 2.1);
    vec3 c = vec3(rel, z - eyeM.z);
    float size = 2.5 + 5.0 * h(id * 6.1);
    int vi = gl_VertexID;
    vec2 corner = vec2(vi == 1 || vi == 2 || vi == 4 ? 1.0 : -1.0, vi >= 2 && vi != 3 ? 1.0 : -1.0);
    vec3 w = eye + (c + (right * corner.x + upv * corner.y) * size) * s;
    gl_Position = VP * vec4(w, 1.0);
    q = corner;
    float d = length(c);
    vd = d * s; soft = 6.0 * s;
    float edge = smoothstep(0.5 * cube, 0.3 * cube, max(abs(rel.x), abs(rel.y)));
    va = k * edge * smoothstep(2.0, 8.0, d) * exp(-(z - gz) / (0.35 * band));
  }`;
  const DUST_FS = `#version 300 es
  precision highp float;
  in vec2 q; in float va; in float vd; in float soft;
  uniform sampler2D geoT; uniform vec2 res; uniform vec3 col;
  out vec4 frag;
  void main() {
    float g = abs(texture(geoT, gl_FragCoord.xy / res).r);
    float a = va * smoothstep(1.0, 0.0, length(q));
    if (g > 0.0) a *= smoothstep(0.0, soft, g - vd);     // (thins out into the ground and the walls, no edge cut there)
    if (a < 0.003) discard;
    frag = vec4(col, a * 0.35);
  }`;
  const MESH_VS = `#version 300 es
  layout(location = 0) in vec3 p; layout(location = 1) in vec3 n; layout(location = 2) in vec3 c;
  uniform mat4 VP; uniform mat3 R; uniform vec3 org; uniform float s;
  out vec3 wpos; out vec3 nw; out vec3 col;
  void main() { wpos = org + R * p * s; nw = R * n; col = c; gl_Position = VP * vec4(wpos, 1.0); }`;
  const MESH_FS = `#version 300 es
  precision highp float;
  in vec3 wpos; in vec3 nw; in vec3 col;
  uniform vec3 eye, sunDir;
  layout(location = 0) out vec4 o0; layout(location = 1) out vec4 o1; layout(location = 2) out vec4 o2;
  void main() {
    vec3 n = normalize(nw);
    float lam = max(dot(n, sunDir), 0.0);
    // a light (colour + 10: a lit window, a lamp, a canopy's lights): dark glass by day, its colour glowing at night
    bool em = col.r > 9.5;
    vec3 cc = em ? vec3(0.13, 0.15, 0.18) : col;
    // the sky's light on faces turned up, less on the sides and under (the cloud pass adds one flat ambient)
    vec3 c = cc * (0.72 + 0.28 * n.z);
    o0 = vec4(c, lam);
    o1 = vec4(length(wpos - eye), 0.0, 0.0, 1.0);
    o2 = em ? vec4(col - 10.0, 1.0) : vec4(0.0);
  }`;
  const DECAL_VS = `#version 300 es
  layout(location = 0) in vec3 p; layout(location = 1) in vec3 n; layout(location = 2) in vec2 uv;
  uniform mat4 VP; uniform mat3 R; uniform vec3 org; uniform float s;
  out vec3 wpos; out vec3 nw; out vec2 vuv;
  void main() { wpos = org + R * p * s; nw = R * n; vuv = uv; gl_Position = VP * vec4(wpos, 1.0); }`;
  const DECAL_FS = `#version 300 es
  precision highp float;
  in vec3 wpos; in vec3 nw; in vec2 vuv;
  uniform vec3 eye, sunDir; uniform sampler2D tex;
  layout(location = 0) out vec4 o0; layout(location = 1) out vec4 o1; layout(location = 2) out vec4 o2;
  void main() {
    if (vuv.x < 0.0 || vuv.x > 1.0 || vuv.y < 0.0 || vuv.y > 1.0) discard;
    vec4 t = texture(tex, vuv);
    if (t.a < 0.15) discard;
    vec3 n = normalize(nw);
    if (!gl_FrontFacing) n = -n;
    float lam = max(dot(n, sunDir), 0.0);
    o0 = vec4(t.rgb * (0.72 + 0.28 * n.z), lam);
    o1 = vec4(length(wpos - eye), 0.0, 0.0, 1.0);
    o2 = vec4(0.0);
  }`;

  // the mesonet probe cars (probes.js): each vertex its colour and class -- the paint (1-3: the player's colours), the
  // lights (4 head, 5 DRL, 6 tail, 7 brake, 8 turn, 9 reverse, 10 / 11 the light bar, 12 the radar screen: lit by
  // lit[class], glowing their colour at night, brighter lenses by day), the glass (13 windscreen, 14 privacy:
  // dithered to their opacity so the cabin shows, or left out from inside the car).  The class byte's high bits
  // (probes.js finish): the surface's finish for the experimental look (CAR_FS: 0 matte, 1 gloss, 2 satin, 3 chrome,
  // 4 bare metal, 5 tyre, 6 underbody, 7 glass not dithered).  lp, ln: the part's own position and normal (m), hz
  // the height over the ground (pz: the part's pivot's, up: the car's up)
  const CAR_VS = `#version 300 es
  layout(location = 0) in vec3 p; layout(location = 1) in vec3 n; layout(location = 2) in vec4 c;
  uniform mat4 VP; uniform mat3 R; uniform vec3 org; uniform float s; uniform vec3 paint[3]; uniform vec3 up; uniform float pz;
  out vec3 wpos; out vec3 nw; out vec3 col; out vec3 lp; out vec3 ln; out float hz; flat out int cls; flat out int mat;
  void main() {
    int raw = int(c.a * 255.0 + 0.5);
    cls = raw % 16; mat = raw / 16;
    col = cls >= 1 && cls <= 3 ? paint[cls - 1] : c.rgb;
    lp = p; ln = n; hz = pz + dot(R * p, up);
    wpos = org + R * p * s; nw = R * n; gl_Position = VP * vec4(wpos, 1.0);
  }`;
  // the cars made from code (carmesh.js, 9 floats a vertex): the class and finish carried in the red's whole part
  // (colour + 4 x (class + 16 x finish)), into the same CAR_FS
  const CARM_VS = `#version 300 es
  layout(location = 0) in vec3 p; layout(location = 1) in vec3 n; layout(location = 2) in vec3 c;
  uniform mat4 VP; uniform mat3 R; uniform vec3 org; uniform float s; uniform vec3 up; uniform float pz;
  out vec3 wpos; out vec3 nw; out vec3 col; out vec3 lp; out vec3 ln; out float hz; flat out int cls; flat out int mat;
  void main() {
    int raw = int(floor(c.r * 0.25));
    cls = raw % 16; mat = raw / 16;
    col = vec3(c.r - 4.0 * float(raw), c.g, c.b);
    lp = p; ln = n; hz = pz + dot(R * p, up);
    wpos = org + R * p * s; nw = R * n; gl_Position = VP * vec4(wpos, 1.0);
  }`;
  // gfx 0: the old look exactly.  gfx 1: the lighting pass has no specular, so the gloss is made here and stored as
  // albedo (the cloud pass multiplies it by the sky's light, so the reflections dim with the storm and the night by
  // themselves): a clear coat's Fresnel reflection of a storm sky, a sharp sun highlight, metal flake; the glass dark
  // and mirror-like; chrome the sky's bands; tyres matte with a sidewall; the underbody in its own shadow; water
  // beading on top and running down the sides in the rain.  A lit lens writes its colour into the light target with
  // alpha 0 (the lamp pools' convention: the cloud pass adds alb x light x 3, at any time of day, not only once the
  // lamps are on), bright enough for the bloom
  const CAR_FS = `#version 300 es
  precision highp float;
  in vec3 wpos; in vec3 nw; in vec3 col; in vec3 lp; in vec3 ln; in float hz; flat in int cls; flat in int mat;
  uniform vec3 eye, sunDir; uniform float lit[16]; uniform vec3 em[16]; uniform float glass;
  // gfx: the experimental look; wet the road's wetness, rain, flash a lightning flash's light, nightK (0 day, 1 night),
  // time (s: the water running), wr the wheel's radius (m)
  uniform float gfx, wet, rain, flash, nightK, time, wr;
  layout(location = 0) out vec4 o0; layout(location = 1) out vec4 o1; layout(location = 2) out vec4 o2;
  float hash3(vec3 q) { return fract(sin(dot(q, vec3(12.9898, 78.233, 37.719))) * 43758.5453); }
  // the storm's sky in a mirror (as albedo, against the ambient light): blue-grey overhead, paler at the horizon, the
  // dark ground under it; the sun's glow (su: how much it shows); a flash's blue-white
  vec3 skyRefl(vec3 r, float su) {
    vec3 c = mix(vec3(0.46, 0.50, 0.55), vec3(0.17, 0.21, 0.27), smoothstep(0.0, 0.6, r.z));
    c = mix(vec3(0.05, 0.05, 0.045), c, smoothstep(-0.1, 0.03, r.z));
    c += vec3(1.0, 0.82, 0.6) * pow(max(dot(r, sunDir), 0.0), 6.0) * 0.4 * su;
    return c + vec3(0.7, 0.8, 1.0) * flash * smoothstep(-0.1, 0.3, r.z);
  }
  void main() {
    if (cls == 13 || cls == 14) {
      float a = cls == 13 ? 0.42 : 0.78;
      vec2 q = floor(gl_FragCoord.xy);
      float h = fract(sin(dot(q, vec2(12.9898, 78.233))) * 43758.5453);
      if (glass < 0.5 || h > a) discard;
    }
    vec3 n = normalize(nw);
    if (!gl_FrontFacing) n = -n;
    float lam = max(dot(n, sunDir), 0.0);
    bool on = cls >= 4 && cls <= 12 && lit[cls] > 0.5;
    o1 = vec4(length(wpos - eye), 0.0, 0.0, 1.0);
    if (gfx < 0.5) {
      vec3 cc = on ? mix(col, em[cls], 0.75) * 1.4 : col;
      o0 = vec4(min(cc, vec3(1.0)) * (0.72 + 0.28 * n.z), lam);
      o2 = on ? vec4(em[cls], 1.0) : vec4(0.0);
      return;
    }
    bool paint = cls >= 1 && cls <= 3, lens = cls >= 4 && cls <= 12, isGlass = cls == 13 || cls == 14 || mat == 7;
    vec3 base = pow(col, vec3(2.2));
    // the finish: how much clear coat, how rough, how much metal
    float coat = 0.0, rough = 0.7, metal = 0.0;
    if (paint) { coat = 1.0; rough = 0.06; }
    else if (isGlass || lens) { coat = 1.0; rough = 0.02; }
    else if (mat == 1) { coat = 0.7; rough = 0.15; }
    else if (mat == 2) { coat = 0.3; rough = 0.45; }
    else if (mat == 3) { metal = 1.0; rough = 0.06; }
    else if (mat == 4) { metal = 0.6; rough = 0.4; }
    // the tyres: rubber, not black; on the sidewall a ring and raised lettering, on the tread its blocks (the wheel's
    // own axes: the axle along y), faded where a pixel covers several
    if (mat == 5) {
      base = vec3(0.03, 0.03, 0.032);
      if (wr > 0.0) {
        float rr = length(lp.xz) / wr, ang = atan(lp.z, lp.x), fw = 1.0 - smoothstep(0.5, 1.5, fwidth(rr) * 40.0);
        if (abs(ln.y) > 0.6) {
          float band = smoothstep(0.76, 0.78, rr) * smoothstep(0.88, 0.86, rr);
          float letters = step(0.45, hash3(vec3(floor(ang * 30.0), floor(rr * 40.0), 1.0)));
          base *= 1.0 + fw * (band * (0.5 + 1.5 * letters) + 0.8 * smoothstep(0.03, 0.0, abs(rr - 0.72)));
        } else {
          float groove = max(step(0.8, fract(ang * 7.64)), smoothstep(0.014, 0.006, abs(lp.y)));
          base *= 1.0 - 0.55 * groove * fw;
        }
      }
    }
    // the rain on it: beads on what faces up, water running down the sides (the part's own axes: they ride with the
    // car), on the smooth surfaces only; none under the car
    float wf = wet * (mat == 6 ? 0.3 : 1.0), wm = 0.0;
    vec3 wn = vec3(0.0);
    if (wet > 0.01 && hz > 0.25 && (coat > 0.2 || metal > 0.5)) {
      vec2 q = lp.xy * 30.0, cid = floor(q), d = fract(q) - 0.5;
      vec2 o = vec2(hash3(vec3(cid, 2.0)), hash3(vec3(cid, 3.0))) - 0.5;
      float hb = hash3(vec3(cid, 1.0)), r = 0.1 + 0.2 * hb;
      d -= o * 0.4;
      float bead = smoothstep(r, r * 0.55, length(d)) * step(0.3, hb) * smoothstep(0.35, 0.75, ln.z);
      float u = abs(ln.y) > abs(ln.x) ? lp.x : lp.y, hs = hash3(vec3(floor(u * 55.0), 4.0, 0.0));
      float g = fract(lp.z * 1.6 + time * (0.2 + 0.35 * hs) + hs * 13.0);
      float streak = smoothstep(0.45, 0.97, g) * smoothstep(0.42, 0.12, abs(fract(u * 55.0) - 0.5)) * step(0.55, hs)
                   * (1.0 - smoothstep(0.3, 0.7, abs(ln.z)));
      float fade = (1.0 - smoothstep(0.4, 1.2, length(fwidth(q)))) * smoothstep(0.0, 0.5, wet);
      wm = max(bead, streak) * fade;
      wn = vec3(d / r * bead * 0.8 * fade, 0.0);           // the bead's dome
    }
    // wet: the paint deeper, rough surfaces darker, all of it smoother under a film of water
    base *= mix(1.0, paint || isGlass || lens || metal > 0.5 ? 0.82 : 0.6, wf);
    rough = mix(rough, min(rough, 0.03), wf * 0.85);
    coat = max(coat, 0.55 * wf);
    if (wm > 0.0) { n = normalize(n + wn); coat = max(coat, wm); rough = mix(rough, 0.02, wm); }
    vec3 V = normalize(eye - wpos), r = reflect(-V, n);
    float ndv = max(dot(n, V), 0.0), F = 0.04 + 0.96 * pow(1.0 - ndv, 5.0);
    float su = smoothstep(0.0, 0.12, sunDir.z) * (1.0 - 0.65 * rain);
    vec3 env = mix(skyRefl(r, su), vec3(0.24, 0.27, 0.31), rough);       // rough: the sky blurred
    // under the car (low, facing down): in its own shadow, the dark road a hand's width below
    float ao = mix(0.35, 1.0, smoothstep(0.08, 0.6, hz)) * mix(0.6, 1.0, smoothstep(-0.7, 0.1, n.z));
    float k = coat * (isGlass ? max(F, 0.12) : F) * (1.0 - 0.6 * rough) + 0.3 * wm;
    vec3 diff = base * (0.72 + 0.28 * n.z) * (1.0 - metal);
    vec3 alb = (diff * (1.0 - k) + env * k * 1.8 + base * env * metal * 2.2) * ao;
    // metal flake: a sparkle in the paint, brightest toward the sun (gone where a pixel covers many)
    if (paint) {
      vec3 fq = lp * 300.0;
      float fl = step(0.92, hash3(floor(fq))) * (1.0 - smoothstep(0.3, 1.0, length(fwidth(fq))));
      alb += base * fl * (0.25 + 1.5 * pow(max(dot(r, sunDir), 0.0), 12.0) * su);
    }
    // the sun's highlight: white albedo, full sun factor (the cloud pass's shadow takes it away under the cloud)
    float hl = pow(max(dot(r, sunDir), 0.0), min(2.0 / max(rough * rough, 0.0005), 3000.0)) * su * max(coat, metal) * (1.0 - rough) * ao;
    alb += vec3(1.0, 0.95, 0.85) * hl * 0.9;
    float a = max(lam * (1.0 - 0.7 * k), hl);
    o2 = vec4(0.0);
    if (on) {
      // a lit lens: its glow colour at full strength, a little less at night (the eye's adapted: the cloud pass's
      // expo), more in the rain; the DRL and the radar screen dimmer
      vec3 e = em[cls];
      float m = max(max(e.r, e.g), e.b);
      if (m > 0.01) {
        vec3 ec = e / m;
        float gk = (cls == 12 ? 0.25 : cls == 5 ? 0.6 : 1.0) * mix(1.0, 0.45, nightK) * (1.0 + 0.3 * rain);
        alb = mix(alb, ec, 0.9);
        o2 = vec4(min(ec * gk, vec3(1.0)), 0.0);
      }
    }
    o0 = vec4(pow(clamp(alb, 0.0, 1.0), vec3(1.0 / 2.2)), a);
  }`;
  let carmProg = null;                                 // CARM_VS + CAR_FS (null: the cars made from code as meshes)
  // the cars' look this frame (frame(): CAR_FS's gfx, wet, rain, flash, nightK)
  let carLook = { gfx: 0, wet: 0, rain: 0, flash: 0, nightK: 0 };
  // CAR_FS's uniforms for the frame, on the program in use
  function carUniforms(u, VP, eye, sun, s) {
    gl.uniformMatrix4fv(u.VP, false, VP); gl.uniform3f(u.eye, ...eye); gl.uniform3f(u.sunDir, ...sun); gl.uniform1f(u.s, s);
    const k = carLook;
    gl.uniform1f(u.gfx, k.gfx); gl.uniform1f(u.wet, k.wet); gl.uniform1f(u.rain, k.rain); gl.uniform1f(u.flash, k.flash);
    gl.uniform1f(u.nightK, k.nightK); gl.uniform1f(u.time, performance.now() / 1000 % 3600);
  }
  // the code cars' lights (carmesh.js classes): their glow colours; on (experimental look only) the head and tail
  // lights at night and in heavy rain, as people drive
  const CARM_EM = new Float32Array(48);
  [[4, [1, 0.95, 0.85]], [5, [0.9, 0.95, 1]], [6, [1, 0.05, 0.02]], [7, [1, 0.03, 0.01]], [8, [1, 0.5, 0.05]], [9, [1, 1, 1]],
   [10, [1, 0.45, 0.05]], [11, [1, 0.45, 0.05]]].forEach(([i, c]) => CARM_EM.set(c, i * 3));
  const carmLit = new Float32Array(16);

  // The rain and snow falling round the camera (setPrecip's amounts): drops and flakes fixed in the world, falling
  // and blown with the model's wind at the car, in a cube of side `cube` m that wraps round the eye.  Each is a
  // quad drawn from the vertex id: a rain drop is a streak along its motion past the camera during `expo` s (what
  // the eye smears it to), a flake a soft dot.  Behind the roads, buildings, trees and cars (the geometry pass's
  // distance), faded at the cube's edge and right at the eye.
  const PRECIP_VS = `#version 300 es
  uniform mat4 VP; uniform vec3 eye; uniform float s, t, cube, snow, hail, minD, expo, focal;
  uniform vec3 camV, wind, cameraM; uniform vec2 drift; uniform vec2 res;
  out float va; out vec2 vq; out float vd; flat out float vkind;
  float h(float n) { return fract(sin(n) * 43758.5453); }
  void main() {
    float id = float(gl_InstanceID);
    int c = gl_VertexID;
    vec3 r = vec3(h(id * 1.13 + 0.1), h(id * 2.71 + 0.3), h(id * 3.97 + 0.7));
    float pRoll = h(id * 7.31 + 0.9);
    // 20% of the original 0.35 hail particle fraction -> 0.07 max fraction
    bool hl = pRoll < hail * 0.07;
    bool sn = !hl && pRoll < snow;
    // Skewed hailstone size distribution: lots of small pea/marble stones (6-14 mm), medium quarter/walnut stones,
    // and occasional large golf-ball to baseball stones (40-70 mm) in intense hail cores
    float szRand = h(id * 9.17 + 0.4);
    float szCurve = mix(r.z * r.z, pow(szRand, 3.2), 0.65);
    float szFrac = clamp(szCurve * (0.45 + 0.75 * hail), 0.0, 1.0);
    // (its fall and drift, x the time since the rain began, from its own draw alone: with the intensity in them every
    // stone shot off as the hail came on or let up)
    float szFall = clamp(szCurve * 0.9, 0.0, 1.0);
    float fall = hl ? 11.0 + 24.0 * sqrt(szFall) : sn ? 0.9 + 0.7 * r.x : 6.5 + 3.0 * r.y;
    float carry = hl ? mix(0.75, 0.35, szFall) : sn ? 1.0 : 0.9;
    vec3 vel = vec3(wind.xy * carry, -fall);
    vec3 p0 = r * cube + vec3(drift * carry, -fall * t);
    if (sn) p0.xy += 0.35 * vec2(sin(t * (1.1 + r.z) + id), cos(t * (0.8 + r.x) + id * 1.7));
    vec3 eyeM = cameraM;
    vec3 rel = mod(p0 - eyeM, cube) - 0.5 * cube;
    float d = length(rel);
    vec3 dv = (vel - camV) * (sn ? 0.0 : hl ? expo * (0.14 + 0.14 * (1.0 - szFrac)) : expo);
    vec4 c0 = VP * vec4(eye + rel * s, 1.0), c1 = VP * vec4(eye + (rel - dv) * s, 1.0);
    if (c0.w < 0.3 * s || c1.w < 0.3 * s || d < minD) { gl_Position = vec4(2.0, 2.0, 2.0, 1.0); va = 0.0; return; }
    vec2 a = c0.xy / c0.w * res * 0.5, b = c1.xy / c1.w * res * 0.5;
    vec2 dir = b - a; float L = length(dir);
    dir = L > 0.01 ? dir / L : vec2(0.0, 1.0);
    vec2 nrm = vec2(-dir.y, dir.x);
    // Physical diameter from 6 mm (pea) to 68 mm (baseball) + screen-space min size that preserves size variation
    float stoneM = 0.006 + 0.062 * szFrac;
    float px = (hl ? stoneM : sn ? 0.007 : 0.0016) * s * focal / max(c0.w, 1e-6);
    float minPx = hl ? (0.95 + 3.2 * szFrac) : sn ? 1.4 : 0.9;
    float wpx = max(px, minPx);
    float cover = clamp(px / wpx, hl ? (0.55 + 0.4 * szFrac) : sn ? 0.45 : 0.7, 1.0);
    int corner[6] = int[6](0, 1, 2, 2, 1, 3);
    int k = corner[c];
    float e = float(k / 2), side = float(k % 2) * 2.0 - 1.0;
    vec2 P = mix(a, b, e) + nrm * side * wpx + dir * (e * 2.0 - 1.0) * (sn || hl ? wpx : 0.5);
    float w = mix(c0.w, c1.w, e);
    gl_Position = vec4(P / (res * 0.5) * w, mix(c0.z, c1.z, e), w);
    vq = vec2(e * 2.0 - 1.0, side);
    // Each end of a streak has its own eye distance. Interpolate it in
    // perspective so the tail can pass behind geometry before the head.
    vd = length(rel - e * dv) * s; vkind = hl ? 2.0 + szFrac : sn ? 1.0 : 0.0;
    float edge = 1.0 - smoothstep(0.32 * cube, 0.5 * cube, max(abs(rel.x), max(abs(rel.y), abs(rel.z))));
    // Fade rain passing close to the lens before it spans the screen.
    if (!sn && !hl) {
      edge *= smoothstep(0.3, 1.15, min(c0.w, c1.w) / s);
      edge *= 1.0 - smoothstep(0.09, 0.24, L / res.y);
    }
    va = edge * smoothstep(minD, minD + 0.6, d) * cover * (hl ? 0.92 : sn ? 0.9 : 0.5 * clamp(2.5 / max(L, 1.0) + 0.55, 0.45, 1.0));
  }`;
  const PRECIP_FS = `#version 300 es
  precision highp float;
  in float va; in vec2 vq; in float vd; flat in float vkind;
  uniform sampler2D geoT; uniform vec2 res; uniform vec3 col;
  out vec4 frag;
  void main() {
    float g = abs(texture(geoT, gl_FragCoord.xy / res).r);
    if (g > 0.0 && g < vd) discard;
    float r = length(vq);
    float a = vkind > 1.5 ? va * (1.0 - smoothstep(0.42, 1.0, r))
            : vkind > 0.5 ? va * (1.0 - smoothstep(0.25, 1.0, r))
            : va * (1.0 - abs(vq.y)) * (1.0 - smoothstep(0.6, 1.0, abs(vq.x)));
    if (a < 0.004) discard;
    vec3 c = vkind > 1.5 ? mix(col * 1.35, vec3(0.92, 0.95, 1.0), 0.55) * (1.12 - 0.35 * r * r)
           : col * (vkind > 0.5 ? 1.15 : 1.0);
    frag = vec4(c, a);
  }`;

  // the trees (scenery.js): a hexagonal trunk and a lumpy low-poly crown, one instance per tree
  const TREE_VS = `#version 300 es
  layout(location = 0) in vec3 p; layout(location = 1) in vec3 n; layout(location = 2) in float part;
  layout(location = 3) in vec4 a; layout(location = 4) in vec2 b;
  uniform mat4 VP; uniform vec3 org; uniform float s;
  // the wind in the trees: uWind (the model's u, v m/s at the camera, its gust factor), uTime s.  A tree leans
  // downwind (bend ~ W^2: 1 % of its height at 10 m/s, 10 % at 30, 40 % at 60), sways and shivers about it, more in
  // the gusts.
  uniform vec3 uWind; uniform float uTime;
  out vec3 wpos; out vec3 nw; out vec3 col;
  vec2 swayAt(vec2 xy, float h, float f, float sd) {
    vec2 w = uWind.xy; float W = length(w);
    if (W < 0.3) return vec2(0.0);
    vec2 dir = w / W;
    float lean = min(0.00011 * W * W, 0.42), fr = 0.35 + 0.012 * W;
    float osc = sin(uTime * 6.2832 * fr + sd * 40.0) * (0.25 + 0.35 * clamp((W - 15.0) / 40.0, 0.0, 1.0));
    float gust = (uWind.z - 1.0) * max(0.0, sin(uTime * 0.9 + xy.x * 0.01) * sin(uTime * 2.3 + xy.y * 0.013 + 1.0));
    vec2 perp = vec2(-dir.y, dir.x) * sin(uTime * 6.2832 * 2.7 * fr + sd * 17.0) * 0.12 * lean;
    return (dir * lean * (1.0 + 0.6 * gust) * (1.0 + osc) + perp) * h * f * f;
  }
  void main() {
    float h = a.w, cr = b.x, sd = b.y;
    vec3 local, nn;
    if (part < 0.5) {
      float tr = 0.12 + h * 0.018;
      local = vec3(p.xy * tr, p.z * (h - cr * 1.1));
      nn = n; col = vec3(0.42, 0.35, 0.29);
    } else {
      float lump = 1.0 + 0.2 * sin(p.x * 3.1 + sd * 40.0) * sin(p.y * 2.7 + sd * 17.0) + 0.14 * sin(p.z * 4.3 + sd * 9.0);
      vec3 sc = vec3(cr, cr * (0.85 + 0.3 * fract(sd * 3.7)), cr * (0.8 + 0.45 * fract(sd * 7.3)));
      local = vec3(0.0, 0.0, h - sc.z) + p * sc * lump;
      nn = normalize(n / sc);
      col = mix(vec3(0.34, 0.43, 0.23), vec3(0.50, 0.55, 0.32), fract(sd * 13.7)) * (0.82 + 0.22 * p.z);
    }
    float c = cos(sd * 31.0), si = sin(sd * 31.0);
    mat2 rot = mat2(c, si, -si, c);
    local.xy = rot * local.xy; nn.xy = rot * nn.xy;
    nw = nn;
    vec2 sw = swayAt(a.xy, h, clamp(local.z / max(h, 0.5), 0.0, 1.2), sd);
    local.xy += sw; local.z -= 0.5 * dot(sw, sw) / max(h, 0.5);
    wpos = org + (a.xyz + local) * s;
    gl_Position = VP * vec4(wpos, 1.0);
  }`;
  function treeMesh() {
    const V = [];
    const P = (x, y, z, nx, ny, nz, part) => V.push(x, y, z, nx, ny, nz, part);
    for (let i = 0; i < 6; i++) {                     // the trunk: a hexagonal prism, radius 1, 0..1 high
      const a0 = i * Math.PI / 3, a1 = (i + 1) * Math.PI / 3, am = (a0 + a1) / 2;
      const q = [[Math.cos(a0), Math.sin(a0), 0], [Math.cos(a1), Math.sin(a1), 0], [Math.cos(a1), Math.sin(a1), 1], [Math.cos(a0), Math.sin(a0), 1]];
      for (const k of [0, 1, 2, 0, 2, 3]) P(...q[k], Math.cos(am), Math.sin(am), 0, 0);
    }
    // the crown: an icosahedron, each face split in four, pushed out to the sphere
    const t = (1 + Math.sqrt(5)) / 2;
    let vs = [[-1, t, 0], [1, t, 0], [-1, -t, 0], [1, -t, 0], [0, -1, t], [0, 1, t], [0, -1, -t], [0, 1, -t], [t, 0, -1], [t, 0, 1], [-t, 0, -1], [-t, 0, 1]];
    const fs = [[0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11], [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8],
                [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9], [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1]];
    const nrm = v => { const l = Math.hypot(...v); return v.map(x => x / l); };
    vs = vs.map(nrm);
    for (const [a, b, c] of fs) {
      const A = vs[a], B = vs[b], C = vs[c];
      const ab = nrm(A.map((x, i) => x + B[i])), bc = nrm(B.map((x, i) => x + C[i])), ca = nrm(C.map((x, i) => x + A[i]));
      for (const tri of [[A, ab, ca], [ab, B, bc], [ca, bc, C], [ab, bc, ca]]) for (const v of tri) P(v[0], v[1], v[2], v[0], v[1], v[2], 1);
    }
    const near = V.length / 7;
    // far away: the plain icosahedron, no trunk
    for (const f of fs) for (const k of f) P(...vs[k], ...vs[k], 1);
    return { data: new Float32Array(V), near, far: V.length / 7 - near };
  }

  // The model's own cloud, alive: its small detail (volume.js's erosion and lumps) carried with the storm (drift m/s
  // over the model's time flowT s).  The cloud's shape is the model's (the volume, carried along its own 3-D wind
  // between snapshots by the blend: MIX_FS).
  // the clear distance (occUpdate): B voxels a block's side, R blocks the farthest told
  const OCC = { B: 4, R: 12 };
  const FLOW_GLSL = `
  uniform float flowT; uniform vec2 drift;                     // (flowT: the model time mod 20 s, for the 4 s phases)
  // Where the storm has carried the detail (drift x the model time), as each lookup needs it: turned, over its own repeat, mod 1
  // (0 the warp, 1..3 the octaves, 4 the rain; 5, 6 the phases of the bend).  Worked out in double precision: km from the start of the run in
  // shader floats moved in half-metre jerks after three days.
  uniform vec3 flowO[7];
  // k: the detail's coordinates (km), carried with the storm
  vec3 flowK(vec3 p) { return p * toKm; }                      // (km from the box middle; the rest is in flowO)
  // the detail's scale where media() is reading (km): the cell of the finest grid there -- a nest's own, not the
  // box's, or the box's coarse cell would shift and erode a 37 m nest's funnel (100-200 m wide) into nothing
  // and how much of it (the Detail slider's): it fades out on grids under ~150 m, which resolve the cloud's real
  // structure -- made-up erosion and lumps there would break the model's own funnel and wall cloud into nothing
  float gDkm = 1.0, gDet = 0.0, sampledCell = 0.0;
  // The view march diverges across pixels. Implicit noise mip derivatives there can
  // choose a different octave on either side of a ray quad. Use a common footprint
  // for the view and its relief probes. Rotate only subgrid noise, never model data.
  float detailLod = 0.0;
  uniform vec4 dnT;
  int gMode = 2;                                               // media()'s mode, for shapeDetail
  uniform float dnFloor;                                       // the parts of the cloud's shape, 1 on, 0 as in 3.4.9
  float gStepKm = 0.34;                                        // the ray's own step (main)
  const mat3 noiseBasis = mat3(2.0, -2.0, 1.0, 1.0, 2.0, 2.0, -2.0, -1.0, 2.0) / 3.0;
  // a nest's share of the detail's scale at p: 1 in its middle, down to 0 over its outer 30 % (and its top 15 %) --
  // far wider than its data's own blend (insW, 8 %): the look changes with the scale, and over a narrow band that
  // change showed as a hard line at the nest's edge
  // (detBox: the nest's place gliding over the blend, not insBox: a nest that is recentred on its tornado, a
  // few cells every so often, moved the cloud base kilometres off in one frame)
  float insWd(vec3 p, int i) {
    vec4 b = detBox[i];
    vec3 u = vec3((p.x - b.x) / (b.z - b.x), (p.y - b.y) / (b.w - b.y), p.z / insTop[i]);
    if (any(lessThan(u, vec3(0.0))) || any(greaterThan(u, vec3(1.0)))) return 0.0;
    vec2 e = min(u.xy, 1.0 - u.xy);
    return smoothstep(0.0, 1.0, clamp(min(min(e.x, e.y) / 0.3, (1.0 - u.z) / 0.15), 0.0, 1.0));
  }
  // the grid's cell at box point p (box units): the box's, each nest's blended in over it (log), coarsest to finest
  // (the insets come finest first), so nests inside nests go over smoothly too
#define FAINT
  // (3.4.11) what the detail goes by: x the cell (km), y how much of it, z of its warp -- the box's (detG0), each nest's (detG, w: how
  // far a nest has come in) blended over it.  From the blended cell itself they fell from all to nothing between 250 and 100 m: over a
  // 56 m nest that is a sixth of the way in, an edge in the cloud base
  uniform vec3 detG0; uniform vec4 detG[4]; uniform float nestEase;
  // The box's points come closer together too when the first zoom appears (1 km to 500 m), and its warp's waves with them.  Over that
  // blend the old warp goes over into the new: regrid.x the new one's share (1: no such blend, no second read), y the old detailKm,
  // z the rain bands' strength, w their detailKm (they fade out at the old scale and in at the new); flowW, cellWas: the old warp's
  // offset and cell; reachCell the larger cell, for the clear distances
  uniform vec4 regrid; uniform vec3 flowW, cellWas, reachCell;
  vec3 gDetG = vec3(0.0);
  float cellIn(float lc, vec3 p, int i, float n) {
    float w = insWd(p, i);
    gDetG = mix(gDetG, detG[i].xyz, min(1.25 * w, 1.0) * detG[i].w);     // (all of it from where a 56 m nest had it: no more noise to read)
    return mix(lc, log((insBox[i].z - insBox[i].x) / n), w);
  }
  float cellAt(vec3 p) {
    float lc = log(size.x * texel.x);
    gDetG = detG0;
    if (insN > 3) lc = cellIn(lc, p, 3, float(textureSize(ins3, 0).x));
    if (insN > 2) lc = cellIn(lc, p, 2, float(textureSize(ins2, 0).x));
    if (insN > 1) lc = cellIn(lc, p, 1, float(textureSize(ins1, 0).x));
    if (insN > 0) lc = cellIn(lc, p, 0, float(textureSize(ins0, 0).x));
    float c = exp(lc);
    if (nestEase < 0.5) gDetG = vec3(c * toKm.x, smoothstep(0.1, 0.25, c * toKm.x), smoothstep(0.12, 0.35, c * toKm.x));
    return c;
  }
  float cellFrom(vec3 p, float box) {
    float lc = log(box);
    if (insN > 3) lc = mix(lc, log((insBox[3].z - insBox[3].x) / float(textureSize(ins3, 0).x)), insWd(p, 3));
    if (insN > 2) lc = mix(lc, log((insBox[2].z - insBox[2].x) / float(textureSize(ins2, 0).x)), insWd(p, 2));
    if (insN > 1) lc = mix(lc, log((insBox[1].z - insBox[1].x) / float(textureSize(ins1, 0).x)), insWd(p, 1));
    if (insN > 0) lc = mix(lc, log((insBox[0].z - insBox[0].x) / float(textureSize(ins0, 0).x)), insWd(p, 0));
    return exp(lc);
  }
  // the view's march step at p: in a nest at most k of its cell (the box's own step is ~1/420 of the box, ~340 m
  // over chase's 100 km, which steps over a 200 m funnel), else dt.  Only the tornado's own nests (cells under
  // 100-200 m, faded in between), and a little coarser far off: at most 2x, from 6 km (a 150 m funnel 7 km off
  // is still ~20 pixels wide -- the old growth, 5x there, stepped right over it)
  // (3.4.10) the box's step in cloud d km from the eye, km: short near by, where a pixel is metres wide and the subgrid detail
  // has as fine waves (shapeDetail goes by gStepKm), up to the march's own (base) from ~12 km.  Smooth in d
  uniform vec4 nearStep;                                       // km at the eye, km more a km; the growth a step at most; halvings
  // The step really taken grows from there where it shows little: up to marchK.x of the light left a step, marchK.y km at most.
  // marchK.z: a sample that adds less takes the light of the one before it (every other one); w: the rest of the light left is
  // given to the last sample.  marchJ: x the light left from which steps may grow, y the spacing's spread, z the nests' steps
  // deep inside, times; w the stride in clear air beside cloud, steps
  uniform vec4 marchK, marchJ;
  // the look ahead: the light left a step may take there (0: off), its shortest step x gFineKm; z: in clear air beside cloud, the
  // longest step x gFineKm (600 m ones met a wisp in one pixel and missed it in the next: dots, however short the steps in cloud)
  uniform vec3 marchA;
  float gRef = 1.0;                                            // (cloudOff 'ref': a quarter)
  // (the shortest step d km off; one as long as the box's own, 340 m, crossed a dense cloud's whole lit skin from a random start: grain)
  float gFineKm = 1.0;
  float stepKmAt(float d, float base) { return quality > 0 && nearStep.x > 0.0 ? min(base, nearStep.x + nearStep.y * d) : base; }
  uniform float nestStep;                                      // x the cell (0: off): the Settings' quality
  float stepForCell(vec3 p, float dt, float k, float cell) {
    if (insN == 0 || nestStep <= 0.0) return dt;
    float fade = smoothstep(0.1, 0.2, cell * toKm.x);
    if (fade >= 1.0) return dt;
    float dk = length((p - eye) * toKm);
    return mix(min(dt, cell * k * nestStep * clamp(dk / 6.0, 1.0, 2.0)), dt, fade);
  }
  float nestDt(vec3 p, float dt, float k) {
    return insN > 0 ? stepForCell(p, dt, k, cellAt(p)) : dt;
  }
  // How far the ray may go on from p (in t) before it can meet x: anything at all, y: cloud (rain and dust passed
  // over), from the blue and alpha channels of the grids shown (occUpdate: the distances in 4-voxel blocks, every
  // read media() can make counted in).  Lower bounds, never past where a grid it has not asked starts to show.
  vec2 clearRun(vec2 code, vec3 p, vec3 inv, vec3 span, ivec3 n) {
    vec3 hop = ${OCC.B}.0 * span / vec3(n) * abs(inv);
    return max(code * 255.0 - 1.02, vec2(0.0)) * min(hop.x, min(hop.y, hop.z));
  }
  vec2 clearAhead(vec3 p, vec3 rd) {
    vec3 inv = 1.0 / mix(rd, vec3(1e-6), lessThan(abs(rd), vec3(1e-6)));
    vec3 reach = 0.825 * detail * reachCell * size;               // media()'s domain warp at its most
    vec2 run = vec2(1e9);
    for (int i = 0; i < 4; i++) {                             // finest first
      if (i >= insN) break;
      vec3 lo = vec3(insBox[i].xy, 0.0), hi = vec3(insBox[i].zw, insTop[i]), sp = hi - lo;
      vec3 a = (lo - reach - p) * inv, b = (hi + reach - p) * inv, mn = min(a, b), mx = max(a, b);
      float ta = max(mn.x, max(mn.y, mn.z)), tb = min(mx.x, min(mx.y, mx.z));
      if (tb <= 0.0 || ta >= tb) continue;
      if (ta > 0.0) { run = min(run, vec2(ta)); continue; }         // not in it yet: as far as its edge
      vec3 u = (p - lo) / sp;
      if (i == 0) run = min(run, clearRun(textureLod(ins0, u, 0.0).ba, p, inv, sp, textureSize(ins0, 0)));
      else if (i == 1) run = min(run, clearRun(textureLod(ins1, u, 0.0).ba, p, inv, sp, textureSize(ins1, 0)));
      else if (i == 2) run = min(run, clearRun(textureLod(ins2, u, 0.0).ba, p, inv, sp, textureSize(ins2, 0)));
      else run = min(run, clearRun(textureLod(ins3, u, 0.0).ba, p, inv, sp, textureSize(ins3, 0)));
      if (run.y <= 0.0) return vec2(0.0);
      // deep in it nothing coarser shows (insW 1): up to where that ends
      vec4 wa = winK < 1.0 ? winA[i] : winB[i], wb = winB[i];
      vec2 fa = 0.2 * (wa.zw - wa.xy), fb = 0.2 * (wb.zw - wb.xy);
      vec3 li = vec3(max(wa.xy + fa, wb.xy + fb) + reach.xy, -1.0), hd = vec3(min(wa.zw - fa, wb.zw - fb), 0.8 * insTop[i]) - reach;
      if (all(greaterThan(p, li)) && all(lessThan(p, hd))) {
        vec3 e = max((li - p) * inv, (hd - p) * inv);
        return min(run, vec2(min(e.x, min(e.y, e.z))));
      }
    }
    vec3 u = vec3(p.xy / size.xy + 0.5, p.z / size.z);
    return min(run, clearRun(textureLod(vol, u, 0.0).ba, p, inv, size, textureSize(vol, 0)));
  }
  const mat3 noiseBasis2 = mat3(6.0, 3.0, 2.0, -2.0, 6.0, -3.0, -3.0, 2.0, 6.0) / 7.0;
  // (3.4.11) The cloud base of each column (basePut; unit 2's green, beside the ground): 200 x its height (km over the model's zero),
  // whole, plus how strong its relief is, 0-1.  Two in one number, so four plain reads and not the sampler's own blend: a third and
  // fourth channel slowed every read of the ground.  baseK: x the relief in its shade, w km: no base reaches higher (0: off)
  uniform vec4 baseK;
  float baseSee(vec3 p) {
    float z = p.z * toKm.z;
    if (z > baseK.w) return 0.0;
    ivec2 n = textureSize(gnd, 0);
    vec2 u = (p.xy / size.xy + 0.5) * vec2(n) - 0.5, f = fract(u), a = vec2(0.0);
    for (int i = 0; i < 4; i++) {
      ivec2 o = ivec2(i & 1, i >> 1);
      float g = texelFetch(gnd, clamp(ivec2(floor(u)) + o, ivec2(0), n - 1), 0).g, w = fract(g) * (o.x == 1 ? f.x : 1.0 - f.x) * (o.y == 1 ? f.y : 1.0 - f.y);
      a += w * vec2(1.0, floor(g) / 200.0);
    }
    z -= a.y / max(a.x, 1e-5);
    return 1.6 * baseK.x * a.x * (1.0 - smoothstep(0.5, 1.2, z)) * smoothstep(-1.0, -0.5, z);
  }
  const float dnWarp = 1.5;
  vec3 gWv = vec3(0.0), gWo = vec3(0.0);
  float gWarp = 0.0;                                           // the warp's first channel, for the lookups below
  // The share of the grid cell's mean cloud water that is at this very point.  The volume holds means over a cell;
  // within one real cloud is uneven, most where the model's own water falls off fast (gGrad: an edge), little inside a
  // deck or a core.  A log-normal share of mean 1: lumps and gaps, but as much cloud as the model has.
  // Three fixed octaves (repeats 7.6, 2.3, 0.71 km, turned against each other; longest waves a fifth of that).  Each
  // shows only as far as the grid does not hold it itself and the step or the pixel can follow it (least, km).
  float subgridShare(vec3 k, vec3 p, float code) {
    float cell = gDetG.x, amt = detail / 0.7 * gDetG.y, zk = p.z * toKm.z;
    if (amt <= 0.0) return 1.0;                                // (none in a tornado's own nests: the model draws those itself)
    float least = max(insN > 0 ? stepForCell(p, gStepKm / toKm.x, 0.6, sampledCell) * toKm.x : gStepKm, 0.004 * length((p - eye) * toKm));
    float gr = gGrad * cell / (size.x * texel.x * toKm.x);     // codes a cell of the grid here
    float edge = smoothstep(4.0, 34.0, gr), a = amt * mix(0.30 * (1.0 - smoothstep(105.0, 125.0, code)), dnT.x, edge);
    if (a < 0.02 && code > 105.0) return 1.0;                  // (over 10 per km: opaque within a step)
    float fib = smoothstep(6.0, 9.0, zk) * (1.0 - 0.6 * edge);
    // The octaves are read along bent lines (waves of 27 and 10 km, up to ~2 km aside, fixed to the storm): straight
    // ones showed the noise's own repeat every 7.6 km over a 100 km deck.
    vec3 kw = k + gWarp * vec3(1.9, -1.3, 0.8) + 1.8 * sin(0.23 * k.yzx + flowO[5]) + 0.4 * sin(0.61 * k.zxy + flowO[6]);
    float lod = log2(least * dnT.z);
    vec2 v;
    float z = 0.0, w = 4.5 * (1.0 - smoothstep(3.0, 6.5, 1.52 / cell));
    if (w > 0.0) {
      v = textureLod(noiseTex, noiseBasis * kw / 7.6 + flowO[1], max(0.0, lod + 3.07)).ba - 0.5;
      z = w * mix(v.x, v.y, fib);
    }
    // (the light's probes stand 0.65 cells either side: the finer octaves would only be noise to them)
    w = gMode == 1 ? 0.0 : 5.0 * dnT.w * (1.0 - smoothstep(3.0, 6.5, 0.46 / cell)) * smoothstep(0.35, 1.0, 0.46 / least);
    if (w > 0.0) {
      v = textureLod(noiseTex, noiseBasis2 * kw / 2.3 + flowO[2], max(0.0, lod + 4.8)).ba - 0.5;
      z += w * mix(v.x, v.y, fib);
    }
    w = gMode == 1 ? 0.0 : smoothstep(0.35, 1.0, 0.142 / least);
    if (w > 0.0) z += 3.5 * w * (textureLod(noiseTex, noiseBasis * k.zxy / 0.71 + flowO[3], max(0.0, lod + 6.49)).b - 0.5);
    z = clamp(z, -2.5, 2.5);
    // A real edge is metres wide, the volume's a cell or two of ever thinner cloud.  r: 0 at its outer end, 1/2 a cell
    // in, 1 where nothing changes, however thin or thick the cloud: cut it there, along a line the same noise makes ragged
    // (next to no water: the codes are logarithmic).
    // Only as sharp as the ray's steps can follow: shorter steps, a sharper edge.
    float r = code / (code + gr + 1.0), soft = clamp(dnT.z * 0.8 * least / cell, 0.05, 0.3);
    // (at that outer end the lumps gather up no water: a haze of 0.01 g/kg stood over the towers as opaque wisps)
    a *= mix(1.0, smoothstep(0.3, 0.6, r), edge);
    return exp(a * z - 0.5 * a * a) * mix(1.0, smoothstep(dnT.y - soft, dnT.y + soft, r + 0.11 * z), min(amt, 1.0));
  }
  // the lumps of subgridShare's two larger octaves at p (the second at 0.6: in full it was grain) against those 0.3 km toward up
  float baseLump(vec3 p, vec3 up) {
    float cell = gDetG.x, least = max(gStepKm, 0.004 * length((p - eye) * toKm)), lod = log2(least * dnT.z);
    vec3 k = flowK(p), kw = k + gWarp * vec3(1.9, -1.3, 0.8) + 1.8 * sin(0.23 * k.yzx + flowO[5]) + 0.4 * sin(0.61 * k.zxy + flowO[6]);
    vec3 a = noiseBasis * kw / 7.6 + flowO[1], b = noiseBasis2 * kw / 2.3 + flowO[2];
    float la = max(0.0, lod + 3.07), lb = max(0.0, lod + 4.8);
    return 4.5 * (1.0 - smoothstep(3.0, 6.5, 1.52 / cell)) * (textureLod(noiseTex, a, la).b - textureLod(noiseTex, a + noiseBasis * up * 0.3 / 7.6, la).b)
      + 3.0 * dnT.w * (1.0 - smoothstep(3.0, 6.5, 0.46 / cell)) * smoothstep(0.35, 1.0, 0.46 / least) * (textureLod(noiseTex, b, lb).b - textureLod(noiseTex, b + noiseBasis2 * up * 0.3 / 2.3, lb).b);
  }
  float gShade = 1.0, gShadeT = 0.9;                           // a base's relief along this ray, and the light left at which to look again
  // (3.4.11) Turbulence finer than a tornado zoom's cells, turning with the vortex: a log-normal share of mean 1, as
  // subgridShare, so nothing is drawn where the model has no cloud.  The noise is turned by the model wind's own angular
  // speed at each radius, but never for longer than half a period either way: two layers, one fading in as the other goes,
  // each new one from another place in the noise (swF: that place, and its age, s).  So nothing winds up, and age and place
  // come from the model time alone.  A short period where the air turns fast, a long one where it turns slowly.
  uniform vec2 swirl;                                          // x: the density's spread, y: the light's
  uniform vec4 swF[4], swP[3]; uniform vec3 swQ[3]; uniform vec2 swW, swC[24];   // swP: radius (km), 2 V / R (rad/s), V (m/s), share; swQ: noise repeat (km), updraft (km/s), twist (rad/km: the lumps drawn out along the rising spiral); swC: the axis every 250 m up
  float gSwirl = 0.0;
  float swirlShare(vec3 p) {
    gSwirl = 0.0;
    float zk = p.z * toKm.z, held = (1.0 - smoothstep(0.1, 0.25, sampledCell * toKm.x)) * (1.0 - smoothstep(1.4, 1.9, zk));
    if (held <= 0.0) return 1.0;
    float h = clamp(zk / 0.25, 0.0, 6.999), w1 = 0.0, w2 = 0.0, om = 0.0, tw = 0.0; int j = int(h), b = 0; vec2 d = vec2(0.0);
    for (int i = 0; i < 3; i++) {
      if (swP[i].w <= 0.0) continue;
      vec2 e = (p.xy - mix(swC[8 * i + j], swC[8 * i + j + 1], h - float(j))) * toKm.xy;
      float q = dot(e, e) / (swP[i].x * swP[i].x), o = swP[i].y / (1.0 + q), v = abs(o) * sqrt(q) * swP[i].x * 1000.0;
      // (inside the core by its fastest wind: the middle turns as one)
      float w = swP[i].w * smoothstep(6.0, 18.0, q < 1.0 ? swP[i].z : v);
      if (w > w1) { w2 = w1; w1 = w; d = e; om = o; tw = swQ[i].z / (1.0 + q); b = i; } else w2 = max(w2, w);
    }
    float a = held * (w1 - w2);                                // (0 halfway between two vortices: no seam)
    if (a <= 0.01) return 1.0;
    float L = swQ[b].x, least = max(stepForCell(p, gStepKm / toKm.x, 0.6, sampledCell) * toKm.x, 0.002 * length((p - eye) * toKm));
    // (drawn out means narrower across: a coarser level of the noise there, or it frayed into threads)
    float lod = max(0.0, log2(32.0 * least / L * (1.0 + 0.7 * (abs(tw) * length(d) + abs(om))))), fast = smoothstep(0.08, 0.2, abs(om)), z = 0.0;
    for (int i = 0; i < 4; i++) {
      float k = (i < 2 ? fast : 1.0 - fast) * ((i & 1) == 0 ? swW[i >> 1] : 1.0 - swW[i >> 1]);
      if (k <= 0.0) continue;
      float t = swF[i].w, h = om * t + zk * tw, c = cos(h), s = sin(h);
      vec3 q = vec3(c * d.x + s * d.y, c * d.y - s * d.x, zk - swQ[b].y * t);
      z += k * (textureLod(noiseTex, noiseBasis * q / L + swF[i].xyz, lod).b - 0.5);
    }
    // (the layers are independent: their sum's spread kept)
    vec2 f = vec2(swW.x * swW.x + (1.0 - swW.x) * (1.0 - swW.x), swW.y * swW.y + (1.0 - swW.y) * (1.0 - swW.y));
    z = clamp(5.0 * z / sqrt(fast * fast * f.x + (1.0 - fast) * (1.0 - fast) * f.y), -2.5, 2.5);
    gSwirl = a * z; a *= swirl.x;
    return exp(a * z - 0.5 * a * a);
  }
  vec2 shapeDetail(vec3 k, vec2 s, vec3 p, float code) {
    if (s.x > 0.0) s.x *= subgridShare(k, p, code);
    if (gMode == 1) return s;                                  // a probe for the light: only its cloud is used
    if (s.y <= 0.0) return s;
    // wrapping RFD rain bands: dual-phase advection along the low-level mesocyclone/RFD wind field
    // (the wind the dust's grid holds ~45 m up: the tornado's nests' lowest, blended as the cloud is; calm outside)
    vec2 rfdW = dustRead(p.xy, 45.0).gb - drift;
    float wMag = length(rfdW);
    float P = 4.0, f1 = fract(flowT / P), f2 = fract(flowT / P + 0.5);
    vec2 k1 = k.xy - (rfdW * f1 * P) / 1000.0;
    vec2 k2 = k.xy - (rfdW * f2 * P) / 1000.0;
    float r1 = textureLod(noiseTex, vec3(k1 / (regrid.w * 6.5), k.z / (regrid.w * 75.0)) + flowO[4] + 0.61, detailLod).g;
    float r2 = textureLod(noiseTex, vec3(k2 / (regrid.w * 6.5), k.z / (regrid.w * 75.0)) + flowO[4] + 0.23, detailLod).g;
    float rBand = mix(r1, r2, abs(2.0 * f1 - 1.0));
    float rfdDet = regrid.z * max(0.8 * gDet, clamp(wMag / 28.0, 0.0, 0.85) * detail);
    s.y *= max(mix(1.0, 2.55 * rBand - 0.25, rfdDet), 0.0);
    return s;
  }
  // the light the ground sends up (bounce): the ground under and round about lit by the sun and the sky (the light
  // volume's lowest layer), its share coming up through the cloud below (the light volume's third channel)
  uniform float bounce;
  vec3 bounceAt(vec3 p, vec3 skyLight) {
    if (bounce <= 0.0 || useLight == 0) return vec3(0.0);
    vec3 uvw = vec3(p.x / size.x + 0.5, p.y / size.y + 0.5, p.z / size.z);
    float td = exp2(texture(lightTex, uvw).b) - 1.0;
    float z0 = 0.5 / float(textureSize(lightTex, 0).z), hk = p.z * toKm.z;
    vec2 off = vec2(max(2.0, 2.0 * hk) / toKm.x) / size.xy;
    vec2 g = 0.4 * exp(-vec2(1.0, 0.5) * readShadow(vec3(uvw.xy, z0)));
    for (int j = 0; j < 4; j++) {
      vec2 o = j == 0 ? vec2(off.x, 0.0) : j == 1 ? vec2(-off.x, 0.0) : j == 2 ? vec2(0.0, off.y) : vec2(0.0, -off.y);
      g += 0.15 * exp(-vec2(1.0, 0.5) * readShadow(vec3(uvw.xy + o, z0)));
    }
    vec3 E = SUN * max(litDir.z, 0.0) * g.x * 0.35 + skyLight * (0.10 + 0.30 * g.y);
    return bounce * 0.6 * vec3(0.17, 0.19, 0.13) * E * exp(-0.35 * td);
  }`;

  // Night (game.js sky()): dayK 1 by day, 0 at night (the real sun's height, civil twilight between); expo the eye's
  // adaptation; the moon's direction and how much of it is lit (moonK, 0 under the horizon).  Lightning
  // (lightning.js): a flash at flashP (box coords; w: its brightness) lighting the cloud round it, and flashC the
  // light it throws on everything near.  Headlights: up to 4 (headP: box coords, w: on; headD: where they point).
  // lampK: the lamps and lit windows on (lights.js), the geometry buffer's light target (geoE) the light they throw.
  const NIGHT_UNI = `
  uniform float litSky;                                      // the light volume's sky light (skyLit); 0: from the depth overhead
  uniform float dnRho;                                       // air density on (airRho); up here, as nestNear reads it before the rest
  // cloud extinction with air density on, x the 25 per km a g/kg of 3.4.9: a display constant within the physical range.
  // 44.4 = 3 / (2 rho_ice r_e) x 1.225 kg/m3 at an effective radius of 45 um (ice anvils: ~25-50, typical values, not
  // measured here).  35 um hid all form in the bases.  25 fitted ice at anvil height only, and with the air's density the
  // storm came out up to 3 times too thin.  Cloud of droplets (8-14 um) is really 2 to 5 times thicker than this
  const float CLOUD_AIR = 1.776;
  uniform float toneExpo; uniform float dayK, expo, moonK, lampK; uniform vec3 moonDir;
  // (3.4.10) at night the light volumes and the cloud's direct light are the moon's: litDir its direction (by day the
  // sun's), litMoon its strength.  Before, a moonlit storm had only the even light of the night sky
  uniform vec3 litDir; uniform float litMoon;
  const vec3 MOONC = vec3(0.80, 0.88, 1.0) * 0.015;
  uniform float dustHaze;                                    // 0..1: blowing dust in the air (a dryline's dry side)
  uniform vec4 flashP, flashP2; uniform vec3 flashC;           // (flashP2: the second brightest flash)
  // (3.4.10) Lightning under the night's picture gain.  flashL: its share of flashC; flashSoft 0: as 3.4.9
  uniform vec3 flashL; uniform float flashSoft;
  // A display choice, not physics: the gain (expo, up to 8) stands for an eye used to the dark, and with it every cloud within
  // ~20 km of a flash was past white.  Strong flash light is let through as its root, faint light whole; nothing by day.
  // (No factor for the cloud between: cloud absorbs next to none, so an inner flash comes out of the sides about as
  // bright as in clear air or brighter; checked by diffusion and by photons, handoff light.md P2.6)
  float flashDim(float f) { return inversesqrt(1.0 + flashSoft * max(expo - 1.0, 0.0) * f); }
  uniform vec4 headP[4]; uniform vec3 headD[4]; uniform int headN;
  uniform sampler2D geoE;
  // power flashes (setPowerFlashes): pwP xyz box coords, w its ground light's radius (m); pwC its colour x brightness;
  // pwN of them light the ground, the first pwM (the brightest seen from the eye) the cloud and rain round them too,
  // and the sky toward them (pwD: the way from the eye, w the glow's strength)
  uniform vec4 pwP[16]; uniform vec3 pwC[16]; uniform int pwN, pwM; uniform vec4 pwD[4];
  uniform float pwS[4];                                     // the first pwM's reach into the cloud (km)
  // the towns' light pollution (game.js lightPollution): glowZ the sky's brightening overhead over the natural sky's
  // (Walker's law, sum of 0.01 P d^-2.5), glowA[16] the extra low toward the towns, by azimuth from the north
  uniform float glowZ, glowA[16];
`;
  // the night sky's own light, shared by the cloud shader's sky and the star pass (STAR_FS): the natural sky, the
  // towns' glow, and the sky's brightness over the natural sky's (S) that sets what shows of the stars
  const SKYGLOW_GLSL = `
  // the towns' glow: sodium orange and LED white mixed, as most American towns now are
  const vec3 CITY = vec3(1.0, 0.74, 0.48);
  // the light pollution's brightening (x the natural night sky) toward rd: overhead glowZ (a little more low down,
  // through more of the lit air), and the domes toward the towns low on the horizon (glowA, by azimuth)
  // (the eye's adaptation, expo, is a dark country sky's: under a city's it adapts less, so its sky is a dim orange)
  float eyeGlow(float g) { return g / (1.0 + g / 12.0); }
  float glowAt(vec3 rd) {
    float h = max(rd.z, 0.0), a = atan(rd.x, rd.y) / 6.2831853 * 16.0;
    a = a < 0.0 ? a + 16.0 : a;
    int i0 = int(floor(a)) % 16, i1 = (i0 + 1) % 16;
    float dome = mix(glowA[i0], glowA[i1], fract(a));
    return glowZ * (0.7 + 0.6 * pow(1.0 - h, 3.0)) + dome * exp(-h / 0.14);
  }
  // the clear night sky toward rd without its stars: its own faint light, the moon's, the towns'
  // (darker than it was, 0.002-0.011: with the eye's adaptation, x8, a moonless country sky came out a pale slate grey
  // instead of near black behind its stars; the moon's light now over the whole sky, more near it and low down)
  vec3 nightBase(vec3 rd) {
    float h = max(rd.z, 0.0);
    vec3 c = mix(vec3(0.0055, 0.0062, 0.0095), vec3(0.0009, 0.0013, 0.0032), pow(h, 0.35));
    c += vec3(0.0035, 0.0055, 0.011) * moonK * (0.45 + 0.55 * (1.0 - h) + 0.8 * pow(max(dot(rd, moonDir), 0.0), 4.0));
    return c + CITY * 0.0018 * eyeGlow(glowAt(rd));
  }
`;
  // The air's light, as physSky has it, for what the sun and the sky light: the sun's light at a height (reddened and dimmed
  // by the air on its way, none in the earth's shadow) and the sky's on the whole.  Before, the cloud took nearly full
  // sunlight from a sun on the horizon, and from one 3 degrees under it: white cloud from below in a dark sky.
  const Air = (() => {
    const RE = 6360, RA = 6420, RAY = [5.802e-3, 13.558e-3, 33.1e-3], OZ = [0.650e-3, 1.881e-3, 0.085e-3], MIE = [0.0110, 0.0133, 0.0165];
    const clamp = x => Math.max(0, Math.min(1, x)), ss = (a, b, x) => { const t = clamp((x - a) / (b - a)); return t * t * (3 - 2 * t); };
    const len = (r, mu) => -r * mu + Math.sqrt(Math.max(r * r * (mu * mu - 1) + RA * RA, 0));
    const dens = h => [Math.exp(-h / 8), Math.exp(-h / 1.2), Math.max(1 - Math.abs(h - 25) / 15, 0)];
    const dip = r => -Math.sqrt(Math.max(1 - RE * RE / (r * r), 0));
    const through = d => RAY.map((k, i) => Math.exp(-(k * d[0] + MIE[i] * d[1] + OZ[i] * d[2])));
    // the density along the way out from r (Chapman's function, Schueler's fit; the ozone as a thin shell;
    // the haze twice over: the Plains' own, on the way of a low sun)
    const col = (r, mu, H) => {
      const c = Math.sqrt(1.5708 * r / H), a = Math.exp((RE - r) / H) * c / ((c - 1) * Math.abs(mu) + 1);
      if (mu >= 0) return H * a;
      const rt = r * Math.sqrt(1 - mu * mu);
      return H * (2 * Math.sqrt(1.5708 * rt / H) * Math.exp((RE - rt) / H) - a);
    };
    const path = (r, mu) => {
      const q = Math.min(r / (RE + 25), 1);
      let o = 1 - ss(10, 40, r - RE);
      if (mu < 0) { const f = ss(-0.02, 0, mu); o = (2 - o) * (1 - f) + o * f; }
      return [col(r, mu, 8), 2 * col(r, mu, 1.2), 15 * o / Math.sqrt(Math.max(1 - q * q * (1 - mu * mu), 0.004))];
    };
    // the sun's light at r: its half degree of width let the shadow's edge in softly
    const sun = (r, mu) => {
      const up = ss(-0.012, 0.012, mu - dip(r));
      return up > 0 ? through(path(r, Math.max(mu, dip(r)))).map(v => v * up) : [0, 0, 0];
    };
    // the light scattered more than once, at two heights (1, 12 km) by the sun's height there (sin -0.2 .. 0.3, 11 steps):
    // the second scattering, the rest as a series of it (Hillaire 2020), the ground giving back 0.2
    const HS = [1, 12], N = 11, table = HS.map(h => Array.from({ length: N }, (_, m) => {
      const mu = -0.2 + 0.05 * m, sd = [Math.sqrt(1 - mu * mu), 0, mu], r0 = RE + h, L2 = [0, 0, 0], F = [0, 0, 0], NT = 8, NP = 8, NS = 20;
      for (let a = 0; a < NT; a++) for (let b = 0; b < NP; b++) {
        const z = -1 + 2 * (a + 0.5) / NT, ph = 2 * Math.PI * (b + 0.5) / NP, c = Math.sqrt(1 - z * z), d = [c * Math.cos(ph), c * Math.sin(ph), z];
        const disc = r0 * r0 * (z * z - 1) + RE * RE, hit = z < 0 && disc > 0, L = hit ? -r0 * z - Math.sqrt(disc) : len(r0, z), tv = [0, 0, 0];
        const at = t => { const p = [d[0] * t, d[1] * t, r0 + d[2] * t], r = Math.hypot(...p); return [r, (p[0] * sd[0] + p[2] * sd[2]) / r]; };
        for (let i = 0, prev = 0; i < NS; i++) {
          const t = L * ((i + 1) / NS) ** 2, ds = t - prev, [r, smu] = at(L * ((i + 0.5) / NS) ** 2), q = dens(r - RE);
          const T = through(tv.map((v, k) => v + 0.5 * q[k] * ds)), I = sun(r, smu);
          for (let k = 0; k < 3; k++) { tv[k] += q[k] * ds; const w = T[k] * (RAY[k] * q[0] + 0.012 * q[1]) * ds / (NT * NP); L2[k] += w * I[k] / (4 * Math.PI); F[k] += w; }
          prev = t;
        }
        if (hit) { const T = through(tv), [, smu] = at(L), I = sun(RE + 0.01, smu); for (let k = 0; k < 3; k++) L2[k] += T[k] * I[k] * Math.max(smu, 0) * 0.2 / Math.PI / (NT * NP); }
      }
      return L2.map((v, k) => v / (1 - F[k]));
    }));
    const more = (h, mu) => {
      const x = clamp((mu + 0.2) / 0.5) * (N - 1), i = Math.min(Math.floor(x), N - 2), f = x - i, w = clamp((h - 1) / 11);
      return [0, 1, 2].map(k => { const v = t => t[i][k] * (1 - f) + t[i + 1][k] * f; return v(table[0]) * (1 - w) + v(table[1]) * w; });
    };
    // (stop: a camera's shorter exposure while a low sun is in the sky)
    const stop = z => 1 - 0.3 * (1 - ss(0.12, 0.454, z)) * ss(-0.06, 0.06, z);
    const gain = z => (1 + 0.5 * (1 - ss(0.2, 0.75, z)) + 0.3 * (1 - ss(0, 0.2, z))) * (1 + 1.6 * (1 - ss(-0.1, 0, z))) * stop(z);
    // the clear sky toward d (as physSky); glow: the share of the bright glow round the sun
    const sky = (d, sd, glow) => {
      const r0 = RE + 0.3, L = len(r0, d[2]), mu = d[0] * sd[0] + d[2] * sd[2], out = [0, 0, 0], tv = [0, 0, 0];
      const pr = 0.0596831 * (1 + mu * mu), pm = 0.0795775 * (1 - glow) + glow * 0.1193662 * 0.36 * (1 + mu * mu) / (2.64 * (1.64 - 1.6 * mu) ** 1.5);
      for (let i = 0, prev = 0; i < 12; i++) {
        const t = L * ((i + 1) / 12) ** 2, ds = t - prev, tc = L * ((i + 0.5) / 12) ** 2, p = [d[0] * tc, d[1] * tc, r0 + d[2] * tc], r = Math.hypot(...p);
        const q = dens(r - RE), smu = (p[0] * sd[0] + p[2] * sd[2]) / r, T = through(tv.map((v, k) => v + 0.5 * q[k] * ds)), I = sun(r, smu), M = more(r - RE, smu);
        for (let k = 0; k < 3; k++) { const ray = RAY[k] * q[0], mie = 0.012 * q[1]; out[k] += T[k] * ds * (I[k] * (ray * pr + mie * pm) + M[k] * (ray + mie)); tv[k] += q[k] * ds; }
        prev = t;
      }
      return out;
    };
    const toward = z => [Math.sqrt(1 - z * z), 0, z];
    // the sky's light on level ground (over the sky; both hands alike)
    const skyOn = z0 => {
      const sd = toward(z0), E = [0, 0, 0];
      for (let a = 0; a < 5; a++) for (let b = 0; b < 6; b++) {
        const z = Math.sqrt((a + 0.5) / 5), c = Math.sqrt(1 - z * z), ph = Math.PI * (b + 0.5) / 6, v = sky([c * Math.cos(ph), c * Math.sin(ph), z], sd, 1);
        for (let k = 0; k < 3; k++) E[k] += v[k];
      }
      return E;
    };
    // the air's own colour far off, by the way looked: away from the sun .. toward it in 5 steps, low down and 30 degrees up.
    // (little of the glow round the sun: the storm stands between that air and the sun)
    const hazeOn = (z0, k0) => {
      const sd = toward(z0), H = new Float32Array(30);
      [0.05, 0.5].forEach((z, e) => { for (let a = 0; a < 5; a++) {
        const ca = -1 + 0.5 * a, c = Math.sqrt(1 - z * z);
        H.set(sky([c * ca, c * Math.sqrt(1 - ca * ca), z], sd, 0.1).map(v => v * k0), 3 * (5 * e + a));
      } });
      return H;
    };
    const Z1 = 0.454, day = Array.from({ length: 8 }, (_, i) => sun(RE + 2.5 * i, Z1)), sky1 = skyOn(Z1), clear = z => (0.8 + 15.5 * Math.sqrt(Math.max(z, 0))) / 12.96;
    // of the sun z = sin(its height): its light every 2.5 km up and the sky's, as shares of those by day (27 degrees and up: 1)
    let was = NaN, now = null;
    function light(z) {
      if (z === was) return now;
      was = z;
      const g = gain(z) / gain(Z1), up = z < 0 ? gain(z) / gain(0) * stop(0) : stop(z), K = new Float32Array(24), low = z < Z1;
      // (the air bends the light: a sun on the horizon is half a degree under it)
      for (let i = 0; i < 8; i++) {
        const v = low ? sun(RE + 2.5 * i, z + 0.0095 * (1 - ss(0, 0.2, z))) : null;
        for (let k = 0; k < 3; k++) K[3 * i + k] = low ? up * Math.min(1, v[k] / day[i][k]) : 1;
      }
      const E = low ? skyOn(z) : null;
      return now = { gain: gain(z), sun: K, haze: hazeOn(z, 24 * gain(z)), sky: low ? E.map((v, k) => clear(Z1) * g * (1 + 1.5 * (1 - ss(-0.08, 0.03, z))) * v / sky1[k]) : [clear(z), clear(z), clear(z)] };
    }
    // (a uniform: a const array this long is copied for each pixel: slow)
    const glsl = `uniform vec3 airMS[${2 * N}];
  vec3 airMore(float h, float mu) {
    float x = clamp((mu + 0.2) / 0.5, 0.0, 1.0) * ${N - 1}.0; int i = min(int(x), ${N - 2}); float f = x - float(i);
    return mix(mix(airMS[i], airMS[i + 1], f), mix(airMS[i + ${N}], airMS[i + ${N + 1}], f), clamp((h - 1.0) / 11.0, 0.0, 1.0));
  }`;
    return { light, glsl, table: new Float32Array(table.flat(2)) };
  })();
  const NIGHT_GLSL = SKYGLOW_GLSL + `
  vec3 nightAmb() {
    // (the towns' light lights the cloud from below: an overcast over a town glows orange)
    return vec3(0.006, 0.008, 0.016) + vec3(0.010, 0.011, 0.013) * moonK + CITY * 0.0022 * eyeGlow(glowZ);
  }
  // the night sky: its own light, the moon's, the towns' (the stars and the Milky Way: the star pass, STAR_FS, over
  // what of the sky the cloud leaves showing -- the cloud shader has no texture unit left for them)
  vec3 nightSky(vec3 rd) {
    vec3 c = nightBase(rd);
    // the moon: its disc (half a degree) and a glow round it
    float md = dot(rd, moonDir), up = step(-0.01, moonDir.z);
    c += vec3(0.95, 0.93, 0.86) * up * (smoothstep(0.999955, 0.99997, md) * (0.25 + 1.2 * moonK) + pow(max(md, 0.0), 300.0) * 0.01 * moonK);
    return c;
  }
  // The clear sky with Experimental graphics on (sky() hook below): sunlight scattered once by the air (Rayleigh: the
  // deep blue overhead, the paler horizon), by the haze (Mie: the bright glow round the sun) and taken by the ozone (the
  // blue left overhead at twilight), marched along the view ray (12 steps, more near the eye) with each step's own path
  // to the sun (5 steps) and the earth's shadow.  Its sunsets, twilight and dimming come from that, not set colours.
  // Scaled to the old gradient's brightness by day and brightened as the sun gets low (the eye adapting, airGain: the
  // cloud's own light goes by the same).  The eye 0.3 km up (the Plains).
  // Light scattered more than once is airMore below: without it all that lies in the earth's shadow -- the sky away from
  // a set sun -- was black beside the orange.  Faded in below 27 degrees (by day the gradient's brightness has it already).
  const float SK_RE = 6360.0, SK_RA = 6420.0;
  uniform float airGain;                                     // the eye adapting to a low sun (airLight)
  float skLen(float r, float mu) { return -r * mu + sqrt(max(r * r * (mu * mu - 1.0) + SK_RA * SK_RA, 0.0)); }
  vec3 skDens(float h) { return vec3(exp(-h / 8.0), exp(-h / 1.2), max(1.0 - abs(h - 25.0) / 15.0, 0.0)); }
  vec3 skExt(vec3 d) {
    return vec3(5.802e-3, 13.558e-3, 33.1e-3) * d.x + vec3(0.0110, 0.0133, 0.0165) * d.y + vec3(0.650e-3, 1.881e-3, 0.085e-3) * d.z;
  }
  // the air on the way out to the sun from r, mu the cosine to the zenith (as airPath below)
  float skCol(float r, float mu, float H) {
    float c = sqrt(1.5708 * r / H), a = exp((SK_RE - r) / H) * c / ((c - 1.0) * abs(mu) + 1.0);
    if (mu >= 0.0) return H * a;
    float rt = r * sqrt(1.0 - mu * mu);
    return H * (2.0 * sqrt(1.5708 * rt / H) * exp((SK_RE - rt) / H) - a);
  }
  vec3 skPath(float r, float mu) {
    float q = min(r / (SK_RE + 25.0), 1.0);
    float o = 1.0 - smoothstep(10.0, 40.0, r - SK_RE);
    if (mu < 0.0) o = mix(2.0 - o, o, smoothstep(-0.02, 0.0, mu));  // (dipping: through the layer above on the far side too)
    return vec3(skCol(r, mu, 8.0), 2.0 * skCol(r, mu, 1.2), 15.0 * o / sqrt(max(1.0 - q * q * (1.0 - mu * mu), 0.004)));
  }
  ${Air.glsl}
  vec3 physSky(vec3 rd) {
    rd = normalize(vec3(rd.xy, max(rd.z, 1e-4)));
    vec3 sd = normalize(sunDir);
    float r0 = SK_RE + 0.3, L = skLen(r0, rd.z), mu = dot(rd, sd), g = 0.8;
    float pr = 0.0596831 * (1.0 + mu * mu);
    float pm = 0.1193662 * (1.0 - g * g) * (1.0 + mu * mu) / ((2.0 + g * g) * pow(max(1.0 + g * g - 2.0 * g * mu, 1e-4), 1.5));
    vec3 tv = vec3(0.0), c = vec3(0.0);
    float prev = 0.0, more = 1.0 - smoothstep(0.2, 0.454, sd.z);
    for (int i = 0; i < 12; i++) {
      float f1 = float(i + 1) / 12.0, fc = (float(i) + 0.5) / 12.0;
      float t = L * f1 * f1, ds = t - prev;
      prev = t;
      vec3 p = vec3(0.0, 0.0, r0) + rd * (L * fc * fc);
      float r = length(p);
      vec3 d = skDens(r - SK_RE), ray = vec3(5.802e-3, 13.558e-3, 33.1e-3) * d.x;
      float smu = dot(p, sd) / r, mie = 0.012 * d.y;
      // (the earth's shadow with a soft edge a step wide: a hard one stood in the twilight as bands)
      float up = smoothstep(-0.012, 0.012, smu + sqrt(max(1.0 - SK_RE * SK_RE / (r * r), 0.0)));
      vec3 tau = skExt(tv + 0.5 * d * ds);
      if (up > 0.0) c += up * exp(-tau - skExt(skPath(r, max(smu, -sqrt(max(1.0 - SK_RE * SK_RE / (r * r), 0.0)))))) * (ray * pr + mie * pm) * ds;
      if (more > 0.0) c += more * exp(-tau) * (ray + mie) * airMore(r - SK_RE, smu) * ds;
      tv += d * ds;
    }
    return c * 24.0 * airGain;
  }
  // the sunlight at a height (airLight: every 2.5 km), the moon's at night
  uniform vec3 sunK[8]; uniform vec3 skyK;
  uniform vec3 hazeK[10];
  vec3 airHaze(vec3 rd) {
    vec2 a = normalize(rd.xy + 1e-5), b = normalize(sunDir.xy + 1e-5);
    float x = clamp(2.0 + 2.0 * dot(a, b), 0.0, 3.999); int i = int(x);
    return mix(mix(hazeK[i], hazeK[i + 1], x - float(i)), mix(hazeK[i + 5], hazeK[i + 6], x - float(i)), clamp((rd.z - 0.05) / 0.45, 0.0, 1.0));
  }
  vec3 sunAt(vec3 p) {
    float h = clamp(p.z * toKm.z / 2.5, 0.0, 6.999); int i = int(h);
    return vec3(1.0, 0.95, 0.88) * 3.4 * dayK * mix(sunK[i], sunK[i + 1], h - float(i)) + MOONC * litMoon;
  }
  vec3 flashAt(vec3 p) {
    // (the lightning's light round the eye is in amb already, dimmed by the cloud above: not a second time here)
    vec3 r = flashSoft > 0.0 ? flashC - flashL : flashC;
    if (flashP.w > 0.0) {
      vec3 d = (p - flashP.xyz) * toKm;
      float f = flashP.w / (1.0 + dot(d, d) / 1.6);
      d = (p - flashP2.xyz) * toKm; f += flashP2.w / (1.0 + dot(d, d) / 1.6);
      r += f * flashDim(f) * vec3(0.82, 0.86, 1.0);
    }
    // the power flashes' blue-green light on the cloud and rain round them: a column over each, s (pwS) km across --
    // most light the tornado and the lowered wall cloud and mesocyclone just over them, not the whole base (the user
    // 2026-12-19); a rare big one (s ~2 km) lights the base for a couple of km round.  Up to ~1.5 km over it
    for (int i = 0; i < 4; i++) {
      if (i >= pwM) break;
      vec3 d = (p - pwP[i].xyz) * toKm;
      float s = pwS[i];
      float lat = exp(-dot(d.xy, d.xy) / (s * s)), up = 1.0 / (1.0 + d.z * d.z / (1.2 + s * s));
      r += pwC[i] * 0.2 * min(1.0, 0.6 / s) * lat * up;      // (a wide one dimmer a point: as much light, spread)
    }
    return r;
  }
  // the low sky (and the haze, the far ground and cloud fading into it) toward each power flash: a wide glow along
  // the horizon, brightest just over the flash (PWS: worked out once a pixel, in main, before sky())
  vec3 PWS = vec3(0.0);
  vec3 pwSky(vec3 rd) {
    vec3 c = vec3(0.0);
    for (int i = 0; i < 4; i++) {
      if (i >= pwM) break;
      vec3 dd = pwD[i].xyz;
      float g = max(dot(rd, dd), 0.0);
      float band = exp(-6.0 * max(rd.z - dd.z, 0.0) - 20.0 * max(dd.z - rd.z, 0.0));   // over it more than under
      c += pwC[i] * pwD[i].w * (0.35 * pow(g, 6.0) * band + pow(g, 60.0));
    }
    return c;
  }
  // the power flashes' light on the ground and what is drawn on it at g (box coords; n its normal)
  vec3 powerLight(vec3 g, vec3 n) {
    vec3 L = vec3(0.0);
    for (int i = 0; i < 16; i++) {
      if (i >= pwN) break;
      vec3 dv = (pwP[i].xyz - g) * toKm * 1000.0;               // m, toward the flash
      float dd = length(dv), r = pwP[i].w;
      if (dd >= r) continue;
      float x = dd / r, f = (1.0 - x * x) * (1.0 - x * x);
      L += pwC[i] * f * (0.25 + 1.6 * 400.0 / (dd * dd + 400.0)) * max(dot(n, dv / max(dd, 1e-3)), 0.25);
    }
    return L;
  }
  vec3 headLight(vec3 g, vec3 n) {
    vec3 L = vec3(0.0);
    for (int h = 0; h < 4; h++) {
      if (h >= headN) break;
      vec3 dv = (g - headP[h].xyz) * toKm * 1000.0;
      float dd = length(dv);
      if (dd > 160.0 || headP[h].w <= 0.0) continue;
      vec3 l = dv / max(dd, 1e-3);
      float cs = dot(l, headD[h]);
      float beam = smoothstep(0.9, 0.985, cs) + 0.08 * smoothstep(0.6, 0.9, cs);
      L += vec3(1.0, 0.94, 0.84) * headP[h].w * beam * 34.0 / (dd * dd + 9.0) * max(dot(n, -l), 0.3);
    }
    return L;
  }
`;

  // The rain's extinction per km from its g/kg (x the Rain slider): as the model's (1.2 a g/kg) for heavy rain, from
  // RAIN_HEAVY g/kg up, and much less below it -- light rain is a thin veil, not a grey wall (0.3 g/kg: a quarter of
  // the linear, 0.1 g/kg: a ninth)
  const RAIN_GLSL = `
  float rainExt(float q) { return 1.2 * q * min(1.0, pow(q / 1.5, 0.9)); }
  // light that has diffused through the cloud: deep in a thick cloud the sun and the sky are scattered many times
  // over and fall off about as 1 / optical depth (two-stream), not exponentially, which keeps a storm's base and the
  // ground under it grey, not black -- the part of it the scattering octaves (exponential) leave out
  float fdiff(float tau) { return 1.0 / (1.0 + 0.12 * tau) - exp(-0.12 * tau); }
`;

  // The tornado's dust and debris cloud, simulated (dustSim, DSIM_*_FS below): a tracer -- how much dust is in the
  // air -- on its own grid over the tornado's nests (DS.NX x DS.NY points, DS.NZ levels from the ground to DS.TOP m,
  // finer low down), stepped DS.HZ times a second on the GPU: raised off the ground where the nests' wind at their
  // lowest level is past DS.U0 (~90 mph: the tornado's own ring of wind -- from 18 and 30 m/s an EF5's whole grid
  // filled with an opaque brown wall, from 48 it raised none to speak of: the user 2026-12-19; ~ the speed over it cubed, as saltation goes,
  // saturating in a strong core),
  // carried along the nests' wind (up the vortex's rising sheath, round with it, out with the inflow's streamers),
  // settling, falling out on the ground and fading slowly.  What is drawn is that field, as it lies: no painted skirt.
  // Its constants (also in the shaders below as numbers):
  //  NX, NY, NZ: the dust's grid; WX, WY, WZ: the wind's on it (the nests' wind comes at every second point anyway);
  //  TOP m: its top above the ground, levels at h(s) = TOP s (1 + s) / 2 (s 0..1: ~20 m apart at the ground, ~60 at
  //    the top); HZ steps a second, at most CATCH a frame (a slow frame skips the rest, it does not pile them up);
  //  U0, U1 m/s: the wind raising dust from, and the scale of its rise (x = ((U - U0) / (U1 - U0))^3, x / (1 + x));
  //  EMAX: what the ground gives up a second at the most (the tracer's units: ~1 in a strong core); EH m its depth
  //    (spread up through the corner flow's turbulent foot: 0.5 EH in a gust front's, 2 EH in a violent core);
  //  VS m/s: the fine dust's settling; DECAY s: its e-folding (so it does not fill the box); VD m/s: fallout at the
  //    ground; CMAX: the most there may be; EXT per km at 1 (x the Cloud density slider and the Tornado dust's);
  //  SPAN m: a grid wider than this (two tornadoes far apart on coarse nests) takes the finest nests only;
  //  IDLE ms without fine nests and it is cleared
  const DS = { NX: 160, NY: 160, NZ: 40, WX: 80, WY: 80, WZ: 20, TOP: 1600, HZ: 20, CATCH: 3, U0: 32, U1: 62, EMAX: 1.6, EH: 48,
               VS: 0.3, DECAY: 30, VD: 1.5, CMAX: 6, EXT: 13.2, SPAN: 12000, IDLE: 10000 };
  // dustTex: the simulated field, RGBA half floats: R the dust (0..CMAX), G, B, A the wind there (east, north, up m/s),
  // over dustBox (box units), its levels by height over the ground (dustS); dustK: its extinction per km at 1 (DS.EXT)
  // x the Tornado dust slider.  dustOn 0: none (no nests with wind, the
  // Tornado dust slider at 0); the wind it holds also carries the rain bands round the vortex (shapeDetail)
  const DUST_GLSL = `
  const float DUST_TOP = ${DS.TOP.toFixed(1)};
  uniform highp sampler3D dustTex; uniform vec4 dustBox; uniform float dustT, dustK; uniform int dustOn;
  float gDust = 0.0;
  // the level (0..1 over the grid) at h m above the ground: the inverse of h(s) = TOP s (1 + s) / 2
  float dustS(float h) { return (sqrt(1.0 + 8.0 * max(h, 0.0) / DUST_TOP) - 1.0) * 0.5; }
  // the field at box point xy, h m above the ground: (the dust, the wind east, north, up m/s); nothing outside it
  vec4 dustRead(vec2 xy, float h) {
    vec2 u = (xy - dustBox.xy) / (dustBox.zw - dustBox.xy);
    float s = dustS(h);
    if (dustOn == 0 || any(lessThan(u, vec2(0.0))) || any(greaterThan(u, vec2(1.0))) || s > 1.0) return vec4(0.0);
    // (faded out over the grid's outer eighth: dust carried to its sides ends in no square wall)
    vec2 e = min(u, 1.0 - u);
    vec4 c = texture(dustTex, vec3(u, s));
    // Fade corners as well as sides. A min() made a diagonal crease at every corner.
    // The wind fades with it: the rain bands and billows it carries jumped at the box's sides, a straight wall in the
    // rain.  And over the top eighth: no flat lid.
    vec2 edge = smoothstep(vec2(0.0), vec2(0.14), e);
    return c * (edge.x * edge.y * (1.0 - smoothstep(0.875, 1.0, s)));
  }
  float dustAt(vec3 p) {
    if (dustOn == 0) return 0.0;
    float hm = max(0.0, (p.z - gz(p.xy)) * toKm.z * 1000.0);  // m above the ground
    if (hm > DUST_TOP) return 0.0;
    vec4 c = dustRead(p.xy, hm);
    float C = c.r;
    if (C < 0.003) return 0.0;
    // the grid's ~40 m cells smooth it: the small billows on top, carried along its own wind (two phases of a 2.5 s
    // cycle, each faded out as it wraps), up the sheath with its rise -- mild (0.4..1.6 x), so the simulated shape
    // (the streamers, the sheath, the wrap round the funnel) is what shows
    vec3 w = c.gba, k = vec3((p.xy * toKm.xy + kmOrigin.xy) * 1000.0, hm);
    float P = 2.5, f1 = fract(dustT / P), f2 = fract(dustT / P + 0.5);
    vec3 sc = vec3(170.0, 170.0, 110.0);
    float n1 = textureLod(noiseTex, (k - w * f1 * P) / sc, 1.0).r;
    float n2 = textureLod(noiseTex, (k - w * f2 * P) / sc + 0.37, 1.0).r;
    float n = mix(n1, n2, abs(2.0 * f1 - 1.0));
    // thin dust (the inflow's, a gust front's, what is left behind the tornado: under ~1) a faint veil you see the
    // ground through, a strong core's (3 and more) dense: the extinction C x 0.03 .. 1 (from 0.08 over 0.2 .. 1.6 the
    // left-behind dust lay round an EF5 in a flat brown sheet km wide: the user 2026-12-19); the noise breaks up the
    // thin edge more than the core (no smooth rim)
    // (3.4.3 hotfix: in the strong circulation near the ground the dust shows dense from far less of it -- U0 32,
    // U1 62, EH 48 too -- so a tornado's foot is a clear debris cloud while the dust left round it stays faint)
    float foot = smoothstep(32.0, 52.0, length(w.xy)) * (1.0 - smoothstep(100.0, 350.0, hm));
    float th = mix(smoothstep(0.8, 3.0, C), smoothstep(0.12, 1.45, C), foot);
    // the heavy debris low down, what the updraft lifts higher thinned out into the funnel (no opaque dome up to the
    // cloud base hiding an EF5: the user 2026-12-19): full to ~120 m, a fifth by ~500 m, its top ragged with the noise
    float hk = mix(0.2, 1.0, 1.0 - smoothstep(120.0, 500.0, hm * (0.75 + 0.5 * n)));
    return hk * C * (0.03 + 0.97 * th) * clamp(mix(1.8 * n - 0.3, 0.4 + 1.2 * n, th), 0.0, 1.6) * density * dustK;
  }`;

  // volume.js's media(): the cloud and rain at box point p (extinction per km), its detail (mode > 0) carried along
  // with the storm (flowK); and the tornado's dust (dustAt: counted with the rain, its share in gDust)
  const MEDIA_GLSL = DUST_GLSL + `
  // The grids' codes at p, as nested() blends them, but nothing is read that a finer nest hides: smoothly, the box's cubic
  // read is eight.  gridHid: a nest hid the box (cubic() did not run, so gGrad is not from here)
  bool gridHid = false;
  vec2 gridAt(vec3 p, bool smoothly) {
    vec3 u0, u1, u2, u3; vec4 w = vec4(0.0);
    if (insN > 0) w.x = insW(p, 0, u0);
    if (insN > 1 && w.x < 1.0) w.y = insW(p, 1, u1);
    if (insN > 2 && max(w.x, w.y) < 1.0) w.z = insW(p, 2, u2);
    if (insN > 3 && max(max(w.x, w.y), w.z) < 1.0) w.w = insW(p, 3, u3);
    gridHid = max(max(w.x, w.y), max(w.z, w.w)) >= 1.0;
    vec3 uvw = vec3(p.xy / size.xy + 0.5, p.z / size.z);
    vec2 v = gridHid ? vec2(0.0) : smoothly ? cubic(uvw) : textureLod(vol, uvw, 0.0).rg;
    if (w.w > 0.0) v = mix(v, textureLod(ins3, u3, 0.0).rg, w.w);
    if (w.z > 0.0) v = mix(v, textureLod(ins2, u2, 0.0).rg, w.z);
    if (w.y > 0.0) v = mix(v, textureLod(ins1, u1, 0.0).rg, w.y);
    if (w.x > 0.0) v = mix(v, textureLod(ins0, u0, 0.0).rg, w.x);
    return v;
  }
  float rainHere = 0.0;                                        // the rain's extinction per km, left by media() for the march (mode 2)
  // the optical depth of the nests' own cloud over 0.44 km from p along w (box units a km)
  float nestSun(vec3 p, vec3 w) {
    float tau = 0.0;
    for (int i = 0; i < 3; i++) {
      vec3 q = p + w * (i == 0 ? 0.05 : i == 1 ? 0.15 : 0.32);
      vec4 b = textureLod(vol, vec3(q.xy / size.xy + 0.5, q.z / size.z), 0.0);
      tau += 25.0 * gkg(nested(q, b).rg).x * density * (i == 2 ? 0.24 : 0.1);
    }
    return tau;
  }
  // (3.4.10) Near self-shadow and a smooth sun depth. FS_LIGHT starts one cell out, so a lit face had no shadow of its
  // own (sunlight 60 % too strong there at 40 deg), and one trilinear read creases at every cell plane.
  // litNear, litCubic 0: as 3.4.9
  uniform float litNear, litCubic;
  // the nests' own cloud over the first len km from p along w (box units a km)
  float nestNear(vec3 p, vec3 w, float len) {
    float tau = 0.0;
    for (int i = 0; i < 3; i++) {
      vec3 q = p + w * len * (i == 0 ? 0.114 : i == 1 ? 0.341 : 0.727);
      tau += 25.0 * gkg(gridAt(q, false)).x * density * len * (i == 2 ? 0.546 : 0.227) * (dnRho > 0.5 ? CLOUD_AIR * airRho(q.z * toKm.z) : 1.0);
    }
    return tau;
  }
  // (3.4.11) The storm's shade on a funnel, by the tornado zoom's own cells. Under a storm no direct sun is left, and the light
  // volume's 500 m cells give both sides of a 200 m funnel the same diffuse light: a flat cut-out. That light comes in from
  // the side where the storm is open, so each side gets it by the nests' cloud in its way. No light is added: what the open
  // side gains the other loses.  x: how much (0 off), y: the shade a unit of depth gives (diffuse, as fdiff), z: of the lean at most
  uniform vec3 nestLit;
  vec3 gOpen = vec3(0.0, 0.0, -1.0);                           // the way to the open side, and how one-sided: once a ray
  float gNear = 1.0;                                           // the last one worked out
  float nestTau(vec3 p, vec3 w, float cell) {                  // the depth over the first 5 cells along w (km), by one read at 2
    vec3 q = p + w * cell * 2.0;
    return 125.0 * gkg(gridAt(q, false)).x * density * cell * toKm.x * (dnRho > 0.5 ? CLOUD_AIR * airRho(p.z * toKm.z) : 1.0);
  }
  float nestShade(vec3 p, float cell) {
    float k = nestLit.x * (1.0 - smoothstep(0.12, 0.25, cell * toKm.x));
    if (k <= 0.0) return 1.0;
    if (gOpen.z < 0.0) {                                       // the sky's light 4 km off to the four sides
      vec3 c = vec3(p.xy / size.xy + 0.5, p.z / size.z), h = vec3(4.0 / (toKm.xy * size.xy), 0.0);
      vec4 a = vec4(textureLod(lightTex, c + h.xzz, 0.0).a, textureLod(lightTex, c - h.xzz, 0.0).a,
                    textureLod(lightTex, c + h.zyz, 0.0).a, textureLod(lightTex, c - h.zyz, 0.0).a);
      vec2 g = vec2(a.x - a.y, a.z - a.w);
      float l = length(g);
      gOpen = vec3(g / max(l, 1e-5), min(l / (0.5 * (a.x + a.y + a.z + a.w) + 1e-4), nestLit.z));
    }
    vec3 w = vec3(gOpen.xy, 0.0);
    float a = 1.0 / (1.0 + nestLit.y * nestTau(p, w, cell)), b = 1.0 / (1.0 + nestLit.y * nestTau(p, -w, cell));
    return 1.0 + k * gOpen.z * (a - b) / (a + b);
  }
  // the light volume's sun depth by cubic B-spline (8 reads, as cubic())
  float sunCubic(vec3 uvw) {
    vec3 sz = vec3(textureSize(lightTex, 0));
    vec3 c = uvw * sz - 0.5, i = floor(c), f = c - i, f2 = f * f, f3 = f2 * f;
    vec3 w0 = (1.0 - 3.0 * f + 3.0 * f2 - f3) / 6.0, w1 = (4.0 - 6.0 * f2 + 3.0 * f3) / 6.0;
    vec3 w2 = (1.0 + 3.0 * f + 3.0 * f2 - 3.0 * f3) / 6.0, w3 = f3 / 6.0;
    vec3 g0 = w0 + w1, g1 = w2 + w3, t0 = (i - 0.5 + w1 / g0) / sz, t1 = (i + 1.5 + w3 / g1) / sz;
    float r = 0.0;
    for (int k = 0; k < 8; k++) {
      vec3 hi = vec3(float(k & 1), float((k >> 1) & 1), float((k >> 2) & 1)), g = mix(g0, g1, hi);
      r += g.x * g.y * g.z * textureLod(lightTex, mix(t0, t1, hi), 0.0).r;
    }
    return exp2(r) - 1.0;
  }
  vec2 media(vec3 p, int mode) {
    vec3 uvw = vec3(p.x / size.x + 0.5, p.y / size.y + 0.5, p.z / size.z);
    if (any(lessThan(uvw, vec3(-0.01))) || any(greaterThan(uvw, vec3(1.01)))) return vec2(0.0);
    vec3 ka = vec3(0.0);
    gMode = mode;
    // The lighting and history probes need the actual resolution even with
    // subgrid texture disabled. Keep this independent of the Detail slider.
    gDetG = detG0;
    float localCell = mode > 0 && insN > 0 ? cellAt(p) : size.x * texel.x;
    sampledCell = localCell;
    gDkm = detailKm * localCell / (size.x * texel.x);
    gDet = detail;
    if (mode > 0 && detail > 0.0) {
      ka = flowK(p);
      // none at all on a grid that resolves the cloud itself (a tornado zoom's nests, ~37-110 m), as the 3-D view
      // (volume.js media): even a tenth of it shifted the funnel by ~50 m and eroded its thin lower part away
      gDet = detail * gDetG.z;
      // domain warp: the surface pushed in and out by about a box cell -- towers, billows, cauliflower; on the
      // box's scale (see shapeDetail), none in the tornado's nests (gDet)
      if (gDet > 0.0) {
        vec3 wq = noiseBasis * ka.zxy / (detailKm * 5.0) + flowO[0];
        // (one read of three channels; its reach, +-0.5, is what the clear distances count on)
        // the light's probes take the sample's own: they compare the cloud either side of it, not two warps
        if (mode != 1) gWv = textureLod(noiseTex, wq, detailLod).gba - 0.5;
        gWarp = gWv.x;
        vec3 wv = clamp(gWv * dnWarp, -0.5, 0.5);
        if (regrid.x < 1.0) {
          if (mode != 1) gWo = textureLod(noiseTex, noiseBasis * ka.zxy / (regrid.y * 5.0) + flowW, max(0.0, detailLod - log2(regrid.y / detailKm))).gba - 0.5;
          gWarp = mix(gWo.x, gWarp, regrid.x);
          wv = mix(clamp(gWo * dnWarp, -0.5, 0.5) * cellWas / texel, wv, regrid.x);
        }
        uvw += wv * texel * 1.65 * gDet;
      }
    }
    bool smoothly = mode == 2 && quality > 0;
    vec2 raw = gridAt(vec3((uvw.x - 0.5) * size.x, (uvw.y - 0.5) * size.y, uvw.z * size.z), smoothly);
    if (smoothly && gridHid && raw.x > 0.0 && gDetG.y > 0.0) cubic(uvw);      // (subgridShare goes by the box's gGrad)
    vec2 m = gkg(raw);
    if (mode == 2) rainHere = rain * rainExt(m.y) * density;
    // the codes' floor (0.001 g/kg) let in gently: its step drew a line along faint edges seen through kilometres of them
    if (dnFloor > 0.5) m.x *= smoothstep(0.0, 16.0, raw.x * 255.0);
    vec2 s = vec2(25.0 * m.x, rain * rainExt(m.y)) * density;  // rain: the Rain slider (x the model's)
    if (dnRho > 0.5) s *= vec2(CLOUD_AIR, 1.0) * airRho(p.z * toKm.z);
    vec2 e = min(uvw.xy, 1.0 - uvw.xy) / 0.03;                 // the box's sides fade: no walls of cloud
    s *= clamp(min(e.x, e.y), 0.0, 1.0);
    if (mode > 0 && detail > 0.0 && s.x + s.y > 1e-3) {
      s = shapeDetail(ka, s, p, raw.x * 255.0);
      if (mode == 2 && insN > 0 && swirl.x > 0.0 && s.x > 0.0) s.x *= swirlShare(p);
    }
    if (mode != 1) { gDust = dustAt(p); s.y += gDust; }
    return s;
  }`;

  // The far cloud (setFar; game.js loadFar): two coarse volumes round the box out to the visibility, 0 the nearer and
  // finer, 1 the wider and coarser, marched after the box's own march where the ray leaves the box's inner part
  // (the box's cloud fades out over its sides as theirs fades in).  Each tier carries its own light (farLightSource:
  // the codes, and the optical depth to the sun and to the sky, worked out when it comes).  The level of detail drops
  // with the distance: the steps grow with it (1 % of it), the sub-grid warp stops past 250 km, and the wider,
  // coarser grid takes over past the nearer's edge.
  const TINT_GLSL = `
  // the storm's colours (Settings, Storm tint): as real storms show them, not a filter over everything --
  //  - green: deep in the rain and hail core, lit by sunlight that came through a lot of cloud (the water takes the
  //    red, the low sun's warm light makes it greener): strongest in a late-day supercell's precipitation core;
  //  - blue: the shadowed underside, the rain shafts and the core away from the sun, a cold blue-grey under the sky's
  //    light.  0: plain grey cloud; 1: as seen; 2: stronger.  The light's brightness kept about the same.
  // (3.4.4) by how much rain there is, not only its share of what is there: light rain and the thin shafts round the
  // RFD stay grey, moderate rain turns a slate blue, and only a heavy core goes green.  Before, any shaft that was
  // mostly rain under thick cloud took the whole green and the whole blue at once, a flat teal
  uniform float stormTint;
  vec3 stormTintC(vec2 s, float sg, float ts, float skyv) {
    if (stormTint <= 0.0) return vec3(1.0);
    float rs = clamp(s.y / (sg + 1e-6), 0.0, 1.0);              // the rain and hail's share here
    float ra = smoothstep(0.15, 1.8, s.y);                       // how much: light rain (~10 km visibility) to heavy
    float rh = smoothstep(1.5, 6.0, s.y);                        // a heavy rain and hail core
    float deep = 1.0 - exp(-0.05 * ts);                          // the sunlight's way in through the cloud
    float low = 1.0 - smoothstep(0.1, 0.65, sunDir.z);           // a low sun: the warmer light, the greener core
    float day = smoothstep(-0.04, 0.06, sunDir.z);
    float g = clamp(smoothstep(0.15, 0.7, rs) * rh * deep * (0.5 + 0.5 * low) * day * 1.3, 0.0, 1.0);
    // the shadowed cloud keeps its blue; where the rain is, its blue goes with its amount (grey when light)
    float b = clamp(0.6 * rs * ra + 0.6 * (1.0 - skyv) * mix(1.0, 0.35 + 0.65 * ra, rs), 0.0, 1.0) * (1.0 - 0.5 * g);
    // a slate blue (less green in it than before, which read as teal) and a core green with more of the yellow in it
    vec3 c = mix(vec3(1.0), vec3(0.72, 1.08, 0.86), g) * mix(vec3(1.0), vec3(0.82, 0.91, 1.20), b);
    return max(mix(vec3(1.0), c, stormTint), vec3(0.0));
  }
`;

  const FAR_GLSL = `
  uniform sampler3D farT0, farT1; uniform ivec2 farHas; uniform vec4 farBox[2]; uniform vec2 farTop, farCell;
  vec3 farU(vec3 p, int i) {
    vec4 b = farBox[i];
    return vec3((p.x - b.x) / (b.z - b.x), (p.y - b.y) / (b.w - b.y), p.z / farTop[i]);
  }
  float farEdge(vec3 u, float w) {
    if (any(lessThan(u, vec3(0.0))) || any(greaterThan(u, vec3(1.0)))) return 0.0;
    vec2 e = min(u.xy, 1.0 - u.xy) / w;
    return clamp(min(e.x, e.y), 0.0, 1.0);
  }
  vec3 farWarp(vec3 k, float cell) {
    vec3 q = k / (cell * 3.0);
    return vec3(textureLod(noiseTex, q, 2.0).rg, textureLod(noiseTex, q.zxy + 0.41, 2.0).r) - 0.5;
  }
  // extinction per km (cloud, precipitation) of the far cloud at p, less the box's own share there (media() fades
  // the box's sides over 3 %), and in lt its light (optical depth to the sun, to the sky: each tier's own light
  // pass); warpK: the sub-grid warp, in cells
  vec2 farMedia(vec3 p, float warpK, out vec2 lt) {
    lt = vec2(0.0);
    vec3 ub = vec3(p.x / size.x + 0.5, p.y / size.y + 0.5, 0.5);
    float wb = p.z > size.z ? 0.0 : farEdge(ub, 0.03);
    if (wb >= 0.999) return vec2(0.0);
    vec3 k = p * toKm + kmOrigin;
    vec4 c = vec4(0.0);
    float w0 = 0.0;
    if (farHas.x == 1) {
      vec3 u = farU(p, 0);
      w0 = farEdge(u, 0.08);
      if (w0 > 0.0) {
        if (warpK > 0.0) u += farWarp(k, farCell.x) * warpK / vec3(textureSize(farT0, 0));
        c = textureLod(farT0, u, 0.0);
      }
    }
    vec2 m = gkg(c.rg) * w0;
    lt = c.ba;
    if (farHas.y == 1 && w0 < 1.0) {
      vec3 u = farU(p, 1);
      float w1 = farEdge(u, 0.04);
      if (w1 > 0.0) {
        if (warpK > 0.0) u += farWarp(k, farCell.y) * warpK / vec3(textureSize(farT1, 0));
        vec4 c1 = textureLod(farT1, u, 0.0);
        m += gkg(c1.rg) * w1 * (1.0 - w0);
        lt = w0 > 0.0 ? mix(c1.ba, c.ba, w0) : c1.ba;
      }
    }
    lt = exp2(lt) - 1.0;
    return vec2(25.0 * m.x, rain * rainExt(m.y)) * density * (1.0 - wb) * (dnRho > 0.5 ? vec2(CLOUD_AIR, 1.0) * airRho(p.z * toKm.z) : vec2(1.0));
  }
  vec3 farMarch(vec3 ro, vec3 rd, float tg, float jit, vec3 haze, vec3 amb, vec3 wd, float kmPerW, out float Tf) {
    Tf = 1.0;
    vec3 col = vec3(0.0);
    if (farHas.x + farHas.y == 0) return col;
    int o = farHas.y == 1 ? 1 : 0;
    vec4 b = farBox[o];
    vec3 t0 = (vec3(b.xy, 0.0) - ro) / rd, t1 = (vec3(b.zw, farTop[o]) - ro) / rd;
    vec3 tmn = min(t0, t1), tmx = max(t0, t1);
    float ta = max(max(tmn.x, tmn.y), max(tmn.z, 0.0)), tb = min(min(tmx.x, tmx.y), tmx.z);
    // the box's inner part is its own cloud's alone: from where the ray leaves it
    vec3 il = vec3(-size.x * 0.47, -size.y * 0.47, -1e3), ih = vec3(size.x * 0.47, size.y * 0.47, size.z);
    if (all(greaterThan(ro, il)) && all(lessThan(ro, ih))) {
      vec3 e = max((il - ro) / rd, (ih - ro) / rd);
      ta = max(ta, min(min(e.x, e.y), e.z));
    }
    float kmPer = length(rd * toKm);
    tb = min(min(tb, tg), 4.5 * hazeKm / kmPer);                // past this the haze has it all
    if (tb <= ta) return col;
    float cth = dot(rd, litDir), cell = farHas.x == 1 ? farCell.x : farCell.y;
    float t = ta + jit * clamp(ta * kmPer * 0.01, 0.3, 8.0) / kmPer;
    for (int i = 0; i < 400; i++) {
      if (t > tb || Tf < 0.01) break;
      float dk = t * kmPer;
      float sk = clamp(dk * 0.01, max(0.3, 0.35 * cell), 8.0);  // km: the step grows with the distance
      vec3 p = ro + rd * t;
      vec2 lt;
      vec2 s = farMedia(p, dk < 250.0 ? 1.5 * detail : 0.0, lt);
      float sg = sig(s);
      if (sg <= 1e-3) { t += 2.0 * sk / kmPer; continue; }
      float ts = lt.x, tu = lt.y;
      float L = 0.0, aa = 1.0, bb = 1.0, cc = 1.0;
      for (int q = 0; q < 3; q++) {
        L += aa * exp(-bb * ts) * mix(hg(cth, 0.7 * cc), hg(cth, -0.25 * cc), 0.3);
        aa *= 0.5; bb *= 0.4; cc *= 0.5;
      }
      float skyv = exp(-0.45 * tu);
      float hgt = clamp(p.z / size.z * 2.0, 0.0, 1.0);
      float albedo = mix(0.98, 0.78, s.y / (sg + 1e-6));
      float skyA = litSky > 0.0 ? 0.502 * pow(1.0 + 0.0064 * tu, -2.7)
                 : 0.9 * fdiff(tu) + (0.18 + 0.42 * skyv) * (0.55 + 0.45 * hgt) * (0.45 + 0.55 * exp(-0.12 * ts));
      vec3 S = albedo * (flashAt(p) + SUN * max(litDir.z, 0.0) * 1.1 * fdiff(ts) + SUN * L * 4.5 + amb * skyA);
      S *= stormTintC(s, sg, ts, skyv);
      S = mix(S, haze * mix(0.5, 1.0, skyv), 1.0 - exp(-dk / hazeKm));
      float al = 1.0 - exp(-sg * sk);
      col += Tf * al * S;
      Tf *= 1.0 - al;
      t += sk / kmPer;
    }
    return col;
  }
`;

  // the 3-D view's cloud shader with a contrast control on the cloud alone (the ground and sky as they are):
  // dark bases darker, sunlit towers brighter, around a mid grey in log light
  // What the light goes by is settled (litNear, litCubic, litSky: 1), but as uniforms the compiler had to keep all that they
  // leave out: 3.4.9's relief alone is two more copies of media(), never reached.  A program's size costs time in itself (on an M5
  // Pro a quarter of the cloud pass; the picture is the same), so they are constants, except in the debug programs (dbgProg),
  // where they can still be changed
  function cloudSource(dev = false) {
    let src = cloudParts();
    if (!dev) for (const [a, b] of [['uniform float litNear, litCubic;', 'const float litNear = 1.0, litCubic = 1.0;'], ['uniform float litSky;', 'const float litSky = 1.0;']])
      if (src.split(a).length === 2) src = src.replace(a, b);
      else console.warn('chase: light switch not found:', a);
    return src;
  }
  function cloudParts() {
    let src = L().FS_CLOUD;
    const head = 'in vec2 ndc; out vec4 frag;', tail = 'vec3 c = col + T * bg;';
    if (!src.includes(head) || !src.includes(tail)) return src;
    // geoWins: with the detailed map the geometry (the map, the cars on it) is never hidden by the model's coarser ground
    // gfxOn: Settings, Experimental graphics (1 on): the storm's coloured light on the detailed map (geoHooks)
    src = src.replace(head, head + '\n  uniform float cloudContrast; uniform int geoWins; uniform float gfxOn, gndA;' + NIGHT_UNI + RAIN_GLSL);
    // a nest's weight goes by its window, not by its texture's box, which holds both its places while it moves (setVolume): the
    // window of the old place (winA) fades into that of the new (winB).  One box gliding over covered corners that neither holds
    const nBoxes = 'uniform vec4 insBox[4];', nEdge = '    vec2 e = min(u.xy, 1.0 - u.xy);\n    return smoothstep(0.0, 1.0, clamp(min(min(e.x, e.y), 1.0 - u.z) / 0.2, 0.0, 1.0));';
    if (src.split(nBoxes).length !== 2 || src.split(nEdge).length !== 2) throw new Error('chase: nest weight hook not found');
    src = src.replace(nBoxes, nBoxes + ' uniform vec4 detBox[4], winA[4], winB[4]; uniform float winK;\n  float winAt(vec2 p, vec4 w, float z) { vec2 q = (p - w.xy) / (w.zw - w.xy), e = min(q, 1.0 - q); return smoothstep(0.0, 1.0, clamp(min(min(e.x, e.y), z) / 0.2, 0.0, 1.0)); }').replace(nEdge, `    float w = winAt(p.xy, winB[i], 1.0 - u.z);
    return winK < 1.0 ? mix(winAt(p.xy, winA[i], 1.0 - u.z), w, winK) : w;`);
    // the cloud's detail carried with the storm (FLOW_GLSL): media() as volume.js's, its detail from flowK's coordinates
    const media = 'vec2 media(vec3 p, int mode) {', ret = '    return s;\n  }\n  float sig(vec2 s)';
    const m0 = src.indexOf(media), m1 = src.indexOf('\n  float sig(vec2 s)');
    if (m0 >= 0 && m1 > m0 && src.slice(m0, m1).includes('vec3 k = p * toKm + kmOrigin;')) {
      src = src.slice(0, m0) + MEDIA_GLSL.trim() + src.slice(m1);
    } else console.warn('chase: the cloud\'s media() not as expected; its detail stays put');
    // the detailed map's pixels (distance stored negative): already lit as under a clear sky, taken wherever they
    // are (the model's coarser ground would otherwise cut through them), then darkened by the cloud's shadow and
    // the sky the cloud hides.  With gfxOn that light is coloured as a storm's (mapL): the sun warm when low where it
    // gets in under the anvil, the sky's light a cool blue-grey, the light through the cloud cooler under the rain and
    // green under a deep core (stormTintC with the cloud and rain 1.2 km over the point), about as bright as the grey
    // it replaces so the exposure stays put.  stormTintC only if its hooks below will place it
    const tintOk = src.split('  void main() {').length === 2 && src.split('          float fog = 1.0 - exp(-t * kmPer / hazeKm);').length === 2;
    const geoHooks = [
      ['bool tree = false; vec4 ga = vec4(0.0);', 'bool tree = false; vec4 ga = vec4(0.0); bool prelit = false;'],
      ['float tt = texture(geoT, su).r;', 'float tr = texture(geoT, su).r, tt = abs(tr);'],
      ['if (tt > 0.0 && tt < tg) { tg = tt; tree = true; ga = texture(geoA, su); }',
       'if (tt > 0.0 && (tt < tg || tr < 0.0 || geoWins == 1)) { tg = tt; tree = true; ga = texture(geoA, su); prelit = tr < 0.0; }'],
      ['vec3 grd = alb * (SUN * sl * lit * 0.35 + amb * (0.10 + 0.30 * skyv) * (0.6 + 0.4 * n.z));',
       'vec3 grd = alb * (SUN * sl * lit * 0.35 + amb * (0.10 + 0.30 * skyv) * (0.6 + 0.4 * n.z));\n' +
       '      grd += alb * (SUN * max(sunDir.z, 0.0) * 0.35 * fdiff(lt.x) + amb * 0.3 * fdiff(lt.y));\n' +
       '      // (the map is lit as by day: under a low sun its light and the sky\'s go by the air\'s)\n' +
       '      vec3 sunG = sunK[0], skyG = pow(min(skyK, vec3(1.0)), vec3(0.35)) * (1.0 + 1.2 * smoothstep(-0.05, 0.05, sunDir.z) * (1.0 - smoothstep(0.1, 0.4, sunDir.z))); float gndUp = smoothstep(-0.02, 0.2, sunDir.z);\n' +
       '      vec3 mapL = sunG * (0.68 * lit * gndUp + 0.7 * fdiff(lt.x)) + 0.32 * (0.25 + 0.75 * skyv) * skyG;\n' +
       '      if (prelit && gfxOn > 0.5) {\n' +
       '        vec2 so = media(g + vec3(0.0, 0.0, 1.2 / toKm.z), 0);\n' +
       '        float rso = clamp(so.y / (sig(so) + 1e-6), 0.0, 1.0);\n' +
       '        vec3 sunL = vec3(1.04, 1.0, 0.94) * sunG;\n' +
       '        vec3 skyL = mix(vec3(0.82, 0.95, 1.22), vec3(0.88, 0.97, 1.12), skyv);\n' +
       '        vec3 difL = mix(vec3(0.88, 0.95, 1.12), vec3(0.80, 0.90, 1.20), rso * smoothstep(0.3, 3.0, so.y))' +
       (tintOk ? ' * stormTintC(so, sig(so), lt.x, skyv)' : '') + ';\n' +
       '        mapL = 0.68 * lit * gndUp * sunL + 0.32 * (0.25 + 0.75 * skyv) * skyL * skyG + 0.7 * fdiff(lt.x) * difL * sunG;\n' +
       '      }\n' +
       '      if (prelit) grd = pow(ga.rgb, vec3(2.2)) * mapL;'],
    ];
    if (geoHooks.every(([a]) => src.includes(a))) for (const [a, b] of geoHooks) src = src.replace(a, b);
    else console.warn('chase: geometry hooks not found; the detailed map is drawn as plain geometry');
    // winter mode's snow on the basic map's ground (what is drawn as geometry gets it from wildfx.js)
    const snowHook = '      if (tree) { alb = pow(ga.rgb', skyFn = '  vec3 sky(vec3 rd) {';
    if (src.split(snowHook).length === 2 && src.includes(skyFn)) {
      src = src.replace(snowHook, '      if (snowG > 0.0) alb = mix(alb, vec3(0.78, 0.82, 0.90), 0.93 * smoothstep(1.0 - snowG - 0.25, 1.0 - snowG + 0.35, v + 0.25 * snowG));\n' + snowHook)
               .replace(skyFn, '  uniform float snowG;\n' + skyFn);
    } else console.warn('chase: snow hook not found; the basic map stays bare in winter mode');
    // night: the sun's light and the sky's faded out under a night sky, the eye adapted (expo); lightning lighting
    // the cloud from inside and everything round; headlights, lamps and lit windows on what is drawn
    const nightHooks = [
      ['  vec3 sky(vec3 rd) {', NIGHT_GLSL + '  vec3 sky(vec3 rd) {'],
      ['    c *= mix(0.45, 1.0, smoothstep(-0.02, 0.3, sunDir.z));\n', '    c *= mix(0.45, 1.0, smoothstep(-0.02, 0.3, sunDir.z));\n' +
       '    c = mix(c, vec3(0.66, 0.53, 0.38) * (0.75 + 0.5 * max(sunDir.z, 0.0)), dustHaze * (0.3 + 0.6 * pow(1.0 - abs(rd.z), 2.0)));\n' +
       '    c = mix(nightSky(rd), c, dayK) + PWS;\n'],
      ['    SUN = mix(vec3(1.0, 0.55, 0.28) * 2.4, vec3(1.0, 0.95, 0.88) * 3.4, low);\n',
       '    SUN = vec3(1.0, 0.95, 0.88) * 3.4 * dayK * sunK[0];\n'],
      ['    vec3 amb = vec3(0.40, 0.50, 0.68);\n', '    // the clear sky lights less as the sun gets low: 0.8 + 15.5 sqrt(sin h) klx (IES clear sky), as a share of that at 38 degrees\n' +
       '    vec3 skyEl = litSky > 0.0 ? skyK : vec3(1.0);\n' +
       '    vec3 amb = mix(nightAmb(), vec3(0.40, 0.50, 0.68) * skyEl, dayK) + flashC;\n'],
      ['    vec3 haze = mix(vec3(0.70, 0.62, 0.55), vec3(0.64, 0.71, 0.80), low);\n',
       '    PWS = pwM > 0 ? pwSky(rd) : vec3(0.0);\n' +
       '    vec3 haze = mix(mix(vec3(0.70, 0.62, 0.55), vec3(0.64, 0.71, 0.80), low), vec3(0.64, 0.51, 0.36), dustHaze) * mix(0.025, 1.0, dayK) + flashC * 0.5 + PWS;\n' +
       '    // under a low sun the air far off has the colour of the sky low down that way, not one pale grey all round\n' +
       '    float hzLow = gfxOn > 0.5 ? (1.0 - smoothstep(0.1, 0.4, sunDir.z)) * (1.0 - dustHaze) : 0.0;\n' +
       '    if (hzLow > 0.0) haze = mix(haze, airHaze(rd) * dayK + nightBase(rd) * (1.0 - dayK) + flashC * 0.5 + PWS, hzLow);\n'],
      // (the map's light mapL from geoHooks; lightning lights it the more in its own blue-white with gfxOn)
      ['      if (prelit) grd = pow(ga.rgb, vec3(2.2)) * mapL;',
       '      if (prelit) grd = pow(ga.rgb, vec3(2.2)) * mapL * mix(0.03 + 0.03 * moonK, 1.0, dayK);\n' +
       '      if (prelit) grd += alb * flashC * (gfxOn > 0.5 ? vec3(1.0, 1.1, 1.3) : vec3(0.4));\n' +
       '      grd += alb * headLight(g, n);\n' +
       '      if (pwN > 0) grd += alb * powerLight(g, n);\n' +
       '      if (tree) {\n' +
       '        vec4 E = texture(geoE, gl_FragCoord.xy / vec2(textureSize(geoT, 0)));\n' +
       '        grd += E.a > 0.5 ? E.rgb * E.rgb * 1.4 * lampK : alb * E.rgb * 3.0;\n' +
       '      }'],
      ['    c = aces(c * 0.85);', '    c = aces(c * 0.85 * expo);'],
      // the sun's disk 8x the sunlight, which the air has reddened and dimmed (sunK), its glow halved when low
      ['    SUNC = SUN * (smoothstep(0.99955, 0.9998, s) * 8.0 + pow(s, 80.0) * 0.10);\n',
       '    SUNC = SUN * (smoothstep(0.99955, 0.9998, s) * 8.0 + pow(s, 80.0) * mix(0.05, 0.10, smoothstep(0.0, 0.35, sunDir.z)));\n'],
    ];
    if (nightHooks.every(([a]) => src.split(a).length === 2)) for (const [a, b] of nightHooks) src = src.replace(a, b);
    else console.warn('chase: night hooks not found:', nightHooks.filter(([a]) => src.split(a).length !== 2).map(([a]) => a.trim().slice(0, 40)));
    // the physical clear sky (physSky in NIGHT_GLSL) in place of the gradient with Experimental graphics on: its sun
    // disk, the dryline's dust, the night sky's fade and the power flashes' glow still go on top (the lines after it)
    const skyHook = '    c = mix(c, vec3(0.66, 0.53, 0.38)';
    if (src.split(skyHook).length === 2 && src.includes('vec3 physSky(vec3 rd)')) {
      src = src.replace(skyHook, '    if (gfxOn > 0.5) c = physSky(rd);\n' + skyHook);
    } else console.warn('chase: sky hook not found; the sky stays the gradient');
    // at night the alpha is how much of the sky shows (the light through all the cloud, near and far; none on the
    // ground or a tree or building): the star pass (drawStars) adds the stars by it and puts it back to 1
    const outHook = '    frag = vec4(pow(c, vec3(1.0 / 2.2)), 1.0);';
    if (src.split(outHook).length === 2) {
      src = src.replace(outHook, '    frag = vec4(pow(c, vec3(1.0 / 2.2)), gndA > 0.5 && tg < 1e8 ? 0.0 : dayK < 0.95 ? (tg < 1e8 ? 0.0 : clamp(T, gndA * 0.008, 1.0)) : 1.0);');
    } else console.warn('chase: cloud output hook not found; no stars');
    // the nests' cloud (volume.js nested): each blended into the next coarser one round it -- in volume.js's own
    // shaders now (both views had the frontlit box edge), so nothing to hook here
    // the tornado's dust (DUST_GLSL): its share of each step's extinction (taken before the light's own reads of
    // media()), a dull albedo and its colour, the brown-grey of the Plains' dry soil (~0.62, 0.52, 0.42 lit)
    const dustHooks = [
      ['        vec2 s = media(p, 2);\n        float sg = sig(s);\n', '        vec2 s = media(p, 2);\n        float sg = sig(s);\n        float dsh = clamp(gDust / (sg + 1e-6), 0.0, 1.0);\n'],
      ['float albedo = mix(0.98, 0.78, s.y / (sg + 1e-6));', 'float albedo = mix(mix(0.98, 0.78, s.y / (sg + 1e-6)), 0.5, dsh);'],
      ['          float fog = 1.0 - exp(-t * kmPer / hazeKm);', '          S *= mix(vec3(1.0), vec3(1.0, 0.84, 0.68), dsh);\n          float fog = 1.0 - exp(-t * kmPer / hazeKm);'],
    ];
    if (dustHooks.every(([a]) => src.split(a).length === 2)) for (const [a, b] of dustHooks) src = src.replace(a, b);
    else console.warn('chase: dust hooks not found; the tornado\'s dust drawn as rain');
    // the light coming up off the ground
    const sHook = 'vec3 S = albedo * (SUN * L * 4.5 + ';
    const mWd = 'vec3 wd = normalize(sunDir / toKm);', mC = '      float cth = dot(rd, sunDir);', mSky = '    vec3 bg = sky(rd);\n';
    // (after sky(): the sun's disc is not to show in the moon's light)
    if ([mWd, mC, mSky].every(h => src.split(h).length === 2)) src = src.replace(mWd, 'vec3 wd = normalize(litDir / toKm);').replace(mC, '      float cth = dot(rd, litDir);').replace(mSky, mSky + '    SUN += MOONC * litMoon;\n');
    else console.warn('chase: moonlight hooks not found');
    // and the light diffused down through the cloud above (fdiff): the storm's base grey, not black
    if (src.includes(sHook) && src.includes(media) && src.includes(ret)) {
      src = src.replace(sHook, 'vec3 S = albedo * (bounceAt(p, amb) + flashAt(p) + SUN * max(litDir.z, 0.0) * 1.1 * fdiff(ts) + amb * 0.9 * fdiff(lt.y) + SUN * L * 4.5 + ');
    } else console.warn('chase: ground bounce hook not found');
    // the march through the nests at their own resolution (nestDt): the same step for the extinction and the advance;
    // fine only in cloud (the funnel, the wall cloud), not through rain alone, which is smooth and would cost the most
    // (every step lit)
    // Keep adjacent rays out of lockstep without a diagonal screen pattern.
    // A stable pixel phase avoids crawling when the camera or model pauses.
    src = src.replace(/float jit = fract\(52[^;]+;/, `
    highp uvec2 px = uvec2(gl_FragCoord.xy);
    highp uint hsh = px.x * 1597334677u ^ px.y * 3812015801u;
    hsh ^= hsh >> 16u;
    hsh *= 2246822519u;
    hsh ^= hsh >> 13u;
    float jit = (float(hsh >> 8u) + 0.5) / 16777216.0;
    // Assign all four depth quarters once in each 2x2 neighbourhood. Shuffle
    // their order per tile so the phase cannot form a repeating diagonal.
    highp uvec2 tile = px >> 1u;
    highp uint perm = tile.x * 2246822519u ^ tile.y * 3266489917u;
    perm ^= perm >> 16u;
    highp uint lane = (px.x & 1u) + 2u * (px.y & 1u);
    highp uint quarter = (lane * (1u + (perm & 2u)) + (perm >> 2u)) & 3u;
    float phase = (float(quarter) + jit) * 0.25;`);
    // The search for raised ground: only the part of the ray under its highest point.
    const flHook = '    vec3 col = vec3(0.0); float T = 1.0;\n';
    if (src.split(flHook).length === 2) src = src.replace(flHook, '    amb -= (1.0 - flashDim(flashL.b)) * flashL;\n' + flHook);
    else console.warn('chase: flash light hook not found');
    const gHook = '      for (int i = 0; i < 1000; i++) {\n        float t = min(tn + (float(i) + jit) * ds, te)', gEnd = '        if (t >= te) break;\n        ta = tb;';
    if (src.split(gHook).length === 2 && src.split(gEnd).length === 2) {
      src = src.replace(gHook, `      float i0 = rd.z < 0.0 ? max(0.0, floor(((gHi - ro.z) / rd.z - tn) / ds) - 1.0) : 0.0;
      ta = tb = min(tn + i0 * ds, te);
      for (int i = 0; i < 1000; i++) {
        float t = min(tn + (i0 + float(i) + jit) * ds, te)`).replace(gEnd, `        if (t >= te || (rd.z >= 0.0 && ro.z + rd.z * t > gHi)) break;
        ta = tb;`).replace('uniform sampler2D gnd;', 'uniform float gHi; uniform sampler2D gnd;');
    } else console.warn('chase: ground search hook not found');
    // At grazing angles the unbounded fallback plane used a different
    // asymptotic colour than the adjacent sky ray. Only distant, fogged
    // ground approaches the sky radiance. Keep the solar disk occluded.
    src = src.replace('      SUNC = vec3(0.0);',
      '      vec3 horizonSky = max(bg - SUNC, vec3(0.0));\n      SUNC = vec3(0.0);')
      .replace('      float dist = length((g - ro) * toKm);',
        '      float dist = length((g - ro) * toKm);\n' +
        '      if (!tree) grd = mix(grd, horizonSky, smoothstep(0.65, 1.5, dist / hazeKm));')
      .replace('      bg = mix(grd, haze * mix(0.5, 1.0, skyv),',
        '      vec3 air = mix(haze * mix(0.5, 1.0, skyv), horizonSky, tree ? 0.0 : smoothstep(0.65, 1.5, dist / hazeKm));\n      bg = mix(grd, air,');
    const marchHooks = [
      ['float t = tn + dt * jit;', `float lastClear = tn;
      detailLod = clamp(log2(4.0 * dt * kmPer / detailKm), 0.0, 2.5);
      sampledCell = size.x * texel.x;
      gStepKm = dt * kmPer;
      float t = tn + nestDt(ro + rd * tn, dt, 0.6) * phase;
      // A varying nest stride can collapse distinct start phases onto the
      // same shell. Decorrelate the spacing as well, with unit mean and
      // matching optical depths. Keep the seed fixed for native stills.
      float rayScale = 1.0 + marchJ.y * (fract(phase * 3.0 + 0.37) - 0.5);
      bool entering = true;
      bool haveS = false;
      float srch = 0.0, back = tn, hit = tn;                    // (srch: probes left, -1 after the last)
      float grown = gStepKm; vec3 lastS = vec3(0.0);
      // In the tornado's dust the first stretch counts too. It was left out, a
      // different length for every pixel: a dotted ground up close.
      float lead = 0.0;
      if (dustOn == 1) {
        float gd = dustAt(ro + rd * min(tn + 0.02 / kmPer, 0.5 * (tn + tf)));
        if (gd > 0.3) {
          t = min(t, tn + min(0.2 / gd / kmPer, tf - tn) * phase);
          lead = t - tn;
        }
      }`],
      ['for (int i = 0; i < 900; i++) {', 'for (int i = 0; i < 2400; i++) {'],
      ['        vec2 s = media(p, 2);\n', '        gStepKm = dt * kmPer; gFineKm = stepKmAt(t * kmPer, gStepKm);\n        vec2 s = media(p, 2);\n'],
      ['        float dsh = clamp(gDust / (sg + 1e-6), 0.0, 1.0);\n', `        float dsh = clamp(gDust / (sg + 1e-6), 0.0, 1.0);
        if (srch > 0.0) {                                       // looking for the edge between back (clear) and hit (not)
          if (sg > 1e-3) hit = t; else back = t;
          srch -= 1.0;
          if (srch > 0.5 && (hit - back) * kmPer > gFineKm) { t = mix(back, hit, 0.5); continue; }
          srch = -1.0;                                          // found: goes on from its near end
          if (sg <= 1e-3) { t = hit; continue; }
        }\n`],
      ['if (sg <= 1e-3) { t += dt * 1.8; continue; }', `if (sg <= 1e-3) {
          // Clear air: whole strides over what is known to be empty, so the
          // samples that count stay where they were. Next to a fine nest's
          // cloud shorter ones: a 3-cell stride stepped right over a funnel.
          float go = stepForCell(p, dt * 1.8, 1.5, sampledCell) * rayScale;
          srch = 0.0;
          float run = clearAhead(p, rd).x;
          if (run > go) {
            t += floor(run / go) * go;
            lastClear = t - go;
          } else {
            lastClear = t;
            t += max(run, min(go, stepForCell(p, min(dt * 1.8, marchJ.w * min(gStepKm, marchA.z * gFineKm) / kmPer), 0.6, sampledCell) * rayScale));
          }
          entering = true;
          continue;
        }
        // Recover the thin leading edge skipped by a long clear-air step: only
        // straight out of clear air. After dust or rain it took the ray back
        // to before them, and they were counted twice in front of a funnel.
        // (3.4.10) Halved until the stretch the edge can lie in is no longer than a step.  Each probe is a pass of this loop with
        // its one read of media(): a read of its own here made the neighbours' rays wait, and the program longer
        if (entering && srch == 0.0 && nearStep.w > 0.0 && s.x > 0.15 * sg) { back = lastClear; hit = t; srch = nearStep.w; t = mix(back, hit, 0.5); continue; }
        bool fresh = entering;
        entering = false; srch = 0.0;
        float cloudPart = smoothstep(0.08, 0.36, s.x / (sg + 1e-6));
        // In a close rain-wrapped nest the 4-cell rain step could skip an
        // entire funnel. Keep the old distant and Simulation Priority cost.
        float rainStep = quality > 0 && insN > 0 ? mix(2.0, 4.0, smoothstep(1.5, 4.0, t * kmPer)) : 4.0;
        // (3.4.10) by what a step adds to the picture: longer deep inside (in thin cloud at an edge it made dots).  It grows by nearStep.z at most from one step to the next: thin air before a dense core is no surprise
        if (fresh) grown = 2.0 * gFineKm;
        float dk = min(clamp(marchK.x / max(sg * T, 1e-4), gFineKm, max(gStepKm, mix(marchK.y, gStepKm, smoothstep(0.5 * marchJ.x, marchJ.x, T)))), max(grown * nearStep.z, gFineKm));
        if (quality == 0) dk = gStepKm;
        grown = dk;
        float dl = dk * gRef / kmPer, deep = mix(marchJ.z, 1.0, smoothstep(0.08, 0.5, T));
        float stride = stepForCell(p, dl, mix(rainStep, 0.6, cloudPart) * deep, sampledCell) * rayScale;
        // A long step in thin cloud ended anywhere in the dense cloud behind it, each pixel at another depth of its lit
        // skin: grain.  One look at where it would end, and it goes only as far as what is there adds little to the picture.
        if (quality > 0 && marchA.x > 0.0 && cloudPart > 0.0 && stride * kmPer > 2.0 * gFineKm) {
          vec3 q = p + rd * stride;
          float sq = 25.0 * gkg(gridAt(q, false)).x * density * (dnRho > 0.5 ? CLOUD_AIR * airRho(q.z * toKm.z) : 1.0);
          if (sq > 1.5 * sg) stride = clamp(marchA.x / max(sq * T, 1e-4), marchA.y * gFineKm, stride * kmPer) / kmPer;
        }
        // Rain and dust in front of a funnel: the long stride only as far as
        // there is no cloud. From there the cloud's own step, or one faint
        // sample of rain carried the ray through the funnel unseen.
        if (insN > 0 && cloudPart < 1.0) {
          float fine = stepForCell(p, dl, 0.6, sampledCell) * rayScale;
          if (stride > fine) {
            // The grids asked at the fine step's own points, up to the first with cloud, or until taking
            // this sample's rain for theirs would be off by a hundredth of the picture.
            // (clearAhead goes by blocks of 4 voxels: under a cloud base it gave 0 all the way along a level ray)
            float open = fine, off = 0.0;
            for (int j = 0; j < 8 && open < stride; j++) {
              vec2 c = gridAt(p + rd * (open + fine), false);
              off += T * abs(rain * rainExt(gkg(c).y) * density - rainHere) * fine * kmPer;
              if (c.x * 255.0 > 0.5 || off > 0.01) break;
              open += fine;
            }
            stride = min(stride, open);
          }
        }
        // The tornado's dust is far finer than the cells the step goes by.
        // Where it is dense, steps by its own depth, ahead of the ray too.
        if (dustOn == 1) {
          float gd = max(dsh * sg, max(dustAt(p + rd * stride * 0.5), dustAt(p + rd * stride)));
          if (gd > 0.3) stride = min(stride, max(0.006, 0.2 / gd) / kmPer * rayScale);
        }`],
      ['float ds = dt * kmPer;', 'float ds = (min(stride, tf - t) + lead) * kmPer;\n        lead = 0.0;\n' +
        '        float wS = T * (1.0 - exp(-sg * ds));\n' +
        '        if (haveS && wS < marchK.z) {              // (hardly seen: the last light again, twice running only behind most of the cloud)\n' +
        '          haveS = T < 0.1; col += wS * lastS; FAINT T -= wS; t += stride; continue;\n        }'],
      ['          float al = 1.0 - exp(-sg * ds);\n', '          float al = 1.0 - exp(-sg * ds);\n          if (T * (1.0 - al) < marchK.w) al = 1.0;\n          lastS = S; haveS = true;\n'],
      ['        t += dt;\n', '        t += stride;\n'],
    ];
    if (src.includes(media) && src.includes(ret)) {
      // Trilinear and cross-snapshot filtering in log(1 + optical depth): a
      // dense corner no longer blackens the entire neighbouring clear cell.
      src = src.replace('return texture(lightTex, uvw).rg;', 'return readShadow(uvw);');
      src = src.replace(media, `
  vec2 readShadow(vec3 uvw) { return exp2(texture(lightTex, uvw).rg) - 1.0; }
  ` + FLOW_GLSL + '\n  ' + media);
      if (marchHooks.every(([a]) => src.includes(a))) for (const [a, b] of marchHooks) src = src.replace(a, b);
      else console.warn('chase: march hooks not found; the nests are marched at the box\'s step');
    }
    // A wall cloud shares the overhead deck's diffuse shadow. Only adjust
    // condensate below 2 km, preserving rain, dust and the direct sun.
    src = src.replace('float skyv = exp(-0.45 * lt.y);', `
          float wall = cloudPart * (1.0 - smoothstep(0.8, 2.0, p.z * toKm.z));
          if (wall > 0.0 && useLight == 1 && litSky <= 0.0) {
            vec3 above = vec3(p.xy / size.xy + 0.5, (p.z + 0.55 / toKm.z) / size.z);
            vec2 deck = readShadow(above);
            float cover = smoothstep(0.8, 5.0, deck.y);
            lt.y = mix(lt.y, deck.y, wall * cover * 0.35);
            ts = mix(ts, deck.x, wall * cover * 0.35);
          }
          float skyv = exp(-0.45 * lt.y);`);
    // The light volume has the box's ~500 m cells: a funnel 100-300 m wide in a fine nest hardly shadowed itself, and
    // with the sun behind it scattered nearly the whole of its light forward -- as bright as the sky it should have
    // stood dark against.  Its own depth toward the sun over the next 0.44 km, from the nest that holds it.
    if (src.split('float ts = lt.x;').length === 2) src = src.replace('float ts = lt.x;', `float ts = lt.x;
          float fineK = insN > 0 && useLight == 1 && dayK + litMoon > 0.0 ? (1.0 - smoothstep(0.25, 0.5, sampledCell * toKm.x)) * smoothstep(0.15, 0.4, s.x / (sg + 1e-6)) : 0.0;
          if (litNear <= 0.0) { if (fineK > 0.0) ts = max(ts, fineK * nestSun(p, wd / kmPerW)); }
          // only where the sun still shows (past a depth of 20 its light is under 5 %) and the pixel sees the sample
          float litK = useLight == 1 && dayK + litMoon > 0.0 ? 1.0 - smoothstep(10.0, 20.0, lt.x) : 0.0;
          if (litCubic > 0.0 && litK > 0.0 && T > 0.03)
            ts += (sunCubic(vec3(p.xy / size.xy + 0.5, p.z / size.z)) - lt.x) * litK * smoothstep(0.03, 0.1, T);
          if (litNear > 0.0 && litK > 0.0) {
            float gap = length(wd * size / vec3(textureSize(lightTex, 0))), nr = 0.0;   // what FS_LIGHT leaves out
            if (fineK > 0.0) nr = fineK * nestNear(p, wd / kmPerW, gap * kmPerW);
            if (fineK < 1.0) {
              // one read half way (its error is 5 % of the light, against 25 to 48 % without).  Without the sub-grid detail:
              // with it (mode 1) the present long steps drew it as grain
              vec2 m = media(p + wd * gap * 0.5, 0);
              // a step deeper than ~1 lands anywhere in the lit skin while its light comes from the front: the near shadow in
              // full there was dark speckle.  So only the step's mean transmittance of it; finer steps bring it in by themselves
              float od = max(sg * ds, 1e-3);
              // the Relief slider: how far that way toward the sun counts as it is, 0.6 in full; at 0 as if the cloud went on
              // evenly from here -- no lumps lit, and the mean shadow kept that the sun's gain (LIT_GAIN) was fitted with
              float near = max(sig(m) - gDust, 0.0);
              if (abs(relief - 0.6) > 0.001) near = max(mix(max(sg - gDust, 0.0), near, relief / 0.6), 0.0);
              nr += (1.0 - fineK) * near * gap * kmPerW * (1.0 - exp(-od)) / od;
            }
            ts += litNear * litK * nr;
          }`);
    else console.warn('chase: nest self-shadow hook not found');
    // (3.4.11) the vortex's relief at this sample, kept before the light's reads of media() write over it
    const swHook = '        float sg = sig(s);\n        float dsh';
    if (src.split(swHook).length === 2) src = src.replace(swHook, '        float sg = sig(s), swK = gSwirl; gSwirl = 0.0;\n        float dsh');
    else console.warn('chase: swirl hook not found');
    const skyOld = 'amb * (0.18 + 0.42 * skyv) * (0.55 + 0.45 * hgt) * (0.45 + 0.55 * exp(-0.12 * ts))', skyTwo = 'amb * 0.9 * fdiff(lt.y) + ';
    const skyLt = 'vec2 lt = lightAt(p, wd, kmPerW);\n', skyRead = 'return exp2(texture(lightTex, uvw).rg) - 1.0;';
    if ([skyOld, skyTwo, skyLt, skyRead].every(h => src.split(h).length === 2)) {
      src = src.replace(skyRead, 'gLt = texture(lightTex, uvw); return exp2(gLt.rg) - 1.0;').replace('vec2 readShadow(vec3 uvw)', 'vec4 gLt = vec4(0.0);\n  vec2 readShadow(vec3 uvw)');
      // (3.4.10) straight from the volume: the march's samples are in the box, and it is always there in Chase (useLight 1).
      // lightAt's shadow rays for a page without one, 11 more copies of media() to compile, stay for the ground outside the box
      src = src.replace(skyLt, 'vec2 lt = readShadow(vec3(p.xy / size.xy + 0.5, p.z / size.z));\n          float skyA = gLt.a;\n          // (worked out anew at every sample that shows: only at a few a ray drew contour lines.  By the cells of the grids shown: texel is the finest this page ever had)\n          float nearC = smoothstep(0.1, 0.4, s.x / (sg + 1e-6));\n          if (litSky > 0.0 && insN > 0 && wS > 0.015 && nearC > 0.0 && T > 0.08) gNear = mix(1.0, nestShade(p, cellFrom(p, size.x / float(textureSize(vol, 0).x))), nearC);\n          float nearK = nearC > 0.0 ? gNear : 1.0;\n          nearK *= max(1.0 + swirl.y * swK, 0.3);   // (a lump sees more of the light round it than a hollow)\n          skyA *= nearK;\n').replace(skyTwo, '');
      src = src.replace('albedo * (bounceAt(p, amb) + ', 'albedo * (nearK * bounceAt(p, amb) + ').replace('* 1.1 * fdiff(ts)', '* 1.1 * fdiff(ts) * nearK');
      src = src.replace(skyOld, `amb * (litSky > 0.0 && useLight == 1 ? skyA : 0.9 * fdiff(lt.y) + ${skyOld.slice(6)})`);
    } else console.warn('chase: sky light hooks not found', [skyOld, skyTwo, skyLt, skyRead].map(h => src.split(h).length - 1));
    // A centred difference along sunlight replaces four axis-aligned reads
    // and a normalized surface normal. Weak gradients now fade continuously.
    // Modulate direct scattering only, leaving flashes and diffuse light alone.
    const iRelief = src.indexOf('          if (relief > 0.0) {');
    const iEnd = src.indexOf('\n          }', iRelief);
    const lightHook = '          vec3 S = albedo * (';
    if (iRelief > 0 && iEnd > iRelief && src.slice(iRelief, iEnd).includes('0.6 * relief);') && src.includes(lightHook)) {
      src = src.slice(0, iRelief) + src.slice(iEnd + '\n          }'.length);
      src = src.replace(lightHook, `          float rlf = relief * dayK * smoothstep(0.10, 0.20, gDkm)
                    * smoothstep(0.15, 0.40, s.x / (sg + 1e-6)) * (1.0 - smoothstep(4.0, 14.0, ts))
                    * smoothstep(0.01, 0.05, T * (1.0 - exp(-sg * ds)));   // (thin or hidden: its two probes would not show)
          rlf *= 1.0 - clamp(litNear, 0.0, 1.0);
          if (rlf > 0.0) {
            vec3 offsetSun = wd * (0.65 / length(wd / (texel * size)));
            float sunward = media(p + offsetSun, 1).x;
            float leeward = media(p - offsetSun, 1).x;
            float slopeSun = (leeward - sunward) / (0.5 + leeward + sunward);
            L *= 1.0 + 0.40 * rlf * slopeSun;
          }
` + lightHook);
    } else console.warn('chase: relief hook not found');
    // (3.4.11) Relief in the shade of a base.  The light volume knows one value a cell there, so the lumps under a base were all lit
    // alike and it was one flat dark sheet.  What light there is comes in mostly from the side where the storm is open: a lump's side to it gets
    // more, the far side less, about evenly, so a base is as dark as before on the whole.  Its strength is a display choice.  (Not in the
    // tornado's own fine nests: their cells hold the lumps themselves)
    const baseHook = '          vec3 S = albedo * (', baseLit = ['bounceAt(p, amb) + ', 'SUN * max(litDir.z, 0.0) * 1.1 * fdiff(ts)', 'amb * (litSky > 0.0 && useLight == 1'];
    if (!BASE_TEX) ; else if (src.split(baseHook).length === 2 && baseLit.every(h => src.split(h).length === 2)) {
      for (const h of baseLit) src = src.replace(h, () => 'shade * ' + h);
      src = src.replace(baseHook, `          // (worked out where a tenth and where half of the ray is used up: a base is opaque within a few steps, its lumps are wider than
          // one.  At every sample it cost a tenth of the cloud pass)
          if (T * exp(-sg * ds) < gShadeT && useLight == 1) {
            gShadeT = gShadeT > 0.6 ? 0.5 : -1.0; gShade = 1.0;
            float bk = smoothstep(0.12, 0.25, sampledCell * toKm.x) * smoothstep(4.0, 12.0, ts) * smoothstep(0.15, 0.40, s.x / (sg + 1e-6));
            if (bk > 0.0) bk *= baseSee(p);
            if (bk > 0.01) {
              // the way to the open side of the storm: how the sky's light grows, over 1.5 cells either way; and a little down
              vec3 q = vec3(p.xy / size.xy + 0.5, p.z / size.z), lc = 1.5 / vec3(textureSize(lightTex, 0));
              vec3 up = vec3(textureLod(lightTex, q + vec3(lc.x, 0.0, 0.0), 0.0).a - textureLod(lightTex, q - vec3(lc.x, 0.0, 0.0), 0.0).a,
                             textureLod(lightTex, q + vec3(0.0, lc.y, 0.0), 0.0).a - textureLod(lightTex, q - vec3(0.0, lc.y, 0.0), 0.0).a, 0.0);
              up = normalize(up / max(length(up), 0.02) + vec3(0.0, 0.0, -0.5));
              // the lumps' own water, not the cloud's: a base's water always thins toward the open side, and going by that lit every
              // base by a third more.  As much up as down in log light, as it shows
              gShade = exp(bk * clamp(baseLump(p, up), -2.5, 2.5));
            }
          }
          float shade = gShade;
` + baseHook);
    } else console.warn('chase: base relief hook not found');
    // the far cloud (FAR_GLSL) behind the box's, in front of the ground and the sky
    const mainHead = '  void main() {';
    // (3.4.10) the sun's gain with the depth complete: fitted to true slabs (handoff light.md, phase 2)
    const LIT_GAIN = '4.7', gainAt = src.split('SUN * L * 4.5');
    if (gainAt.length === 2) src = gainAt.join(`SUN * L * (litNear > 0.0 ? ${LIT_GAIN} : 4.5)`);
    else console.warn('chase: sun gain hook not found');
    // the storm's greens and blues (TINT_GLSL): before the far cloud, which uses them too
    const fogHook = '          float fog = 1.0 - exp(-t * kmPer / hazeKm);';
    if (src.split(mainHead).length === 2 && src.split(fogHook).length === 2) {
      src = src.replace(mainHead, TINT_GLSL + mainHead).replace(fogHook, '          S *= stormTintC(vec2(s.x, max(0.0, s.y - sg * dsh)), sg, ts, skyv);\n' + fogHook);
    } else console.warn('chase: storm tint hooks not found; the cloud stays grey');
    if (src.split(mainHead).length === 2) {
      src = src.replace(mainHead, FAR_GLSL + mainHead);
      src = src.replace(tail, `if (T < 1.0) {                                    // 1 % and less is none, without a step
      float T1 = max(0.0, (T - 0.01) / 0.99);
      col *= (1.0 - T1) / (1.0 - T); T = T1;
    }
    if (T > 0.0) {
      float Tf; vec3 fc = farMarch(ro, rd, tg, jit, haze, amb, wd, kmPerW, Tf);
      col += T * fc; T *= Tf;
    }
    ${tail}`);
    } else console.warn('chase: no place for the far cloud in the cloud shader');
    src = src.replace(tail, `/*quad*/
    if (cloudContrast != 1.0 && T < 0.995) {
      vec3 Lc = col / (1.0 - T);
      // (3.4.10) on the light as it is shown: before the night's gain it crushed every night cloud to black
      // (bright cloud spread no further than 4 x the grey: white already, it only burnt out what form it had)
      // (about the grey of this light: about the day's, dusk went black)
      float piv = 0.55 * (toneExpo > 0.0 ? mix(1.0, clamp(1.15 * expo * dayK * dot(skyK, vec3(0.2126, 0.7152, 0.0722)), 0.15, 1.0), smoothstep(0.0, 0.1, dayK) * (1.0 - smoothstep(0.2, 0.45, sunDir.z))) : 1.0);
      float l = clamp(dot(Lc, vec3(0.2126, 0.7152, 0.0722)) * (toneExpo > 0.0 ? expo : 1.0), 1e-4, 4.0 * piv);
      // (half as strong once the sun is down: under a storm there was nothing left to see)
      col *= pow(l / piv, (cloudContrast - 1.0) * (toneExpo > 0.0 ? mix(0.5, 1.0, smoothstep(-0.05, 0.05, sunDir.z)) : 1.0));
    }
    // toward a low sun cloud scatters its light forward tens of times over: kept under what a screen shows as plain white
    if (T < 0.995 && sunDir.z < 0.45) {
      float lum = dot(col, vec3(0.2126, 0.7152, 0.0722)) / (1.0 - T) * (toneExpo > 0.0 ? expo : 1.0), over = max(lum - 0.8, 0.0);
      if (over > 0.0) col *= mix(1.0, (0.8 + over / (1.0 + over / 0.9)) / lum, 1.0 - smoothstep(0.2, 0.45, sunDir.z));
    }
    ${tail}`);
    // the sun's light on cloud by its height: the tops still lit when the base is in the earth's shadow
    const byHeight = [['SUN * L * ', 2], ['SUN * max(litDir.z, 0.0) * 1.1 * ', 2]];
    if (byHeight.every(([h, n]) => src.split(h).length === n + 1)) for (const [h] of byHeight) src = src.replaceAll(h, h.replace('SUN', 'sunAt(p)'));
    else console.warn('chase: sunlight hooks not found; the cloud lit as at the ground');
    src = src.replace('    /*quad*/\n', () => OFF_QUAD);
    return src;
  }

  // ---------------------------------------------------------------- 3.4.8 temporal clouds: the split cloud pass
  // With the temporal path on (view.temporal, cloudtemporal.js) the cloud pass above runs as two programs, both made
  // from cloudSource() by more string hooks (a hook not found: a warning and the temporal path off, cloudProg as it is):
  //  - cloudLoSource: the cloud alone, marched at a reduced resolution with a per-frame subpixel jitter (tJit: the
  //    ray's offset in NDC, added to the projection) and march start (tSeed), stopped where the ground, the terrain or
  //    what is drawn is (the geometry's distance from the low-res conservative depth, geoT, read at the ray's own
  //    place), no sky, ground or tone mapping.  Two targets: the linear light in front and the transmittance
  //    (vec4(col, T), the far cloud in it: what fed c = col + T * bg before the contrast), and its depths (vec4(tRep:
  //    contribution-weighted, tFront: where 10 % is hidden, reactive 0..1, tStop: where it stopped, 1e4 sky), box units
  //    along the box-space ray.
  //  - surfaceSource: the sky, the ground and what is drawn, lit as in 3.4.7 at full resolution, with the resolved
  //    cloud (tCol: vec4(col, T)) in place of the march, then the 3.4.7 tail (contrast, c = col + T * bg, the sun's disk,
  //    ACES, gamma, the night's alpha).  tDebug > 0: tCol shown as it is (cloudtemporal.js's debug views).
  // (3.4.10) Off draws each 2 x 2 block's four march starts and never put them together: dots along every thin edge.  Each
  // pixel gets its block's mean of the cloud (light and transmittance; the ground, the sky and what is drawn stay sharp).  From the
  // derivatives, so without a pass or a read; Direct3D gives the block's first row and column to all four (coarse), so
  // the last pixel is in its own mean only.  A block across the edge of something drawn or of the ground stays as it is
  const OFF_QUAD = `    {
      vec2 odd = vec2(px & 1u);                                 // (1 in the block's second column, row)
      if (dFdx(odd.x) < 0.0) odd.x = 1.0 - odd.x;               // (a picture turned over, of an odd size)
      if (dFdy(odd.y) < 0.0) odd.y = 1.0 - odd.y;
      float both = dFdx(odd.x * odd.y), fineD = abs(dFdy(both)), ys = 1.0;   // fineD 1: the derivatives are each row's own
      if (fineD < 0.5 && both > 0.5) { odd.y = 1.0 - odd.y; ys = -1.0; }      // coarse ones from the second row (turned over)
      vec2 sg2 = odd * 2.0 - 1.0;
      float own = odd.x * odd.y, tl = (1.0 - odd.x) * (1.0 - odd.y);
      vec4 cq = vec4(col, T), rowS = dFdx(cq * sg2.x), colS = ys * dFdy(cq * sg2.y), c00 = -dFdx(cq * tl);
      vec4 mq = (rowS + colS - c00) / 3.0;
      if (own > 0.5) mq = 0.75 * mq + 0.25 * cq;
      if (fineD > 0.5) mq = 0.5 * dFdy(0.5 * rowS * sg2.y);
      float tf0 = -dFdx(tf * tl), far = max(abs(dFdx(tf)), abs(dFdy(tf)));
      if (fineD > 0.5) { tf0 = tf; far = max(far, abs(dFdy(dFdx(tf)))); }     // (each row's own: the pixel across the corner too, or bright dots along every outline)
      if (max(far, abs(tf - tf0)) < 0.05 * tf) {
        col = max(mq.rgb, vec3(0.0)); T = clamp(mq.a, 0.0, 1.0);
      }
    }\n`;
  const TC_MARCH = '    if (tf > tn) {\n', TC_CONTRAST = '    if (cloudContrast != 1.0 && T < 0.995) {\n';
  const TC_FAR = '      float Tf; vec3 fc = farMarch(';
  // every hook [find, replace] found exactly once, or null (and why); replaced as given (no $ patterns)
  function tcHooks(src, hooks, what) {
    const miss = hooks.filter(([a]) => src.split(a).length !== 2);
    if (miss.length) { console.warn(`chase temporal clouds: ${what} hooks not found:`, miss.map(([a]) => a.trim().slice(0, 48))); return null; }
    for (const [a, b] of hooks) src = src.replace(a, () => b);
    return src;
  }
  function cloudLoSource(dev = false) {
    let src = cloudSource(dev).replace(OFF_QUAD, '');
    const end = src.lastIndexOf('\n  }'), iC = src.indexOf(TC_CONTRAST);
    if (iC < 0 || src.indexOf(TC_CONTRAST, iC + 1) >= 0 || end < iC) { console.warn('chase temporal clouds: no cloud tail'); return null; }
    // reactive (as cloudmotion.js cmMarchReactive, the fine nests' share capped at 0.3): the tornado's fine nests (cells
    // under ~150 m) a little -- their history kept, the vortex itself is cmReactive's in the resolve --, its dust, a flash
    const dsh = src.includes('float dsh = clamp(gDust') ? 'dsh' : '0.0';
    const fine = src.includes('float cellAt(vec3 p)') ? 'insN > 0 ? 0.3 * (1.0 - smoothstep(0.10, 0.18, cellAt(p) * toKm.x)) : 0.0' : '0.0';
    // the tail: the march's own outputs in place of the contrast, the background and the tone mapping
    src = src.slice(0, iC) + `    float tStop = tg < 1e8 ? tg : 1e4;
    float wS = tW + gTn * gFarW;
    float tRep = wS > 1e-4 ? (tWt + gTn * gFarWt) / wS : tStop;
    float tFr = tFront >= 0.0 ? tFront : gFarFront >= 0.0 ? gFarFront : tStop;
    frag = vec4(col, T);
    fragD = vec4(tRep, tFr, tW > 1e-4 ? clamp(tR / tW, 0.0, 1.0) : 0.0, tStop);
    fragNone = vec4(0.0);
    fragD.b += 2.0 * float(aim);   // (reactive: the near march's own weights)` + src.slice(end);
    // the ground's and the drawn things' shading: none (the surface pass's); where they are still stops the march
    const g0 = src.indexOf('    if (tg < 1e8) {\n      vec3 horizonSky');
    const gEnd = '      bg = mix(grd, air, 1.0 - exp(-dist / hazeKm));\n    }\n';
    const g1 = g0 < 0 ? -1 : src.indexOf(gEnd, g0);
    if (g1 < 0) { console.warn('chase temporal clouds: no ground block'); return null; }
    src = src.slice(0, g0) + src.slice(g1 + gEnd.length);
    // (the maps are read by the ground's shading alone: not at all now, so their samplers take no unit)
    for (const a of ['texture(mapTex, uv)', 'texture(mapTex2, u2)']) if (src.split(a).length === 2) src = src.replace(a, 'vec4(0.0)');
    const hooks = [
      // (3.4.11) an empty output at 0 and the two real ones after it: Direct3D's link builds a program for its output 0 alone
      // and the first draw builds it again for the targets it finds, so the whole march was built twice (15 s each)
      ['in vec2 ndc; out vec4 frag;', 'in vec2 ndc; layout(location = 0) out vec4 fragNone; layout(location = 1) out vec4 frag; layout(location = 2) out vec4 fragD;\n' +
       '  uniform vec2 tJit, tAim; uniform float tSeed; uniform vec4 tRay;\n' +
       '  float gFarW = 0.0, gFarWt = 0.0, gFarFront = -1.0, gFarThr = 0.9, gTn = 0.0;'],
      ['    vec3 bg = sky(rd);\n', '    vec3 bg = vec3(0.0);\n'],
      // the ray through the centre of a full-res pixel, and whether it meets the ground (level, or raised: the march's own
      // search, over the part under the highest ground)
      ['  void main() {\n', `  vec3 rayAt(vec2 px, vec2 fs) {
    vec2 nc = (px + 0.5) / fs * 2.0 - 1.0 - tJit;
    vec4 a = invVP * vec4(nc, -1.0, 1.0), b = invVP * vec4(nc, 1.0, 1.0);
    return normalize(b.xyz / b.w - a.xyz / a.w);
  }
  bool onGround(vec3 ro, vec3 rd) {
    if (rd.z < 0.0) return true;
    if (hasG == 0 || ro.z >= gHi) return false;
    vec2 a = (-0.5 * size.xy - ro.xy) / rd.xy, b = (0.5 * size.xy - ro.xy) / rd.xy, lo = min(a, b), hi = max(a, b);
    float tn = max(max(lo.x, lo.y), 0.0), te = min(min(hi.x, hi.y), (gHi - ro.z) / max(rd.z, 1e-9)), ds = length(size) / 500.0;
    float ta = tn, tb = tn, ca = 1e9, cb = gclear(ro + rd * tn), tm;
    for (int i = 0; i < 1000; i++) {
      float t = min(tn + (float(i) + 0.5) * ds, te), c = gclear(ro + rd * t);
      if ((c < 0.0 && t < te) || (cb <= min(ca, c) && gdip(ro, rd, ta, t, tm))) return true;
      if (t >= te) break;
      ta = tb; ca = cb; tb = t; cb = c;
    }
    return false;
  }
  void main() {
`],
      // the march's start (and the far march's) moves each frame (jitM); the terrain search keeps 3.4.7's fixed phase
      // (jit), as the surface pass's, so the low-res terrain stop agrees with the full-res one and the horizon holds still
      ['    float phase = (float(quarter) + jit) * 0.25;', '    float phase = (float(quarter) + jit) * 0.25;\n    float jitM = fract(phase + tSeed);'],
      ['float t = tn + nestDt(ro + rd * tn, dt, 0.6) * phase;', 'float t = tn + nestDt(ro + rd * tn, dt, 0.6) * jitM;'],
      ['fract(phase * 3.0 + 0.37)', 'fract(phase * 3.0 + tSeed + 0.37)'],
      // A ray that ends on the ground or on something drawn takes the centre of the full-res pixel it goes through, as the
      // surface pass meets it there.  On its jittered way the horizon row's ground came nearer or went on to the sky from
      // frame to frame, by kilometres, or the ray ran on under it.  Only the rays into the open sky keep the jitter
      ['    float tg = rd.z < 0.0 ? -ro.z / rd.z : 1e9;\n', `    vec3 rdJ = rd;
    int aim = 0;
    {
      vec2 fs = vec2(textureSize(geoT, 0)), pf = floor((floor(gl_FragCoord.xy) + 0.5 + tRay.xy) / tRay.zw * fs);
      // (3.4.10) The ground's last two rows: at a reduced scale no ray at all goes through one of them in some jitter
      // phases, the next row's ground is several times nearer or farther, and what the resolve then made up was a dark
      // dash. Every other ray whose share of the picture holds such a row's pixel takes it (the others keep their jitter,
      // for the row beside it; they change places each frame). A share of both rows: one ray the last, the next the other.  r0, r1: the first and last full-res rows of this texel's
      // share; aim: 1 + the row taken - r0, told to the resolve
      int turn = (int(gl_FragCoord.x) + int(tAim.y)) & 1;
      if (tAim.x > 0.5) {
        float ty = floor(gl_FragCoord.y), r0 = ceil(ty / tRay.w * fs.y - 0.5), r1 = ceil((ty + 1.0) / tRay.w * fs.y - 0.5) - 1.0;
        if (onGround(ro, rayAt(vec2(pf.x, r0), fs)) && !onGround(ro, rayAt(vec2(pf.x, r1 + 2.0), fs))) {
          float r = r0;                                        // the last of the ground, in this share or up to one row over it
          for (int k = 1; k < 5; k++) { if (r0 + float(k) > r1 + 1.0 || !onGround(ro, rayAt(vec2(pf.x, r0 + float(k)), fs))) break; r += 1.0; }
          bool both = r > r0 && r <= r1;
          if (r > r1 || (both && turn == 1)) r -= 1.0;
          if ((both || turn == 0) && r >= r0 && texelFetch(geoT, ivec2(pf.x, r), 0).r == 0.0) { pf.y = r; aim = 1 + int(r - r0); }
        }
      }
      rd = rayAt(pf, fs);
    }
    float tg = rd.z < 0.0 ? -ro.z / rd.z : 1e9;
`],
      ['    float tf = min(tx, tg);\n', '    if (tg > 1e8) { rd = rdJ; aim = 0; }\n    float tf = min(tx, tg);\n'],
      // the geometry's distance (gb.dist, full res) of the very pixel this ray goes through: no low-res minimum, so a
      // gap between trees or wires is marched to the sky as in 3.4.7 (prelit map pixels negative, as there)
      ['vec2 su = gl_FragCoord.xy / vec2(textureSize(geoT, 0));',
       'vec2 su = (floor(gl_FragCoord.xy) + 0.5 + tRay.xy) / tRay.zw; ivec2 gsz = textureSize(geoT, 0);   // (as the resolve finds it)\n      ivec2 gpx = clamp(ivec2(su * vec2(gsz)), ivec2(0), gsz - 1);'],
      ['float tr = texture(geoT, su).r, tt = abs(tr);', 'float tr = texelFetch(geoT, gpx, 0).r, tt = abs(tr);'],
      ['ga = texture(geoA, su);', ''],
      ['    vec3 col = vec3(0.0); float T = 1.0;\n', '    vec3 col = vec3(0.0); float T = 1.0;\n    float tW = 0.0, tWt = 0.0, tR = 0.0, tFront = -1.0;\n'],
      ['#define FAINT\n', '#define FAINT tW += wS; tWt += wS * t; if (tFront < 0.0 && T - wS < 0.9) tFront = t;\n'],
      ['          col += T * al * S;\n          T *= 1.0 - al;\n',
       `          float fineR = ${fine}, flr = 0.0;
          if (flashP.w > 0.0 || pwM > 0 || flashC.r + flashC.g + flashC.b > 0.0) {
            float fI = dot(flashAt(p), vec3(0.333));      // (lightning and the power flashes)
            flr = clamp(fI / (fI + 0.5 * dot(SUN, vec3(0.333)) + dot(amb, vec3(0.333)) + 1e-3), 0.0, 1.0);
          }
          col += T * al * S;
          tW += T * al; tWt += T * al * t; tR += T * al * max(max(fineR, min(1.0, 2.0 * ${dsh})), flr);
          T *= 1.0 - al;
          if (tFront < 0.0 && T < 0.9) tFront = t;
`],
    ];
    if (src.split(TC_FAR + 'ro, rd, tg, jit, ').length === 2) hooks.push(
      [TC_FAR + 'ro, rd, tg, jit, ', '      gTn = T; gFarThr = 0.9 / max(T, 1e-4);\n' + TC_FAR + 'ro, rd, tg, jitM, '],
      ['      col += Tf * al * S;\n      Tf *= 1.0 - al;\n',
       '      col += Tf * al * S;\n      gFarW += Tf * al; gFarWt += Tf * al * t;\n      Tf *= 1.0 - al;\n      if (gFarFront < 0.0 && Tf < gFarThr) gFarFront = t;\n']);
    return tcHooks(src, hooks, 'low-res march');
  }
  function surfaceSource() {
    let src = cloudSource();
    const iM = src.indexOf(TC_MARCH), iC = src.indexOf(TC_CONTRAST);
    if (iM < 0 || iC < iM || src.indexOf(TC_MARCH, iM + 1) >= 0 || src.indexOf(TC_CONTRAST, iC + 1) >= 0) {
      console.warn('chase temporal clouds: no cloud march to replace'); return null;
    }
    // the march (and the far cloud's) gone: the resolved cloud read in their place
    // (fix round 2) a sky / coarse-terrain pixel (no G-buffer surface) whose class the resolve chose otherwise than this
    // pass's own full-res ray did (the horizon row: a terrain-stopped low-res sample, T ~ 1, under the storm base) takes
    // the resolved cloud of the nearest pixel up to 3 above (sky) or below (terrain) that the resolve put in its class.
    // tAux: the resolve's aux (x < 0: terrain-class, w: the G-buffer distance); tCls 0: the resolve marks no classes
    src = src.slice(0, iM) + `    {
      ivec2 pc = ivec2(gl_FragCoord.xy);
      vec4 rc = texelFetch(tCol, pc, 0);
      if (tCls == 1 && !tree) {
        bool ter = tg < 1e8;
        if ((texelFetch(tAux, pc, 0).x < 0.0) != ter) {
          ivec2 hi = textureSize(tCol, 0) - 1;
          int dy = ter ? -1 : 1;
          for (int k = 1; k <= 3; k++) {
            ivec2 q = clamp(pc + ivec2(0, dy * k), ivec2(0), hi);
            vec4 aq = texelFetch(tAux, q, 0);
            if (aq.w == 0.0 && (aq.x < 0.0) == ter) { rc = texelFetch(tCol, q, 0); break; }
          }
        }
      }
      col = rc.rgb; T = rc.a;
    }
` + src.slice(iC);
    return tcHooks(src, [
      ['in vec2 ndc; out vec4 frag;', 'in vec2 ndc; out vec4 frag;\n  uniform highp sampler2D tCol, tAux; uniform int tDebug, tCls;'],
      ['  void main() {\n', '  void main() {\n    if (tDebug > 0) { frag = vec4(texture(tCol, ndc * 0.5 + 0.5).rgb, 1.0); return; }\n'],
      // (the far cloud is the march's: its samplers gone, so this program has exactly the 15 it reads)
      ['uniform sampler3D farT0, farT1; ', ''],
      ['vec3(textureSize(farT0, 0))', 'vec3(1.0)'], ['vec3(textureSize(farT1, 0))', 'vec3(1.0)'],
      ['textureLod(farT0, u, 0.0)', 'vec4(0.0)'], ['textureLod(farT1, u, 0.0)', 'vec4(0.0)'],
    ], 'surface');
  }

  // ---------------------------------------------------------------- 3.4.10 cloud march debug and isolation (developer)
  // view.cloudOff: parts of the cloud march left out, a list or 'erosion,warp' (DBG_OFF, DBG_JS); view.cloudView: a
  // quantity in place of the picture (DBG_VIEW), 'steps' or 'steps:800' (its full scale).  Render.cloudDebug({ off, view })
  // sets both from the console, over the view's; cloudDebug(null) clears them.
  // They run in their own copies of the march, compiled the first time one is asked for (a stall of seconds): cloudProg
  // and the low-res march keep their source to the letter, so neither the picture nor its cost can change with these off.
  // The parts work with temporal clouds on or off; a quantity is always drawn by the full-res march, with no history,
  // no bloom and nothing drawn over it.  To compare GPU cost, use cloudOff 'none' as the base: the same program.
  const DBG_OFF = { none: 0, erosion: 1, warp: 2, rainbands: 4, sun: 8, shadow: 16, scatter: 32, relief: 64, jitter: 128,
                    skyocc: 256, skip: 512, ref: 1024 };
  const DBG_UNI = { nests: 'insN', dust: 'dustOn', far: 'farHas', bounce: 'bounce', tint: 'stormTint' };   // by the uniforms there are
  const DBG_JS = Object.keys(DBG_UNI);
  // name: [code, full scale, log10 of the scale's start (null: linear from 0)]
  const DBG_VIEW = { density: [1, 100, -2], tau: [2, 1000, -2], steps: [3, 200, null], lit: [4, 100, null], nests: [5, 1, null],
                     mip: [6, 2.5, null], alias: [7, 2, null], pixel: [8, 1, null], light: [9, 1, null], missed: [10, 100, -3],
                     reads: [11, 4000, null], sunlit: [12, 100, null] };
  // A name that does not exist, a hook that does not fit or a program that does not build: never the ordinary picture in
  // its place.  The frame is plain magenta (dbgEnd), the console says why, and cloudDebug() returns it (failed).
  const dbg = { over: null, progs: {}, said: {}, failed: {}, why: {}, bad: false };
  const dbgFail = (k, m) => { dbg.failed[k] = m; dbg.bad = true; dbgSay(k + m, m); };
  const dbgSay = (k, m) => { if (!dbg.said[k]) { dbg.said[k] = 1; console.warn('chase cloud debug:', m); } };
  // what this frame asks for: null (nothing), or { bits, js: Set, code, max, lo }
  function dbgOf(view) {
    const o = dbg.over || {}, off = o.off || view.cloudOff, vw = o.view || view.cloudView;
    if ((!off || !off.length) && (!vw || vw === 'off')) return null;
    const r = { bits: 0, js: new Set(), code: 0, max: 1, lo: null };
    for (const n of Array.isArray(off) ? off : String(off || '').split(',')) {
      const k = n.trim();
      if (!k) continue;
      if (k in DBG_OFF) r.bits |= DBG_OFF[k]; else if (DBG_JS.includes(k)) r.js.add(k);
      else dbgFail(k, `no part '${k}'; have ${[...Object.keys(DBG_OFF), ...DBG_JS].join(' ')}`);
    }
    if (vw && vw !== 'off') {
      const [k, m] = String(vw).split(':'), d = DBG_VIEW[k];
      if (d) { r.code = d[0]; r.max = +m > 0 ? +m : d[1]; r.lo = d[2]; }
      else dbgFail(k, `no quantity '${k}'; have ${Object.keys(DBG_VIEW).join(' ')}`);
    }
    return r;
  }
  // the hooks: [find, replace, how often it is there]
  // kind: 'main', 'lo' (the low-res march: the parts only), 'reads' and 'missed' (their own programs: the compiler ran
  // missed's 16 more reads of media() a step even with it off, 8x the frame's time)
  function dbgHooks(src, kind) {
    const lo = kind === 'lo', reads = kind === 'reads', missed = kind === 'missed';
    const off = n => `(dbgOff & ${DBG_OFF[n]}) != 0`, on = n => `(dbgOff & ${DBG_OFF[n]}) == 0`;
    const H = [
      ['uniform sampler3D vol; uniform sampler3D noiseTex;', 'uniform sampler3D vol; uniform sampler3D noiseTex;\n' +
       '  uniform int dbgOff, dbgView; uniform vec2 dbgScale; float dbgTau = 0.0, dbgMax = 0.0, dbgN = 0.0, dbgLit = 0.0, dbgW = 0.0, dbgMiss = 0.0, dbgSun = 0.0;\n' +
       '  vec4 dbgQ = vec4(0.0); vec3 dbgNest = vec3(0.0);' + (reads ? '\n  int dbgReads = 0;\n#define texture(a, b) (dbgReads++, texture(a, b))\n' +
       '#define textureLod(a, b, c) (dbgReads++, textureLod(a, b, c))\n#define texelFetch(a, b, c) (dbgReads++, texelFetch(a, b, c))\n' : ''), 1],
      src.includes('s.x *= subgridShare(') ? ['if (s.x > 0.0) s.x *= subgridShare(', `if (s.x > 0.0 && ${on('erosion')}) s.x *= subgridShare(`, 1]
        : ['if (gDet > 0.0 && s.x > 0.0) {', `if (gDet > 0.0 && s.x > 0.0 && ${on('erosion')}) {`, 1],
      ['if (gDet > 0.0) {\n        vec3 wq', `if (gDet > 0.0 && ${on('warp')}) {\n        vec3 wq`, 1],
      ['dk < 250.0 ? 1.5 * detail', `dk < 250.0 && ${on('warp')} ? 1.5 * detail`, 1],
      ['if (s.y <= 0.0) return s;', `if (s.y <= 0.0 || ${off('rainbands')}) return s;`, 1],
      // the sunlight scattered once (the first octave), and all that is scattered more often: the other octaves and fdiff
      ['for (int o = 0; o < 3; o++) {\n            L += aa', `for (int o = 0; o < 3; o++) {\n            L += (o == 0 ? ${off('sun')} : ${off('scatter')}) ? 0.0 : aa`, 1],
      ['for (int q = 0; q < 3; q++) {\n        L += aa', `for (int q = 0; q < 3; q++) {\n        L += (q == 0 ? ${off('sun')} : ${off('scatter')}) ? 0.0 : aa`, 1],
      ['1.1 * fdiff(ts)', `(${off('scatter')} ? 0.0 : 1.1) * fdiff(ts)`, 2],
      // (light's skyLit: all the sky's light in one fitted share, 0.502 with nothing in the way; scatter leaves it alone)
      ...src.includes('float skyA = gLt.a;') ? [['float skyA = gLt.a;', `float skyA = ${off('skyocc')} ? 0.502 : gLt.a;`, 1]]
        : [['amb * 0.9 * fdiff(', `amb * (${off('scatter')} ? 0.0 : 0.9) * fdiff(`, 2]],
// (after light's near shadow where there is one)
      src.includes('ts += litNear * litK * nr;\n          }') ? ['ts += litNear * litK * nr;\n          }', `ts += litNear * litK * nr;\n          }\n          if (${off('shadow')}) ts = 0.0;\n          if (${off('skyocc')}) lt.y = 0.0;`, 1]
        :       ['fineK * nestSun(p, wd / kmPerW));', `fineK * nestSun(p, wd / kmPerW));\n          if (${off('shadow')}) ts = 0.0;\n          if (${off('skyocc')}) lt.y = 0.0;`, 1],
      ['lt.y = mix(lt.y, deck.y,', `if (${on('skyocc')}) lt.y = mix(lt.y, deck.y,`, 1],
      ['ts = mix(ts, deck.x,', `if (${on('shadow')}) ts = mix(ts, deck.x,`, 1],
      ['float ts = lt.x, tu = lt.y;', `float ts = ${off('shadow')} ? 0.0 : lt.x, tu = ${off('skyocc')} ? 0.0 : lt.y;`, 1],
      ['if (rlf > 0.0) {', `if (rlf > 0.0 && ${on('relief')}) {`, 1],
      // (the search for the ground keeps its own phase: the surface pass's)
      ['float phase = (float(quarter) + jit) * 0.25;', `float phase = (float(quarter) + jit) * 0.25;\n    if (${off('jitter')}) phase = 0.5;`, 1],
      ['bool entering = true;', `if (${off('jitter')}) rayScale = 1.0;\n      bool entering = true;`, 1],
      ['float run = clearAhead(p, rd).x;', `float run = ${off('skip')} ? 0.0 : clearAhead(p, rd).x;`, 1],
      ['j < 8 && open < stride', `j < 8 && open < stride && ${on('skip')}`, 1],
      // ref: a quarter of every step (nestStep too, by its uniform), the noise read as at the usual one
      ['detailLod = clamp(log2(4.0 * dt * kmPer / detailKm), 0.0, 2.5);', `detailLod = clamp(log2(4.0 * dt * kmPer / detailKm), 0.0, 2.5);\n      if (${off('ref')}) dt *= 0.25;`, 1],
      ['i < 2400; i++', `i < (${off('ref')} ? 9600 : 2400); i++`, 1],
    ];
    // (steps by range: ref keeps the detail and the edges of the usual step)
    if (src.includes('gFineKm = stepKmAt(')) H.push(
      ['gStepKm = dt * kmPer; gFineKm = ', `if (${off('ref')}) gRef = 0.25;\n        gStepKm = dt / gRef * kmPer; gFineKm = `, 1],
      ['wS < marchK.z', `${on('ref')} && wS < marchK.z`, 1]);
    if (!lo) H.push(
      ['farMarch(ro, rd, tg, jit, ', `farMarch(ro, rd, tg, ${off('jitter')} ? 0.5 : jit, `, 1],
      ['if (t > tf || T < 0.01) break;', 'if (t > tf || T < (dbgView == 2 ? -1.0 : 0.01)) break;\n        dbgN += 1.0;', 1],
      ['if (sg <= 1e-3) {\n', 'dbgMax = max(dbgMax, sg);\n        float dbgDet = gDet;\n        if (sg <= 1e-3) {\n', 1],
      // missed: what the march would have met in the stretch it is about to skip
      ['          if (run > go) {\n', !missed ? '          if (run > go) {\n' : '          if (run > go) for (int j = 0; j < 16; j++) dbgMiss = max(dbgMiss, sig(media(p + rd * min(floor(run / go) * go, tf - t) * (float(j) + phase) / 16.0, 2)));\n          if (run > go) {\n', 1],
      ['          col += T * al * S;\n          T *= 1.0 - al;\n        }\n', `          {
            float w = T * al, texelKm = 7.0 * detailKm / 64.0 * exp2(detailLod);
            dbgTau += sg * ds; dbgLit += 1.0; dbgW += w; dbgSun += ts < 20.0 ? 1.0 : 0.0;
            // the detail's share here, the step and the pixel over the smallest wave the noise holds at this mip (2 texels;
            // over 0.5 the step, or the pixel, is too long for it)
            dbgQ += w * vec4(dbgDet / max(detail, 1e-3), stride * kmPer / (2.0 * texelKm), t * kmPer * dbgPix / (2.0 * texelKm), 0.0);
            if (dbgView == 5) dbgNest += w * dbgNestCol(p);
            if (dbgView == 9) dbgNest += w * vec3(exp(-ts), exp(-0.45 * lt.y), 0.0);
          }
          col += T * al * S;
          T *= 1.0 - al;
        }
`, 1],
      ['    vec3 col = vec3(0.0); float T = 1.0;\n', '    vec3 col = vec3(0.0); float T = 1.0, dbgPix = length(dFdy(rd));\n', 1],
      ['  void main() {\n', `  // which grid the cloud at p is read from: grey the box, blue, green, yellow and red the nests, coarsest to finest
  vec3 dbgNestCol(vec3 p) {
    vec3 c = vec3(0.45), q;
    if (insN > 3) c = mix(c, vec3(0.15, 0.3, 1.0), insW(p, 3, q));
    if (insN > 2) c = mix(c, vec3(0.1, 0.8, 0.2), insW(p, 2, q));
    if (insN > 1) c = mix(c, vec3(1.0, 0.85, 0.1), insW(p, 1, q));
    if (insN > 0) c = mix(c, vec3(1.0, 0.1, 0.1), insW(p, 0, q));
    return c;
  }
  // black, blue, cyan, yellow, red, white at 0, 0.2 .. 1 (straight lines between: decode_view.py reads it back)
  vec3 dbgRamp(float x) {
    x = clamp(x, 0.0, 1.0) * 5.0;
    return vec3(clamp(x - 2.0, 0.0, 1.0), clamp(x - 1.0, 0.0, 1.0) - clamp(x - 3.0, 0.0, 1.0) + clamp(x - 4.0, 0.0, 1.0),
                clamp(x, 0.0, 1.0) - clamp(x - 2.0, 0.0, 1.0) + clamp(x - 4.0, 0.0, 1.0));
  }
  // the scale along the bottom edge (8 px)
  vec4 dbgShow() {
    float W = max(dbgW, 1e-4), v = 0.0;
    vec4 q = dbgQ / W;
    if (dbgView == 5 || dbgView == 9) return vec4(dbgNest / W * (dbgView == 5 ? smoothstep(0.0, 0.5, dbgW) : step(0.02, dbgW)), 1.0);
    v = dbgView == 1 ? dbgMax : dbgView == 2 ? dbgTau : dbgView == 3 ? dbgN : dbgView == 4 ? dbgLit : dbgView == 10 ? dbgMiss : dbgView == 12 ? dbgSun :
        dbgView == 6 ? detailLod * q.x : dbgView == 7 ? q.y * step(0.02, q.x) : dbgView == 8 ? q.z * step(0.02, q.x) : ${reads ? 'float(dbgReads)' : '0.0'};
    if (dbgView >= 6 && dbgView <= 8 && dbgW < 0.02) v = 0.0;
    float x = dbgScale.x > -90.0 ? (log(max(v, 1e-9)) / 2.302585 - dbgScale.x) / (dbgScale.y - dbgScale.x) : v / dbgScale.y;
    if (gl_FragCoord.y < 8.0) x = ndc.x * 0.5 + 0.5;
    return vec4(dbgRamp(x), 1.0);
  }
  void main() {
`, 1],
      ['    vec3 c = col + T * bg;', '    if (dbgView > 0) { frag = dbgShow(); return; }\n    vec3 c = col + T * bg;', 1]);
    const miss = H.filter(([a, , n]) => src.split(a).length !== n + 1);
    if (miss.length) throw new Error('hooks not found: ' + miss.map(([a]) => JSON.stringify(a.trim().slice(0, 50))).join(', '));
    for (const [a, b] of H) src = src.split(a).join(b);
    return src;
  }
  // the program for r ('main' or 'lo'), or null: it did not compile (dbgFail)
  function dbgProg(r, which) {
    const k = which === 'main' && r.code === 11 ? 'reads' : which === 'main' && r.code === 10 ? 'missed' : which;
    if (dbg.progs[k] === undefined) {
      const t0 = performance.now();
      try {
        dbg.progs[k] = program(L().VS, dbgHooks(k === 'lo' ? cloudLoSource(true) : cloudSource(true), k));
        console.info(`chase cloud debug: ${k} program compiled in ${Math.round(performance.now() - t0)} ms`);
      } catch (e) { dbg.progs[k] = null; dbg.why[k] = String(e && e.message || e).slice(0, 600); }
    }
    const p = dbg.progs[k];
    if (!p) { dbgFail('program ' + k, dbg.why[k]); return null; }
    // (the parts that are only a uniform: it must be there)
    for (const n of r.js) if (!p.u[DBG_UNI[n]]) dbgFail(n, `the ${k} program has no ${DBG_UNI[n]}: '${n}' does nothing`);
    if (r.code && !(p.u.dbgView && p.u.dbgScale) || !p.u.dbgOff && r.bits) dbgFail('switches ' + k, `the ${k} program has not got its switches`);
    return p;
  }
  // after cloudUniforms: the switches (and the parts that are only a uniform)
  function dbgSet(p, r, view) {
    const u = p.u, zero = (n, f = 'uniform1i') => { if (u[n]) gl[f](u[n], 0); };
    gl.uniform1i(u.dbgOff, r.bits); if (u.dbgView) gl.uniform1i(u.dbgView, r.code);
    if (u.dbgScale) gl.uniform2f(u.dbgScale, r.lo === null ? -99 : r.lo, r.lo === null ? r.max : Math.log10(r.max));
    if (r.js.has('nests')) zero('insN');
    if (r.js.has('dust')) zero('dustOn');
    if (r.js.has('far') && u.farHas) gl.uniform2i(u.farHas, 0, 0);
    if (r.js.has('bounce')) zero('bounce', 'uniform1f');
    if (r.js.has('tint')) zero('stormTint', 'uniform1f');
    if (r.bits & DBG_OFF.ref && u.nestStep) gl.uniform1f(u.nestStep, 0.25 * (view.nestStep === undefined ? 1 : view.nestStep));
  }
  // the frame's end: magenta when what was asked for could not be drawn
  function dbgEnd() {
    if (!dbg.bad) return;
    dbg.bad = false;
    gl.bindFramebuffer(gl.FRAMEBUFFER, null); gl.disable(gl.SCISSOR_TEST); gl.colorMask(true, true, true, true);
    gl.clearColor(1, 0, 1, 1); gl.clear(gl.COLOR_BUFFER_BIT);
  }
  // (the console's and the tests': what there is, what is set, and what failed: null, or { what: why }.  Setting something
  // builds its program at once -- a stall of seconds the first time -- so that the answer is about this very request)
  function cloudDebug(o) {
    if (o !== undefined) {
      dbg.over = o ? { off: o.off || '', view: o.view || '' } : null;
      dbg.failed = {}; dbg.bad = false;
      const r = o && gl ? dbgOf({}) : null;
      if (r) dbgProg(r, r.code || !(tc.ready && tc.prev) ? 'main' : 'lo');
    }
    return { set: dbg.over, failed: Object.keys(dbg.failed).length ? { ...dbg.failed } : null, off: [...Object.keys(DBG_OFF), ...DBG_JS], view: Object.keys(DBG_VIEW),
             temporal: ['depth', 'motion', 'valid', 'rejected', 'confidence', 'current', 'resolved'] };
  }

  function compile(type, src) {
    const s = gl.createShader(type);
    gl.shaderSource(s, src); gl.compileShader(s);
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
    return s;
  }
  // (3.4.11) boot: what prepare() has under way or ready. pool: programs started before init(), by their source; main: the
  // main cloud program while a start with temporal clouds leaves it to the background; log: ms of each step
  const boot = { on: false, pool: new Map(), main: null, t0: 0, log: null };
  function program(vs, fs) {
    const h = boot.pool.get(vs + fs);
    if (h) { boot.pool.delete(vs + fs); return h.done || programFinish(h); }
    const p = gl.createProgram();
    gl.attachShader(p, compile(gl.VERTEX_SHADER, vs)); gl.attachShader(p, compile(gl.FRAGMENT_SHADER, fs));
    gl.linkProgram(p);
    if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p));
    p.u = {};
    const n = gl.getProgramParameter(p, gl.ACTIVE_UNIFORMS);
    for (let i = 0; i < n; i++) { const a = gl.getActiveUniform(p, i); const nm = a.name.replace(/\[0\]$/, ''); p.u[nm] = gl.getUniformLocation(p, a.name); }
    return p;
  }
  const texParams = (target, filter, wrap) => {
    for (const [k, v] of [[gl.TEXTURE_MIN_FILTER, filter], [gl.TEXTURE_MAG_FILTER, filter], [gl.TEXTURE_WRAP_S, wrap],
                          [gl.TEXTURE_WRAP_T, wrap]].concat(target === gl.TEXTURE_3D ? [[gl.TEXTURE_WRAP_R, wrap]] : []))
      gl.texParameteri(target, k, v);
  };

  // ---------------------------------------------------------------- bloom (Settings, Experimental graphics)
  // With view.gfx the frame is drawn into bl.fbo instead of the canvas (its colour kept from frame to frame: view.blend
  // mixes the last one in, as it did the canvas's), its bright parts (a soft threshold on the tone-mapped picture)
  // blurred down a chain of half-size targets and back up (dual-filter Kawase, each level added onto the next larger),
  // and the glow screened over the picture onto the canvas.  All that is drawn after the cloud pass is in it on
  // purpose: the dust, rain and snow (a drop lit by a flash glints), lightning's channels and the power flashes' glows.
  // In rain the wider levels count for more and the taps spread: halos round the lights.  Off: none of it runs.
  const BLOOM_N = 5;                             // levels: 1/2 .. 1/32 of the picture
  const bl = { on: false, w: 0, h: 0, fbo: null, tex: null, mip: [], downProg: null, upProg: null, outProg: null };
  // down: 5 taps (the centre and the 4 diagonal corners, bilinear: a 4x4 footprint); the first level from the picture
  // through the bright pass (thr: threshold, knee), its taps weighted down by their brightness (Karis: a lone hot
  // pixel, a glinting drop, does not flicker into a blob)
  const BLOOM_DOWN_FS = `#version 300 es
  precision highp float;
  in vec2 ndc; out vec4 frag;
  uniform sampler2D src; uniform vec2 texel, thr; uniform int first;
  vec3 bright(vec3 c) {
    float b = max(c.r, max(c.g, c.b));
    float r = clamp(b - thr.x + thr.y, 0.0, 2.0 * thr.y);
    r = r * r / (4.0 * thr.y + 1e-4);
    return c * (max(r, b - thr.x) / max(b, 1e-4)) / max(1.0 - thr.x, 0.05);
  }
  void main() {
    vec2 uv = ndc * 0.5 + 0.5;
    vec3 c[5];
    c[0] = texture(src, uv).rgb;
    c[1] = texture(src, uv - texel).rgb; c[2] = texture(src, uv + texel).rgb;
    c[3] = texture(src, uv + vec2(texel.x, -texel.y)).rgb; c[4] = texture(src, uv + vec2(-texel.x, texel.y)).rgb;
    vec3 s = vec3(0.0); float ws = 0.0;
    for (int i = 0; i < 5; i++) {
      vec3 v = first == 1 ? bright(c[i]) : c[i];
      float w = (i == 0 ? 4.0 : 1.0) * (first == 1 ? 1.0 / (1.0 + dot(v, vec3(0.2126, 0.7152, 0.0722))) : 1.0);
      s += v * w; ws += w;
    }
    frag = vec4(s / ws, 0.0);
  }`;
  // up: 8 taps round the point (a tent), times gain, added (blend ONE, ONE) onto the next larger level's own
  const BLOOM_UP_FS = `#version 300 es
  precision highp float;
  in vec2 ndc; out vec4 frag;
  uniform sampler2D src; uniform vec2 texel; uniform float gain, spread;
  void main() {
    vec2 uv = ndc * 0.5 + 0.5, h = texel * spread;
    vec3 s = texture(src, uv + vec2(-2.0 * h.x, 0.0)).rgb + texture(src, uv + vec2(2.0 * h.x, 0.0)).rgb
           + texture(src, uv + vec2(0.0, -2.0 * h.y)).rgb + texture(src, uv + vec2(0.0, 2.0 * h.y)).rgb
           + 2.0 * (texture(src, uv + h).rgb + texture(src, uv - h).rgb
                    + texture(src, uv + vec2(h.x, -h.y)).rgb + texture(src, uv + vec2(-h.x, h.y)).rgb);
    frag = vec4(s / 12.0 * gain, 0.0);
  }`;
  // onto the canvas: the picture as it was, pixel for pixel, the glow screened over it (it cannot clip to a flat
  // white), a little dither where there is glow (no banding in the 8-bit canvas); the picture's alpha kept
  const BLOOM_OUT_FS = `#version 300 es
  precision highp float;
  out vec4 frag;
  uniform highp sampler2D geoT;
  uniform sampler2D scene, glow; uniform vec2 res; uniform float k;
  uniform int tcOn, edge;                                    // (3.4.8) temporal clouds: already resolved, no sky filter
  void main() {
    vec2 uv = gl_FragCoord.xy / res;
    vec4 s = texture(scene, uv);
    // Resolve isolated march noise in the sky. Keep foreground geometry
    // untouched and reject strong edges (funnel, horizon, lightning).
    // (3.4.10) edges: a tap reads the 2 x 2 texels of its corner. Where one of them is drawn geometry, or ground beside
    // sky (the cloud pass leaves alpha 0 on the ground), the tap is left out: it smeared the horizon and every outline
    ivec2 at = ivec2(uv * vec2(textureSize(scene, 0))), top = textureSize(scene, 0) - 1;
    if (tcOn == 0 && texture(geoT, uv).r == 0.0) {
      bool gnd = texelFetch(scene, at, 0).a < 0.002;
      // (the ground's last two rows are kilometres apart: they were smeared into each other)
      bool rim = false;
      if (edge == 1 && gnd) for (int k = 0; k < 4; ++k)
        rim = rim || texelFetch(scene, clamp(at + (k < 2 ? ivec2(0, 4 * k - 2) : ivec2(4 * k - 10, 0)), ivec2(0), top), 0).a >= 0.002;
      vec2 tap = 0.72 / vec2(textureSize(scene, 0));
      vec3 sum = 1.5 * s.rgb;
      float weight = 1.5;
      for (int i = 0; i < 4 && !rim; ++i) {
        ivec2 q = ivec2(i < 2 ? -1 : 1, (i & 1) == 0 ? -1 : 1);
        if (edge == 1) {
          bool cut = false;
          for (int k = 1; k < 4; ++k) {
            ivec2 n = clamp(at + q * ivec2(k & 1, k >> 1), ivec2(0), top);
            cut = cut || texelFetch(geoT, n, 0).r != 0.0 || (texelFetch(scene, n, 0).a < 0.002) != gnd;
          }
          if (cut) continue;
        }
        vec3 c0 = texture(scene, uv + vec2(q) * tap).rgb;
        vec3 delta = c0 - s.rgb;
        float w = 1.0 - smoothstep(0.016, 0.12, dot(delta, delta));
        sum += w * c0;
        weight += w;
      }
      s.rgb = sum / weight;
    }
    vec3 b = min(texture(glow, gl_FragCoord.xy / res).rgb * k, vec3(1.0));
    vec3 c = 1.0 - (1.0 - s.rgb) * (1.0 - b);
    float n = fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(0.06711056, 0.00583715))));
    c += (n - 0.5) / 255.0 * step(0.002, b.r + b.g + b.b);
    frag = vec4(c, edge == 1 && tcOn == 0 ? 1.0 : s.a);
  }`;
  // the targets at this size (true: made anew, their content gone)
  function bloomTargets(w, h) {
    if (bl.w === w && bl.h === h) return false;
    bl.w = w; bl.h = h;
    gl.bindTexture(gl.TEXTURE_2D, bl.tex);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, w, h, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
    texParams(gl.TEXTURE_2D, gl.LINEAR, gl.CLAMP_TO_EDGE);
    gl.bindFramebuffer(gl.FRAMEBUFFER, bl.fbo);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, bl.tex, 0);
    bl.mip.forEach((m, i) => {
      m.w = Math.max(1, w >> (i + 1)); m.h = Math.max(1, h >> (i + 1));
      gl.bindTexture(gl.TEXTURE_2D, m.tex);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA16F, m.w, m.h, 0, gl.RGBA, gl.HALF_FLOAT, null);
      texParams(gl.TEXTURE_2D, gl.LINEAR, gl.CLAMP_TO_EDGE);
      gl.bindFramebuffer(gl.FRAMEBUFFER, m.fbo);
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, m.tex, 0);
    });
    gl.bindTexture(gl.TEXTURE_2D, null);          // none left bound where a pass drawing into them could read it
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    return true;
  }
  // before the cloud pass: draw into bl.fbo (cleared when new or after a spell off, as a resized canvas is); false
  // with gfx off (the canvas, as before)
  function bloomBegin(view, W, H) {
    if (!view.gfx || !bl.outProg) { bl.on = false; return false; }
    const fresh = bloomTargets(W, H) || !bl.on;
    gl.bindFramebuffer(gl.FRAMEBUFFER, bl.fbo);
    bl.fresh = fresh; // A replacement target has no previous frame to blend.
    bl.on = true;
    return true;
  }
  // after everything: the chain, then the picture and its glow onto the canvas (left bound, blend off)
  function bloomEnd(view, W, H, dayK) {
    const pr = view.precip;
    // how thick the air is with rain or snow round the eye (0..1: precipView's drops for its intensity), wet a little
    const rk = Math.min(1, (pr && pr.n > 0 ? pr.n / (9000 + 6000 * (pr.snow || 0)) : 0) + 0.3 * (view.wet || 0));
    const night = 1 - Math.max(0, Math.min(1, dayK === undefined ? 1 : dayK));
    const g = 0.75 + 0.5 * rk;                    // the wider levels' share: more in rain (light scattered by the drops)
    gl.disable(gl.BLEND); gl.bindVertexArray(vao); gl.activeTexture(gl.TEXTURE0);
    // down: the bright pass into the first level, then halving; by day only the brightest (the sun, a flash), at
    // night the lamps and lit windows too, lower in rain
    let u = bl.downProg.u;
    gl.useProgram(bl.downProg); gl.uniform1i(u.src, 0);
    gl.uniform2f(u.thr, 0.8 - 0.16 * night - 0.08 * rk, 0.15);
    for (let i = 0; i < BLOOM_N; i++) {
      const s = i ? bl.mip[i - 1] : { tex: bl.tex, w: W, h: H }, d = bl.mip[i];
      gl.bindTexture(gl.TEXTURE_2D, s.tex);
      gl.uniform2f(u.texel, 1 / s.w, 1 / s.h); gl.uniform1i(u.first, i ? 0 : 1);
      gl.bindFramebuffer(gl.FRAMEBUFFER, d.fbo); gl.viewport(0, 0, d.w, d.h);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
    }
    // up: each level's blur added onto the next larger
    u = bl.upProg.u;
    gl.useProgram(bl.upProg); gl.uniform1i(u.src, 0);
    gl.uniform1f(u.gain, g); gl.uniform1f(u.spread, 1 + 0.6 * rk);
    gl.enable(gl.BLEND); gl.blendFunc(gl.ONE, gl.ONE);
    for (let i = BLOOM_N - 1; i > 0; i--) {
      const s = bl.mip[i], d = bl.mip[i - 1];
      gl.bindTexture(gl.TEXTURE_2D, s.tex); gl.uniform2f(u.texel, 1 / s.w, 1 / s.h);
      gl.bindFramebuffer(gl.FRAMEBUFFER, d.fbo); gl.viewport(0, 0, d.w, d.h);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
    }
    gl.disable(gl.BLEND);
    // onto the canvas: the sum of the levels' weights out, then modest (stronger at night and in rain)
    let norm = 0;
    for (let i = 0; i < BLOOM_N; i++) norm += Math.pow(g, i);
    u = bl.outProg.u;
    gl.useProgram(bl.outProg);
    gl.activeTexture(gl.TEXTURE7); gl.bindTexture(gl.TEXTURE_2D, gb.dist); gl.uniform1i(u.geoT, 7);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null); gl.viewport(0, 0, cv.width, cv.height);
    gl.bindTexture(gl.TEXTURE_2D, bl.tex); gl.uniform1i(u.scene, 0);
    gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_2D, bl.mip[0].tex); gl.uniform1i(u.glow, 1);
    gl.uniform2f(u.res, cv.width, cv.height); gl.uniform1f(u.k, (0.7 + 0.3 * night + 0.5 * rk) / norm);
    if (u.tcOn) gl.uniform1i(u.tcOn, bl.tc ? 1 : 0);
    if (u.edge) gl.uniform1i(u.edge, bl.cls ? 1 : 0);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    // the targets unbound: next frame's passes draw into bl.fbo, and a sampler left on unit 0 or 1 must not read it
    gl.bindTexture(gl.TEXTURE_2D, null); gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, null);
  }

  // ---------------------------------------------------------------- blending volumes
  // With the model's wind (warp 1) the blend carries the picture along it instead of fading: the start (a, model
  // time sa s ago) read from where the air here was then, the newest (b, sb s from now) from where it will be, each
  // by its own wind (wa, wb: 3 bytes a point, 0.5 m/s steps about 128).  org, span: the grid's box (its corner and
  // size, m east, north, up).
  // A grid that moved between the two (a nest following its tornado: moved 1) has its start (a) in its old box (orgA,
  // spanA): read there by world position, the newest alone where the old box did not reach (its window fades over: winBoxes).  sa, sb come from the
  // blend's own fraction, which runs past 1 while the next volume is late (the newest carried on along its wind);
  // f, the share of the newest, stops at 1.
  const MIX_FS = `#version 300 es
  precision highp float; precision highp sampler3D;
  out vec4 frag;
  uniform sampler3D a, b, wa, wb; uniform float f, sa, sb; uniform int layer, warp, moved;
  uniform vec3 org, span, orgA, spanA, res;
  uniform vec3 orgB, spanB, orgWA, spanWA, orgWB, spanWB;       // where b, wa and wb lie (a nest on its way: org, span hold both its places)
  uniform vec2 vel; uniform float lag; uniform int coded;      // (warpOf)
  const int STEPS = 0;                                         // of the trace round a vortex (0: 3.4.9's single one; cloudmotion.js STEPS)
  vec3 wind(sampler3D t, vec3 uvw) { return (texture(t, uvw).rgb * 255.0 - 128.0) * 0.5; }
  // A wind field is one moment's, and its vortex travels: tracing through it as if it stood still throws the air of
  // the core out of the funnel. Follow the air relative to the moving vortex instead (vel). There a condensation
  // funnel is nearly steady, so where the air turns by more than about a radian -- further than two winds can say --
  // the trace gives way to the vortex's own travel.
  vec3 traceFlow(sampler3D t, vec3 p, vec3 o, vec3 extent, float seconds) {
    vec3 V = vec3(vel, 0.0), d = (wind(t, (p - o) / extent) - V) * seconds;
    float cell = extent.x / float(textureSize(t, 0).x) * 0.5;
    float steps2 = dot(d.xy,d.xy) / (cell * cell);
    if (cell < 200.0 && steps2 > 0.25) {
      if (STEPS > 0) {
        // (3.4.10) along the turn: one step cut across it, and every azimuth of a funnel by another length
        vec3 q = p;
        float h = seconds / float(max(STEPS, 1));
        for (int i = 0; i < STEPS; i++) {
          vec3 e = (wind(t, (q - o) / extent) - V) * h;
          vec3 w = (wind(t, (q + 0.5 * e - o) / extent) - V) * h;
          // (a step that still turns too far gives way, as the single one did: without it a late packet cut a cone)
          q += w * (1.0 - smoothstep(0.2, 0.6, length(w.xy - e.xy) / max(length(e.xy), 1e-3)));
        }
        return mix(d, q - p, smoothstep(0.25, 1.0, steps2));
      }
      vec3 mid = (wind(t, (p + 0.5 * d - o) / extent) - V) * seconds;
      float turn = length(mid.xy - d.xy) / length(d.xy);
      mid *= 1.0 - smoothstep(0.35, 1.0, turn);
      d = mix(d, mid, smoothstep(0.25, 1.0, steps2));
    }
    return d;
  }
  // every value read and written kept finite: one NaN or infinity (a light depth past the half floats' range) was
  // carried into every later blend -- read with interpolation, it spread to the cells round it: black dots growing
  // across the sky, a glow or a black shadow under the storm until a teleport started the picture again
  // a NaN or an infinity told by its exponent bits (all ones): Direct3D compiles isnan() away (it missed every NaN
  // on an RTX 3060), not a test of the bits
  bvec4 bad(vec4 v) { return equal(floatBitsToUint(v) & uvec4(0x7f800000u), uvec4(0x7f800000u)); }
  // where one of the two is bad, the other's value (not 0: a light depth of 0 is full sun -- a glow under the storm),
  // where both are, 0; then within what they hold (0 or more: cloud codes, light depths)
  vec4 gkgOf(vec4 c) { c *= 255.0; return exp2(((c - 1.0) / 40.0 - 3.0) * 3.321928) * smoothstep(0.0, 1.0, c); }
  vec4 pair(vec4 va, vec4 vb, float f) {
    bvec4 ba = bad(va), bb = bad(vb);
    va = mix(va, vb, ba); vb = mix(vb, va, bb);
    vec4 r = mix(va, vb, f);
    if (coded == 1) {
      // Cloud codes are logarithms: halfway between 1 g/kg and clear air they said 0.03, and a funnel the two volumes
      // place slightly apart all but vanished. Mix the water itself.
      vec4 q = mix(gkgOf(va), gkgOf(vb), f);
      r = mix(vec4(0.0), (40.0 * (log2(max(q, vec4(1e-9))) * 0.30103 + 3.0) + 1.0) / 255.0, step(vec4(1e-3), q));
    }
    return clamp(mix(r, vec4(0.0), bad(r)), vec4(0.0), vec4(60000.0));
  }
  // how much the start (a) has to say at its point ua: all of it well inside its box, fading to nothing over its
  // outer part (its sides and top; the ground is its floor): 15 % for a nest that moved, 2 % for the box -- a cut
  // there showed as a hard straight line across the cloud wherever the storm had changed between the two volumes
  float inA(vec3 ua) {
    if (any(lessThan(ua, vec3(0.0))) || any(greaterThan(ua, vec3(1.0)))) return 0.0;
    vec2 e = min(ua.xy, 1.0 - ua.xy);
    return smoothstep(0.0, 1.0, clamp(min(min(e.x, e.y), 1.0 - ua.z) / (moved == 1 ? 0.15 : 0.02), 0.0, 1.0));
  }
  // the newest's share: a nest on its way (moved 1) shows at each point whichever of its two places holds it, both where both do
  float share(float ia, vec3 ub) {
    if (moved != 1) return mix(1.0, f, ia);
    // (the newest is good up to its own edge: over a feather as wide as the old place's a funnel near it showed twice)
    float e = min(min(ub.x, 1.0 - ub.x), min(ub.y, 1.0 - ub.y));
    float g = max(f, 1e-3) * smoothstep(0.0, 0.05, e), h = max(1.0 - f, 1e-3) * ia;
    return g / max(g + h, 1e-9);
  }
  void main() {
    ivec3 c = ivec3(ivec2(gl_FragCoord.xy), layer);
    if (warp == 0 && moved == 0) { frag = pair(texelFetch(a, c, 0), texelFetch(b, c, 0), f); return; }
    vec3 uvw = (vec3(c) + 0.5) / res;
    vec3 pm = org + uvw * span;
    vec3 pa = pm, pb = pm;
    if (warp == 0) {
      vec3 ua0 = (pa - orgA) / spanA;
      vec3 ub0 = (pb - orgB) / spanB;
      frag = pair(texture(a, ua0), texture(b, ub0), share(inA(ua0), ub0));
      return;
    }
    // pm in each volume's own wind field: moved back to that wind's moment along the vortex's track
    vec3 V = vec3(vel, 0.0);
    pb = pm + V * sb; pb += traceFlow(wb, pb, orgWB, spanWB, sb);
    vec3 ub = (pb - orgB) / spanB;
    vec4 vb = texture(b, ub);
    if (f >= 1.0) { frag = pair(vb, vb, 1.0); return; }          // the start no longer shows: half the reads
    pa = pm - V * (sa + lag); pa += traceFlow(wa, pa, orgWA, spanWA, -sa) + V * lag;
    // The floor is a boundary. A backward trace through it must not switch
    // immediately to B in an updraft while the neighbouring voxels still mix.
    pa.z = max(pa.z, orgA.z);
    vec3 ua = (pa - orgA) / spanA;
    frag = pair(texture(a, ua), vb, share(inA(ua), ub));
  }`;
  // The box and the nests over it, as the cloud pass nests them (volume.js nested), read onto another grid: the start
  // of a nest that has just appeared, or the end of one that is going (setVolume). A nest then always blends between
  // two pictures on its own grid, and the cloud pass needs no more than its usual textures.
  const COMPOSE_FS = `#version 300 es
  precision highp float; precision highp sampler3D;
  out vec4 frag;
  uniform sampler3D v, n0, n1, n2, n3; uniform vec3 org, span, res; uniform int layer, nN;
  uniform vec4 vBox, nBox[4], nWin[4]; uniform float vTop, nTop[4];
  vec4 over(vec4 c, sampler3D t, vec4 b, vec4 win, float top, vec3 p) {
    vec3 u = vec3((p.xy - b.xy) / (b.zw - b.xy), p.z / top);
    if (any(lessThan(u, vec3(0.0))) || any(greaterThan(u, vec3(1.0)))) return c;
    vec2 q = (p.xy - win.xy) / (win.zw - win.xy), e = min(q, 1.0 - q);
    return mix(c, texture(t, u), smoothstep(0.0, 1.0, clamp(min(min(e.x, e.y), 1.0 - u.z) / 0.2, 0.0, 1.0)));
  }
  void main() {
    vec3 p = org + (vec3(gl_FragCoord.xy, float(layer) + 0.5)) / res * span;
    vec4 c = texture(v, vec3((p.xy - vBox.xy) / (vBox.zw - vBox.xy), p.z / vTop));
    if (nN > 3) c = over(c, n3, nBox[3], nWin[3], nTop[3], p);
    if (nN > 2) c = over(c, n2, nBox[2], nWin[2], nTop[2], p);
    if (nN > 1) c = over(c, n1, nBox[1], nWin[1], nTop[1], p);
    if (nN > 0) c = over(c, n0, nBox[0], nWin[0], nTop[0], p);
    frag = c;
  }`;
  const OCC_SEEN_FS = `#version 300 es
  precision highp float; precision highp sampler3D; precision highp sampler2D;
  layout(location = 0) out vec4 o[1];
  uniform sampler3D v, dustTex; uniform sampler2D gnd;
  uniform int layer, margin, dustOn, hasG; uniform float rainMin, toM, gHi;
  uniform vec3 org, span, size; uniform vec4 dustBox;
  float gz(vec2 xy) { return hasG == 1 ? texture(gnd, xy / size.xy + 0.5).r * size.z * toM : 0.0; }   // m
  float dustS(float h) { return (sqrt(1.0 + 8.0 * max(h, 0.0) / ${DS.TOP}.0) - 1.0) * 0.5; }
  bool dusty(vec3 lo, vec3 hi) {
    if (any(greaterThan(lo.xy, dustBox.zw)) || any(lessThan(hi.xy, dustBox.xy)) || lo.z * toM > ${DS.TOP}.0 + gHi) return false;
    if (dustOn == 1) return true;                             // a coarse grid: anywhere over the dust's box
    vec2 c = 0.5 * (lo.xy + hi.xy);
    float g0 = min(min(gz(lo.xy), gz(hi.xy)), min(gz(vec2(lo.x, hi.y)), min(gz(vec2(hi.x, lo.y)), gz(c)))) ;
    float g1 = max(max(gz(lo.xy), gz(hi.xy)), max(gz(vec2(lo.x, hi.y)), max(gz(vec2(hi.x, lo.y)), gz(c))));
    vec3 n = vec3(textureSize(dustTex, 0));
    vec3 a = vec3((lo.xy - dustBox.xy) / (dustBox.zw - dustBox.xy), dustS(lo.z * toM - g1 - 60.0)) * n;
    vec3 b = vec3((hi.xy - dustBox.xy) / (dustBox.zw - dustBox.xy), dustS(hi.z * toM - g0 + 60.0)) * n;
    ivec3 i0 = clamp(ivec3(floor(a)) - 3, ivec3(0), ivec3(n) - 1), i1 = clamp(ivec3(floor(b)) + 3, ivec3(0), ivec3(n) - 1);
    // (one read at a corner of 2x2x2 voxels is their mean: an eighth of the least that shows)
    for (int z = i0.z; z <= i1.z; z += 2) for (int y = i0.y; y <= i1.y; y += 2) for (int x = i0.x; x <= i1.x; x += 2)
      if (textureLod(dustTex, vec3(x + 1, y + 1, z + 1) / n, 0.0).r > 0.003 / 8.0) return true;
    return false;
  }
  vec4 at(int layer) {
    ivec3 n = textureSize(v, 0), b = ivec3(ivec2(gl_FragCoord.xy), layer) * ${OCC.B};
    if (b.z >= n.z) return vec4(0.0);
    ivec3 lo = max(b - margin, ivec3(0)), hi = min(b + ${OCC.B - 1} + margin, n - 1);
    bool wet = false;
    // (one read at a corner of 2x2x2 voxels is their mean: any cloud shows in it, and rain enough to count is an eighth
    // of itself at the least; only then are the eight read one by one.  The last pair of an odd row laps the one before)
    ivec3 last = max(hi - 1, lo);
    for (int z = lo.z; z <= hi.z; z += 2) for (int y = lo.y; y <= hi.y; y += 2) for (int x = lo.x; x <= hi.x; x += 2) {
      ivec3 q = min(ivec3(x, y, z), last);
      vec2 m = textureLod(v, vec3(q + 1) / vec3(n), 0.0).rg;
      if (m.r > 0.0) return vec4(1.0);
      if (wet || m.g < rainMin * 0.11) continue;
      for (int i = 0; i < 8; i++)
        if (texelFetch(v, min(q + ivec3(i & 1, i >> 1 & 1, i >> 2), n - 1), 0).g >= rainMin) wet = true;
    }
    vec4 some = vec4(1.0, 0.0, 0.0, 0.0);
    if (wet) return some;
    if (dustOn > 0) {
      vec3 cell = span / vec3(n);
      if (dusty(org + vec3(b) * cell, org + vec3(b + ${OCC.B}) * cell)) return some;
    }
    return vec4(0.0);
  }
  void main() { o[0] = at(layer); }`;
  const OCC_REACH_FS = `#version 300 es
  precision highp float; precision highp sampler3D;
  layout(location = 0) out vec4 o[1];
  uniform sampler3D v; uniform int layer, mode; uniform ivec3 core, rim; uniform vec3 blockUV;
  vec4 at(int layer) {
    ivec3 n = textureSize(v, 0), c = ivec3(ivec2(gl_FragCoord.xy), layer);
    if (c.z >= n.z) return vec4(0.0);
    if (mode == 0) {
      // near the sides (insWd under 1) the detail is the coarser grid's, and its warp reaches as far
      vec3 a = vec3(c) * blockUV, b = a + blockUV;
      bool side = any(lessThan(a.xy, vec2(0.3))) || any(greaterThan(b.xy, vec2(0.7))) || b.z > 0.85;
      ivec3 r = side ? rim : core, lo = max(c - r, ivec3(0)), hi = min(c + r, n - 1);
      vec2 s = vec2(0.0);
      for (int z = lo.z; z <= hi.z; z++) for (int y = lo.y; y <= hi.y; y++) for (int x = lo.x; x <= hi.x; x++)
        s = max(s, texelFetch(v, ivec3(x, y, z), 0).rg);
      return vec4(s, 0.0, 0.0);
    }
    int ax = mode - 1; ivec2 best = ivec2(${OCC.R + 1});
    ivec3 q = c;
    for (int d = -${OCC.R}; d <= ${OCC.R}; d++) {
      q[ax] = c[ax] + d;
      if (q[ax] < 0 || q[ax] >= n[ax]) continue;
      vec2 s = texelFetch(v, q, 0).rg;
      ivec2 far = mode == 1 ? ivec2(s.x > 0.5 ? 0 : ${OCC.R + 1}, s.y > 0.5 ? 0 : ${OCC.R + 1}) : ivec2(s * 255.0 + 0.5);
      best = min(best, max(ivec2(abs(d)), far));
    }
    return vec4(vec2(best) / 255.0, 0.0, 0.0);
  }
  void main() { o[0] = at(layer); }`;
  const OCC_PUT_FS = `#version 300 es
  precision highp float; precision highp sampler3D;
  layout(location = 0) out vec4 o[1];
  uniform sampler3D v; uniform int layer;
  vec4 at(int layer) {
    ivec3 b = ivec3(ivec2(gl_FragCoord.xy), layer) / ${OCC.B};
    return b.z < textureSize(v, 0).z ? vec4(0.0, 0.0, texelFetch(v, b, 0).rg) : vec4(0.0);
  }
  void main() { o[0] = at(layer); }`;
  // The tornado's dust (DS, DUST_GLSL), the wind for its steps: on the dust's box (dBox, world m) at DS.WX x DS.WY
  // points and DS.WZ levels (over the ground, as the dust's), (east, north, up m/s, and A: the dust the ground puts
  // into the air there a second -- its lowest levels only).  The wind from the finest nest over each point (they come bound finest
  // first, as wa0..3 / wb0..3), the volume before's (a: over boxA, to topA; 0 none) and the newest's (b) mixed by f as
  // the cloud is; each nest's levels are evenly over its top, from the model's zero (the ground's height added); calm
  // outside them.  The ground (gnd: as the cloud pass's, its height / gTop over gBox m).
  const DSIM_WIND_FS = `#version 300 es
  precision highp float; precision highp sampler3D; precision highp sampler2D;
  out vec4 frag;
  uniform sampler3D wa0, wa1, wa2, wa3, wb0, wb1, wb2, wb3;
  uniform vec4 boxA[4], boxB[4]; uniform float topA[4], topB[4]; uniform int nN; uniform float f;
  uniform sampler2D gnd; uniform int hasG; uniform vec4 gBox; uniform float gTop;
  uniform vec4 dBox; uniform int layer; uniform vec3 res;
  uniform vec3 emis; uniform vec2 src;                         // DS.EMAX, DS.U0, DS.U1; (0, DS.EH)
  uniform sampler2D soil;                                      // how much the ground gives up, over dBox (SOIL)
  // (3.4.3) where the wind comes from a grid too coarse to hold the tornado (a 150-300 m nest, or the run's own grid:
  // dustParent), the tornado's own vortex on top of it: vtx[i] its x, y (m), the most wind it adds (m/s, from the
  // tracked tornado's, less on a finer grid that holds some of it) and its core's radius (m) -- a Rankine vortex
  // turning cyclonically, inflow into its foot and the rising ring round its core, so its dust swirls and climbs
  uniform vec4 vtx[2]; uniform int vtxN;
  uniform vec4 mov[2]; uniform int movN;                       // each tornado's x, y and its way between the snapshots (m)
  vec3 vortexW(vec2 xy, float h) {
    vec3 r = vec3(0.0);
    for (int i = 0; i < 2; i++) {
      if (i >= vtxN) break;
      vec2 d = xy - vtx[i].xy;
      float rr = max(length(d), 1.0), R = vtx[i].w, V = vtx[i].z;
      float vt = V * (rr < R ? rr / R : R / rr) * (1.0 - smoothstep(600.0, 1600.0, h));
      float inf = 0.35 * vt * (1.0 - smoothstep(30.0, 250.0, h)) * smoothstep(0.3 * R, R, rr);
      float dr = (rr - R) / R;  // GLSL pow is undefined for negative inputs inside the core
      float up = 0.45 * V * exp(-dr * dr) * smoothstep(0.0, 120.0, h) * (1.0 - smoothstep(800.0, 1600.0, h));
      r += vec3(vec2(-d.y, d.x) / rr * vt - d / rr * inf, up);
    }
    return r;
  }
  float hOf(float s) { return ${DS.TOP.toFixed(1)} * s * (1.0 + s) * 0.5; }
  vec3 code(sampler3D t, vec3 u) { return (textureLod(t, u, 0.0).rgb * 255.0 - 128.0) * 0.5; }
  vec3 inBox(vec3 q, vec4 b, float top) {
    vec3 u = vec3((q.xy - b.xy) / (b.zw - b.xy), q.z / max(top, 1.0));
    return top > 0.0 && all(greaterThanEqual(u, vec3(0.0))) && all(lessThanEqual(u, vec3(1.0))) ? u : vec3(-1.0);
  }
  // one nest's wind at q (x, y m; z m over the model's zero), w 1 where it holds q (0: not there)
  vec4 nestW(sampler3D a, sampler3D b, vec4 ba, vec4 bb, float ta, float tb, vec3 q) {
    vec3 ua = inBox(q, ba, ta), ub = inBox(q, bb, tb);
    // each snapshot read where the tornado stood in it (debrisWind): one vortex on its way, not two fading in place
    if (f < 1.0 && ua.x >= 0.0 && ub.x >= 0.0) for (int i = 0; i < 2; i++) {
      if (i >= movN) break;
      float k = clamp(2.0 - length(q.xy - mov[i].xy) / 1000.0, 0.0, 1.0);
      if (k <= 0.0) continue;
      vec3 va = inBox(vec3(q.xy - f * k * mov[i].zw, q.z), ba, ta), vb = inBox(vec3(q.xy + (1.0 - f) * k * mov[i].zw, q.z), bb, tb);
      if (va.x >= 0.0 && vb.x >= 0.0) { ua = va; ub = vb; }
      break;
    }
    bool ia = ua.x >= 0.0, ib = ub.x >= 0.0;
    if (!ib) return vec4(0.0); // a retired/moved fine grid must yield to the current enclosing grid
    vec3 A = ia ? code(a, ua) : vec3(0.0), B = ib ? code(b, ub) : vec3(0.0);
    return vec4(ia ? mix(A, B, f) : B, 1.0);
  }
  vec4 windAt(vec3 q) {
    vec4 r = nestW(wa0, wb0, boxA[0], boxB[0], topA[0], topB[0], q);
    if (r.w > 0.0 || nN < 2) return r;
    r = nestW(wa1, wb1, boxA[1], boxB[1], topA[1], topB[1], q);
    if (r.w > 0.0 || nN < 3) return r;
    r = nestW(wa2, wb2, boxA[2], boxB[2], topA[2], topB[2], q);
    if (r.w > 0.0 || nN < 4) return r;
    return nestW(wa3, wb3, boxA[3], boxB[3], topA[3], topB[3], q);
  }
  void main() {
    vec2 c = gl_FragCoord.xy / res.xy;
    float s = (float(layer) + 0.5) / res.z;
    vec2 xy = mix(dBox.xy, dBox.zw, c);
    float g = 0.0;
    if (hasG == 1) {
      vec2 gu = (xy - gBox.xy) / (gBox.zw - gBox.xy);
      if (all(greaterThanEqual(gu, vec2(0.0))) && all(lessThanEqual(gu, vec2(1.0)))) g = textureLod(gnd, gu, 0.0).r * gTop;
    }
    vec4 W = windAt(vec3(xy, g + hOf(s)));
    W.xyz += vortexW(xy, hOf(s));
    // the dust raised a second at this level: from the wind over the ground (the nest's lowest level),
    // x = ((U - U0) / (U1 - U0))^3, saturating (r = x / (1 + x): half at U1, EF2+ cores all thick), spread up from
    // the ground over H = EH (0.5 + 1.5 r) -- the corner flow's turbulence tosses it higher the stronger the vortex
    // (~17 m in a gust front's, ~70 m in a violent core: where a real vortex's updraft takes over), none above 3.2 H
    float E = 0.0, h = hOf(s);
    if (h < 6.4 * src.y) {
      vec4 W0 = windAt(vec3(xy, g + 2.0));
      W0.xy += vortexW(xy, 2.0).xy;
      float e = max(0.0, length(W0.xy) - emis.y) / (emis.z - emis.y), e3 = e * e * e, r = e3 / (1.0 + e3);
      float H = src.y * (0.5 + 1.5 * r);
      // x what the ground there gives up (SOIL: a ploughed or bare field all of it, grass under half, a lake none)
      E = emis.x * r * W0.w * exp(-h / H) * (1.0 - smoothstep(1.8 * H, 3.2 * H, h)) * textureLod(soil, c, 0.0).r * 2.0;
    }
    frag = vec4(W.xyz, E);
  }`;
  // A step of the dust (DS.HZ a second, dt s), in two passes (MacCormack): plain semi-Lagrangian advection smears
  // the field by about u dx / 2 -- some 700 m2/s in a 70 m/s core on a 20 m grid, which stripped the dust out of the
  // vortex's rising ring faster than it climbed (none got past ~150 m).  So:
  //  pass 0: each point of the new grid (dBox, world m) traced back along the wind (the midpoint's: RK2; less the
  //    settling, DS.VS) to where its air was dt ago, the dust there read from the old field (old, over oBox: the grid
  //    follows the tornado's nests, so it is read where it lay in the world -- no jump when the box moves; none
  //    outside it or above the top: clean air comes in) -- the estimate (hat);
  //  pass 1: the estimate traced forward again and its error taken off (C = hat + (old - hat forward) / 2: second
  //    order, next to no smearing), kept within the old field's eight points round the traced-back point (no new
  //    highs or lows: no ringing, never below 0); then the dust the ground gives up (the wind's A: DSIM_WIND_FS works
  //    it out for each level), its slow fading (DECAY) and its fallout on the ground (VD over the lowest level).
  // Kept finite and within 0..CMAX.  Written (pass 1): the dust, and the wind there (the cloud pass's billows and rain
  // bands are carried along it).  oValid 0: a fresh start (nothing there yet).
  const DSIM_STEP_FS = `#version 300 es
  precision highp float; precision highp sampler3D;
  out vec4 frag;
  uniform sampler3D old, hat, wind; uniform vec4 dBox, oBox; uniform int layer, oValid, pass; uniform vec3 res;
  uniform float dt, vs, decay, vd, cmax;                       // DS.VS, DECAY, VD, CMAX
  const float TOP = ${DS.TOP.toFixed(1)};
  float hOf(float s) { return TOP * s * (1.0 + s) * 0.5; }
  float sOf(float h) { return (sqrt(1.0 + 8.0 * max(h, 0.0) / TOP) - 1.0) * 0.5; }
  // (Direct3D compiles isnan() away: told by the exponent bits, as MIX_FS does)
  bool bad(float v) { return (floatBitsToUint(v) & 0x7f800000u) == 0x7f800000u; }
  vec3 toNew(vec3 q) { return vec3((q.xy - dBox.xy) / (dBox.zw - dBox.xy), sOf(q.z)); }
  vec3 toOld(vec3 q) { return vec3((q.xy - oBox.xy) / (oBox.zw - oBox.xy), sOf(q.z)); }
  bool inside(vec3 u) { return all(greaterThanEqual(u, vec3(0.0))) && all(lessThanEqual(u, vec3(1.0))); }
  vec3 windAt(vec3 q) { return textureLod(wind, toNew(q), 0.0).xyz - vec3(0.0, 0.0, vs); }
  float oldAt(vec3 q) {
    vec3 u = toOld(q);
    float v = oValid == 1 && inside(u) ? textureLod(old, u, 0.0).r : 0.0;
    return bad(v) ? 0.0 : v;
  }
  float hatAt(vec3 q) {
    vec3 u = toNew(q);
    float v = inside(u) ? textureLod(hat, u, 0.0).r : 0.0;
    return bad(v) ? 0.0 : v;
  }
  void main() {
    vec2 c = gl_FragCoord.xy / res.xy;
    float s = (float(layer) + 0.5) / res.z;
    vec3 q = vec3(mix(dBox.xy, dBox.zw, c), hOf(s));
    vec4 W = textureLod(wind, vec3(c, s), 0.0);
    vec3 u1 = W.xyz - vec3(0.0, 0.0, vs);
    vec3 p = q - dt * windAt(q - 0.5 * dt * u1);
    if (pass == 0) { frag = vec4(oldAt(p), 0.0, 0.0, 0.0); return; }
    vec3 f = q + dt * windAt(q + 0.5 * dt * u1);
    float C = hatAt(q) + 0.5 * (oldAt(q) - hatAt(f));
    vec3 uo = toOld(p);
    if (oValid == 1 && inside(uo)) {
      ivec3 n = textureSize(old, 0);
      vec3 g = uo * vec3(n) - 0.5;
      ivec3 a = clamp(ivec3(floor(g)), ivec3(0), n - 1), b = min(a + 1, n - 1);
      float v0 = texelFetch(old, a, 0).r, v1 = texelFetch(old, ivec3(b.x, a.y, a.z), 0).r;
      float v2 = texelFetch(old, ivec3(a.x, b.y, a.z), 0).r, v3 = texelFetch(old, ivec3(b.x, b.y, a.z), 0).r;
      float v4 = texelFetch(old, ivec3(a.x, a.y, b.z), 0).r, v5 = texelFetch(old, ivec3(b.x, a.y, b.z), 0).r;
      float v6 = texelFetch(old, ivec3(a.x, b.y, b.z), 0).r, v7 = texelFetch(old, b, 0).r;
      float lo = min(min(min(v0, v1), min(v2, v3)), min(min(v4, v5), min(v6, v7)));
      float hi = max(max(max(v0, v1), max(v2, v3)), max(max(v4, v5), max(v6, v7)));
      C = bad(C) || bad(lo) || bad(hi) ? 0.0 : clamp(C, lo, hi);
    } else C = 0.0;
    C += (bad(W.w) ? 0.0 : W.w) * dt;
    C *= exp(-dt / decay);
    if (layer == 0) C *= exp(-dt * vd / hOf(1.0 / res.z));
    C = bad(C) ? 0.0 : clamp(C, 0.0, cmax);
    vec3 w = W.xyz;
    w = vec3(bad(w.x) ? 0.0 : w.x, bad(w.y) ? 0.0 : w.y, bad(w.z) ? 0.0 : w.z);
    frag = vec4(C, clamp(w, vec3(-80.0), vec3(80.0)));
  }`;
  // The detailed map (worldlink.js), drawn by Three.js into its own target, into the geometry buffer: its colour as
  // it is lit under a clear sky (the cloud pass then darkens it under the storm's shadow and its cloud above), its
  // distance along each ray in box units, stored negative to say so, and the depth the cars are tested against.
  const MERGE_FS = `#version 300 es
  precision highp float;
  in vec2 ndc;
  uniform sampler2D wCol, wDep; uniform mat4 invVP, VP; uniform vec3 eye;
  uniform float n, f, tanY, aspect, mToBox, aoOn;
  layout(location = 0) out vec4 o0; layout(location = 1) out vec4 o1; layout(location = 2) out vec4 o2;
  // a point of the map in the view's frame (m, -z ahead) from its depth at uv
  vec3 vpos(vec2 uv) {
    float d = texture(wDep, uv).r, z = 2.0 * n * f / ((f + n) - (2.0 * d - 1.0) * (f - n));
    vec2 q = uv * 2.0 - 1.0;
    return vec3(q.x * tanY * aspect * z, q.y * tanY * z, -z);
  }
  // ambient occlusion (experimental graphics): how much of the sky round a point the geometry near it hides -- the
  // dark where walls meet the ground, under eaves, cars and trees, between close buildings. 10 taps on a spiral
  // turned per pixel; the normal from the nearer of each pair of neighbours (none bent across an edge); taps past
  // the radius left out (no dark rim round a near thing against the far ground); faded out far off, where it would
  // only be noise
  float ssao(vec2 uv, float vz) {
    float fade = 1.0 - smoothstep(120.0, 350.0, vz);
    if (fade <= 0.0) return 1.0;
    vec2 ts = vec2(textureSize(wDep, 0)), px = 1.0 / ts;
    vec3 P = vpos(uv);
    vec3 r = vpos(uv + vec2(px.x, 0.0)) - P, l = P - vpos(uv - vec2(px.x, 0.0));
    vec3 t = vpos(uv + vec2(0.0, px.y)) - P, b = P - vpos(uv - vec2(0.0, px.y));
    vec3 N = normalize(cross(abs(r.z) < abs(l.z) ? r : l, abs(t.z) < abs(b.z) ? t : b));
    float mpp = vz * 2.0 * tanY / ts.y;                                   // m a pixel across, here
    float rpx = clamp(1.4 / mpp, 3.0, 64.0);                              // 1.4 m, kept to a span the cache likes
    float R = rpx * mpp, R2 = R * R, bias = 0.02 * R + 0.002 * vz;
    float rot = 6.2832 * fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(0.06711056, 0.00583715))));
    float occ = 0.0;
    for (int i = 0; i < 10; i++) {
      float fi = float(i) + 0.5, a = fi * 2.39996 + rot;
      vec3 v = vpos(uv + vec2(cos(a), sin(a)) * sqrt(fi / 10.0) * rpx * px) - P;
      float d2 = dot(v, v);
      occ += max(dot(v, N) - bias, 0.0) * inversesqrt(d2 + 1e-4) * (1.0 - smoothstep(R2, 4.0 * R2, d2));
    }
    return mix(1.0, clamp(1.0 - 1.5 * occ / 10.0, 0.0, 1.0), fade);
  }
  void main() {
    vec2 uv = gl_FragCoord.xy / vec2(textureSize(wDep, 0));
    float d = texture(wDep, uv).r;
    if (d >= 1.0) discard;
    float vz = 2.0 * n * f / ((f + n) - (2.0 * d - 1.0) * (f - n));     // m along the view axis
    vec2 q = uv * 2.0 - 1.0;
    float dist = vz * length(vec3(q.x * tanY * aspect, q.y * tanY, 1.0)) * mToBox;
    vec4 a = invVP * vec4(q, -1.0, 1.0), b = invVP * vec4(q, 1.0, 1.0);
    vec3 p = eye + normalize(b.xyz / b.w - a.xyz / a.w) * dist;
    vec4 c = VP * vec4(p, 1.0);
    gl_FragDepth = clamp((c.z / c.w) * 0.5 + 0.5, 0.0, 1.0);
    vec3 col = max(texture(wCol, uv).rgb, vec3(0.0));
    if (aoOn > 0.5) col *= ssao(uv, vz);
    o0 = vec4(pow(col, vec3(1.0 / 2.2)), 1.0);
    o1 = vec4(-dist, 0.0, 0.0, 1.0);
    o2 = vec4(0.0);
  }`;
  // the down channel of chase mode's light volume: the cloud between a point and the ground (for the light the
  // ground sends back up, bounceAt)
  // (and the rain's extinction as the cloud pass's, rainExt)
  function lightSource() {
    const end = 'frag = vec4(ts, tu, 0.0, 1.0);', sig = 'float sig0(vec3 p) {', lin = '(25.0 * m.x + 1.2 * rain * m.y)';
    let src = L().FS_LIGHT;
    if (src.includes(sig) && src.includes(lin)) {
      src = src.replace(sig, RAIN_GLSL + `
  uniform float dnRho;
  float airRho(float zKm) { return exp(-zKm * (0.096 + 0.0015 * zKm)); }   // (as the cloud pass's)
  ` + sig).replace(lin, '(dnRho > 0.5 ? airRho(p.z * toKm.z) : 1.0) * ((dnRho > 0.5 ? 44.4 : 25.0) * m.x + rain * rainExt(m.y))');   // (44.4: CLOUD_AIR)
    } else console.warn('chase: light volume rain hook not found');
    if (!src.includes(end)) { console.warn('chase: light volume hook not found; no ground bounce'); return src; }
    return src.replace(end, `float td = 0.0, dzb = p.z / 8.0;
    for (int j = 0; j < 8; j++) td += sig0(p - vec3(0.0, 0.0, (float(j) + 0.5) * dzb)) * dzb * toKm.z;
    td = (floatBitsToUint(td) & 0x7f800000u) == 0x7f800000u ? 60000.0 : clamp(td, 0.0, 60000.0);
    frag = vec4(log2(1.0 + vec3(ts, tu, td)), skyLit(p, tu));`).replace('  void main() {', SKYLIT_GLSL + '  void main() {');
  }
  // (3.4.10) the share of the sky's light that reaches a point: straight up and four ways at 50 degrees.  Form and numbers
  // fitted to photon walks through real storms (handoff light.md P3.1).  The straight-up depth alone lit a storm's base
  // evenly, whatever stood open round it
  const SKYLIT_GLSL = `
  uniform float litSky;
  float skyLit(vec3 p, float tu) {
    if (litSky <= 0.0) return 1.0;
    float a = 0.054 * pow(1.0 + 0.0064 * tu, -2.7);
    for (int k = 0; k < 4; k++) {
      vec3 u = vec3((k & 1) == 0 ? 0.4545 : -0.4545, (k & 2) == 0 ? 0.4545 : -0.4545, 0.766);
      float t = length(u * size / lres * toKm), d = 0.5, r = 0.0;      // (km; from the next cell on, as the sun's)
      for (int j = 0; j < 6; j++) { r += sig0(p + u * (t + 0.5 * d) / toKm) * d; t += d; d *= 1.7; }
      a += 0.112 * pow(1.0 + 0.0064 * r, -2.7);
    }
    return a;
  }
`;
  // the far cloud's tiers: the cloud and rain (their codes) and their light (to the sun, to the sky) in one texture
  function farLightSource() {
    const end = 'frag = vec4(log2(1.0 + vec3(ts, tu, td)), skyLit(p, tu));', src = lightSource();
    if (!src.includes(end)) throw new Error('chase: far cloud light hook not found');
    return src.replace(end, `if (litSky > 0.0) tu = (pow(0.502 / skyLit(p, tu), 0.3704) - 1.0) / 0.0064;
    frag = vec4(texture(vol, uvw).rg, log2(1.0 + vec2(ts, max(tu, 0.0))));`);
  }
  // a 3-D texture of this size and format (re-allocated only when they change), optionally filled with data
  function alloc3D(tex, ifmt, nx, ny, nz, fmt, type, data) {
    const k = `${ifmt}/${nx}/${ny}/${nz}`;
    gl.bindTexture(gl.TEXTURE_3D, tex);
    if (data || tex._k !== k) {
      gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
      // (never flipped or premultiplied: a 3-D upload with either on fails outright -- the detailed map's Three.js
      // and the land's pictures turn FLIP_Y on for their own, and a volume, a nest's wind came in while it was)
      gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false); gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, false);
      if (data && tex._k === k) {
        gl.texSubImage3D(gl.TEXTURE_3D, 0, 0, 0, 0, nx, ny, nz, fmt, type, data);
        return;
      }
      gl.texImage3D(gl.TEXTURE_3D, 0, ifmt, nx, ny, nz, 0, fmt, type, data || null);
      texParams(gl.TEXTURE_3D, gl.LINEAR, gl.CLAMP_TO_EDGE);
      tex._k = k;
    }
  }
  // dst = mix(a, b, f), layer by layer (all three the same size); w: { org, span (this grid's box, m), orgA, spanA
  // (the start's, when the grid moved), warp: carried along the wind (wa, wb), fw: the blend's own fraction (past 1
  // while the next volume is late) } -- the times from mixSt
  // Apple's GPUs draw in tiles: every layer of a grid drawn as a pass of its own costs them a set-up as dear as the
  // drawing (a blend of a storm and its nests: 320 passes).  There a program fills several layers a pass, as occSources'
  // do; the others keep one, as before.  fs: writes `frag` for the layer `layer` (int or float); the uniform keeps its name
  const slab = { M: 1, fbo: null };
  function slabInit() {
    const e = gl.getExtension('WEBGL_debug_renderer_info'), name = String(gl.getParameter(e ? e.UNMASKED_RENDERER_WEBGL : gl.RENDERER));
    slab.M = /Apple|Metal/i.test(name) && !SLAB_OFF ? Math.min(8, gl.getParameter(gl.MAX_DRAW_BUFFERS), gl.getParameter(gl.MAX_COLOR_ATTACHMENTS)) : 1;
    if (slab.M < 2) return;
    // (an old iPhone or iPad holds fewer bytes a pixel than eight RGBA16F targets take: as many as it does)
    const t = gl.createTexture(), f = gl.createFramebuffer(), at = i => gl.COLOR_ATTACHMENT0 + i;
    gl.bindTexture(gl.TEXTURE_3D, t); gl.texStorage3D(gl.TEXTURE_3D, 1, gl.RGBA16F, 4, 4, 8); gl.bindFramebuffer(gl.FRAMEBUFFER, f);
    for (let i = 0; i < slab.M; i++) gl.framebufferTextureLayer(gl.FRAMEBUFFER, at(i), t, 0, i);
    for (;;) {
      gl.drawBuffers(Array.from({ length: slab.M }, (_, i) => at(i)));
      if (slab.M < 2 || gl.checkFramebufferStatus(gl.FRAMEBUFFER) === gl.FRAMEBUFFER_COMPLETE) break;
      const n = slab.M >> 1;
      for (let i = n; i < slab.M; i++) gl.framebufferTextureLayer(gl.FRAMEBUFFER, at(i), null, 0, 0);
      slab.M = n;
    }
    gl.bindFramebuffer(gl.FRAMEBUFFER, null); gl.bindTexture(gl.TEXTURE_3D, null); gl.deleteFramebuffer(f); gl.deleteTexture(t);
  }
  const slabFs = new Map();
  function slabbed(fs) {
    const M = slab.M;
    if (M < 2) return fs;
    if (slabFs.has(fs)) return slabFs.get(fs);
    const decl = fs.match(/uniform (int|float) ([^;]*\blayer\b[^;]*);/), outs = fs.match(/(layout\(location = 0\) )?out vec4 frag;/);
    if (!decl || !outs || fs.split('void main() {').length !== 2) { console.warn('chase: a grid program stays at one layer a pass'); slabFs.set(fs, fs); return fs; }
    const rest = decl[2].split(',').map(v => v.trim()).filter(v => v !== 'layer'), type = decl[1];
    const src = fs.replace(decl[0], `uniform ${type} ${['layer0', ...rest].join(', ')}; ${type} layer;`)
      .replace(outs[0], `layout(location = 0) out vec4 slabOut[${M}]; vec4 frag;`).replace('void main() {', 'void oneLayer() {') + `
  void main() {
    vec4 r[${M}];
    for (int i = 0; i < ${M}; i++) { layer = layer0 + ${type}(i); oneLayer(); r[i] = frag; }
    ${Array.from({ length: M }, (_, i) => `slabOut[${i}] = r[${i}];`).join(' ')}
  }`;
    slabFs.set(fs, src);
    return src;
  }
  // every layer of dst (nx x ny x nz) drawn with the program in use; one: the framebuffer for a layer a pass
  function drawLayers(u, dst, nx, ny, nz, one) {
    const M = u.layer0 ? slab.M : 1, put = u.layer0 ? u.layer0 : u.layer;
    if (M > 1 && !slab.fbo) slab.fbo = gl.createFramebuffer();
    gl.bindFramebuffer(gl.FRAMEBUFFER, M > 1 ? slab.fbo : one);
    gl.viewport(0, 0, nx, ny);
    for (let k = 0; k < nz; k += M) {
      if (M > 1) {
        const on = [];
        for (let i = 0; i < M; i++) {
          const has = k + i < nz;
          gl.framebufferTextureLayer(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0 + i, has ? dst : null, 0, has ? k + i : 0);
          on.push(has ? gl.COLOR_ATTACHMENT0 + i : gl.NONE);
        }
        gl.drawBuffers(on);
        // (no invalidateFramebuffer: 0.6 ms a call in Chrome on a Mac)
      } else gl.framebufferTextureLayer(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, dst, 0, k);
      if (u.isFloat) gl.uniform1f(put, k); else gl.uniform1i(put, k);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
    }
  }
  function mixInto(dst, a, b, f, nx, ny, nz, w, coded = true) {
    gl.disable(gl.BLEND);
    gl.useProgram(mixProg); gl.bindVertexArray(vao);
    const u = mixProg.u;
    gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_3D, a); gl.uniform1i(u.a, 0);
    gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_3D, b); gl.uniform1i(u.b, 1);
    gl.uniform1f(u.f, f); gl.uniform3f(u.res, nx, ny, nz);
    gl.uniform1i(u.warp, w && w.warp ? 1 : 0);
    gl.uniform1i(u.moved, w && w.moved ? w.regrid ? 2 : 1 : 0);
    gl.uniform1i(u.coded, coded ? 1 : 0);
    if (w) {
      gl.uniform3f(u.org, ...w.org); gl.uniform3f(u.span, ...w.span);
      gl.uniform3f(u.orgA, ...(w.orgA || w.org)); gl.uniform3f(u.spanA, ...(w.spanA || w.span));
      for (const [k, d] of [['B', ''], ['WA', 'A'], ['WB', 'B']]) {
        gl.uniform3f(u['org' + k], ...(w['org' + k] || w['org' + d] || w.org)); gl.uniform3f(u['span' + k], ...(w['span' + k] || w['span' + d] || w.span));
      }
    }
    if (w && w.warp) {
      gl.activeTexture(gl.TEXTURE2); gl.bindTexture(gl.TEXTURE_3D, w.wa); gl.uniform1i(u.wa, 2);
      gl.activeTexture(gl.TEXTURE3); gl.bindTexture(gl.TEXTURE_3D, w.wb); gl.uniform1i(u.wb, 3);
      gl.uniform1f(u.sa, w.sa); gl.uniform1f(u.sb, w.sb); gl.uniform1f(u.lag, w.lag);
      gl.uniform2f(u.vel, w.vel[0], w.vel[1]);
    }
    drawLayers(u, dst, nx, ny, nz, mixFbo);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
  }
  // grid (a nest's header) filled into dst from vol over h and nests [{ins, tex}], finest first (COMPOSE_FS)
  function composeInto(dst, grid, vol, h, nests) {
    if (!composeProg) composeProg = program(L().VS, COMPOSE_FS);
    const two = h.channels === 2, u = composeProg.u, B = new Float32Array(16), N = new Float32Array(16), T = new Float32Array(4).fill(1);
    alloc3D(dst, two ? gl.RG8 : gl.R8, grid.nx, grid.ny, grid.nz, two ? gl.RG : gl.RED, gl.UNSIGNED_BYTE, null);
    nests.forEach((n, i) => { B.set(n.ins.box, 4 * i); N.set(n.win || n.ins.box, 4 * i); T[i] = n.ins.ztop; });
    gl.disable(gl.BLEND); gl.useProgram(composeProg); gl.bindVertexArray(vao);
    [vol, 0, 1, 2, 3].forEach((t, i) => {
      gl.activeTexture(gl.TEXTURE0 + i); gl.bindTexture(gl.TEXTURE_3D, i ? (nests[t] ? nests[t].tex : vol) : vol);
      gl.uniform1i(i ? u['n' + t] : u.v, i);
    });
    const g = grid.box;
    gl.uniform3f(u.org, g[0], g[1], 0); gl.uniform3f(u.span, g[2] - g[0], g[3] - g[1], grid.ztop); gl.uniform3f(u.res, grid.nx, grid.ny, grid.nz);
    gl.uniform4f(u.vBox, h.box[0], h.box[1], h.box[2], h.box[3]); gl.uniform1f(u.vTop, h.ztop);
    gl.uniform1i(u.nN, nests.length); gl.uniform4fv(u.nBox, B); gl.uniform4fv(u.nWin, N); gl.uniform1fv(u.nTop, T);
    gl.bindFramebuffer(gl.FRAMEBUFFER, mixFbo); gl.viewport(0, 0, grid.nx, grid.ny);
    for (let k = 0; k < grid.nz; k++) {
      gl.framebufferTextureLayer(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, dst, 0, k);
      gl.uniform1i(u.layer, k); gl.drawArrays(gl.TRIANGLES, 0, 3);
    }
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    for (let i = 4; i >= 0; i--) { gl.activeTexture(gl.TEXTURE0 + i); gl.bindTexture(gl.TEXTURE_3D, null); }
  }
  const sameBox = (p, q) => p && q && p.length === q.length && p.every((v, i) => Math.abs(v - q[i]) < 1e-6);
  const sameGrid = (p, q) => p && q && p.nx === q.nx && p.ny === q.ny && p.nz === q.nz;

  // the context and the cheap checks (once: init() after prepare() finds them done)
  function openGl(canvas) {
    if (boot.on && cv === canvas) return true;
    cv = canvas;
    // (high-performance: on a PC with two GPUs, the dedicated one -- the browser picks, this asks for it)
    gl = cv.getContext('webgl2', { antialias: false, preserveDrawingBuffer: true, powerPreference: 'high-performance' });
    if (!gl) return false;
    if (!gl.getExtension('EXT_color_buffer_float')) throw new Error('this browser cannot render to float textures (EXT_color_buffer_float)');
    floatLinear = !!gl.getExtension('OES_texture_float_linear');
    slabInit();
    tcInit();                                      // (3.4.8) temporal clouds: cheap checks only, programs compiled lazily
    return true;
  }
  const mainCloud = () => cloudProg || (cloudProg = program(L().VS, cloudSource()));
  // (3.4.11) is the main program there, or still being made in the background (asking for it then stops the game: 26 s
  // measured)?  Until it is, Off keeps the temporal clouds and a photo takes the picture on the screen
  function mainReady() {
    if (cloudProg || !boot.main) return true;
    const ext = gl.getExtension('KHR_parallel_shader_compile');
    if (ext && !gl.getProgramParameter(boot.main.p, ext.COMPLETION_STATUS_KHR)) return false;
    boot.main = null; boot.log.main = Date.now() - boot.t0;
    try { mainCloud(); } catch (e) { console.warn('chase main clouds:', e.message); }
    return true;
  }
  // (3.4.11) The start, faster and with its progress: await prepare(canvas, {temporal}, say), then init() as ever.
  // init() alone still works: it makes the programs one after another.  Here all are started at once, the driver works on
  // them side by side, and say(ready, total, still) hears how many are done (still: the page is about to stand still).
  // Programs that write several targets are built a second time at their first draw, in Direct3D's one thread: that is
  // done here.  With temporal clouds the main program is not waited for: it is started last and made in the background, for a
  // photo or a fallback.  A program missing in this list is made by init(): slower, not wrong
  function startList() {
    const V = L().VS, o = occSources();
    return [[V, slabbed(lightSource())], [V, farLightSource()], [V, slabbed(MIX_FS)], ...o.map(f => [V, f]), [V, DSIM_WIND_FS], [V, slabbed(DSIM_STEP_FS)], [V, GDEB_STEP_FS], [gdebVS('flat'), MESH_FS], ...nearSources(),
            [V, MERGE_FS], [ROAD_VS, ROAD_FS], [MESH_VS, MESH_FS], [CAR_VS, CAR_FS], [CARM_VS, CAR_FS], [DECAL_VS, DECAL_FS], [TREE_VS, MESH_FS], [PRECIP_VS, PRECIP_FS],
            [V, BLOOM_DOWN_FS], [V, BLOOM_UP_FS], [V, BLOOM_OUT_FS], [LAMP_VS, LAMP_FS], [BOLT_VS, BOLT_FS], [DEBRIS_VS, MESH_FS], [DUST_VS, DUST_FS], [V, STAR_FS], [PWR_VS, PWR_FS]];
  }
  async function prepare(canvas, o, say) {
    if (!openGl(canvas)) return false;
    boot.on = true;
    const ext = gl.getExtension('KHR_parallel_shader_compile'), t0 = boot.t0 = Date.now(), log = boot.log = {};
    const mark = k => { if (!(k in log)) log[k] = Date.now() - t0; };
    const wait = ms => new Promise(r => setTimeout(r, ms));
    // (two frames, so that the text is on the screen; a hidden tab has no frames: 200 ms at most)
    const shown = () => Promise.race([new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r))), wait(200)]);
    // a draw really done: gl.finish() only flushes in Chromium, so a fence is asked after (without holding the page up)
    const drawn = async () => {
      const f = gl.fenceSync(gl.SYNC_GPU_COMMANDS_COMPLETE, 0); gl.flush();
      if (f) { do await wait(30); while (!gl.isContextLost() && gl.getSyncParameter(f, gl.SYNC_STATUS) !== gl.SIGNALED); gl.deleteSync(f); }
    };
    const temporal = !!(o && o.temporal && o.temporal !== 'off' && tc.ok);
    let warm = false;                              // (their first draws done)
    const start = (v, f) => { const k = v + f; if (!boot.pool.has(k)) boot.pool.set(k, programStart(v, f)); return boot.pool.get(k); };
    if (temporal) tcCompile(false);
    const list = startList().map(([v, f]) => start(v, f));
    let main = temporal ? null : start(L().VS, cloudSource());
    const occN = occSources().length, occH = list.slice(3, 3 + occN);
    const isDone = h => h.ok || (h.ok = !!ext && !!gl.getProgramParameter(h.p, ext.COMPLETION_STATUS_KHR));
    // what the start waits for: not the main program when the temporal clouds are to draw.  Theirs count as four, done
    // when they are warmed up
    const need = () => temporal && tc.ok ? list : [...list, main || (main = start(L().VS, cloudSource()))];
    let last = '';
    const tell = still => {
      const n = need().filter(isDone).length + (warm && tc.ready ? 4 : 0), m = need().length + (temporal && tc.ok ? 4 : 0), k = `${n}/${m}/${!!still}`;
      if (say && k !== last) { last = k; say(n, m, !!still); }
      return n === m;
    };
    let occDone = false;
    for (;;) {
      if (gl.isContextLost()) break;
      if (tell(false) && occDone) break;
      if (!ext) {                                  // (no way to ask without waiting: one waited for at a time)
        const h = need().find(x => !x.ok);
        await shown();
        if (h) { gl.getProgramParameter(h.p, gl.LINK_STATUS); h.ok = true; }
      }
      if (temporal && tc.ok && !tc.ready && tcCompile(!ext)) {
        mark('temporalLinked'); tell(true); await shown();
        tcWarm('init'); await drawn(); warm = true; mark('temporalWarm');
        continue;
      }
      if (!occDone && !(temporal && tc.ok && !tc.ready) && occH.every(isDone)) {
        occDone = true; warmMany(occH); await drawn(); mark('clearAirWarm');
        continue;
      }
      if (main && isDone(main)) mark('main');
      await wait(30);
    }
    mark('ready');
    if (!main && !gl.isContextLost()) boot.main = start(L().VS, cloudSource());
    return true;
  }
  // the first draw of programs that write o[M], into M small targets (a failure here is init()'s to report)
  function warmMany(hs) {
    let d = null; const t = [];
    try {
      d = tcDummies();
      const M = Math.min(8, gl.getParameter(gl.MAX_DRAW_BUFFERS), gl.getParameter(gl.MAX_COLOR_ATTACHMENTS));
      gl.bindFramebuffer(gl.FRAMEBUFFER, d.fbo);
      for (let i = 0; i < M; i++) {
        t.push(gl.createTexture()); gl.bindTexture(gl.TEXTURE_2D, t[i]);
        gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, 1, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
        gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0 + i, gl.TEXTURE_2D, t[i], 0);
      }
      gl.drawBuffers(t.map((_, i) => gl.COLOR_ATTACHMENT0 + i));
      gl.disable(gl.BLEND); gl.disable(gl.DEPTH_TEST); gl.disable(gl.CULL_FACE); gl.disable(gl.SCISSOR_TEST);
      gl.viewport(0, 0, 1, 1);
      for (const h of hs) { h.done = programFinish(h); tcBindDummies(h.done, d); gl.drawArrays(gl.TRIANGLES, 0, 3); }
    } catch (e) { console.warn('chase start:', e.message); }
    gl.bindFramebuffer(gl.FRAMEBUFFER, null); gl.useProgram(null);
    if (d) {
      for (let u = 0; u < Math.max(d.units, 1); u++) { gl.activeTexture(gl.TEXTURE0 + u); gl.bindTexture(gl.TEXTURE_2D, null); gl.bindTexture(gl.TEXTURE_3D, null); }
      gl.activeTexture(gl.TEXTURE0); gl.deleteFramebuffer(d.fbo); [d.t2, d.t3, d.tcu, d.rt, ...t].forEach(x => gl.deleteTexture(x));
    }
  }

  function init(canvas) {
    const initOpts = arguments[1];                 // (3.4.8) {temporal: the saved setting}: prepare the temporal clouds now
    if (!openGl(canvas)) return false;
    hintedPrograms(initOpts);
    nearStart();                                   // (3.4.11) debris close by
    // (3.4.11: temporal clouds ready: the main program, theirs only for a photo or a fallback, comes from the background)
    cloudProg = boot.on && tc.ready ? null : program(L().VS, cloudSource());
    lightProg = program(L().VS, slabbed(lightSource()));
    try { farLightProg = program(L().VS, farLightSource()); } catch (e) { console.warn('chase far cloud:', e.message); }
    mixProg = program(L().VS, slabbed(MIX_FS));
    occInit();
    dustInit();
    gdebInit();
    mergeProg = program(L().VS, MERGE_FS);
    roadProg = program(ROAD_VS, ROAD_FS);
    meshProg = program(MESH_VS, MESH_FS);
    try { carProg = program(CAR_VS, CAR_FS); } catch (e) { console.warn('chase probe cars:', e.message); }
    if (carProg) try { carmProg = program(CARM_VS, CAR_FS); } catch (e) { console.warn('chase code cars:', e.message); }
    try { decalProg = program(DECAL_VS, DECAL_FS); } catch (e) { console.warn('chase decals:', e.message); }
    treeProg = program(TREE_VS, MESH_FS);
    try { precipProg = program(PRECIP_VS, PRECIP_FS); } catch (e) { console.warn('chase rain and snow:', e.message); }
    try {                                          // the bloom (gfx): its programs and targets (sized in bloomTargets)
      bl.downProg = program(L().VS, BLOOM_DOWN_FS); bl.upProg = program(L().VS, BLOOM_UP_FS);
      bl.fbo = gl.createFramebuffer(); bl.tex = gl.createTexture();
      for (let i = 0; i < BLOOM_N; i++) bl.mip.push({ tex: gl.createTexture(), fbo: gl.createFramebuffer(), w: 1, h: 1 });
      bl.outProg = program(L().VS, BLOOM_OUT_FS);
    } catch (e) { bl.outProg = null; console.warn('chase bloom:', e.message); }
    trees.vao = gl.createVertexArray(); trees.mesh = gl.createBuffer(); trees.inst = gl.createBuffer();
    const tm = treeMesh();
    gl.bindVertexArray(trees.vao);
    gl.bindBuffer(gl.ARRAY_BUFFER, trees.mesh); gl.bufferData(gl.ARRAY_BUFFER, tm.data, gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 28, 0);
    gl.enableVertexAttribArray(1); gl.vertexAttribPointer(1, 3, gl.FLOAT, false, 28, 12);
    gl.enableVertexAttribArray(2); gl.vertexAttribPointer(2, 1, gl.FLOAT, false, 28, 24);
    gl.bindBuffer(gl.ARRAY_BUFFER, trees.inst);
    gl.enableVertexAttribArray(3); gl.vertexAttribPointer(3, 4, gl.FLOAT, false, 24, 0); gl.vertexAttribDivisor(3, 1);
    gl.enableVertexAttribArray(4); gl.vertexAttribPointer(4, 2, gl.FLOAT, false, 24, 16); gl.vertexAttribDivisor(4, 1);
    gl.bindVertexArray(null);
    trees.near = tm.near; trees.far = tm.far;
    vao = gl.createVertexArray();
    volTex = gl.createTexture(); gndTex = gl.createTexture(); lightTex = gl.createTexture(); lightFbo = gl.createFramebuffer();
    volA = gl.createTexture(); volB = gl.createTexture(); lightA = gl.createTexture(); lightB = gl.createTexture();
    mixFbo = gl.createFramebuffer();
    for (let i = 0; i < 4; i++) { insTex.push(gl.createTexture()); insA.push(gl.createTexture()); insB.push(gl.createTexture()); }
    windA = gl.createTexture(); windB = gl.createTexture();
    for (let i = 0; i < 4; i++) { wInsA.push(gl.createTexture()); wInsB.push(gl.createTexture()); }
    noiseTex = L().makeNoise(gl);
    gb.fbo = gl.createFramebuffer(); gb.col = gl.createTexture(); gb.dist = gl.createTexture(); gb.depth = gl.createRenderbuffer();
    gb.light = gl.createTexture();
    lampProg = program(LAMP_VS, LAMP_FS);
    boltProg = program(BOLT_VS, BOLT_FS);
    debrisProg = program(DEBRIS_VS, MESH_FS);
    dustProg = program(DUST_VS, DUST_FS);
    try { starProg = program(L().VS, STAR_FS); } catch (e) { console.warn('chase: the star pass is off:', e.message); }
    {
      const cube = [];
      CarMesh.box(cube, -0.5, 0.5, -0.5, 0.5, -0.5, 0.5, [1, 1, 1]);
      debris.vao = gl.createVertexArray(); debris.inst = gl.createBuffer();
      const cb = gl.createBuffer();
      gl.bindVertexArray(debris.vao); gl.bindBuffer(gl.ARRAY_BUFFER, cb);
      gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(cube), gl.STATIC_DRAW);
      gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 36, 0);
      gl.enableVertexAttribArray(1); gl.vertexAttribPointer(1, 3, gl.FLOAT, false, 36, 12);
      gl.bindBuffer(gl.ARRAY_BUFFER, debris.inst);
      for (let i = 0; i < 4; i++) { gl.enableVertexAttribArray(3 + i); gl.vertexAttribPointer(3 + i, 3, gl.FLOAT, false, 48, 12 * i); gl.vertexAttribDivisor(3 + i, 1); }
      gl.bindVertexArray(null);
      debris.cube = cube.length / 9;
      nearInit();
    }
    bolts.vao = gl.createVertexArray(); bolts.buf = gl.createBuffer();
    gl.bindVertexArray(bolts.vao); gl.bindBuffer(gl.ARRAY_BUFFER, bolts.buf);
    gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 4, gl.FLOAT, false, 20, 0);
    gl.enableVertexAttribArray(1); gl.vertexAttribPointer(1, 1, gl.FLOAT, false, 20, 16);
    gl.bindVertexArray(null);
    try {
      pw.prog = program(PWR_VS, PWR_FS);
      pw.vao = gl.createVertexArray(); pw.buf = gl.createBuffer();
      gl.bindVertexArray(pw.vao); gl.bindBuffer(gl.ARRAY_BUFFER, pw.buf);
      for (let i = 0; i < 3; i++) { gl.enableVertexAttribArray(i); gl.vertexAttribPointer(i, 4, gl.FLOAT, false, 48, 16 * i); gl.vertexAttribDivisor(i, 1); }
      gl.bindVertexArray(null);
    } catch (e) { pw.prog = null; console.warn('chase power flashes:', e.message); }
    lamps.vao = gl.createVertexArray(); lamps.buf = gl.createBuffer();
    gl.bindVertexArray(lamps.vao); gl.bindBuffer(gl.ARRAY_BUFFER, lamps.buf);
    gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 4, gl.FLOAT, false, 32, 0); gl.vertexAttribDivisor(0, 1);
    gl.enableVertexAttribArray(1); gl.vertexAttribPointer(1, 4, gl.FLOAT, false, 32, 16); gl.vertexAttribDivisor(1, 1);
    gl.bindVertexArray(null);
    roads.buf = gl.createBuffer(); roads.vao = gl.createVertexArray();
    Land.init(gl, () => {});
    Land.setTrees(false);                          // no trees in chase mode (yet)
    // (3.4.8 fix round 4) the temporal clouds saved on: compiled and warmed up here, under the loading screen (no hint:
    // nothing more than 3.4.7's init)
    if (initOpts && initOpts.temporal && initOpts.temporal !== 'off' && tc.ok) tcPrepareNow('init');
    nearReady();
    return true;
  }

  // ---------------------------------------------------------------- the volume
  // blendMs > 0: blend from what is shown now to this volume over that many ms (when it is the same box on the same
  // grid; otherwise, and with 0, it replaces it at once)
  // Verify the whole packet before swapping any live textures, including the last wind inset.
  function checkPacket(h,data) {
    const count = dims => {
      if (!Array.isArray(dims) || dims.length !== 3 || !dims.every(n=>Number.isSafeInteger(n) && n>0))
        throw Error('Invalid weather grid');
      return dims[0]*dims[1]*dims[2];
    };
    const size = m => count([m.nx,m.ny,m.nz]);
    if (![1,2].includes(h.channels) || !(h.ztop>0)) throw Error('Invalid weather header');
    const nests=h.insets || [];
    if (!Array.isArray(nests) || nests.length>4) throw Error('Invalid weather insets');
    let bytes = size(h)*h.channels + (h.ground ? 2*h.nx*h.ny : 0);
    for (const m of nests) bytes += size(m)*h.channels;
    if (h.wind && h.wind.dims) {
      bytes += 3*count(h.wind.dims);
      for(const m of nests) if(m.wind) bytes += 3*count(m.wind);
    }
    if (!Number.isSafeInteger(bytes) || data.byteLength < bytes) throw Error('Incomplete weather packet');
  }
  // The server packs finest first. A new fine nest changes every following
  // slot. Match overlapping footprints at the same resolution, then put the
  // unused texture handles in the remaining slots (never alias two targets).
  // A nest that moves (setVolume): box, nx, ny are its texture's, over its old and its new place while it is on its way; own its
  // newest packet's; win where it shows, if not all of own
  const ownOf = s => s.at || s.own || s, winOf = s => s.win || (s.own || s).box;
  function insetOrder(old, next) {
    const order = [-1,-1,-1,-1], free = new Set([0,1,2,3]), pairs = [];
    next.forEach((n,i) => old.forEach((o,j) => {
      if (o.ztop !== n.ztop || o.dx !== n.dx) return;
      const a = ownOf(o).box, b = ownOf(n).box;
      const x = (a[0]+a[2]-b[0]-b[2]) / Math.min(a[2]-a[0], b[2]-b[0]);
      const y = (a[1]+a[3]-b[1]-b[3]) / Math.min(a[3]-a[1], b[3]-b[1]);
      const d = x*x + y*y;
      if (d < 1) pairs.push({i,j,d});
    }));
    for (const {i,j} of pairs.sort((a,b) => a.d-b.d))
      if (order[i] < 0 && free.delete(j)) order[i] = j;
    const matched = order.map(j => j >= 0), rest = [...free];
    return {matched, order: order.map(j => j < 0 ? rest.shift() : j)};
  }
  // How a nest's rotation travels between two packets (m/s): the shift that best lays the older low-level vorticity
  // on the newer. The nest's own box steps and jumps, and the storm's mean motion is not its tornado's. Null where
  // the two do not match (no rotation yet, or another vortex).
  function vorticityOf(s) {
    const [nx, ny, nz] = s.dims, d = s.data, top = Math.max(1, Math.min(nz, Math.round(1500 / s.ztop * nz))), dk = Math.max(1, top >> 3);
    const z = new Float32Array(nx * ny);
    for (let k = 0; k < top; k += dk) for (let j = 1; j < ny - 1; j++) for (let i = 1, o = (k * ny + j) * nx + 1; i < nx - 1; i++, o++)
      z[j * nx + i] += d[3 * (o + 1) + 1] - d[3 * (o - 1) + 1] - d[3 * (o + nx)] + d[3 * (o - nx)];
    return z;
  }
  function rotationTravel(a, b, dt, guess) {
    if (!a || !b || !a.data || !b.data || !(dt > 0)) return null;
    const za = vorticityOf(a), zb = vorticityOf(b), [ax, ay] = a.dims, [bx, by] = b.dims;
    const cx = (b.box[2] - b.box[0]) / bx, cy = (b.box[3] - b.box[1]) / by;
    if (Math.abs((a.box[2] - a.box[0]) / ax / cx - 1) > 0.05 || Math.abs((a.box[3] - a.box[1]) / ay / cy - 1) > 0.05) return null;
    let peak = 0; for (const v of zb) peak = Math.max(peak, Math.abs(v));
    if (!(peak > 0)) return null;
    const at = []; for (let i = 0; i < zb.length; i++) if (Math.abs(zb[i]) > 0.3 * peak) at.push(i);
    if (at.length > 600) { at.sort((p, q) => Math.abs(zb[q]) - Math.abs(zb[p])); at.length = 600; }
    // a cell shift (m, n) of the index is this travel (m)
    const ox = (b.box[0] - a.box[0]) / cx, oy = (b.box[1] - a.box[1]) / cy;
    const m0 = Math.round(ox - guess[0] * dt / cx), n0 = Math.round(oy - guess[1] * dt / cy);
    const R = Math.min(10, Math.max(2, Math.ceil(30 * dt / Math.min(cx, cy))));
    const score = (m, n) => {
      let ab = 0, aa = 0, bb = 0, hit = 0;
      for (const o of at) {
        const i = o % bx + m, j = (o / bx | 0) + n, v = zb[o]; bb += v * v;
        if (i < 0 || j < 0 || i >= ax || j >= ay) continue;
        const u = za[j * ax + i]; ab += u * v; aa += u * u; hit++;
      }
      return hit > 0.6 * at.length && aa > 0 ? ab / Math.sqrt(aa * bb) : -1;
    };
    let best = -1, bm = 0, bn = 0;
    for (let n = n0 - R; n <= n0 + R; n++) for (let m = m0 - R; m <= m0 + R; m++) { const q = score(m, n); if (q > best) { best = q; bm = m; bn = n; } }
    if (best < 0.6) return null;
    // (3.4.10) then between the cells, by the rotation's own centre in each (the vorticity's centroid within 10 cells, from
    // the matched places). A parabola through the whole-cell scores was drawn to the nearest cell: at (12, 7) m/s it said
    // (9, 2). Cells over 400 m tell nothing in a few seconds: the storm's drift there
    if (TX.travel && Math.max(cx, cy) > 400) return null;
    // (wind cells of 50 m or less, a nest of 25 m: half a cell is little there, and the parabola was no worse than the centre)
    if (!TX.travel || Math.max(cx, cy) <= 50) {
      const vertex = (l, c, r) => { const q = l - 2 * c + r; return l < 0 || r < 0 || !(q < 0) ? 0 : Math.max(-0.5, Math.min(0.5, 0.5 * (l - r) / q)); };
      const fm = bm + vertex(score(bm - 1, bn), best, score(bm + 1, bn)), fn = bn + vertex(score(bm, bn - 1), best, score(bm, bn + 1));
      const v = [(ox - fm) * cx / dt, (oy - fn) * cy / dt];
      return Math.hypot(v[0], v[1]) < 60 ? v : null;
    }
    let p = at[0]; for (const o of at) if (Math.abs(zb[o]) > Math.abs(zb[p])) p = o;
    const sign = Math.sign(zb[p]);
    const centre = (z, nx, ny, x, y) => {
      for (let k = 0; k < 12; k++) {
        let w = 0, X = 0, Y = 0;
        for (let j = Math.max(0, Math.ceil(y - 10)); j <= Math.min(ny - 1, y + 10); j++) for (let i = Math.max(0, Math.ceil(x - 10)); i <= Math.min(nx - 1, x + 10); i++) {
          const r = ((i - x) ** 2 + (j - y) ** 2) / 100, q = Math.max(0, sign * z[j * nx + i] - 0.15 * peak) * Math.max(0, 1 - r) ** 2;
          w += q; X += q * i; Y += q * j;
        }
        if (!(w > 0)) return null;
        x = X / w; y = Y / w;
      }
      return [x, y];
    };
    const B = centre(zb, bx, by, p % bx, p / bx | 0), A = B && centre(za, ax, ay, B[0] + bm, B[1] + bn);
    if (!A || Math.hypot(A[0] - B[0] - bm, A[1] - B[1] - bn) > 2) return null;     // (it slid to another vortex)
    const v = [(ox - A[0] + B[0]) * cx / dt, (oy - A[1] + B[1]) * cy / dt];
    return Math.hypot(v[0], v[1]) < 60 ? v : null;
  }
  function setVolume(b, buf, blendMs = 0) {
    const { header, data } = unpack(buf);
    checkPacket(header,data);
    header.insets = (header.insets || []).slice(0, 4);
    const two = header.channels === 2, ifmt = two ? gl.RG8 : gl.R8, fmt = two ? gl.RG : gl.RED;
    // A queued but undrawn upload has no valid mixed output to swap into A.
    // A replay seek backwards must not carry the future storm into the past.
    const tNew = Number.isFinite(header.t) ? header.t : null, hadWind = hasWind;
    const blend = blendMs > 0 && !!head && !mixSt.dirty && mixSt.stage !== 1 && sameBox(box, b) &&
      head.ztop === header.ztop && head.channels === header.channels &&
      !(tNew !== null && mixSt.tB !== null && tNew < mixSt.tB);
    // A nest that is going stays for this one blend, its end the picture of the grids that take over (from: the
    // server's own nests, whose points the packet holds). Then it shows nothing they do not, and goes unseen.
    const old = head ? head.insets || [] : [], sent = header.insets, gone = shareOf(mixSt.fIns) >= 1;
    // (where each nest's points and wind are in the packet: one of them may wait, below)
    let inAt = data.byteOffset + header.nx * header.ny * header.nz * header.channels + (header.ground ? 2 * header.nx * header.ny : 0);
    for (const m of sent) { m.dataAt = inAt; inAt += m.nx * m.ny * m.nz * header.channels; }
    const windAt = inAt;
    if (header.wind && header.wind.dims) inAt += 3 * header.wind.dims[0] * header.wind.dims[1] * header.wind.dims[2];
    for (const m of sent) if (m.wind) { m.windAt = inAt; inAt += 3 * m.wind[0] * m.wind[1] * m.wind[2]; }
    const detWas = blend ? detBoxes(old) : null, easeWas = blend ? detEase(old) : null;
    const oldTex = old.map(o => gone && o.own || o);            // (what the blend starts from: setVolume's swap below)
    if (blend) {
      const m = insetOrder(old, sent), used = new Set(m.order.filter((j, i) => i < sent.length && m.matched[i]));
      let going = old.map((o, j) => j).filter(j => !used.has(j) && !(old[j].ghost && gone));
      // All four places taken: a nest that went at once took its part of the storm with it in one frame (the clear slot beside a
      // tornado shut by the box's coarse rain, 3.4.13).  It fades first; the coarsest of the new ones waits for the next packet
      // (once: the packets may keep coming before the blend is through, and one that is still going then makes room)
      let over = sent.length + going.length - 4;
      going = going.filter(j => !(old[j].ghost && over > 0 && over--));
      const wait = new Set();
      for (let i = sent.length - 1; i >= 0 && over > 0; i--) if (!m.matched[i]) { wait.add(i); over--; }
      const list = sent.map((s, i) => ({ s, j: m.matched[i] ? m.order[i] : -1 })).filter((_, i) => !wait.has(i));
      for (const j of going) {
        const s = { box: oldTex[j].box, nx: oldTex[j].nx, ny: oldTex[j].ny, nz: oldTex[j].nz, ztop: old[j].ztop, dx: old[j].dx,
                    ghost: true, at: { box: ownOf(old[j]).box }, win: detWas[j] };
        const k = list.findIndex(q => q.s.dx > s.dx || q.s.dx === s.dx && q.j > j);      // (over the same ones as before)
        list.splice(k < 0 ? list.length : k, 0, { s, j });
      }
      if (going.length) header.insets = list.map(q => q.s);
    }
    const {matched, order} = insetOrder(old, header.insets), oldIns = order.map(j => old[j]);
    // A nest that is new starts from what the picture shows there now: of the coarser ones only, the finer go over it as before
    const fresh = [];
    if (blend) header.insets.forEach((ins, i) => {
      if (matched[i]) return;
      if (!fadeTex[i]) fadeTex[i] = gl.createTexture();
      const under = old.map((o, j) => ({ ins: o, tex: insTex[j], win: detWas[j], i: matched.findIndex((q, k) => q && order[k] === j) }));
      composeInto(fadeTex[i], ins, volTex, head, under.filter(q => q.i < 0 || q.i > i));
      fresh.push(i);
    });
    // One that moved gets a texture over both its places, on its own points, and its window fades from the one to the other
    // (winBoxes): ground it had not reached showed the newest at once, ground it left went back to the coarser grid at once
    if (blend) header.insets.forEach((ins, i) => {
      if (!matched[i] || ins.ghost) return;
      const w = detWas[order[i]], q = ins.box, cx = (q[2] - q[0]) / ins.nx, cy = (q[3] - q[1]) / ins.ny, up = (d, c) => Math.max(0, Math.ceil(d / c - 1e-3));
      const l = up(q[0] - w[0], cx), d = up(q[1] - w[1], cy), e = up(w[2] - q[2], cx), n = up(w[3] - q[3], cy);
      if (!(l || d || e || n) && w.every((v, k) => Math.abs(v - q[k]) < 1e-6)) return;
      ins.own = { box: q, nx: ins.nx, ny: ins.ny, nz: ins.nz, ztop: ins.ztop };
      ins.box = [q[0] - l * cx, q[1] - d * cy, q[2] + e * cx, q[3] + n * cy, ...q.slice(4)]; ins.nx += l + e; ins.ny += d + n;
    });
    // Main and inset textures are stepped on different frames. Neither is
    // necessarily at the clock's interpolated time when the next packet arrives.
    const tNow = mixSt.tMain, tInset = mixSt.tIns, tPrev = mixSt.tB;
    const rawMain = shareOf(mixSt.fMain) >= 1 && mixSt.lightB === loadSeq, rawIns = gone;
    const wasWarp = mixSt.warp, wasInsWarp = mixSt.insWarp.slice(), oldVel = mixSt.insVel.slice();
    if (blend) {
      // the picture on the screen now becomes the blend's start, carried by the wind the newest volume had
      // (or the newest volume itself, where the picture is nothing but that, carried along: SHARE_END)
      if (rawMain) { [volA, volB] = [volB, volA]; [lightA, lightB] = [lightB, lightA]; }
      else { [volA, volTex] = [volTex, volA]; [lightA, lightTex] = [lightTex, lightA]; }
      for (let i = 0; i < 4; i++) {
        if (rawIns) [insA[i], insB[i]] = [insB[i], insA[i]]; else [insA[i], insTex[i]] = [insTex[i], insA[i]];
      }
      [windA, windB] = [windB, windA];
      for (let i = 0; i < 4; i++) [wInsA[i], wInsB[i]] = [wInsB[i], wInsA[i]];
      [mixSt.wBoxA, mixSt.wBoxB] = [mixSt.wBoxB, mixSt.wBoxA];
      for (const slots of [insA, wInsA, dsim.slot, mixSt.wBoxA]) {
        const held = slots.slice();
        order.forEach((j,i) => { slots[i] = held[j]; });
      }
      for (const i of fresh) {
        [insA[i], fadeTex[i]] = [fadeTex[i], insA[i]];
        alloc3D(fadeTex[i], ifmt, 1, 1, 1, fmt, gl.UNSIGNED_BYTE, null);        // (its memory given back)
      }
    }
    // (the dust's record of what the nests' wind textures hold: the newest's is the one before's while blending)
    dsim.slot.forEach((s,i) => { s.a = blend && matched[i] ? s.b : null; s.b = null; });
    // (a priority step changes the box's points, not its place: the start keeps its own grid, and the blend is drawn on
    // the finer of the two, so the sky does not lose its detail in one frame)
    const gridOf = h => ({ nx: h.nx, ny: h.ny, nz: h.nz });
    const dimsA = blend ? (rawMain ? gridOf(head) : mixSt.dims || gridOf(head)) : null;
    const dims = blend ? { nx: Math.max(dimsA.nx, header.nx), ny: Math.max(dimsA.ny, header.ny), nz: Math.max(dimsA.nz, header.nz) } : gridOf(header);
    const cellWas = NEST_EASE && blend ? boxCell() : null, cellOld = cellFrom, cellAt = cellEase();
    head = header; box = b; loadSeq++; volData = data;
    cellFrom = !cellWas ? null : boxCell().some((v, i) => Math.abs(v / cellWas[i] - 1) > 0.01) ? cellWas : cellAt < 1 ? cellOld : null;
    cellK = cellFrom && cellFrom === cellOld ? cellAt : 0;
    detFrom = header.insets.map((ins, i) => detWas && matched[i] ? detWas[order[i]] : null);
    easeFrom = header.insets.map((ins, i) => !blend ? 1 : matched[i] ? easeWas[order[i]] : 0);
    alloc3D(volB, ifmt, header.nx, header.ny, header.nz, fmt, gl.UNSIGNED_BYTE, data);
    // (what is shown, and the blend's start it becomes, keep the clear distances in blue and alpha: occUpdate)
    const sfmt = occ.ok ? gl.RGBA8 : ifmt, scol = occ.ok ? gl.RGBA : fmt;
    if (!blend) alloc3D(volA, sfmt, header.nx, header.ny, header.nz, scol, gl.UNSIGNED_BYTE, null);
    alloc3D(volTex, sfmt, dims.nx, dims.ny, dims.nz, scol, gl.UNSIGNED_BYTE, null);
    alloc3D(lightTex, gl.RGBA16F, dims.nx, dims.ny, dims.nz, gl.RGBA, gl.HALF_FLOAT, null);
    for (const t of blend ? [lightB] : [lightA, lightB]) alloc3D(t, gl.RGBA16F, header.nx, header.ny, header.nz, gl.RGBA, gl.HALF_FLOAT, null);
    hasWind = !!(header.wind && header.wind.dims);
    // (the dust's record of the run's own wind: windB the newest's box (m) and top, windA the one before's while blending)
    dsim.pA = blend && hadWind ? dsim.pB : null;
    dsim.pB = hasWind ? { box: b.map(v => v * 1000), ztop: header.ztop, dx: (b[2] - b[0]) * 1000 / header.nx } : null;
    // The picture may already be past this packet (carried on while it was late, the model slower than before). Time
    // must not run backwards: it goes on at a quarter of the pace until a packet is ahead of it again.
    const step = tNew !== null && tPrev !== null ? tNew - tPrev : 0;
    const ahead = t => blend && t !== null && step > 0 ? Math.max(tNew, t + 0.25 * step) : tNew;
    const tT = ahead(tNow === null || tInset === null ? tNow : Math.max(tNow, tInset));
    const dtm = tT !== null && tNow !== null && step > 0 ? tT - tNow : 0;
    const warp = blend && hasWind && hadWind && dtm > 0 && dtm < WARP_MAX;
    clockCap = 1;
    // A blend that starts from the picture on the screen has nothing new to show at first: what the volume needs is made
    // in the next few frames, one thing in each (advance), as long as the picture stands on the same points
    const stage = blend && rawMain && !!mixSt.dims && sameGrid(mixSt.dims, dims);
    const keep = stage && rawIns && old.length === header.insets.length &&
      header.insets.every((s, i) => matched[i] && order[i] === i && !s.own && !s.ghost && !old[i].own && sameBox(s.box, old[i].box) && sameGrid(s, old[i]));
    if (stage) mixSt.fMain = 0;
    if (keep) mixSt.fIns = 0;
    Object.assign(mixSt, { t0: performance.now(), dur: blend ? blendMs : 0, f: blend ? 0 : 1, dirty: !stage, stage: stage ? 1 : 0, keep, lightB: -1,
                           tA: blend && tNow !== null ? tNow : tNew, tB: tNew, warp,
                           tPrev: blend ? mixSt.tB : null, tAIns: blend && tInset !== null ? tInset : tNew,
                           tT, dimsA, dims,
                           tSrc: blend && tNow !== null ? (rawMain && wasWarp ? tPrev : tNow) : tNew });
    mixSt.insBlend.fill(false); mixSt.insWarp.fill(false); mixSt.insBoxA.fill(null);
    gMap = null;
    let gndH = null;
    if (header.ground) {
      const n = header.nx * header.ny, off = data.byteOffset + n * header.nz * header.channels;
      const g16 = buf.ground || new Uint16Array(data.buffer.slice(off, off + 2 * n)), gf = buf.heights || new Float32Array(n);
      if (!buf.heights) for (let i = 0; i < n; i++) gf[i] = g16[i] / header.ztop;
      let hi = 0;
      for (let i = 0; i < n; i++) if (g16[i] > hi) hi = g16[i];
      gMap = { nx: header.nx, ny: header.ny, g16, hi };
      gndH = gf;
      if (!BASE_TEX) {
        gl.bindTexture(gl.TEXTURE_2D, gndTex);
        gl.texImage2D(gl.TEXTURE_2D, 0, gl.R32F, header.nx, header.ny, 0, gl.RED, gl.FLOAT, gf);
        texParams(gl.TEXTURE_2D, floatLinear ? gl.LINEAR : gl.NEAREST, gl.CLAMP_TO_EDGE);
      }
    }
    header.insets.forEach((ins, i) => {
      const g = ins.own || ins, n = g.nx * g.ny * g.nz * header.channels;
      // Blend corresponding nests on their original levels even after recropping.
      const o = oldTex[order[i]];
      mixSt.insBlend[i] = blend;
      mixSt.insBoxA[i] = blend && matched[i] && (!sameBox(o.box, ins.box) || !sameGrid(o, ins)) ? { box: o.box, ztop: o.ztop } : null;
      alloc3D(insB[i], ifmt, g.nx, g.ny, g.nz, fmt, gl.UNSIGNED_BYTE, ins.ghost ? null : new Uint8Array(data.buffer, ins.dataAt, n));
      // A clipped nest may change dimensions. Keep its old texture intact;
      // MIX_FS samples it at its original world coordinates.
      if (!mixSt.insBlend[i]) alloc3D(insA[i], sfmt, ins.nx, ins.ny, ins.nz, scol, gl.UNSIGNED_BYTE, null);
      alloc3D(insTex[i], sfmt, ins.nx, ins.ny, ins.nz, scol, gl.UNSIGNED_BYTE, null);
    });
    header.insets.forEach((ins, i) => {
      if (ins.ghost) composeInto(insB[i], ins, volB, header, header.insets.map((q, j) => ({ ins: q.own || q, tex: insB[j], ghost: q.ghost, j })).filter(q => !q.ghost && q.j > i));
    });
    // then the wind: the box's, each nest's (RGB bytes at every second point)
    if (hasWind) {
      let off = windAt;
      const put = (tex, d) => { const n = d[0] * d[1] * d[2] * 3, a = new Uint8Array(data.buffer, off, n); alloc3D(tex, gl.RGB8, d[0], d[1], d[2], gl.RGB, gl.UNSIGNED_BYTE, a); off += n; return a; };
      dsim.pB.data = put(windB, header.wind.dims);
      dsim.pB.dims = header.wind.dims;
      header.insets.forEach((ins, i) => {
        const prev = oldIns[i];
        if (ins.wind) {
          off = ins.windAt; mixSt.wBoxB[i] = (ins.own || ins).box;
          const data = put(wInsB[i], ins.wind);
          dsim.slot[i].b = { box: (ins.own || ins).box.slice(0, 4), ztop: ins.ztop, dx: ins.dx, dims: ins.wind, data };
        }
        const slot = dsim.slot[i], raw = rawIns && matched[i] && wasInsWarp[order[i]];
        const dt = tT !== null && tInset !== null && step > 0 ? tT - tInset : 0;
        mixSt.tSrcIns[i] = blend && tInset !== null ? (raw ? tPrev : tInset) : tNew;
        // (a new nest's start is carried by its own wind, a going one's end by its last)
        mixSt.tWindIns[i] = matched[i] && blend ? tPrev : tNew;
        const guess = (blend && matched[i] && wasInsWarp[order[i]] && oldVel[order[i]]) || header.drift || [0, 0];
        mixSt.insVel[i] = (blend && ins.wind && matched[i] && rotationTravel(slot.a, slot.b, step, guess)) || guess;
        mixSt.insWarp[i] = hadWind && dt > 0 && dt < WARP_MAX && blend && (!!ins.wind || !!ins.ghost) && (!matched[i] || !!prev.wind);
      });
      mixSt.warp = warp;
    } else mixSt.insWarp.fill(false);
    if (BASE_TEX) baseVolume(blend, header, data, gndH);
    swirlVolume(blend, tNew, tPrev);
    dustVolume();
    return header;
  }

  // ---------------------------------------------------------------- the vortex's own relief (3.4.11; GLSL swirlShare)
  // The vortices in the newest volume's tornado zooms and in the one before's, from the model's wind alone: the axis at 8
  // heights 250 m apart, the radius and speed of the fastest wind round it, the core's updraft
  const sw = { a: [], b: [], tA: null, tB: null };
  function vorticesOf(slots) {
    const out = [], seen = [];                                 // (seen: x, y, as far as it reaches)
    for (const s of slots.filter(s => s && s.data && s.dx <= 170).sort((p, q) => p.dx - q.dx)) {
      const [nx, ny, nz] = s.dims, cx = (s.box[2] - s.box[0]) / nx, cy = (s.box[3] - s.box[1]) / ny, zeta = vorticityOf(s);
      for (let tries = 0; tries < 4 && out.length < 3; tries++) {
        let o = -1, top = 0;
        for (let j = 3; j < ny - 3; j++) for (let i = 3; i < nx - 3; i++) {
          const v = Math.abs(zeta[j * nx + i]); if (!(v > top)) continue;
          const x = s.box[0] + (i + .5) * cx, y = s.box[1] + (j + .5) * cy;
          if (seen.some(q => Math.hypot(q[0] - x, q[1] - y) < q[2])) continue;
          top = v; o = j * nx + i;
        }
        if (o < 0) break;
        const sign = Math.sign(zeta[o]), R = Math.max(3, 250 / cx), w = [0, 0, 0];
        const at = (x, y, z) => { readWind(s, x, y, z, w, 1); return w; };
        // each height's centre: the vorticity's centroid, from the height below's
        const c = []; let x = s.box[0] + (o % nx + .5) * cx, y = s.box[1] + ((o / nx | 0) + .5) * cy;
        for (let k = 0; k < 8; k++) {
          const kz = Math.min(nz - 1, Math.max(0, Math.round((k * 250 + 60) / s.ztop * nz - .5)));
          for (let n = 0; n < 6; n++) {
            const u = (x - s.box[0]) / cx - .5, v = (y - s.box[1]) / cy - .5; let W = 0, X = 0, Y = 0;
            for (let j = Math.max(1, Math.ceil(v - R)); j <= Math.min(ny - 2, v + R); j++) for (let i = Math.max(1, Math.ceil(u - R)); i <= Math.min(nx - 2, u + R); i++) {
              const p = 3 * ((kz * ny + j) * nx + i), d = s.data, r = ((i - u) ** 2 + (j - v) ** 2) / (R * R);
              const q = Math.max(0, sign * (d[p + 4] - d[p - 2] - d[p + 3 * nx] + d[p - 3 * nx])) ** 2 * Math.max(0, 1 - r);
              W += q; X += q * i; Y += q * j;
            }
            if (!(W > 0)) break;
            x = s.box[0] + (X / W + .5) * cx; y = s.box[1] + (Y / W + .5) * cy;
          }
          c.push([x, y]);
        }
        seen.push([s.box[0] + (o % nx + .5) * cx, s.box[1] + ((o / nx | 0) + .5) * cy, 500]);
        if (out.some(q => Math.hypot(q.c[1][0] - c[1][0], q.c[1][1] - c[1][1]) < Math.max(700, 2.5 * q.R))) continue;     // (it slid to one there already)
        // the wind round the axis at 300 m, by radius
        let V = 0, rad = cx, up = 0;
        for (let r = cx; r <= 1500; r += Math.max(cx / 2, 25)) {
          let t = 0, z = 0;
          for (let n = 0; n < 16; n++) {
            const h = n * Math.PI / 8, q = at(c[1][0] + r * Math.cos(h), c[1][1] + r * Math.sin(h), 300);
            t += (q[1] * Math.cos(h) - q[0] * Math.sin(h)) / 16; z += q[2] / 16;
          }
          if (sign * t > V) { V = sign * t; rad = r; up = z; }
        }
        if (V < 8) continue;
        seen.push([...c[2], Math.max(900, 2.5 * rad)]);
        out.push({ c, V: sign * V, R: rad, up: Math.max(-20, Math.min(30, up)), dx: s.dx });
      }
    }
    return out;
  }
  function swirlVolume(blend, tNew, tPrev) {
    const on = SWIRL && hasWind;
    sw.a = blend && on ? sw.b : []; sw.tA = blend ? tPrev : null; sw.tB = tNew;
    sw.b = on ? vorticesOf(dsim.slot.map(s => s.b)) : [];
    // the same vortex in both: within what it can travel, on the same zoom (its noise's size goes by it)
    const dt = blend && tPrev !== null && tNew !== null ? tNew - tPrev : 0, used = new Set();
    for (const b of sw.b) {
      b.from = null; let best = 200 + 40 * dt;
      for (const a of sw.a) {
        const d = Math.hypot(a.c[1][0] - b.c[1][0], a.c[1][1] - b.c[1][1]);
        if (!used.has(a) && a.dx === b.dx && a.V * b.V > 0 && d < best) { best = d; b.from = a; }
      }
      if (b.from) used.add(b.from);
    }
    sw.a = sw.a.filter(a => !used.has(a));                     // (the ones that end)
  }
  // t: the model time shown.  Two pairs of layers, 4 s and 16 s: each starts anew at its cycle's end, where it is not seen
  const SW_T = [4, 16];
  function swirlUniforms(u, view, G, t) {
    const F = new Float32Array(16), W = new Float32Array(2), P = new Float32Array(12), Q = new Float32Array(9), C = new Float32Array(48);
    const k = (view.swirl === undefined ? SWIRL : +view.swirl) * Math.min(1, view.detail / 0.7), n = Math.max(1, sw.tB - sw.tA);
    const f = sw.tA === null || sw.tB === null || !(sw.tB > sw.tA) ? 1 : Math.max(0, (t - sw.tA) / n), g = Math.min(1, f);
    const cx = (box[0] + box[2]) / 2, cy = (box[1] + box[3]) / 2, mix = (a, b, x) => a + (b - a) * x;
    let i = 0;
    const put = (v, a, share) => {
      if (i >= 3 || !(share > 0)) return;
      const V = a ? mix(a.V, v.V, g) : v.V, R = a ? mix(a.R, v.R, g) : v.R, up = a ? mix(a.up, v.up, g) : v.up;
      P.set([R / 1000, 2 * V / R, Math.abs(V), share], 4 * i); Q.set([0.012 * v.dx, up / 1000, Math.sign(V) * (view.sw2 || 2) / Math.max(0.3, 0.006 * v.dx)], 3 * i);
      for (let j = 0; j < 8; j++) C.set([0, 1].map(m => ((a ? mix(a.c[j][m], v.c[j][m], f) : v.c[j][m]) / 1000 - [cx, cy][m]) * G.k), 2 * (8 * i + j));
      i++;
    };
    for (const v of sw.b) put(v, v.from, v.from ? 1 : sw.a.length || sw.tA !== null ? g : 1);
    for (const v of sw.a) put(v, null, 1 - g);
    SW_T.forEach((T, m) => {
      const x = t / T; W[m] = 1 - Math.abs(2 * (x - Math.floor(x)) - 1);
      for (let l = 0; l < 2; l++) {
        const y = x + 0.5 * l, c = Math.floor(y), h = q => { const v = Math.sin((c % 4096) * 12.9898 + 37.7 * l + 91.3 * m + q * 78.233) * 43758.5453; return v - Math.floor(v); };
        F.set([h(1), h(2), h(3), (y - c - 0.5) * T], 4 * (2 * m + l));
      }
    });
    gl.uniform2f(u.swirl, i ? k * (view.sw0 || 0.45) : 0, i ? k * (view.sw1 || 0.08) : 0);
    gl.uniform4fv(u.swF, F); gl.uniform4fv(u.swP, P); gl.uniform3fv(u.swQ, Q); gl.uniform2fv(u.swW, W); gl.uniform2fv(u.swC, C);
  }

  // The tornado's dust, simulated (DS, DUST_GLSL, DSIM_WIND_FS, DSIM_STEP_FS): tex the field's three grids (the one
  // read, the step's estimate, its result), cur the one read; wind the wind on it.  box: the world box (m) the field read now lies over;
  // grid: the box the next step writes over (the tornado's fine nests' as the newest volume has them: it follows the
  // tornado, the step reads the old field where it lay, so the dust stays put in the world as the grid moves).
  // alive: there is a field (a fresh start, a teleport, a new run: not).  slot[i]: what nest i's wind textures hold --
  // a: wInsA[i] (the volume before's: only while blending into the newest), b: wInsB[i] (the newest's), each
  // { box m, ztop m, dx m } or null.  noneAt: since when there have been no fine nests (cleared after DS.IDLE).
  // The CPU's old dust (dustLayer: a painted skirt from the wind at the two lowest levels) is gone: float targets are
  // required by init() anyway, so the simulation runs wherever the cloud does (ok false: its shaders failed -- no dust).
  const dsim = { ok: false, windProg: null, stepProg: null, fbo: null, tex: [null, null, null], cur: 0, wind: null,
                 box: null, grid: null, alive: false, last: 0, acc: 0, noneAt: 0, windF: -1, windAt: 0, windDirty: true,
                 steps: 0, slot: [0, 1, 2, 3].map(() => ({ a: null, b: null })), parent: false, vtxN: 0,
                 moves: [], windT: 0 };
  function dustInit() {
    try {
      dsim.windProg = program(L().VS, DSIM_WIND_FS);
      dsim.stepProg = program(L().VS, slabbed(DSIM_STEP_FS));
      dsim.fbo = gl.createFramebuffer();
      dsim.tex = [gl.createTexture(), gl.createTexture(), gl.createTexture()]; dsim.wind = gl.createTexture();
      for (const t of dsim.tex) alloc3D(t, gl.RGBA16F, DS.NX, DS.NY, DS.NZ, gl.RGBA, gl.HALF_FLOAT, null);
      alloc3D(dsim.wind, gl.RGBA16F, DS.WX, DS.WY, DS.WZ, gl.RGBA, gl.HALF_FLOAT, null);
      gl.bindFramebuffer(gl.FRAMEBUFFER, dsim.fbo);
      gl.framebufferTextureLayer(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, dsim.tex[0], 0, 0);
      const st = gl.checkFramebufferStatus(gl.FRAMEBUFFER);
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      if (st !== gl.FRAMEBUFFER_COMPLETE) throw new Error('its half-float grid cannot be drawn into (' + st + ')');
      dsim.ok = true;
    } catch (e) { dsim.ok = false; console.warn('chase: the tornado\'s dust simulation is off:', e.message); }
  }
  function dustReset() { Object.assign(dsim, { alive: false, box: null, grid: null, noneAt: 0, acc: 0, windDirty: true, windF: -1 }); }
  // a volume came in (setVolume, its nests' wind put in wInsB): the grid over its fine nests (dx under 150 m: the
  // tornado's), all of them unless that is wider than DS.SPAN (then the finest ones); a grid off the old one's box
  // altogether (a teleport, a new run) starts afresh
  function dustVolume() {
    if (!dsim.ok) return;
    const now = performance.now();
    dsim.windDirty = true;
    // (3.4.3 hotfix) the nests under 150 m first; else up to 300 m; else the run's own grid round the tornado
    // (dustParent, each frame) -- back onto a nest's wind as soon as one comes in
    const all = dsim.slot.map(s => s.b).filter(b => b);
    let fine = all.filter(b => b.dx < 150);
    if (!fine.length) fine = all.filter(b => b.dx <= 300);
    if (!fine.length) {
      if (!dsim.parent && dsim.grid && !dsim.pB) dustReset();
      dsim.parent = !!dsim.pB;
      if (!dsim.parent && !dsim.noneAt) dsim.noneAt = now;
      return;
    }
    // Reproject the surviving tracer through oBox on overlapping parent/nest transitions.
    dsim.parent = false;
    dsim.noneAt = 0;
    const union = l => [Math.min(...l.map(b => b.box[0])), Math.min(...l.map(b => b.box[1])), Math.max(...l.map(b => b.box[2])), Math.max(...l.map(b => b.box[3]))];
    let bx = union(fine);
    if (Math.max(bx[2] - bx[0], bx[3] - bx[1]) > DS.SPAN) {
      const d0 = Math.min(...fine.map(b => b.dx));
      fine = fine.filter(b => b.dx <= 1.5 * d0); bx = union(fine);
    }
    const o = dsim.box;
    if (o && (bx[0] >= o[2] || bx[2] <= o[0] || bx[1] >= o[3] || bx[3] <= o[1])) dustReset();
    dsim.grid = bx;
  }
  // The night sky's stars (NIGHT_GLSL nightSky): stars.js's catalogue (the Yale Bright Star Catalogue, 9096 stars to
  // ~6.5 mag) on a cube map in J2000 equatorial (+z the north celestial pole, +x the vernal equinox), STAR_N a side
  // (~0.09 deg a texel: a star a pixel or two), each a soft dot of I = STAR_I x 10^(-0.24 (m - 1)) (the eye's squeezed
  // range: Sirius ~2.3, a 6th-magnitude star ~0.04) in its colour (B-V), stored as the square root of I / STAR_MAX in
  // RGBA8 (24 MB; made the first time the sky darkens)
  // (STAR_I 0.6, from 0.35: at the eye's x8 a 4th-magnitude star was a dim speck)
  const STAR_N = 1024, STAR_I = 0.6, STAR_MAX = 2.4, NO_GLOW = new Float32Array(16);
  const stars = { tex: null, tried: false };
  // a star's colour from its B-V (hot blue-white to cool orange; the eye's weak colour sense: kept pale), max 1
  function starCol(bv) {
    const k = [[-0.4, [0.66, 0.77, 1.0]], [0.0, [0.86, 0.91, 1.0]], [0.4, [1.0, 0.98, 0.94]], [0.65, [1.0, 0.94, 0.84]],
               [1.0, [1.0, 0.86, 0.68]], [1.5, [1.0, 0.76, 0.52]], [2.0, [1.0, 0.68, 0.42]]];
    let i = 0;
    while (i < k.length - 2 && bv > k[i + 1][0]) i++;
    const f = Math.max(0, Math.min(1, (bv - k[i][0]) / (k[i + 1][0] - k[i][0])));
    return k[i][1].map((v, j) => v + (k[i + 1][1][j] - v) * f);
  }
  function starsMake() {
    if (stars.tried || !gl) return;
    stars.tried = true;
    if (!window.STARS_BSC5) { console.warn('chase: stars.js not loaded; the night sky has no stars'); return; }
    const bin = atob(window.STARS_BSC5), n = Math.floor(bin.length / 6), N = STAR_N, rad = Math.PI / 180;
    const faces = Array.from({ length: 6 }, () => new Map());
    for (let s = 0; s < n; s++) {
      const o = s * 6, b = q => bin.charCodeAt(o + q);
      const ra = (b(0) | (b(1) << 8)) / 65535 * 360 * rad, de = ((b(2) | (b(3) << 8)) / 65535 * 180 - 90) * rad;
      const m = b(4) / 25 - 2, bv = b(5) / 100 - 0.5;
      const x = Math.cos(de) * Math.cos(ra), y = Math.cos(de) * Math.sin(ra), z = Math.sin(de);
      // (the GL cube's faces: +x, -x, +y, -y, +z, -z; sc, tc on each, over its major axis)
      const ax = Math.abs(x), ay = Math.abs(y), az = Math.abs(z);
      let f, sc, tc, ma;
      if (ax >= ay && ax >= az) { f = x > 0 ? 0 : 1; sc = x > 0 ? -z : z; tc = -y; ma = ax; }
      else if (ay >= az) { f = y > 0 ? 2 : 3; sc = x; tc = y > 0 ? z : -z; ma = ay; }
      else { f = z > 0 ? 4 : 5; sc = z > 0 ? x : -x; tc = -y; ma = az; }
      const px = ((sc / ma + 1) / 2) * N - 0.5, py = ((tc / ma + 1) / 2) * N - 0.5;
      const I = STAR_I * Math.pow(10, -0.24 * (m - 1)), col = starCol(bv);
      // a soft dot over 3 x 3 texels, 1 at its centre (sampled between texels it gives about I)
      const cx = Math.round(px), cy = Math.round(py);
      for (let j = cy - 1; j <= cy + 1; j++) for (let i = cx - 1; i <= cx + 1; i++) {
        if (i < 0 || j < 0 || i >= N || j >= N) continue;
        const w = Math.exp(-((i - px) ** 2 + (j - py) ** 2) / (2 * 0.55 * 0.55)) * I;
        if (w < 1e-4) continue;
        const k = j * N + i, a = faces[f].get(k) || [0, 0, 0];
        faces[f].set(k, [a[0] + w * col[0], a[1] + w * col[1], a[2] + w * col[2]]);
      }
    }
    const tex = gl.createTexture(), px = new Uint8Array(N * N * 4);
    gl.bindTexture(gl.TEXTURE_CUBE_MAP, tex);
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1); gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false); gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, false);
    for (let f = 0; f < 6; f++) {
      px.fill(0);
      for (const [k, v] of faces[f]) for (let c = 0; c < 3; c++) px[k * 4 + c] = Math.round(255 * Math.sqrt(Math.min(1, v[c] / STAR_MAX)));
      gl.texImage2D(gl.TEXTURE_CUBE_MAP_POSITIVE_X + f, 0, gl.RGBA8, N, N, 0, gl.RGBA, gl.UNSIGNED_BYTE, px);
    }
    texParams(gl.TEXTURE_CUBE_MAP, gl.LINEAR, gl.CLAMP_TO_EDGE);
    stars.tex = tex;
  }

  // The star pass (drawStars, right after the cloud pass): the stars and the Milky Way over the night sky, as much of
  // each pixel as the cloud pass left of the sky showing -- its alpha at night (cloudSkyHook: the light through all
  // the cloud, near and far; 0 on the ground, a tree, a building), the stars added by DST_ALPHA and the alpha put back
  // to 1.  Added in the picture's own tone (ACES, x expo) over the night sky the cloud shader drew there (nightBase)
  const STAR_FS = `#version 300 es
  precision highp float; precision highp sampler3D;
  in vec2 ndc; out vec4 frag;
  uniform mat4 invVP; uniform vec3 eye;
  uniform samplerCube starTex; uniform sampler3D noiseTex;
  uniform mat3 starRot; uniform float moonK, expo, dayK; uniform vec3 moonDir;
  uniform float glowZ, glowA[16];
  ${SKYGLOW_GLSL}
  // the Milky Way at J2000 direction eq: its band along the galactic plane, brightest toward the centre (Sagittarius),
  // the Great Rift's dark lane down its middle from Cygnus to the centre, mottled (noiseTex) -- 0 .. ~2
  float milkyWay(vec3 eq) {
    vec3 g = eq * mat3(-0.0548755604, -0.8734370902, -0.4838350155,
                        0.4941094279, -0.4448296300,  0.7469822445,
                       -0.8676661490, -0.1980763734,  0.4559837762);
    float l = atan(g.y, g.x), b = asin(clamp(g.z, -1.0, 1.0));
    float n = texture(noiseTex, g * 2.3).r, n2 = texture(noiseTex, g * 7.1 + 0.3).r;
    float w = 0.11 + 0.05 * (n - 0.5);
    float band = exp(-b * b / (w * w)) * (0.45 + 0.55 * pow(0.5 + 0.5 * cos(l), 2.0));
    float bulge = exp(-(l * l / 0.22 + b * b / 0.035));
    float rift = 1.0 - 0.75 * exp(-pow((b - 0.012 + 0.02 * (n2 - 0.5)) / 0.028, 2.0)) * smoothstep(1.4, 0.4, abs(l + 0.35));
    return (band + 1.3 * bulge) * rift * (0.55 + 0.9 * n2);
  }
  vec3 aces(vec3 x) { return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0.0, 1.0); }
  void main() {
    vec4 a = invVP * vec4(ndc, -1.0, 1.0), b = invVP * vec4(ndc, 1.0, 1.0);
    vec3 rd = normalize(b.xyz / b.w - a.xyz / a.w);
    frag = vec4(0.0, 0.0, 0.0, 1.0);
    if (rd.z < -0.01) return;
    vec3 base = nightBase(rd);
    // the sky's brightness over a dark moonless sky's (the towns', the moon's, the twilight's) sets the faintest star
    // seen (limiting magnitude): 6.5 under a dark sky, ~0.9 mag brighter per magnitude the sky is brightened
    // (the twilight: ~8000x a dark sky with the sun on the horizon -- no stars; the first-magnitude ones by the sun
    // 6 deg down, all of them by 9: was 60 x, so stars showed over a setting sun)
    float S = 1.0 + glowAt(rd) + 10.0 * moonK + 8000.0 * dayK * dayK;
    float lim = 6.5 - 0.9 * 2.5 * log(S) / log(10.0);
    float Ilim = ${STAR_I.toFixed(2)} * pow(10.0, -0.24 * (lim - 1.0));
    // atmospheric extinction: ~0.25 mag per airmass, none below the horizon
    float am = 1.0 / max(rd.z + 0.025, 0.02), ext = exp(-0.23 * (am - 1.0)) * smoothstep(-0.005, 0.03, rd.z);
    vec3 eq = rd * starRot;
    vec3 st = texture(starTex, eq).rgb;
    st *= st * ${STAR_MAX.toFixed(2)};                       // (stored as the square root of I / STAR_MAX)
    float I = max(max(st.r, st.g), st.b);
    vec3 add = st * smoothstep(Ilim * 0.7, Ilim * 2.0, I) * ext;
    // the Milky Way: only under a dark sky (gone by ~3 x the natural brightness), drowned by the moon and twilight
    add += vec3(0.86, 0.84, 0.80) * 0.0045 * milkyWay(eq) * ext * smoothstep(3.2, 1.15, S);
    vec3 d = pow(aces((base + add) * 0.85 * expo), vec3(1.0 / 2.2)) - pow(aces(base * 0.85 * expo), vec3(1.0 / 2.2));
    frag = vec4(max(d, 0.0), 1.0);
  }`;
  let starProg = null;
  function drawStars(VP, eye, nt) {
    if (!(nt.dayK < 0.95)) return;
    if (!starProg || !stars.tex) {
      if (bl.cls) return;                          // (the ground's mark stays: BLOOM_OUT_FS puts the alpha back to 1)
      // (no stars: the alpha put back to 1 all the same, or the page would show through the night sky)
      gl.colorMask(false, false, false, true); gl.clearColor(0, 0, 0, 1); gl.clear(gl.COLOR_BUFFER_BIT); gl.colorMask(true, true, true, true);
      return;
    }
    const u = starProg.u;
    gl.useProgram(starProg); gl.bindVertexArray(vao);
    gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_CUBE_MAP, stars.tex); gl.uniform1i(u.starTex, 0);
    gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_3D, noiseTex); gl.uniform1i(u.noiseTex, 1);
    gl.uniformMatrix4fv(u.invVP, false, L().invert(VP)); gl.uniform3f(u.eye, ...eye);
    gl.uniformMatrix3fv(u.starRot, false, nt.starRot || [1, 0, 0, 0, 1, 0, 0, 0, 1]);
    gl.uniform1f(u.moonK, nt.moonK); gl.uniform1f(u.expo, nt.expo); gl.uniform1f(u.dayK, nt.dayK);
    gl.uniform3f(u.moonDir, ...(nt.moonDir || [0, 0, -1]));
    gl.uniform1f(u.glowZ, nt.glowZ || 0); gl.uniform1fv(u.glowA, nt.glowA || NO_GLOW);
    // (the stars x what of the sky shows, the alpha put back to 1 for what is drawn after and the page)
    gl.enable(gl.BLEND); gl.blendFuncSeparate(gl.DST_ALPHA, gl.ONE, bl.cls ? gl.ZERO : gl.ONE, bl.cls ? gl.ONE : gl.ZERO);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    gl.disable(gl.BLEND);
  }

  // SOIL: what each land cover (land.js's classes, as game.js's LC) gives up to the tornado's wind, x the emission
  // (the user 2026-12-19: dustier over dusty land, less over less dusty): bare ground and ploughed fields the most, a
  // town's debris nearly as much, grass under half, woods (branches, little dust) less, a marsh or a lake hardly any;
  // unknown (no land cover in yet) as a field and grass between.  Made over the dust's grid (SOIL_N^2, stored / 2 in
  // a byte so up to 2 fits) when the grid moves, from Land.coverAt
  const SOIL = { 10: 0.3, 20: 0.45, 30: 0.45, 100: 0.45, 40: 1.0, 50: 0.85, 60: 1.3, 70: 1.3, 80: 0.03, 90: 0.12, 95: 0.12 };
  const SOIL_N = 64, SOIL_ELSE = 0.7;
  function dustSoil() {
    const g = dsim.grid, key = g.map(v => Math.round(v)).join('/') + (window.Land && Land.coverAt ? '' : '-');
    if (dsim.soilKey === key && dsim.soil) return;
    const px = new Uint8Array(SOIL_N * SOIL_N);
    let any = false;
    for (let j = 0; j < SOIL_N; j++) for (let i = 0; i < SOIL_N; i++) {
      const x = g[0] + (i + 0.5) * (g[2] - g[0]) / SOIL_N, y = g[1] + (j + 0.5) * (g[3] - g[1]) / SOIL_N;
      let v = SOIL_ELSE;
      try { const lc = window.Land && Land.coverAt ? Land.coverAt(x / 1000, y / 1000) : 0; if (SOIL[lc] !== undefined) { v = SOIL[lc]; any = true; } } catch (e) { /* (none in yet) */ }
      px[j * SOIL_N + i] = Math.round(Math.min(2, v) / 2 * 255);
    }
    if (!dsim.soil) dsim.soil = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, dsim.soil);
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1); gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.R8, SOIL_N, SOIL_N, 0, gl.RED, gl.UNSIGNED_BYTE, px);
    texParams(gl.TEXTURE_2D, gl.LINEAR, gl.CLAMP_TO_EDGE);
    // (made again next time while the land cover has not come in: it loads after the first volumes)
    dsim.soilKey = any ? key : null;
  }
  // (3.4.3 hotfix) no nest fine enough: the dust's grid DUST_PAR m a side round the tracked tornado nearest the eye
  // inside the run's box, its middle snapped to 250 m (it steps after the tornado, the field kept where it lay), the
  // wind the run's own (dustWind) with the tornado's vortex on it.  None in the box: the dust settles and goes
  const DUST_PAR = 6000, DUST_SNAP = 250;
  // Wind textures contain raw snapshot endpoints, even when the cloud blend
  // starts with a previously displayed intermediate volume.
  function clearDust() {
    // Keep the wind grid selected by the newly loaded volume.
    Object.assign(dsim,{alive:false,box:null,acc:0,windDirty:true,last:0});
    if(typeof gdeb!=='undefined') gdeb.reset=true;
  }
  function debrisFraction(t) {
    const a = mixSt.tPrev, b = mixSt.tB;
    return Number.isFinite(t) && Number.isFinite(a) && b > a ? Math.max(0, Math.min(1, (t-a)/(b-a))) : 1;
  }
  // The same cell-centred RGB8 trilinear lookup as DSIM_WIND_FS. World metres
  // including z above the model datum. No readback and no per-particle arrays.
  function windSlice(d, i, row, a, b, c) {
    const j = i + row;
    return ((d[i]*(1-a) + d[i+c]*a)*(1-b) + (d[j]*(1-a) + d[j+c]*a)*b - 128)*0.5;
  }
  function insideWind(g,x,y,z) {
    return g && g.data && x>=g.box[0] && y>=g.box[1] && x<=g.box[2] && y<=g.box[3] && z>=0 && z<=g.ztop;
  }
  function readWind(g,x,y,z,out,f) {
    const box=g.box, nx=g.dims[0], ny=g.dims[1], nz=g.dims[2];
    const u=Math.max(0,Math.min(nx-1,(x-box[0])*nx/(box[2]-box[0])-.5));
    const v=Math.max(0,Math.min(ny-1,(y-box[1])*ny/(box[3]-box[1])-.5));
    const w=Math.max(0,Math.min(nz-1,z*nz/g.ztop-.5));
    const i=u|0, j=v|0, k=w|0, a=u-i, b=v-j, h=w-k;
    const row=j+1<ny?3*nx:0, col=i+1<nx?3:0, plane=k+1<nz?3*nx*ny:0;
    let n=3*((k*ny+j)*nx+i);
    for(let m=0;m<3;m++,n++) {
      const s=windSlice(g.data,n,row,a,b,col)*(1-h)+windSlice(g.data,n+plane,row,a,b,col)*h;
      out[m]=f===1?s:out[m]+(s-out[m])*f;
    }
  }
  function debrisWind(x,y,z,out,ground) {
    // Detailed-map and model terrain need not have the same vertical datum.
    if(Number.isFinite(ground)) z=Math.max(0,terrain(x,y)+Math.max(0,z-ground));
    let a=dsim.pA, b=dsim.pB, t=mixSt.tMain;
    if(!insideWind(b,x,y,z)) b=null;
    for(let i=0;i<dsim.slot.length;i++) {
      const s=dsim.slot[i];
      if(insideWind(s.b,x,y,z) && (!b || s.b.dx<b.dx)) { a=s.a; b=s.b; t=mixSt.tIns; }
    }
    if(!b) return false;
    const f=a && a.dx===b.dx && insideWind(a,x,y,z)?debrisFraction(t):1;
    if(f<1) {
      // Fading one snapshot into the next in place shows two weak vortices
      // while the tornado crosses its own width. Read each where it stood.
      const M=dsim.moves; let mx=0, my=0;
      for(let i=0;i<M.length;i++) {
        const m=M[i], r2=(x-m.x)*(x-m.x)+(y-m.y)*(y-m.y), k=r2<1e6?1:r2<4e6?2-Math.sqrt(r2)/1000:0;
        if(k>0) { mx=m.dx*k; my=m.dy*k; break; }
      }
      const ax=x-f*mx, ay=y-f*my, bx=x+(1-f)*mx, by=y+(1-f)*my;
      if((mx||my) && insideWind(a,ax,ay,z) && insideWind(b,bx,by,z)) {
        readWind(a,ax,ay,z,out,1);
        readWind(b,bx,by,z,out,f);
      } else {
        readWind(a,x,y,z,out,1);
        readWind(b,x,y,z,out,f);
      }
    } else readWind(b,x,y,z,out,1);
    out[3]=b.dx;
    return true;
  }
  // Use the time represented by the displayed texture. Preserve the game's
  // own track, physics and forecast markers, including legitimate funnel tilt.
  // moves: how far each travels between the two snapshots (from its last
  // TRACK_V s, not one noisy fix), for the wind between them; at most two.
  const TRACK_V = 20;
  function trackAt(pts,t,out) {
    let i=pts.length-1;
    while(i>0 && pts[i][0]>t) i--;
    const a=pts[i], b=pts[i+1], f=b && b[0]>a[0] ? Math.max(0,Math.min(1,(t-a[0])/(b[0]-a[0]))) : 0;
    out[0]=a[1]+(f?f*(b[1]-a[1]):0); out[1]=a[2]+(f?f*(b[2]-a[2]):0);
    return out;
  }
  const trk0=[0,0], trk1=[0,0];
  function debrisSources(tracks) {
    const t=dsim.parent ? mixSt.tMain : mixSt.tIns, out=[];
    dsim.moves.length=0;
    if(!Number.isFinite(t)) return tracks;
    const span=mixSt.tB-mixSt.tPrev;
    for(const v of tracks) {
      const pts=v.pts;
      if(!pts || !pts.length) { out.push(v); continue; }
      let i=pts.length-1;
      while(i>=0 && pts[i][0]>t) i--;
      if(i<0) continue; // not formed yet in the picture shown
      const a=pts[i], b=pts[i+1], s={...v,vx:0,vy:0};
      if(b && b[0]>a[0] && Math.hypot(b[1]-a[1],b[2]-a[2])<4000) {
        const f=(t-a[0])/(b[0]-a[0]);
        s.x=a[1]+f*(b[1]-a[1]); s.y=a[2]+f*(b[2]-a[2]);
        if(Number.isFinite(a[4]+b[4])) s.wind=a[4]+f*(b[4]-a[4]);
      }
      const end=Math.min(pts[pts.length-1][0],t+TRACK_V/2), from=Math.max(pts[0][0],end-TRACK_V), dt=end-from;
      if(dt>=5) {
        trackAt(pts,from,trk0); trackAt(pts,end,trk1);
        const vx=(trk1[0]-trk0[0])/dt, vy=(trk1[1]-trk0[1])/dt;
        if(Math.hypot(vx,vy)<45) {
          s.vx=vx; s.vy=vy;
          if(mixSt.tPrev!==null && span>0 && span<WARP_MAX && dsim.moves.length<2)
            dsim.moves.push({x:s.x,y:s.y,dx:vx*span,dy:vy*span});
        }
      }
      out.push(s);
    }
    return out;
  }
  function dustParent(view) {
    const now = performance.now(), B = dsim.pB && dsim.pB.box;
    const vs = B ? (view.vortices || []).filter(t => Number.isFinite(t.x) && Number.isFinite(t.y) &&
      t.x > B[0] && t.x < B[2] && t.y > B[1] && t.y < B[3]) : [];
    if (!vs.length) { if (!dsim.noneAt) dsim.noneAt = now; return; }
    dsim.noneAt = 0;
    const [ex, ey] = view.eye;
    let t = vs[0];
    for (const v of vs) if (Math.hypot(v.x - ex, v.y - ey) < Math.hypot(t.x - ex, t.y - ey)) t = v;
    const cx = Math.round(t.x / DUST_SNAP) * DUST_SNAP, cy = Math.round(t.y / DUST_SNAP) * DUST_SNAP, H = DUST_PAR / 2;
    const g = [cx - H, cy - H, cx + H, cy + H], o = dsim.box;
    if (o && (g[0] >= o[2] || g[2] <= o[0] || g[1] >= o[3] || g[3] <= o[1])) dustReset();
    if (!dsim.grid || g.some((v, i) => v !== dsim.grid[i])) { dsim.grid = g; dsim.windDirty = true; }
  }
  // the tornadoes' vortices for the wind pass (vtx) where its wind is too coarse to hold them: dx the finest wind's
  // spacing (m) -- none under 150 m, a part on a 150-300 m nest, all of it on a ~1 km grid
  function dustVortices(dx) {
    const VT = new Float32Array(8), g = dsim.grid, k = dx >= 150 ? Math.min(1, Math.max(0.15, (dx - 100) / 400)) : 0;
    let n = 0;
    if (k > 0 && g) for (const t of dsim.vort || []) {
      if (n >= 2 || !(t.wind > 0)) continue;
      if (t.x < g[0] - 1000 || t.x > g[2] + 1000 || t.y < g[1] - 1000 || t.y > g[3] + 1000) continue;
      VT.set([t.x, t.y, t.wind * k, Math.min(450, Math.max(80, 40 + 3 * t.wind))], 4 * n++);
    }
    dsim.vtxN = n;
    return VT;
  }
  // the wind on the dust's grid (DSIM_WIND_FS) for blend fraction f: the nests finest first
  function dustWind(f) {
    dustSoil();
    const par = dsim.parent && dsim.pB;
    const ord = par ? [] : dsim.slot.map((s, i) => ({ i, s, dx: s.b ? s.b.dx : Infinity }))
      .filter(o => o.dx < Infinity).sort((p, q) => p.dx - q.dx);
    const p = dsim.windProg, u = p.u;
    gl.disable(gl.BLEND);
    gl.useProgram(p); gl.bindVertexArray(vao);
    const BA = new Float32Array(16), BB = new Float32Array(16), TA = new Float32Array(4), TB = new Float32Array(4);
    for (let k = 0; k < 4; k++) {
      const o = ord[k], b = o ? o.s.b : null;
      // (the one before only if it is the same nest's: the same spacing)
      const a = o && o.s.a && (!b || o.s.a.dx === b.dx) ? o.s.a : null;
      gl.activeTexture(gl.TEXTURE0 + k); gl.bindTexture(gl.TEXTURE_3D, a ? wInsA[o.i] : null); gl.uniform1i(u['wa' + k], k);
      gl.activeTexture(gl.TEXTURE4 + k); gl.bindTexture(gl.TEXTURE_3D, b ? wInsB[o.i] : null); gl.uniform1i(u['wb' + k], 4 + k);
      if (a) { BA.set(a.box, 4 * k); TA[k] = a.ztop; }
      if (b) { BB.set(b.box, 4 * k); TB[k] = b.ztop; }
    }
    if (par) {
      // (the run's own wind, its two ends as the nests')
      gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_3D, dsim.pA ? windA : null);
      gl.activeTexture(gl.TEXTURE4); gl.bindTexture(gl.TEXTURE_3D, windB);
      if (dsim.pA) { BA.set(dsim.pA.box, 0); TA[0] = dsim.pA.ztop; }
      BB.set(dsim.pB.box, 0); TB[0] = dsim.pB.ztop;
    }
    // (the run's own wind under the nests, where one of the four is free: the grid is the box round them all, and
    // calm air where none of them reached drew their straight edges in the dust)
    const base = !par && dsim.pB && ord.length < 4 ? ord.length : -1;
    if (base >= 0) {
      gl.activeTexture(gl.TEXTURE0 + base); gl.bindTexture(gl.TEXTURE_3D, dsim.pA ? windA : null);
      gl.activeTexture(gl.TEXTURE4 + base); gl.bindTexture(gl.TEXTURE_3D, windB);
      if (dsim.pA) { BA.set(dsim.pA.box, 4 * base); TA[base] = dsim.pA.ztop; }
      BB.set(dsim.pB.box, 4 * base); TB[base] = dsim.pB.ztop;
    }
    gl.uniform4fv(u.boxA, BA); gl.uniform4fv(u.boxB, BB); gl.uniform1fv(u.topA, TA); gl.uniform1fv(u.topB, TB);
    gl.uniform1i(u.nN, par ? 1 : Math.min(4, ord.length + (base >= 0 ? 1 : 0))); gl.uniform1f(u.f, f);
    gl.uniform4fv(u.vtx, dustVortices(par ? dsim.pB.dx : ord.length ? ord[0].dx : 0)); gl.uniform1i(u.vtxN, dsim.vtxN);
    const MV = new Float32Array(8);
    dsim.moves.forEach((m, i) => MV.set([m.x, m.y, m.dx, m.dy], 4 * i));
    gl.uniform4fv(u.mov, MV); gl.uniform1i(u.movN, dsim.moves.length);
    gl.activeTexture(gl.TEXTURE8); gl.bindTexture(gl.TEXTURE_2D, gndTex); gl.uniform1i(u.gnd, 8);
    gl.uniform1i(u.hasG, head && head.ground && box ? 1 : 0);
    if (box) gl.uniform4f(u.gBox, box[0] * 1000, box[1] * 1000, box[2] * 1000, box[3] * 1000);
    gl.uniform1f(u.gTop, head ? head.ztop : 1);
    gl.uniform4f(u.dBox, ...dsim.grid);
    gl.uniform3f(u.res, DS.WX, DS.WY, DS.WZ);
    gl.uniform3f(u.emis, DS.EMAX, DS.U0, DS.U1); gl.uniform2f(u.src, 0, DS.EH);
    gl.activeTexture(gl.TEXTURE9); gl.bindTexture(gl.TEXTURE_2D, dsim.soil); gl.uniform1i(u.soil, 9);
    gl.bindFramebuffer(gl.FRAMEBUFFER, dsim.fbo);
    gl.viewport(0, 0, DS.WX, DS.WY);
    for (let k = 0; k < DS.WZ; k++) {
      gl.framebufferTextureLayer(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, dsim.wind, 0, k);
      gl.uniform1i(u.layer, k);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
    }
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
  }
  // one step of dt s (DSIM_STEP_FS): the field read over box written over grid
  // (the field read: tex[cur]; the estimate into the next, the step's result into the one after it)
  function dustStep(dt) {
    const p = dsim.stepProg, u = p.u, src = dsim.tex[dsim.cur], hat = dsim.tex[(dsim.cur + 1) % 3], dst = dsim.tex[(dsim.cur + 2) % 3];
    gl.disable(gl.BLEND);
    gl.useProgram(p); gl.bindVertexArray(vao);
    gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_3D, src); gl.uniform1i(u.old, 0);
    gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_3D, dsim.wind); gl.uniform1i(u.wind, 1);
    gl.uniform1i(u.hat, 2);
    gl.uniform4f(u.dBox, ...dsim.grid); gl.uniform4f(u.oBox, ...(dsim.box || dsim.grid));
    gl.uniform1i(u.oValid, dsim.alive && dsim.box ? 1 : 0);
    gl.uniform3f(u.res, DS.NX, DS.NY, DS.NZ); gl.uniform1f(u.dt, dt);
    gl.uniform1f(u.vs, DS.VS); gl.uniform1f(u.decay, DS.DECAY); gl.uniform1f(u.vd, DS.VD); gl.uniform1f(u.cmax, DS.CMAX);
    for (let pass = 0; pass < 2; pass++) {
      // (the estimate is read in the second pass, written in the first: unbound from unit 2 while drawn into)
      gl.activeTexture(gl.TEXTURE2); gl.bindTexture(gl.TEXTURE_3D, pass ? hat : null);
      gl.uniform1i(u.pass, pass);
      drawLayers(u, pass ? dst : hat, DS.NX, DS.NY, DS.NZ, dsim.fbo);
    }
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    dsim.cur = (dsim.cur + 2) % 3; dsim.box = dsim.grid.slice(); dsim.alive = true; dsim.steps++;
  }
  // ---------------------------------------------------------------- the small debris (3.4.9), on the GPU
  // Thousands of shingles, boards, sheets, scraps, branches, leaves and clods, moved in the very
  // wind the dust is moved by (dsim.wind, the same grid and clock), so the funnel's foot, its dust and what flies in it
  // go round as one.  Each piece has its own mass over area: drag toward the wind, gravity, the lift of a tumbling flat
  // piece.  Nothing steers it: the light ones stay in the core and go high, the heavy are flung out, fall, and are
  // raised again where the wind at the ground is strong.  damage.js says where and how much (Damage.state.src) and
  // keeps the big pieces and those of broken buildings; with this off (ok false) it throws up all of them, as before.
  // A piece: p (x, y m from O; z m over the ground), v m/s, q (age s, < 0: none; life s; kind + 0..1, less 16 at rest;
  // its turn).  dt 0: nothing moves.  Kept in three float textures, a texel a piece, and stepped by drawing into the
  // other three.  (Not transform feedback: with it the frame's GPU timer, which Dynamic resolution follows, read 15 ms in
  // place of 7 at 60 fps on an RTX 4070 Ti under D3D11, though not with the frame rate let go.)
  // A step costs the frame ~0.9 ms there however few the pieces, so there are HZ a second, as the dust's; between them
  // each is drawn on along its v (late: within some 5 cm of its curve).
  const GDEB = { HZ: 20, W: 120, H: 100, N: 12000, IDLE: 45, FAR: 14000, REBASE: 6000 };
  const gdeb = { ok: false, nearProg: null, pickProg: null, pickTex: null, pickFbo: null, at: [], stepProg: null, prog: null, tex: [], fbo: [], cur: 0, n: 0, O: [0, 0], frame: 0, late: 0, idle: Infinity, reset: true, t: 0 };
  const GDEB_STEP_FS = `#version 300 es
  precision highp float; precision highp int; precision highp sampler3D;
  layout(location = 0) out vec4 o0; layout(location = 1) out vec4 o1; layout(location = 2) out vec4 o2;
  uniform highp sampler2D s0, s1, s2;            // (p, age) (v, life) (kind, turn)
  uniform sampler3D wind; uniform vec4 grid; uniform vec2 shift; uniform float dt, t; uniform int frame, reset, srcN, sub;
  uniform vec4 src[2]; uniform vec4 mixK[2]; uniform float N;
  const float TOP = ${DS.TOP.toFixed(1)}, LIFT = 0.6;
  // the drag per m of each kind (rho Cd / 2 over its mass per area, Cd ~1.2 tumbling): falls at sqrt(g / d) --
  // shingle 13, board 17, sheet 11, scrap 6, branch 20, leaves 8, clod 14 m/s
  const float D[7] = float[7](0.055, 0.035, 0.08, 0.26, 0.024, 0.15, 0.05);
  uint sd; vec3 op, ov; vec4 oq;
  float rnd() { sd = sd * 747796405u + 2891336453u; uint w = ((sd >> ((sd >> 28u) + 4u)) ^ sd) * 277803737u; return float((w >> 22u) ^ w) / 4294967296.0; }
  vec3 windAt(vec3 a) {
    vec3 u = vec3((a.xy - grid.xy) / (grid.zw - grid.xy), (sqrt(1.0 + 8.0 * max(a.z, 0.0) / TOP) - 1.0) * 0.5);
    return textureLod(wind, u, 0.0).xyz;
  }
  bool inGrid(vec2 a) { return all(greaterThan(a, grid.xy)) && all(lessThan(a, grid.zw)); }
  bool bad(float a) { return (floatBitsToUint(a) & 0x7f800000u) == 0x7f800000u; }
  void move(int ID, vec3 p, vec3 v, vec4 q) {
    op = p; ov = v; oq = q;
    op.xy -= shift;
    sd = uint(ID) * 1973u + uint(frame) * 9277u + 26699u; rnd();
    if (reset == 1) { op = vec3(0.0); ov = vec3(0.0); oq = vec4(-1.0, 0.0, 0.0, 0.0); return; }
    if (dt <= 0.0) return;
    if (q.x < 0.0) {
      // none: raised at random over the ground under a tornado, where the wind there is strong enough
      if (srcN == 0 || rnd() > 1.0 - exp(-dt / 1.5)) return;
      int k = srcN > 1 && (ID & 1) == 1 ? 1 : 0;
      if (float(ID) >= N * src[k].w) return;
      float a = rnd() * 6.2831853, r = src[k].z * sqrt(rnd()) * (0.55 + 0.75 * rnd());      // (thinning out, no rim)
      vec2 xy = src[k].xy + r * vec2(cos(a), sin(a));
      if (!inGrid(xy)) return;
      vec3 w = windAt(vec3(xy, 3.0));
      float U = length(w.xy);
      if (U < 26.0 + 16.0 * rnd()) return;
      float m = rnd() * (mixK[k].x + mixK[k].y + mixK[k].z + 1e-6), u = rnd(), kind;
      if (m < mixK[k].x) kind = u < 0.3 ? 0.0 : u < 0.5 ? 1.0 : u < 0.68 ? 2.0 : 3.0;
      else if (m < mixK[k].x + mixK[k].y) kind = u < 0.3 ? 4.0 : 5.0;
      else kind = u < 0.55 ? 6.0 : u < 0.8 ? 5.0 : 3.0;
      op = vec3(xy, 0.3 + 3.0 * rnd());
      ov = vec3(w.xy * (0.45 + 0.4 * rnd()), max(w.z, 0.0) + U * (0.06 + 0.4 * rnd() * rnd()));
      oq = vec4(0.0, 16.0 + 22.0 * rnd(), kind + 0.98 * rnd(), rnd() * 6.2831853);
      return;
    }
    bool rest = q.z < 0.0;
    float kq = rest ? q.z + 16.0 : q.z, var = fract(kq), age = q.x + dt, life = q.y;
    int kind = int(kq);
    // (its own mass over area: the lightest of a kind falls ~1.6 x slower than its heaviest)
    float d = D[kind] * exp2(1.4 * (fract(var * 7.31) - 0.5));
    if (age > life) { oq = vec4(-1.0, 0.0, 0.0, 0.0); return; }
    float h = dt / float(sub), ph = q.w;
    vec3 P = op, V = v;
    float id = float(ID);
    for (int i = 0; i < sub; i++) {
      vec3 w = windAt(P);
      float U = length(w.xy);
      w.xy *= min(1.0, pow(max(P.z, 0.2) / 10.0, 0.14));
      // the corner flow: under a real tornado the inflow turns up within some 20 m of the ground, where the model's levels
      // still have it going round only (7 m/s up at 10 m, 58 at 125: nine tenths stayed under 16 m, a carpet under the
      // funnel).  So the updraft over a piece reaches down to it, in surges, and only where there is one.
      if (P.z < 200.0) {
        float over = windAt(vec3(P.xy, 200.0)).z, surge = 0.5 + 0.5 * sin(t * (0.5 + 0.5 * fract(id * 0.381)) + id * 2.4);
        w.z = max(w.z, over * LIFT * surge * smoothstep(0.0, 14.0, P.z) * (1.0 - smoothstep(100.0, 200.0, P.z)));
      }
      // the eddies smaller than the grid: each piece in its own, of a tenth of the wind
      w += 0.10 * U * vec3(sin(t * 2.3 + id * 1.7), cos(t * 1.9 + id * 2.9), 0.7 * sin(t * 2.9 + id * 0.7)) * min(1.0, P.z / 8.0);
      if (rest && d * U * U < 14.0) continue;
      rest = false;
      vec3 r = w - V;
      float g = d * h * length(r); g = g / (1.0 + g);
      V += r * g;
      V.z += (min(10.5, 0.3 * d * dot(r.xy, r.xy)) - 9.81) * h;
      P += V * h;
      ph += h * (2.0 + 0.16 * length(V)) * (0.6 + 0.8 * fract(var * 3.7));
      if (P.z <= 0.06) {
        P.z = 0.06;
        float hit = max(0.0, -V.z), sp = length(V.xy), keep = (1.0 - 0.35 * min(1.0, hit / 4.0)) * max(0.0, 1.0 - 5.0 * h / max(sp, 1e-3));
        V.xy *= keep; V.z = hit > 1.0 ? 0.25 * hit : 0.0;
        // a gust gets under what skids along: thrown up again, about twice a second in a violent wind
        if (d * U * U > 30.0 && rnd() < h * U * 0.025) V.z = U * (0.05 + 0.3 * rnd() * rnd());
        if (sp * keep < 1.5 && d * U * U < 8.0) { rest = true; V = vec3(0.0); }
      }
    }
    // (out of the wind's grid: gone over its last second, as at the end of its life)
    if (!inGrid(P.xy) || P.z > 0.94 * TOP) life = min(life, age + 1.0);
    op = P; ov = V; oq = vec4(age, life, float(kind) + var - (rest ? 16.0 : 0.0), mod(ph, 6283.1853));
    if (bad(op.x + op.y + op.z) || bad(ov.x + ov.y + ov.z)) { op = vec3(0.0); ov = vec3(0.0); oq = vec4(-1.0, 0.0, 0.0, 0.0); }
  }
  void main() {
    ivec2 c = ivec2(gl_FragCoord.xy);
    vec4 a = texelFetch(s0, c, 0), b = texelFetch(s1, c, 0), d = texelFetch(s2, c, 0);
    move(c.y * ${GDEB.W} + c.x, a.xyz, b.xyz, vec4(a.w, b.w, d.xy));
    o0 = vec4(op, oq.x); o1 = vec4(ov, oq.y); o2 = vec4(oq.zw, 0.0, 0.0);
  }`;
  // drawn as one flat piece each (two triangles, lit on the side seen), never under about 1.5 pixels (thinner, one falls between the pixels and twinkles).
  // (3.4.11) 'pick' and 'near': those large in the picture, picked out and drawn in the shapes of nearMeshes; 'flat' leaves them out
  const gdebVS = pass => `#version 300 es
  precision highp float; precision highp sampler2D;
  uniform highp sampler2D s0, s1, s2;
  uniform mat4 VP; uniform vec3 org, eye; uniform float s, px, late, big; uniform highp sampler2D picked;
  uniform sampler2D gnd; uniform int hasG; uniform vec4 gBox; uniform float gTop; uniform vec3 fixC; uniform float fixV[9];
  ${pass === 'near' ? NEAR_OUT : pass === 'pick' ? 'flat out float id;' : 'out vec3 wpos; out vec3 nw; out vec3 col;'}
  const vec2 SZ[7] = vec2[7](vec2(0.45, 0.34), vec2(2.2, 0.16), vec2(1.3, 0.72), vec2(0.4, 0.3), vec2(1.9, 0.2), vec2(0.8, 0.6), vec2(0.34, 0.3));
  const vec3 CA[7] = vec3[7](vec3(0.24, 0.23, 0.22), vec3(0.64, 0.51, 0.35), vec3(0.74, 0.72, 0.68), vec3(0.66, 0.60, 0.50), vec3(0.34, 0.26, 0.18), vec3(0.28, 0.38, 0.19), vec3(0.42, 0.34, 0.24));
  const vec3 CB[7] = vec3[7](vec3(0.46, 0.33, 0.26), vec3(0.46, 0.35, 0.24), vec3(0.56, 0.42, 0.32), vec3(0.80, 0.74, 0.58), vec3(0.46, 0.36, 0.24), vec3(0.42, 0.45, 0.24), vec3(0.30, 0.25, 0.18));
  float fixAt(vec2 a) {
    vec2 u = clamp((a - fixC.xy) / fixC.z + 1.0, 0.0, 1.999); ivec2 i = ivec2(u); vec2 f = u - vec2(i); int k = i.y * 3 + i.x;
    return mix(mix(fixV[k], fixV[k + 1], f.x), mix(fixV[k + 3], fixV[k + 4], f.x), f.y);
  }
  void main() {
    ${pass === 'near' ? 'nearNone();' : pass === 'pick' ? 'id = 0.0; gl_PointSize = 1.0;' : 'wpos = vec3(0.0); nw = vec3(0.0, 0.0, 1.0); col = vec3(0.0);'}
    int ID = ${pass === 'near' ? `int(texelFetch(picked, ivec2(gl_InstanceID % ${PICK.W}, gl_InstanceID / ${PICK.W}), 0).r) - 1` : pass === 'pick' ? 'gl_VertexID' : 'gl_InstanceID'};
    if (ID < 0) { gl_Position = vec4(2.0, 2.0, 2.0, 1.0); return; }
    ivec2 at = ivec2(ID % ${GDEB.W}, ID / ${GDEB.W});
    vec4 t0 = texelFetch(s0, at, 0);
    if (t0.w < 0.0) { gl_Position = vec4(2.0, 2.0, 2.0, 1.0); return; }
    vec4 t1 = texelFetch(s1, at, 0), q = vec4(t0.w, t1.w, texelFetch(s2, at, 0).xy);
    bool rest = q.z < 0.0;
    float kq = rest ? q.z + 16.0 : q.z, var = fract(kq); int kind = int(kq);
    vec3 p = t0.xyz;
    if (!rest) { p += t1.xyz * late; p.z = max(p.z, 0.06); q.w += late * (2.0 + 0.16 * length(t1.xyz)) * (0.6 + 0.8 * fract(var * 3.7)); }
    q.x += late;
    if (q.x >= q.y) { gl_Position = vec4(2.0, 2.0, 2.0, 1.0); return; }
    float g = fixAt(p.xy);
    if (hasG == 1) { vec2 gu = (p.xy - gBox.xy) / (gBox.zw - gBox.xy); g += textureLod(gnd, clamp(gu, 0.0, 1.0), 0.0).r * gTop; }
    vec3 c = org + vec3(p.xy, p.z + g) * s;
    float a = var * 6.2831853, b = rest ? 0.0 : q.w, e = fract(var * 13.7) * 6.2831853;
    // its plane's two axes: tumbling about an axis of its own that slowly wanders
    vec3 ax = normalize(vec3(cos(a + 0.13 * b), sin(a + 0.13 * b), rest ? 0.0 : 0.6 * sin(e + 0.21 * b)));
    vec3 h0 = normalize(cross(vec3(0.0, 0.0, 1.0), ax)), up = cross(ax, h0);
    vec3 ay = h0 * cos(b) + up * sin(b), n = cross(ax, ay);
    float k = min(1.0, min(0.2 + 4.0 * q.x, q.y - q.x)), dist = length(c - eye);
    vec2 z = SZ[kind] * (0.7 + 0.7 * fract(var * 5.1)) * k * s;
    vec3 tint = mix(CA[kind], CB[kind], fract(var * 23.3)) * (0.85 + 0.3 * fract(var * 41.7));
${pass === 'near' ? `    float th = float[7](0.02, 0.05, 0.02, 0.012, 0.17, 0.4, 0.22)[kind];
    nearVertex(kind == 3 ? 7 : kind, fract(var * 9.17), mat3(ax, ay, n), vec3(p.xy, p.z + g) - eyeM, vec3(z / s, th * z.y / (s * SZ[kind].y)), tint);
  }` : pass === 'pick' ? `    // (in view, its own length to spare)
    vec4 h = VP * vec4(c, 1.0); float R = max(z.x, z.y);
    if (big * dist >= R || h.w < -R || abs(h.x) > h.w + R * length(vec3(VP[0].x, VP[1].x, VP[2].x)) || abs(h.y) > h.w + R * length(vec3(VP[0].y, VP[1].y, VP[2].y))) { gl_Position = vec4(2.0, 2.0, 2.0, 1.0); return; }
    int cell = ID % ${PICK.W * PICK.H};
    id = float(ID + 1);
    gl_Position = vec4((vec2(cell % ${PICK.W}, cell / ${PICK.W}) + 0.5) / vec2(${PICK.W}.0, ${PICK.H}.0) * 2.0 - 1.0, clamp(dist * big / R, 0.0, 1.0) * 1.9 - 0.95, 1.0);
  }` : `    if (big > 0.0) { int cell = ID % ${PICK.W * PICK.H}; if (int(texelFetch(picked, ivec2(cell % ${PICK.W}, cell / ${PICK.W}), 0).r) == ID + 1) { gl_Position = vec4(2.0, 2.0, 2.0, 1.0); return; } }
    float small = px * dist;
    z = max(z, min(vec2(small), z * vec2(4.0, 6.0)));
    int vi = gl_VertexID;
    vec2 co = vec2(vi == 1 || vi == 2 || vi == 4 ? 0.5 : -0.5, vi >= 2 && vi != 3 ? 0.5 : -0.5);
    wpos = c + ax * (co.x * z.x) + ay * (co.y * z.y);
    nw = dot(n, eye - c) < 0.0 ? -n : n;
    col = tint;
    gl_Position = VP * vec4(wpos, 1.0);
  }`}`;
  function gdebInit() {
    try {
      for (let k = 0; k < 2; k++) {
        gdeb.tex[k] = [0, 1, 2].map(() => {
          const t = gl.createTexture(); gl.bindTexture(gl.TEXTURE_2D, t);
          gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA32F, GDEB.W, GDEB.H, 0, gl.RGBA, gl.FLOAT, null);
          texParams(gl.TEXTURE_2D, gl.NEAREST, gl.CLAMP_TO_EDGE); return t;
        });
        gdeb.fbo[k] = gl.createFramebuffer(); gl.bindFramebuffer(gl.FRAMEBUFFER, gdeb.fbo[k]);
        gdeb.tex[k].forEach((t, i) => gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0 + i, gl.TEXTURE_2D, t, 0));
        gl.drawBuffers([0, 1, 2].map(i => gl.COLOR_ATTACHMENT0 + i));
        const st = gl.checkFramebufferStatus(gl.FRAMEBUFFER);
        gl.bindFramebuffer(gl.FRAMEBUFFER, null); gl.bindTexture(gl.TEXTURE_2D, null);
        if (st !== gl.FRAMEBUFFER_COMPLETE) throw new Error('its float textures cannot be drawn into (' + st + ')');
      }
      gdeb.stepProg = program(L().VS, GDEB_STEP_FS); gdeb.prog = program(gdebVS('flat'), MESH_FS); gdeb.ok = true;
    } catch (e) { gdeb.ok = false; gl.bindFramebuffer(gl.FRAMEBUFFER, null); console.warn('chase: the small debris is drawn the old way:', e.message); }
  }
  function gdebBind(u, unit) {
    gdeb.tex[gdeb.cur].forEach((t, i) => { gl.activeTexture(gl.TEXTURE0 + unit + i); gl.bindTexture(gl.TEXTURE_2D, t); gl.uniform1i(u['s' + i], unit + i); });
  }
  // (damage.js: does the GPU throw up the small pieces now?  only on the dust's wind)
  const gpuDebris = () => gdeb.ok && !gdeb.off && dsim.ok && !!dsim.grid && dsim.windF >= 0;
  function gdebStep(view) {
    if (!gdeb.ok || gdeb.off) return;
    const el = Math.min(1, Math.max(0, view.debrisDt || 0)), live = gpuDebris(), g = dsim.grid;
    const S = live && window.Damage && Damage.state.src || [], e = view.eye;
    const src = S.filter(q => q.k > 0.004 && Math.hypot(q.x - e[0], q.y - e[1]) < GDEB.FAR).slice(0, 2);
    if (src.length) { gdeb.idle = 0; gdeb.at = src; } else gdeb.idle += el;
    if (!live || gdeb.idle > GDEB.IDLE) { gdeb.n = 0; gdeb.reset = true; return; }
    if (gdeb.reset && src.length) gdeb.O = [Math.round(src[0].x), Math.round(src[0].y)];
    if (gdeb.reset) gdeb.late = 0;
    gdeb.late += el;
    if (!gdeb.reset && gdeb.late < 0.999 / GDEB.HZ) return;
    const dt = Math.min(1, gdeb.late); gdeb.late = 0;
    let sx = 0, sy = 0;
    if (src.length && !gdeb.reset && Math.hypot(src[0].x - gdeb.O[0], src[0].y - gdeb.O[1]) > GDEB.REBASE) {
      sx = Math.round(src[0].x) - gdeb.O[0]; sy = Math.round(src[0].y) - gdeb.O[1]; gdeb.O = [gdeb.O[0] + sx, gdeb.O[1] + sy];
    }
    // fewer raised when the frame is short of time (those in the air fly on)
    const N = GDEB.N * [1, 0.8, 0.6, 0.4, 0.25][Math.min(4, view.loadLevel | 0)], O = gdeb.O, u = gdeb.stepProg.u;
    gdeb.t = (gdeb.t + dt) % 6283.1853; gdeb.frame = (gdeb.frame + 1) & 0xffffff;
    const SV = new Float32Array(8), MX = new Float32Array(8);
    src.forEach((q, i) => { SV.set([q.x - O[0], q.y - O[1], q.r, Math.min(1, q.k)], 4 * i); MX.set([q.bld, q.tree, q.crop, 0], 4 * i); });
    const nxt = 1 - gdeb.cur;
    gl.useProgram(gdeb.stepProg);
    gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_3D, dsim.wind); gl.uniform1i(u.wind, 0);
    gl.uniform4f(u.grid, g[0] - O[0], g[1] - O[1], g[2] - O[0], g[3] - O[1]); gl.uniform2f(u.shift, sx, sy);
    gl.uniform1f(u.dt, dt); gl.uniform1f(u.t, gdeb.t); gl.uniform1i(u.frame, gdeb.frame); gl.uniform1i(u.reset, gdeb.reset ? 1 : 0);
    gl.uniform1i(u.srcN, src.length); gl.uniform1i(u.sub, Math.max(1, Math.min(12, Math.ceil(dt / 0.034)))); gl.uniform1f(u.N, N);
    gl.uniform4fv(u.src, SV); gl.uniform4fv(u.mixK, MX);
    gdebBind(u, 1);
    gl.disable(gl.BLEND); gl.disable(gl.DEPTH_TEST); gl.disable(gl.CULL_FACE); gl.disable(gl.SCISSOR_TEST); gl.colorMask(true, true, true, true);
    gl.bindVertexArray(vao); gl.bindFramebuffer(gl.FRAMEBUFFER, gdeb.fbo[nxt]); gl.viewport(0, 0, GDEB.W, GDEB.H);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    for (let i = 1; i < 4; i++) { gl.activeTexture(gl.TEXTURE0 + i); gl.bindTexture(gl.TEXTURE_2D, null); }
    gdeb.cur = nxt; gdeb.reset = false; gdeb.n = GDEB.N;
  }
  const NO_FIX = new Float32Array(9);
  function gdebDraw(G, VP, eye, sun, s, fov) {
    if (!gdeb.n || gdeb.reset) return;              // (reset: a seek, those there are of another time)
    // the near pass only where a piece of the cloud (some 1.5 km round where it was raised) can be large in the picture
    const big = gdeb.nearProg ? nearBig(fov) : 0, org = toBox(G, [gdeb.O[0], gdeb.O[1], 0]), reach = 1500 + 3.2 / big;
    const eyeM = eye.map((v, i) => (v - org[i]) / s);
    const near = big > 0 && gdeb.at.some(q => Math.hypot(q.x - gdeb.O[0] - eyeM[0], q.y - gdeb.O[1] - eyeM[1]) < reach);
    gl.disable(gl.CULL_FACE);
    if (near) {
      gl.bindFramebuffer(gl.FRAMEBUFFER, gdeb.pickFbo); gl.viewport(0, 0, PICK.W, PICK.H);
      gl.clearBufferfv(gl.COLOR, 0, [0, 0, 0, 0]); gl.clearBufferfv(gl.DEPTH, 0, [1]);
      gdebPass(gdeb.pickProg, G, VP, eye, sun, s, fov, big, org);
      gl.drawArrays(gl.POINTS, 0, gdeb.n);
      gl.bindFramebuffer(gl.FRAMEBUFFER, gb.fbo); gl.viewport(0, 0, gb.w, gb.h);
    }
    gdebPass(gdeb.prog, G, VP, eye, sun, s, fov, near ? big : 0, org);
    gl.drawArraysInstanced(gl.TRIANGLES, 0, 6, gdeb.n);
    if (near) {
      gdebPass(gdeb.nearProg, G, VP, eye, sun, s, fov, big, org);
      nearUniforms(gdeb.nearProg.u, VP, eye, eyeM, 4);
      gl.drawArraysInstanced(gl.TRIANGLES, 0, NEAR.V, PICK.W * PICK.H);
    }
    for (let i = 1; i < 6; i++) { gl.activeTexture(gl.TEXTURE0 + i); gl.bindTexture(gl.TEXTURE_2D, null); }
  }
  function gdebPass(p, G, VP, eye, sun, s, fov, big, org) {
    const u = p.u, O = gdeb.O, D = window.Damage && Damage.state.gfix;
    gl.useProgram(p);
    gl.uniformMatrix4fv(u.VP, false, VP); gl.uniform3f(u.org, ...org); gl.uniform1f(u.big, big);
    gl.uniform3f(u.eye, ...eye); gl.uniform3f(u.sunDir, ...sun); gl.uniform1f(u.s, s); gl.uniform1f(u.late, gdeb.late);
    gl.uniform1f(u.px, 1.5 * 2 * Math.tan((fov || 1) / 2) / Math.max(1, gb.h || canvas.height));
    gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, gndTex); gl.uniform1i(u.gnd, 0);
    gl.uniform1i(u.hasG, head && head.ground && box ? 1 : 0); gl.uniform1f(u.gTop, head ? head.ztop : 1);
    if (box) gl.uniform4f(u.gBox, box[0] * 1000 - O[0], box[1] * 1000 - O[1], box[2] * 1000 - O[0], box[3] * 1000 - O[1]);
    gl.uniform3f(u.fixC, D ? D.x - O[0] : 0, D ? D.y - O[1] : 0, D ? D.dx : 1); gl.uniform1fv(u.fixV, D ? D.v : NO_FIX);
    gdebBind(u, 1);
    if (p !== gdeb.pickProg) { gl.activeTexture(gl.TEXTURE5); gl.bindTexture(gl.TEXTURE_2D, big > 0 ? gdeb.pickTex : null); gl.uniform1i(u.picked, 5); }
    gl.bindVertexArray(vao);
  }
  // (testing) the pieces now: rows of [x, y m, z m over the ground, vx, vy, vz, age, life, kind, turn, id], those in being
  function _gdeb(off) {
    if (off !== undefined) { gdeb.off = !!off; gdeb.n = 0; gdeb.reset = true; }
    if (!gdeb.ok || !gdeb.n) return { ok: gdeb.ok, rows: [] };
    const A = [0, 1, 2].map(() => new Float32Array(GDEB.N * 4)), rows = [];
    gl.bindFramebuffer(gl.FRAMEBUFFER, gdeb.fbo[gdeb.cur]);
    A.forEach((a, i) => { gl.readBuffer(gl.COLOR_ATTACHMENT0 + i); gl.readPixels(0, 0, GDEB.W, GDEB.H, gl.RGBA, gl.FLOAT, a); });
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    for (let i = 0; i < GDEB.N; i++) {
      const o = i * 4, [a, b, c] = A;
      const l = c[o] < 0 ? 0 : gdeb.late;                // (as drawn)
      if (a[o + 3] >= 0) rows.push([a[o] + b[o] * l + gdeb.O[0], a[o + 1] + b[o + 1] * l + gdeb.O[1], Math.max(0.06, a[o + 2] + b[o + 2] * l), b[o], b[o + 1], b[o + 2], a[o + 3] + gdeb.late, b[o + 3], c[o], c[o + 1], i]);
    }
    return { ok: true, rows };
  }

  // each frame: the steps due (DS.HZ a second of the real clock, at most DS.CATCH at once; none while paused or with
  // the Tornado dust slider at 0), the wind on the grid again when a volume came in and every 100 ms of a blend
  const dustLevels = [[160,40,20],[128,32,15],[96,24,10],[64,16,5]];
  function dustLevel(view, now) {
    const [x,y] = view.eye, b = dsim.grid;
    let d = Infinity;
    for (const t of view.vortices || []) d = Math.min(d, Math.hypot(x-t.x,y-t.y));
    if (!isFinite(d)) d = Math.hypot(x-(b[0]+b[2])/2,y-(b[1]+b[3])/2);
    const limits = [2000,5000,10000];
    let tier = limits.filter(v=>d>=v).length;
    if (view.loadLevel >= 3 && d > 2000) tier = Math.min(3,tier+1);
    if (perf.scale <= .76 && perf.ms > 1.25*(view.frameBudget || 16.67)) tier = Math.min(3,tier+1);
    if (perf.slow) tier = Math.max(2, tier);
    if (dsim.tier === tier) { dsim.nextTier = null; return; }
    if (dsim.tier != null && dsim.alive) {
      if (dsim.nextTier !== tier) { dsim.nextTier=tier; dsim.changeAt=now+750; return; }
      if (now < dsim.changeAt) return;
    }
    const [width,layers,hz] = dustLevels[tier];
    Object.assign(DS,{NX:width,NY:width,NZ:layers,HZ:hz});
    dsim.tier=tier; dsim.nextTier=null; dsim.acc=1000/hz;
  }
  function dustFrame(view) {
    if (!dsim.ok) return;
    dsim.vort = view.vortices;
    if (dsim.parent) dustParent(view);
    if (!dsim.grid) return;
    const now = performance.now();
    dustLevel(view, now);
    const ms = 1000 / DS.HZ;
    if (dsim.noneAt && now - dsim.noneAt > DS.IDLE) { dustReset(); return; }
    const el = view.debrisDt === undefined ? (dsim.last ? now - dsim.last : ms) : view.debrisDt*1000;
    dsim.last = now;
    const dk = view.tdust === undefined ? 1 : view.tdust;
    if (view.paused || !(dk > 0)) {
      dsim.acc = 0;
      if (!view.paused && gdeb.ok) { dsim.windT += el / 1000; dustWindDue(now); }     // (no dust drawn: the debris flies in its wind all the same)
      return;
    }
    // (a fast replay or a slow frame: the same few steps, each longer -- up to 4 x, 0.2 s and ~15 m in a violent core,
    // which the traced-back step takes -- so the dust keeps up with the tornado it came from)
    dsim.acc = Math.min(dsim.acc + el, DS.CATCH * ms * 4);
    const n = Math.min(DS.CATCH, Math.floor(dsim.acc / ms));
    if (!n) return;
    const sdt = Math.min(4 * ms, Math.max(ms, n < DS.CATCH ? ms : dsim.acc / n)) / 1000;
    dsim.acc = Math.max(0, dsim.acc - n * sdt * 1000);
    dsim.windT += n * sdt;
    dustWindDue(now);
    // Keep the live texture as the source and resample it into the two new targets.
    // Resize the former source only once the first step has consumed it.
    if (dsim.width !== DS.NX) {
      const source = dsim.tex[dsim.cur];
      const resize = t => alloc3D(t,gl.RGBA16F,DS.NX,DS.NY,DS.NZ,gl.RGBA,gl.HALF_FLOAT,null);
      gl.activeTexture(gl.TEXTURE0);
      for (const t of dsim.tex) if (t !== source) resize(t);
      dustStep(sdt);
      resize(source);
      dsim.width = DS.NX;
      return;
    }
    for (let i = 0; i < n; i++) dustStep(sdt);
  }
  function dustWindDue(now) {
    const f = debrisFraction(dsim.parent ? mixSt.tMain : mixSt.tIns);
    // (with a vortex added to the wind: again every 200 ms, as the tornado moves)
    if (dsim.windDirty || (f !== dsim.windF && (now - dsim.windAt >= 100 || dsim.windT >= 0.4)) || (dsim.vtxN && now - dsim.windAt >= 200)) {
      dustWind(f);
      Object.assign(dsim, { windDirty: false, windF: f, windAt: now, windT: 0 });
    }
  }
  // (testing) the field now: its box (m), the steps taken, the most dust and its share of the grid over 0.05, by level
  // (slice: a level's dust itself, [row 0 the south][x], channel ch: 0 the dust, 1-3 the wind)
  function _dust(slice, ch = 0) {
    if (!dsim.ok || !dsim.alive) return { ok: dsim.ok, alive: false, grid: dsim.grid, noneAt: dsim.noneAt };
    const px = new Float32Array(DS.NX * DS.NY * 4), lv = [];
    let max = 0, wmax = 0;
    gl.bindFramebuffer(gl.FRAMEBUFFER, dsim.fbo);
    if (slice !== undefined) {
      gl.framebufferTextureLayer(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, dsim.tex[dsim.cur], 0, slice);
      gl.readPixels(0, 0, DS.NX, DS.NY, gl.RGBA, gl.FLOAT, px);
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      return Array.from({ length: DS.NY }, (_, j) => Array.from({ length: DS.NX }, (_, i) => px[(j * DS.NX + i) * 4 + ch]));
    }
    for (let k = 0; k < DS.NZ; k += 1) {
      gl.framebufferTextureLayer(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, dsim.tex[dsim.cur], 0, k);
      gl.readPixels(0, 0, DS.NX, DS.NY, gl.RGBA, gl.FLOAT, px);
      let m = 0, n = 0, up = 0, uh = 0;
      for (let j = 0; j < px.length; j += 4) {
        m = Math.max(m, px[j]); if (px[j] > 0.05) n++;
        uh = Math.max(uh, Math.hypot(px[j + 1], px[j + 2])); up = Math.max(up, px[j + 3]);
      }
      max = Math.max(max, m); wmax = Math.max(wmax, uh);
      // [h m, the most dust, its share over 0.05, the strongest wind across, up]
      lv.push([+(DS.TOP * (k + 0.5) / DS.NZ * (1 + (k + 0.5) / DS.NZ) / 2).toFixed(0), +m.toFixed(3), +(n / (DS.NX * DS.NY)).toFixed(4), +uh.toFixed(1), +up.toFixed(1)]);
    }
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    return { ok: true, alive: true, box: dsim.box, steps: dsim.steps, max, wmax, levels: lv };
  }

  // the far cloud's tier i (0 the nearer, 1 the wider): a volume from volume.py extract (far=1), blended into over
  // blendMs from the one shown (on the same grid; it may have moved); buf null: none
  function setFar(i, buf, blendMs = 0) {
    const s = farV[i];
    if (!gl || !s || !farLightProg) return;
    if (!buf) { s.head = null; return; }
    const { header, data } = unpack(buf);
    if (header.channels !== 2) return;
    checkPacket(header,data);
    if (!s.tex) for (const k of ['tex', 'A', 'B', 'raw']) s[k] = gl.createTexture();
    const blend = blendMs > 0 && !!s.head && sameGrid(s.head, header) && s.head.ztop === header.ztop;
    if (blend) [s.A, s.tex] = [s.tex, s.A];
    s.from = blend && !sameBox(s.head.box, header.box) ? { box: s.head.box, ztop: s.head.ztop } : null;
    const { nx, ny, nz } = header;
    alloc3D(s.raw, gl.RG8, nx, ny, nz, gl.RG, gl.UNSIGNED_BYTE, data.subarray(0, nx * ny * nz * 2));
    for (const t of [s.A, s.B, s.tex]) alloc3D(t, gl.RGBA16F, nx, ny, nz, gl.RGBA, gl.HALF_FLOAT, null);
    Object.assign(s, { head: header, key: '', t0: performance.now(), dur: blend ? blendMs : 0, f: blend ? 0 : 1, dirty: true });
  }
  // a tier's own units (as geometry()'s for the box: its longer side 2) for its light pass
  function farGeom(h) {
    const sx = (h.box[2] - h.box[0]) / 1000, sy = (h.box[3] - h.box[1]) / 1000, k = 2 / Math.max(sx, sy);
    return { sx: sx * k, sy: sy * k, sz: h.ztop / 1000 * k, k };
  }
  function advanceFar(sun, dens, rain) {
    const now = performance.now();
    let lit = false;
    for (const s of farV) {
      if (!s.head) continue;
      // the newest lit when it comes and when the sun (to about half a degree; at most every FAR_RELIGHT ms as it
      // moves with the model's clock) or the sliders change -- one tier a frame, so two never land in one frame;
      // the start of a blend keeps the light it had
      const key = [...sun.map(v => v.toFixed(2)), dens, rain, airOn, skyOn].join('/'), slidKey = `${dens}/${rain}/${airOn}/${skyOn}`;
      const due = s.key === '' || !s.key.endsWith(slidKey) || now - s.litAt > FAR_RELIGHT;
      if (key !== s.key && due && !lit) {
        lightInto(s.B, s.raw, farGeom(s.head), sun, dens, rain, s.head, farLightProg);
        s.key = key; s.litAt = now; s.dirty = true; lit = true;
      }
      if (s.key === '') continue;                // its newest not lit yet (the other tier's turn): next frame
      const f = s.dur > 0 ? Math.min(1, (now - s.t0) / s.dur) : 1;
      if (!s.dirty && (f === s.f || now - s.at < FAR_MIX_EVERY)) continue;
      const h = s.head, w = s.from ? warpOf(null, null, h.box, h.ztop, s.from, false) : null;
      mixInto(s.tex, s.A, s.B, f, h.nx, h.ny, h.nz, w, false);
      Object.assign(s, { f, at: now, dirty: false });
    }
  }

  // where each nest's sub-grid detail fades out (insWd): from its last place to its new one over the blend
  let detFrom = [], easeFrom = [];
  // (3.4.11) how far each nest's own scale of detail has come in: 0 to 1 over the blend of a nest that is new, back to 0 for one that goes
  function detEase(ins) {
    const k = Math.min(1, blendFrac(performance.now())), e = k * k * (3 - 2 * k);
    return ins.map((s, i) => { const a = NEST_EASE && easeFrom[i] !== undefined ? easeFrom[i] : 1, b = NEST_EASE && s.ghost ? 0 : 1; return a + (b - a) * e; });
  }
  // the box's cell before this blend, if it was another (else null), and how far the new one has come in
  let cellFrom = null, cellK = 0;                              // (cellK: how far already when the newest packet came part way)
  function cellEase() { const k = cellFrom ? Math.min(1, blendFrac(performance.now())) : 1; return cellK + (1 - cellK) * k * k * (3 - 2 * k); }
  // the larger of the two while both show: how far the warp can reach (clearAhead, occBuild)
  function reachCell() { const c = boxCell(); return cellFrom ? c.map((v, i) => Math.max(v, cellFrom[i])) : c; }
  const smooth01 = (a, b, x) => { const t = Math.max(0, Math.min(1, (x - a) / (b - a))); return t * t * (3 - 2 * t); };
  const detScale = km => [km, smooth01(0.1, 0.25, km), smooth01(0.12, 0.35, km)];
  // the windows the nests show through: from, to, and the share of the second (cloudSource)
  const winBoxes = ins => ({ a: ins.map((s, i) => (detFrom[i] || winOf(s)).slice(0, 4)), b: ins.map(s => winOf(s).slice(0, 4)), k: shareOf(blendFrac(performance.now())) });
  function detBoxes(ins) {
    const k = shareOf(blendFrac(performance.now()));           // (there when the newest is all that shows: the next packet starts from it)
    return ins.map((s, i) => winOf(s).slice(0, 4).map((v, j) => detFrom[i] ? detFrom[i][j] + (v - detFrom[i][j]) * k : v));
  }

  // (3.4.11) The cloud base of every column of the box (baseSee): [updraft just under it m/s, its height km, 1 where there is one under
  // 4 km], from the packet's own points and wind, evened out over 3 x 3 columns.  No wind in the packet: the updraft 3 m/s, neither way
  const baseM = { a: null, b: null, nx: 0, ny: 0, ground: null, out: null, now: null, at: -1 };
  function baseMap(h, data, wind) {
    const { nx, ny, nz } = h, dz = h.ztop / nz, top = Math.min(nz, Math.ceil(4000 / dz)), n = nx * ny, m = new Float32Array(3 * n), o = new Float32Array(3 * n);
    const W = wind && wind.data, d = W && wind.dims, ch = h.channels;
    for (let j = 0, c = 0; j < ny; j++) for (let i = 0; i < nx; i++, c++) {
      let k = 0;
      while (k < top && data[(k * n + c) * ch] < 69) k++;       // (0.05 g/kg)
      if (k >= top) continue;
      let w = 3;
      if (W) { const K = Math.min(d[2] - 1, Math.max(0, k - 1) * d[2] / nz | 0), J = Math.min(d[1] - 1, j * d[1] / ny | 0), I = Math.min(d[0] - 1, i * d[0] / nx | 0);
        w = (W[3 * ((K * d[1] + J) * d[0] + I) + 2] - 128) / 2; }
      m[3 * c] = w; m[3 * c + 1] = k * dz / 1000; m[3 * c + 2] = 1;
    }
    for (let j = 0, c = 0; j < ny; j++) for (let i = 0; i < nx; i++, c++) {
      let q = 0, w = 0, z = 0, a = 0;
      for (let y = Math.max(0, j - 1); y <= Math.min(ny - 1, j + 1); y++) for (let x = Math.max(0, i - 1); x <= Math.min(nx - 1, i + 1); x++) {
        const e = 3 * (y * nx + x), g = (x === i ? 2 : 1) * (y === j ? 2 : 1); q += g;
        if (m[e + 2]) { a += g; w += g * m[e]; z += g * m[e + 1]; }
      }
      if (a) { o[3 * c] = w / a; o[3 * c + 1] = z / a; o[3 * c + 2] = a / q; }
    }
    return o;
  }
  // the ground (r: its height over the box's) and the bases (g: baseSee) part way through a blend, in one texture: the cloud pass has
  // no unit left
  function basePut(f) {
    const M = baseM, n = M.nx * M.ny, o = M.out, B = M.b, A = M.a;
    if (!B || f === M.at) return;
    const S = M.now, k1 = 1.25, k2 = 0.7;                      // (how strong over still and over fast rising air)
    for (let c = 0, e = 0; c < n; c++, e += 3) {
      if (A && f < 1) {                                        // (a base in only one of them: its own height and updraft, faded)
        const a = A[e + 2] * (1 - f), b = B[e + 2] * f, s = a + b;
        S[e] = s ? (a * A[e] + b * B[e]) / s : 0; S[e + 1] = s ? (a * A[e + 1] + b * B[e + 1]) / s : 0; S[e + 2] = s;
      } else { S[e] = B[e]; S[e + 1] = B[e + 1]; S[e + 2] = B[e + 2]; }
      // Air rising fast from one well-mixed layer condenses at one height: a flat, firm base.  In still or sinking air it evaporates
      // in tatters, the more the drier the air below; how dry is told by the base's height (125 m a degree of dew point spread)
      const still = 1 - smooth01(0.5, 6, S[e]), dry = smooth01(0.8, 2.5, S[e + 1]);
      const k = S[e + 2] * (k2 + (k1 * (0.85 + 0.3 * dry) - k2) * still) / 1.6;
      o[2 * c] = M.ground ? M.ground[c] : 0; o[2 * c + 1] = Math.floor(200 * S[e + 1]) + Math.min(0.99, k);
    }
    gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, gndTex);
    gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false); gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, false); gl.pixelStorei(gl.UNPACK_ALIGNMENT, 4);
    if (M.size !== M.nx + 'x' + M.ny) {
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RG32F, M.nx, M.ny, 0, gl.RG, gl.FLOAT, o);
      texParams(gl.TEXTURE_2D, floatLinear ? gl.LINEAR : gl.NEAREST, gl.CLAMP_TO_EDGE); M.size = M.nx + 'x' + M.ny;
    } else gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, M.nx, M.ny, gl.RG, gl.FLOAT, o);
    M.at = f;
  }
  function baseVolume(blend, header, data, ground) {
    const M = baseM, same = blend && M.b && M.nx === header.nx && M.ny === header.ny, nx = header.nx, ny = header.ny;
    let was = blend ? M.b : null;
    if (was && M.a && M.at < 1) {                              // (a packet part way through a blend goes on from what is shown)
      was = M.now.slice();
    }
    if (was && !same) {                                        // (the box's points came closer: the old bases on the new ones)
      const w = was; was = new Float32Array(3 * nx * ny);
      for (let j = 0, c = 0; j < ny; j++) for (let i = 0; i < nx; i++, c++) {
        const e = 3 * (Math.floor((j + 0.5) * M.ny / ny) * M.nx + Math.floor((i + 0.5) * M.nx / nx));
        for (let k = 0; k < 3; k++) was[3 * c + k] = w[e + k];
      }
    }
    Object.assign(M, { a: was, b: baseMap(header, data, hasWind ? dsim.pB : null), nx, ny, ground, at: -1 });
    if (!M.out || M.out.length !== 2 * nx * ny) { M.out = new Float32Array(2 * nx * ny); M.now = new Float32Array(3 * nx * ny); }
    basePut(was ? 0 : 1);
  }

  // the model time of the picture shown now (part way through a blend: between its two volumes), or null
  function shownT() {
    if (mixSt.tB === null) return null;
    if (mixSt.tA === null) return mixSt.tB;
    return mixSt.tA + blendFrac(performance.now()) * (mixSt.tT - mixSt.tA);
  }
  // the blend's own fraction now: 0 .. 1, on past 1 (to OVERRUN) when carried along the wind and the next is late
  // (3.4.9) a paused replay stops the storm's clock (setStill): the blend may finish, but not run on past clockCap
  let clockStill = false, clockCap = 1;
  function setStill(on) {
    if (on === clockStill) return;
    const now = performance.now(), f = blendFrac(now);
    if (on) clockCap = Math.max(1, f);
    else if (mixSt.dur > 0) mixSt.t0 = Math.max(mixSt.t0, now - f * mixSt.dur);   // go on from where it stood
    clockStill = on;
  }
  function blendFrac(now) {
    if (!(mixSt.dur > 0)) return 1;
    return Math.min(mixSt.warp ? (clockStill ? clockCap : OVERRUN) : 1, (now - mixSt.t0) / mixSt.dur);
  }
  // what the blend of one grid needs to carry it along the wind (MIX_FS): its wind at both ends and its box (m)
  // sa, sb: model s from the start's moment to the picture's, and on to the newest's; lag: the start's moment past its
  // wind's; vel: what the trace moves with (traceFlow)
  function warpOf(wa, wb, bx, ztop, from, warp, t, tSrc, tWind, vel = [0, 0]) {
    const w = { wa, wb, warp, sa: t - tSrc, sb: mixSt.tB - t, lag: tSrc - tWind, vel, org: [bx[0], bx[1], 0], span: [bx[2] - bx[0], bx[3] - bx[1], ztop] };
    if (from) { w.moved = true; w.orgA = [from.box[0], from.box[1], 0]; w.spanA = [from.box[2] - from.box[0], from.box[3] - from.box[1], from.ztop]; }
    return w;
  }

  function materialTime(a, b, fraction) {
    return a === null || b === null ? b : a + fraction * (b - a);
  }
  // (3.4.10) The nests are blended at most every MIX_INS ms: at 60 fps a funnel stood for two or three frames and then
  // jumped. Between two blends each nest is drawn on along its rotation's own travel (insVel, m): the picture alone, as
  // far as its clock has run since its blend, half a cell at the most. The blend itself starts again from its true place
  const glide = [[0, 0], [0, 0], [0, 0], [0, 0]];
  function glideNests() {
    const s = mixSt.tAIns === null || mixSt.tT === null ? 0 : (blendFrac(performance.now()) - mixSt.fIns) * (mixSt.tT - mixSt.tAIns);
    const ins = head.insets || [];
    for (let i = 0; i < 4; i++) {
      const v = mixSt.insVel[i], g = glide[i]; g[0] = g[1] = 0;
      if (!TX.glide || !ins[i] || !v || !mixSt.warp || !mixSt.insWarp[i] || !(s > 0)) continue;
      const k = s * Math.min(1, 0.5 * ins[i].dx / Math.max(1e-6, s * Math.hypot(v[0], v[1])));
      g[0] = k * v[0]; g[1] = k * v[1];
    }
  }
  // nest i's box as drawn (m): the cloud pass (its clear distances, its self-shadow) and the motion vectors read this one.
  // The dust keeps its own place: the nests' clear distances hold a voxel's margin round it, and a glide is half one
  const drawnBox = (s, i) => { const [x, y] = glide[i] || [0, 0], b = s.box; return [b[0] + x, b[1] + y, b[2] + x, b[3] + y]; };
  // the blend now: the volume (and its nests) and their light mixed for this moment, at most every MIX_EVERY ms
  // where the clouds' direct light comes from: the sun, and once its last light is gone (dayK 0, 9 degrees down) the moon,
  // let in over the next 3 degrees
  const litNow = { dir: [0, 0, 1], k: 0 };
  function lightDir(view) {
    const n = view.night, moon = n && !(n.dayK > 0) && n.moonK > 0 && n.moonDir[2] > 0 && view.moonLit !== 0;
    litNow.dir = moon ? n.moonDir : view.sun;
    litNow.k = moon ? n.moonK * (n.el === undefined ? 1 : Math.max(0, Math.min(1, (-9 - n.el) / 3))) : 0;     // (view.sun stays 9 degrees down at night)
  }
  function advance(G, sun, dens, rain, load = 0) {
    const now = performance.now(), rare = perf.slow ? 2 : 1;
    // fw: the blend's own fraction (on past 1, carried along the wind, while the next volume is late); f: the newest's share
    const fw = blendFrac(now), f = Math.min(1, fw), share = shareOf(fw);
    // (a new volume, setVolume's stage: its frame its nests if they moved, then the nests, then the light, then the box.
    // A twentieth of a second's work on a weak GPU, once a second, was one long frame)
    let stage = mixSt.stage ? mixSt.stage++ : 0;
    const lit = buildLight(G, sun, dens, rain, f < 1, stage === 1 || stage === 2);
    if (stage < 3 && lit) stage = 0;                          // (the sun moved on meanwhile: everything at once)
    if (stage === 1 && !mixSt.keep) mixSt.stage = 3;          // (its nests are done now)
    if (stage === 3 || stage === 1 && mixSt.keep) return;
    if (!stage || stage === 4) mixSt.stage = 0;
    // A blend pass over everything costs ~12 ms even on a fast GPU with a tornado's nests in the box (some ten
    // million points, carried along the wind), far too much 30 times a second -- a laptop fell to 20 fps.  So the
    // box (500 m cells: its cloud moves a few metres between passes) at most every MIX_MAIN ms, the nests (the
    // tornado: faster, finer) every MIX_INS ms, never both in one frame; everything at once when a volume comes in
    // or the light changed.
    const all = mixSt.dirty || lit;
    const mainDue = stage ? stage === 4 : all || (fw !== mixSt.fMain && now - mixSt.atMain >= MIX_MAIN * rare * (1 + load * 0.4));
    const insDue = stage ? stage < 3 : all || (!mainDue && fw !== mixSt.fIns && now - mixSt.atIns >= MIX_INS * rare * (1 + load * 0.15));
    if (!mainDue && !insDue) return;
    if (mainDue) {
      const { nx, ny, nz } = mixSt.dims;
      // carried along the wind while blending, and on along the newest's wind past the end until the next comes in
      const w = warpOf(windA, windB, head.box, head.ztop, null, mixSt.warp, materialTime(mixSt.tA, mixSt.tT, fw), mixSt.tSrc, mixSt.tPrev);
      w.moved = w.regrid = !!mixSt.dimsA && !sameGrid(mixSt.dimsA, head) || !sameGrid(mixSt.dims, head);
      mixInto(volTex, volA, volB, share, nx, ny, nz, w);
      mixInto(lightTex, lightA, lightB, share, nx, ny, nz, w, false);
      if (BASE_TEX && baseM.a && (share === 1 || share - baseM.at > 0.06)) basePut(share);     // (1 ms: in 16 steps a blend, each too small to see)
      mixSt.fMain = fw; mixSt.atMain = now;
      mixSt.tMain = materialTime(mixSt.tA, mixSt.tT, fw);
    }
    if (insDue) {
      (head.insets || []).forEach((ins, i) => {
        const fi = mixSt.insBlend[i] ? share : 1, from = mixSt.insBlend[i] ? mixSt.insBoxA[i] : null;
        const wa = mixSt.tWindIns[i] === mixSt.tPrev ? wInsA[i] : wInsB[i];
        const wi = mixSt.insWarp[i] ? warpOf(wa, ins.ghost ? wa : wInsB[i], ins.box, ins.ztop, from, true, materialTime(mixSt.tAIns, mixSt.tT, fw), mixSt.tSrcIns[i], mixSt.tWindIns[i], mixSt.insVel[i])
          : from || ins.own ? warpOf(null, null, ins.box, ins.ztop, from, false) : null;
        if (wi) {
          const put = (k, b) => { if (b) { wi['org' + k] = [b[0], b[1], 0]; wi['span' + k] = [b[2] - b[0], b[3] - b[1], ins.ztop]; } };
          const boxW = wa === wInsA[i] ? mixSt.wBoxA[i] : mixSt.wBoxB[i];
          put('B', (ins.own || ins).box); put('WA', boxW); put('WB', ins.ghost ? boxW : mixSt.wBoxB[i]);
          if (ins.own) wi.moved = true;
        }
        mixInto(insTex[i], insA[i], insB[i], fi, ins.nx, ins.ny, ins.nz, wi);
      });
      mixSt.fIns = fw; mixSt.atIns = now;
      mixSt.tIns = materialTime(mixSt.tAIns, mixSt.tT, mixSt.warp ? fw : f);
    }
    mixSt.f = fw; mixSt.at = now; mixSt.dirty = false;
  }

  // ---------------------------------------------------------------- clear air
  // For each grid as shown now (volTex, insTex, after every blend pass): the distance, in blocks of OCC.B voxels, to
  // the nearest block media() could find anything in (blue), and cloud in (alpha), kept in that grid's own unused
  // channels: the march has no texture unit left.  1. a block's voxels, with a margin for the filters: any cloud, rain
  // enough to count, dust.  2. the domain warp's reach (in a nest's middle its own, near its sides the box's).
  // 3. the distance along x, y, z in turn.  4. into the two channels.  Not built: 0, the march's own steps.
  const occ = { ok: false, M: 1, seen: null, reach: null, put: null, fbo: null, a: [], b: [], main: '', ins: '', steps: [0, 0, 0, 0] };
  function occSources() {
    // several layers a draw (8 on Direct3D 11, 4 at the least)
    const M = occ.M = Math.min(8, gl.getParameter(gl.MAX_DRAW_BUFFERS), gl.getParameter(gl.MAX_COLOR_ATTACHMENTS));
    const body = 'void main() { ' + Array.from({ length: M }, (_, i) => `o[${i}] = at(layer + ${i});`).join(' ') + ' }';
    return [OCC_SEEN_FS, OCC_REACH_FS, OCC_PUT_FS].map(fs => fs.replace('vec4 o[1]', `vec4 o[${M}]`).replace('void main() { o[0] = at(layer); }', body));
  }
  function occInit() {
    try {
      [occ.seen, occ.reach, occ.put] = occSources().map(fs => program(L().VS, fs));
      occ.fbo = gl.createFramebuffer();
      for (let i = 0; i < 5; i++) { occ.a.push(gl.createTexture()); occ.b.push(gl.createTexture()); }
      occ.ok = true;
    } catch (e) { occ.ok = false; console.warn('chase clear air:', e.message); }
  }
  // the rain code under which media() returns nothing worth a step (half of it: its lumps at most x 2.6)
  function occRain(view) {
    const k = 3.12 * view.rain * view.density;
    if (!(k > 0)) return 2;
    return Math.max(1, (Math.log10(Math.pow(5e-4 * Math.pow(1.5, .9) / k, 1 / 1.9)) + 3) * 40 + 1) / 255;
  }
  function occUpdate(G, view) {
    if (!occ.ok) return;
    const rain = occRain(view), ins = head.insets || [], db = dsim.alive && dsim.box;
    const key = [rain, view.detail, view.density > 0, db ? dsim.box.join() : ''].join('/');
    const main = key + mixSt.atMain, nest = key + mixSt.atIns;
    const cx = (box[0] + box[2]) / 2, cy = (box[1] + box[3]) / 2;
    const unit = b => [(b[0] / 1000 - cx) * G.k, (b[1] / 1000 - cy) * G.k, (b[2] / 1000 - cx) * G.k, (b[3] / 1000 - cy) * G.k];
    const all = { G, rain, detail: view.detail, dust: db ? unit(db) : null };
    if (main !== occ.main) {
      occBuild(4, volTex, mixSt.dims || head, [-G.sx / 2, -G.sy / 2, G.sx / 2, G.sy / 2], G.sz, all);
      occ.main = main;
    }
    // (the dust moves on by itself between the nests' blends: never more than one of its steps behind.  Every other nest
    // on every other step then, half the work in a frame)
    const blended = nest !== occ.ins;
    ins.forEach((s, i) => {
      if (!blended && !(db && dsim.steps - occ.steps[i] >= (perf.slow ? 4 : 2))) return;
      occBuild(i, insTex[i], s, unit(s.box), s.ztop / 1000 * G.k, all);
      occ.steps[i] = dsim.steps - (blended ? i & 1 : 0);
    });
    if (ins.length) occ.ins = nest;
  }
  // The box's cell as a share of it, for the cloud's sub-grid shape: the finest this box has had.  A priority step to
  // fewer points must not resize the warp and its noise in one frame.
  let cellBox = null, cellN = null;
  function boxCell() {
    const n = [head.nx, head.ny, head.nz];
    cellN = cellBox && sameBox(cellBox, box) ? n.map((v, i) => Math.max(v, cellN[i])) : n;
    cellBox = box;
    return cellN.map(v => 1 / v);
  }
  function occBuild(slot, tex, n, b, top, all) {
    const { G } = all, B = OCC.B, bx = Math.ceil(n.nx / B), by = Math.ceil(n.ny / B);
    // (in whole draws of M layers, the ones over the top empty: Direct3D makes a program anew for every number of layers
    // it writes, and with fewer than the start had made ready the game stood still for 2 s)
    const bz = Math.ceil(n.nz / B / occ.M) * occ.M;
    const span = [b[2] - b[0], b[3] - b[1], top], dims = [n.nx, n.ny, n.nz], isMain = slot === 4;
    const cellKm = span[0] / n.nx / G.k, A = occ.a[slot], Bt = occ.b[slot];
    for (const t of [A, Bt]) { alloc3D(t, gl.RG8, bx, by, bz, gl.RG, gl.UNSIGNED_BYTE, null); }
    gl.disable(gl.BLEND); gl.bindVertexArray(vao);
    gl.bindFramebuffer(gl.FRAMEBUFFER, occ.fbo);
    const layers = (dst, nz, u) => {
      for (let k = 0; k < nz; k += occ.M) {
        const on = [];
        for (let i = 0; i < occ.M; i++) {
          const has = k + i < nz;
          gl.framebufferTextureLayer(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0 + i, has ? dst : null, 0, has ? k + i : 0);
          on.push(has ? gl.COLOR_ATTACHMENT0 + i : gl.NONE);
        }
        gl.drawBuffers(on);
        gl.uniform1i(u.layer, k); gl.drawArrays(gl.TRIANGLES, 0, 3);
      }
    };
    let u = occ.seen.u;
    gl.useProgram(occ.seen);
    // unbind first: these units may still hold the target of a later pass
    for (let i = 0; i < 3; i++) { gl.activeTexture(gl.TEXTURE0 + i); gl.bindTexture(gl.TEXTURE_3D, null); }
    gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_3D, tex); gl.uniform1i(u.v, 0);
    gl.uniform1i(u.dustTex, 1); gl.uniform1i(u.gnd, 2);
    // (the box: 2 voxels of the cubic read and the warp, which is told in the newest volume's cells (texel) and so is
    // more voxels of the finer grid a tier change is drawn on)
    const boxMargin = 2 + Math.ceil(0.825 * Math.max(1, n.nx * reachCell()[0], n.ny * reachCell()[1], n.nz * reachCell()[2]));
    gl.uniform1i(u.margin, isMain ? boxMargin : 1); gl.uniform1f(u.rainMin, all.rain);
    gl.uniform1i(u.dustOn, all.dust ? cellKm < 0.2 ? 2 : 1 : 0);
    if (all.dust) {
      gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_3D, dsim.tex[dsim.cur]);
      gl.activeTexture(gl.TEXTURE2); gl.bindTexture(gl.TEXTURE_2D, gndTex);
      gl.uniform4f(u.dustBox, ...all.dust); gl.uniform1f(u.gHi, gMap ? gMap.hi : 0);
      gl.uniform1i(u.hasG, head.ground ? 1 : 0); gl.uniform3f(u.size, G.sx, G.sy, G.sz);
    }
    gl.uniform3f(u.org, b[0], b[1], 0); gl.uniform3f(u.span, ...span); gl.uniform1f(u.toM, 1000 / G.k);
    gl.viewport(0, 0, bx, by);
    layers(A, bz, u);
    u = occ.reach.u;
    gl.useProgram(occ.reach);
    gl.activeTexture(gl.TEXTURE0); gl.uniform1i(u.v, 0);
    // the warp's reach in this grid's blocks: with the whole detail, and with what is left of it on this grid's cell
    const s = Math.max(0, Math.min(1, (cellKm - 0.12) / 0.23)), held = s * s * (3 - 2 * s);
    const main3 = reachCell().map((v, i) => v * [G.sx, G.sy, G.sz][i]);
    const blocks = k => main3.map((m, i) => isMain ? 0 : Math.ceil(0.825 * all.detail * k * m * dims[i] / span[i] / B - 1e-6));
    // (while its detail's box glides, a nest's middle is not known by its own sides)
    // (nor while its own scale comes in or goes: the box's warp reaches into it till then)
    const still = isMain || !n.own && (!detFrom[slot] || detFrom[slot].every((v, j) => Math.abs(v - n.box[j]) < 1e-6)) &&
      !(NEST_EASE && (n.ghost || easeFrom[slot] < 1));
    gl.uniform3i(u.core, ...blocks(still ? held : 1)); gl.uniform3i(u.rim, ...blocks(1));
    gl.uniform3f(u.blockUV, B / n.nx, B / n.ny, B / n.nz);
    for (const [mode, src, dst] of [[0, A, Bt], [1, Bt, A], [2, A, Bt], [3, Bt, A]]) {
      gl.bindTexture(gl.TEXTURE_3D, src); gl.uniform1i(u.mode, mode);
      layers(dst, bz, u);
    }
    u = occ.put.u;
    gl.useProgram(occ.put);
    gl.bindTexture(gl.TEXTURE_3D, A); gl.uniform1i(u.v, 0);
    gl.viewport(0, 0, n.nx, n.ny);
    gl.colorMask(false, false, true, true);
    layers(tex, n.nz, u);
    gl.colorMask(true, true, true, true);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
  }

  // the ground's height (m above the model's zero) at world x, y m: bilinear, the same as the cloud pass reads it
  function terrain(x, y) {
    if (!gMap || !box) return 0;
    const fx = ((x / 1000 - box[0]) / (box[2] - box[0])) * gMap.nx - 0.5, fy = ((y / 1000 - box[1]) / (box[3] - box[1])) * gMap.ny - 0.5;
    const nx = gMap.nx, ny = gMap.ny;
    if (!floatLinear) {
      const i = Math.round(fx), j = Math.round(fy);
      return i < 0 || j < 0 || i >= nx || j >= ny ? 0 : gMap.g16[j * nx + i];
    }
    const i0 = Math.max(0, Math.min(nx - 1, Math.floor(fx))), j0 = Math.max(0, Math.min(ny - 1, Math.floor(fy)));
    const i1 = Math.min(nx - 1, i0 + 1), j1 = Math.min(ny - 1, j0 + 1);
    const tx = Math.max(0, Math.min(1, fx - i0)), ty = Math.max(0, Math.min(1, fy - j0)), g = gMap.g16;
    return (g[j0 * nx + i0] * (1 - tx) + g[j0 * nx + i1] * tx) * (1 - ty) + (g[j1 * nx + i0] * (1 - tx) + g[j1 * nx + i1] * tx) * ty;
  }

  // the precipitation (g/kg) a few hundred metres up over world x, y m: the rain reaching the ground there
  function sample(x, y) {
    if (!volData || !head || head.channels !== 2) return 0;
    const i = Math.floor((x / 1000 - box[0]) / (box[2] - box[0]) * head.nx), j = Math.floor((y / 1000 - box[1]) / (box[3] - box[1]) * head.ny);
    if (i < 0 || j < 0 || i >= head.nx || j >= head.ny) return 0;
    let m = 0;
    for (const k of [1, 2]) {
      const c = volData[((k * head.ny + j) * head.nx + i) * 2 + 1];
      if (c) m = Math.max(m, Math.pow(10, (c - 1) / 40 - 3));
    }
    return m;
  }

  // radar/volume-driven hail intensity (0..1) from mid-level graupel/hail core (3.5..9.5 km) and low-level shaft
  function sampleHail(x, y) {
    if (!volData || !head || head.channels !== 2) return 0;
    const i = Math.floor((x / 1000 - box[0]) / (box[2] - box[0]) * head.nx), j = Math.floor((y / 1000 - box[1]) / (box[3] - box[1]) * head.ny);
    if (i < 0 || j < 0 || i >= head.nx || j >= head.ny) return 0;
    const low = sample(x, y);
    if (low < 0.25) return 0;
    const dz = head.ztop / head.nz;
    const k0 = Math.max(2, Math.floor(3500 / dz)), k1 = Math.min(head.nz - 1, Math.ceil(9500 / dz));
    let aloftMax = 0;
    for (let k = k0; k <= k1; k++) {
      const c = volData[((k * head.ny + j) * head.nx + i) * 2 + 1];
      if (c) aloftMax = Math.max(aloftMax, Math.pow(10, (c - 1) / 40 - 3));
    }
    const core = Math.max(aloftMax, low * 0.85);
    return core < 1.2 ? 0 : Math.min(1, (core - 1.2) / 3.8);
  }

  function cloudBase(x, y) {
    if (!volData || !head || head.channels !== 2) return null;
    const ci = Math.floor((x / 1000 - box[0]) / (box[2] - box[0]) * head.nx), cj = Math.floor((y / 1000 - box[1]) / (box[3] - box[1]) * head.ny);
    const dz = head.ztop / head.nz, c0 = Math.round((Math.log10(0.08) + 3) * 40 + 1);   // 0.08 g/kg
    let best = null;
    for (let j = cj - 2; j <= cj + 2; j++) for (let i = ci - 2; i <= ci + 2; i++) {
      if (i < 0 || j < 0 || i >= head.nx || j >= head.ny) continue;
      for (let k = 0; k < head.nz; k++) {
        if (volData[((k * head.ny + j) * head.nx + i) * 2] >= c0) { const z = (k + 0.5) * dz; if (best === null || z < best) best = z; break; }
      }
    }
    return best === null ? null : best - terrain(x, y);
  }

  // the cloud water (g/kg) of the newest volume at a world point (m); null outside the box or with no volume yet
  function cloudAt(x, y, z) {
    if (!volData || !head || head.channels !== 2) return null;
    const i = Math.floor((x / 1000 - box[0]) / (box[2] - box[0]) * head.nx), j = Math.floor((y / 1000 - box[1]) / (box[3] - box[1]) * head.ny);
    if (!(i >= 0 && j >= 0 && i < head.nx && j < head.ny)) return null;
    const k = Math.floor(z / head.ztop * head.nz);
    if (!(k >= 0 && k < head.nz)) return 0;
    const c = volData[((k * head.ny + j) * head.nx + i) * 2];
    return c ? Math.pow(10, (c - 1) / 40 - 3) : 0;
  }

  function geometry() {
    const sx = box[2] - box[0], sy = box[3] - box[1], k = 2 / Math.max(sx, sy);
    return { sx: sx * k, sy: sy * k, sz: (head ? head.ztop / 1000 : 18) * k, k, ex: 1 };
  }
  // world m -> the box's units
  function toBox(G, p) {
    const cx = (box[0] + box[2]) / 2, cy = (box[1] + box[3]) / 2;
    return [(p[0] / 1000 - cx) * G.k, (p[1] / 1000 - cy) * G.k, p[2] / 1000 * G.k];
  }

  // the light volumes: the newest volume's (lightB) when it comes in, and both ends of a blend under way when the sun
  // or the sliders change.  True when one was built (the blend's mix then runs again).
  function buildLight(G, sun, dens, rain, blending, wait) {      // (wait: a new volume's light in a later frame)
    const key = [airOn, skyOn, head.nx, head.ny, head.nz, ...sun.map(v => v.toFixed(3)), dens, rain, G.sx, G.sy, G.sz].join('/');
    if (key !== lightKey) {
      lightInto(lightB, volB, G, sun, dens, rain);
      if (blending) lightInto(lightA, volA, G, sun, dens, rain, mixSt.dimsA || head);
      lightKey = key; mixSt.lightB = loadSeq;
      return true;
    }
    if (mixSt.lightB !== loadSeq && !wait) {
      lightInto(lightB, volB, G, sun, dens, rain);
      mixSt.lightB = loadSeq;
      return true;
    }
    return false;
  }
  // dims: the grid (the box's); prog: lightProg, or farLightProg for a far tier
  let skyOn = 1;                                               // view.litSky
  let airOn = 1;                                               // view.dnRho: air density in the light volumes too
  function lightInto(dst, src, G, sun, dens, rain, dims = head, prog = lightProg) {
    const { nx, ny, nz } = dims;
    alloc3D(dst, gl.RGBA16F, nx, ny, nz, gl.RGBA, gl.HALF_FLOAT, null);
    gl.disable(gl.BLEND);
    gl.useProgram(prog); gl.bindVertexArray(vao);
    const u = prog.u;
    gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_3D, src); gl.uniform1i(u.vol, 0);
    gl.uniform3f(u.size, G.sx, G.sy, G.sz);
    gl.uniform3f(u.toKm, 1 / G.k, 1 / G.k, 1 / G.k);
    gl.uniform3f(u.sunDir, ...sun);
    gl.uniform3f(u.lres, nx, ny, nz);
    gl.uniform1f(u.density, dens); gl.uniform1f(u.rain, rain); gl.uniform1f(u.dnRho, airOn); gl.uniform1f(u.litSky, skyOn);
    u.isFloat = true;                              // (its layer uniform)
    drawLayers(u, dst, nx, ny, nz, lightFbo);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
  }

  // ---------------------------------------------------------------- roads and cars
  function setRoads(verts, origin) {
    gl.bindVertexArray(roads.vao);
    gl.bindBuffer(gl.ARRAY_BUFFER, roads.buf);
    gl.bufferData(gl.ARRAY_BUFFER, verts, gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 28, 0);
    gl.enableVertexAttribArray(1); gl.vertexAttribPointer(1, 2, gl.FLOAT, false, 28, 12);
    gl.enableVertexAttribArray(2); gl.vertexAttribPointer(2, 2, gl.FLOAT, false, 28, 20);
    gl.bindVertexArray(null);
    roads.n = verts.length / 7; roads.origin = origin;
  }

  // floats [0, n) of arr into the buffer bound to ARRAY_BUFFER, its store (o.cap bytes) grown (x1.25) only when too
  // small
  function upload(o, arr, n, usage) {
    const bytes = n * 4;
    if (bytes > (o.cap || 0)) { o.cap = Math.ceil(bytes * 1.25 / 4) * 4; gl.bufferData(gl.ARRAY_BUFFER, o.cap, usage); }
    if (n) gl.bufferSubData(gl.ARRAY_BUFFER, 0, arr, 0, n);
  }
  // the trees' instances (6 floats each), the first nearCount of them close enough for the detailed tree
  function visibleTrees(view,aspect) {
    if (!trees.source || !trees.total) return;
    const x=view.eye[0]-trees.origin[0], y=view.eye[1]-trees.origin[1];
    const dx=view.target[0]-view.eye[0],dy=view.target[1]-view.eye[1];
    const yaw=Math.atan2(dy,dx), pitch=Math.atan2(Math.abs(view.target[2]-view.eye[2]),Math.hypot(dx,dy));
    const angle=Math.atan(Math.tan(view.fov/2)*aspect)+pitch+.34, last=trees.prev;
    if(last && Math.hypot(last.x-x,last.y-y)<20 && Math.abs(yaw-last.yaw)<.14 && Math.abs(angle-last.angle)<.08) return;
    trees.prev={x,y,yaw,angle};
    const a=trees.source, v=trees.visible, ux=Math.cos(yaw),uy=Math.sin(yaw),cut=Math.cos(Math.min(Math.PI,angle));
    let n=0,near=0;
    for(let i=0;i<trees.total;i++){
      const j=i*6,rx=a[j]-x,ry=a[j+1]-y,rr=rx*rx+ry*ry;
      if(rr>22500 && rx*ux+ry*uy < cut*Math.sqrt(rr)) continue;
      for(let k=0;k<6;k++) v[n*6+k]=a[j+k];
      n++; if(i<trees.close) near++;
    }
    gl.bindBuffer(gl.ARRAY_BUFFER, trees.inst);
    upload(trees,v,n*6,gl.DYNAMIC_DRAW);
    trees.count=n; trees.nearCount=near;
  }
  function setTrees(inst, n, nearCount, origin) {
    gl.bindBuffer(gl.ARRAY_BUFFER, trees.inst);
    trees.source = inst; trees.total = n; trees.close = nearCount; trees.prev = null;
    if (!trees.visible || trees.visible.length<n*6) trees.visible=new Float32Array(n*6);
    trees.count = n; trees.nearCount = nearCount; trees.origin = origin;
  }
  // the debris (damage.js): n instances of 12 floats (x, y, z from origin m, angles, size m, colour)
  // look: n floats, what each looks like close by (nearMeshes; none given: all drawn as boxes)
  function setDebris(inst, n, origin, look) {
    debris.n = n; debris.origin = origin || [0, 0];
    if (!n) return;
    gl.bindBuffer(gl.ARRAY_BUFFER, debris.inst);
    if (n * 48 > (debris.cap || 0)) { debris.cap = Math.max(n * 48, inst.byteLength); gl.bufferData(gl.ARRAY_BUFFER, debris.cap, gl.STREAM_DRAW); }
    gl.bufferSubData(gl.ARRAY_BUFFER, 0, inst, 0, n * 12);
    debris.look = nearD.ok && look || null; debris.data = inst;
  }
  // the lamps' pools (lights.js): per lamp x, y, z (m from origin), radius m, r, g, b, intensity
  function setLamps(inst, origin) {
    gl.bindBuffer(gl.ARRAY_BUFFER, lamps.buf);
    upload(lamps, inst, inst.length, gl.DYNAMIC_DRAW);
    lamps.n = inst.length / 8; lamps.origin = origin;
  }
  // the power flashes now (lights.js, game.js: transformers blowing, downed lines arcing), called each frame before
  // frame(): up to 16 of { x, y, z (world m), I (brightness, flicker in), col [r, g, b] linear, r (ground light's
  // radius m) }.  Copied: the list may be the caller's, reused.
  function setPowerFlashes(list) {
    let n = 0;
    const S = pw.src, L = list ? Math.min(list.length, 64) : 0;
    for (let i = 0; i < L && n < PW_MAX; i++) {
      const f = list[i];
      if (!f || !(f.I > 0.002) || !Number.isFinite(f.x) || !Number.isFinite(f.y)) continue;
      const o = n * 8, c = f.col || PW_COL;
      S[o] = f.x; S[o + 1] = f.y; S[o + 2] = Number.isFinite(f.z) ? f.z : 9;
      S[o + 3] = Math.min(f.I, 4); S[o + 4] = c[0]; S[o + 5] = c[1]; S[o + 6] = c[2];
      S[o + 7] = f.r > 0 ? f.r : 120;
      pw.sp[n] = f.sp > 0 ? f.sp : 0.45;
      n++;
    }
    pw.n = n;
  }
  const PW_COL = [0.35, 0.85, 1.0];
  // the rain's extinction per km from its g/kg (RAIN_GLSL rainExt)
  const rainExtJS = (q) => 1.2 * q * Math.min(1, Math.pow(q / 1.5, 0.9));
  // the rain (g/kg) a few hundred metres up over world x, y m (sample(), without its allocation)
  function rainLow(x, y) {
    const i = Math.floor((x / 1000 - box[0]) / (box[2] - box[0]) * head.nx), j = Math.floor((y / 1000 - box[1]) / (box[3] - box[1]) * head.ny);
    if (i < 0 || j < 0 || i >= head.nx || j >= head.ny) return 0;
    const c = Math.max(volData[((head.ny + j) * head.nx + i) * 2 + 1], volData[((2 * head.ny + j) * head.nx + i) * 2 + 1]);
    return c ? Math.pow(10, (c - 1) / 40 - 3) : 0;
  }
  // this frame's power flashes: sorted, their transmittance from the eye, the cloud pass's uniforms (pw.P, C, D, m,
  // amb) and the glows' instances (pw.inst, ni).  dayK: subtler by day (washed out)
  function powerPrep(G, view, eye, W, H, dayK) {
    const n = pw.n;
    pw.amb[0] = pw.amb[1] = pw.amb[2] = 0; pw.m = 0; pw.ni = 0;
    if (!n) return;
    const S = pw.src, ex = view.eye[0], ey = view.eye[1], ez = view.eye[2];
    const cx = (box[0] + box[2]) / 2, cy = (box[1] + box[3]) / 2, k = G.k;
    const rainOK = !!(volData && head && head.channels === 2), rk = (view.rain || 0) * (view.density || 1);
    const hazeKm = view.haze > 0 ? view.haze : 180;
    const ez0 = Math.max(ez, terrain(ex, ey) + 2);
    for (let i = 0; i < n; i++) {
      const o = i * 8, fx = S[o], fy = S[o + 1], fz = S[o + 2];
      const dx = fx - ex, dy = fy - ey, dz = fz - ez;
      const dk = Math.sqrt(dx * dx + dy * dy + dz * dz) / 1000;
      pw.dk[i] = dk;
      // what is between: the haze, the rain near the ground (8 reads), the terrain (a soft line of sight, 6 reads)
      let tau = dk / hazeKm;
      if (rainOK && rk > 0 && dk > 0.05) {
        let q = 0;
        for (let s = 0; s < 8; s++) { const f = (s + 0.5) / 8; q += rainExtJS(rainLow(ex + dx * f, ey + dy * f)); }
        tau += q / 8 * dk * rk;
      }
      let clr = 1e9;
      if (dk > 0.2) {
        const fz0 = Math.max(fz, terrain(fx, fy) + 6);
        for (let s = 1; s <= 6; s++) {
          const f = s / 7, x = ex + dx * f, y = ey + dy * f;
          clr = Math.min(clr, ez0 + (fz0 - ez0) * f - terrain(x, y));
        }
      }
      pw.T[i] = Math.exp(-tau) * Math.max(0, Math.min(1, (clr + 4) / 8));
      pw.sc[i] = S[o + 3] / (1 + dk / 3);
      let j = i;
      while (j > 0 && pw.sc[pw.ord[j - 1]] < pw.sc[i]) { pw.ord[j] = pw.ord[j - 1]; j--; }
      pw.ord[j] = i;
    }
    const dayS = 1 - 0.65 * dayK;                                   // by day a third as strong
    const focal = H * 0.5 / Math.tan((view.fov || 1) / 2), P = pw.P, C = pw.C, D = pw.D, I4 = pw.inst;
    let ni = 0;
    for (let r = 0; r < n; r++) {
      const i = pw.ord[r], o = i * 8, I = S[o + 3], dk = pw.dk[i], T = pw.T[i];
      const bx = (S[o] / 1000 - cx) * k, by = (S[o + 1] / 1000 - cy) * k, bz = S[o + 2] / 1000 * k;
      const cr = S[o + 4], cg = S[o + 5], cb = S[o + 6];
      P[4 * r] = bx; P[4 * r + 1] = by; P[4 * r + 2] = bz; P[4 * r + 3] = S[o + 7];
      C[3 * r] = cr * I * dayS; C[3 * r + 1] = cg * I * dayS; C[3 * r + 2] = cb * I * dayS;
      // the light round the eye (as lightning.js's amb, a power flash far dimmer than a lightning flash): it lights
      // every cloud alike, so only a rare big one (reach past ~1.2 km) gives much; the others light round themselves
      const sp = pw.sp[i], a = I * 0.05 * dayS / (1 + (dk / 5) * (dk / 5)) * (sp > 1.2 ? 0.4 : 0.08);
      if (r < PW_SKY) pw.S[r] = sp;
      pw.amb[0] += cr * a; pw.amb[1] += cg * a; pw.amb[2] += cb * a;
      if (r < PW_SKY) {
        const vx = bx - eye[0], vy = by - eye[1], vz = bz - eye[2], vl = Math.hypot(vx, vy, vz) || 1;
        D[4 * r] = vx / vl; D[4 * r + 1] = vy / vl; D[4 * r + 2] = vz / vl;
        D[4 * r + 3] = 0.08 * Math.sqrt(T) / (1 + (dk / 6) * (dk / 6)) * (sp > 1.2 ? 1 : 0.5);
      }
      // its glow on the screen: a few metres of hot core, ~50-70 m of halo, never under a few pixels
      const amp = Math.min(1.5, I) * T;
      if (amp < 0.003 || !pw.prog) continue;
      const dm = Math.max(dk * 1000, 1);
      const rc = Math.max(H * 0.0022, 4 * focal / dm);
      const rh = Math.min(H * 0.7, Math.max(H * 0.03, 70 * (0.6 + 0.4 * Math.min(I, 1.5)) * focal / dm, rc * 3));
      const q = ni * 12;
      I4[q] = bx; I4[q + 1] = by; I4[q + 2] = bz; I4[q + 3] = dk * k;
      I4[q + 4] = rc; I4[q + 5] = rh; I4[q + 6] = 1 / (1 + dk / 10); I4[q + 7] = 0;
      I4[q + 8] = cr; I4[q + 9] = cg; I4[q + 10] = cb; I4[q + 11] = amp;
      ni++;
    }
    pw.m = Math.min(n, PW_SKY); pw.ni = ni;
  }
  // the glows over the finished picture (powerPrep's instances)
  function drawPower(VP, W, H, dayK) {
    if (!pw.ni || !pw.prog) return;
    const u = pw.prog.u;
    gl.useProgram(pw.prog); gl.bindVertexArray(pw.vao);
    gl.bindBuffer(gl.ARRAY_BUFFER, pw.buf);
    upload(pw, pw.inst, pw.ni * 12, gl.DYNAMIC_DRAW);
    gl.uniformMatrix4fv(u.VP, false, VP); gl.uniform2f(u.res, W, H); gl.uniform1f(u.dayK, dayK);
    gl.activeTexture(gl.TEXTURE7); gl.bindTexture(gl.TEXTURE_2D, gb.dist); gl.uniform1i(u.geoT, 7);
    gl.enable(gl.BLEND); gl.blendFunc(gl.ONE, gl.ONE);
    gl.drawArraysInstanced(gl.TRIANGLES, 0, 6, pw.ni);
    gl.disable(gl.BLEND);
    gl.bindVertexArray(null);
  }
  // the buildings (scenery.js): [{ id, ver, mesh }] chunks (or one Float32Array), 9 floats a vertex.  The same
  // origin: only the chunks whose ver changed uploaded again; a new one: the new set staged (bldPump, from the
  // frame) and drawn in place of the old once it is all up.
  function bldChunk() {
    const vao = gl.createVertexArray(), buf = gl.createBuffer();
    gl.bindVertexArray(vao); gl.bindBuffer(gl.ARRAY_BUFFER, buf);
    gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 36, 0);
    gl.enableVertexAttribArray(1); gl.vertexAttribPointer(1, 3, gl.FLOAT, false, 36, 12);
    gl.enableVertexAttribArray(2); gl.vertexAttribPointer(2, 3, gl.FLOAT, false, 36, 24);
    gl.bindVertexArray(null);
    return { vao, buf, n: 0, ver: -1, cap: 0 };
  }
  function bldUpload(g, mesh, ver) {
    gl.bindBuffer(gl.ARRAY_BUFFER, g.buf);
    upload(g, mesh, mesh.length, gl.DYNAMIC_DRAW);
    g.n = mesh.length / 9; g.ver = ver;
  }
  function bldFree(g) { gl.deleteVertexArray(g.vao); gl.deleteBuffer(g.buf); }
  function bldCount() { let n = 0; for (const g of blds.live.values()) n += g.n; blds.n = n; }
  function setBuildings(chunks, origin) {
    if (!gl) return;
    if (chunks instanceof Float32Array) chunks = [{ id: 'all', ver: ++blds.seq, mesh: chunks }];
    chunks = chunks || [];
    origin = origin || [0, 0];
    const same = blds.has && origin[0] === blds.origin[0] && origin[1] === blds.origin[1];
    if (same && !blds.stage) {
      const seen = new Set();
      for (const c of chunks) {
        seen.add(c.id);
        let g = blds.live.get(c.id);
        if (!g) blds.live.set(c.id, g = bldChunk());
        if (g.ver !== c.ver) bldUpload(g, c.mesh, c.ver);
      }
      for (const [id, g] of blds.live) if (!seen.has(id)) { bldFree(g); blds.live.delete(id); }
      bldCount();
      return;
    }
    // staged: what of an unfinished stage for the same origin is up already kept
    const prev = blds.stage, keep = prev && prev.origin[0] === origin[0] && prev.origin[1] === origin[1] ? prev.set : new Map();
    const S = { origin: origin.slice(), set: new Map(), queue: [], qi: 0 };
    for (const c of chunks) {
      const g = keep.get(c.id);
      if (g && g.ver === c.ver) S.set.set(c.id, g); else S.queue.push(c);
    }
    if (prev) for (const [id, g] of prev.set) if (S.set.get(id) !== g) bldFree(g);
    blds.stage = S;
  }
  // a staged set uploaded, at most BLD_FRAME_BYTES a frame; swapped in for the old once complete
  function bldPump() {
    const S = blds.stage;
    if (!S) return;
    let bytes = 0;
    while (S.qi < S.queue.length && bytes < BLD_FRAME_BYTES) {
      const c = S.queue[S.qi++];
      let g = S.set.get(c.id);
      if (!g) S.set.set(c.id, g = bldChunk());
      bldUpload(g, c.mesh, c.ver);
      bytes += c.mesh.byteLength;
    }
    if (S.qi < S.queue.length) return;
    for (const g of blds.live.values()) bldFree(g);
    blds.live = S.set; blds.origin = S.origin; blds.has = true; blds.stage = null;
    bldCount();
  }

  // a part's buffers let go (stations.js: a station or the route's ribbon rebuilt or out of range)
  function dropPart(data) {
    const b = partBufs.get(data);
    if (!b) return;
    gl.deleteVertexArray(b.vao); if (b.buf) gl.deleteBuffer(b.buf);
    partBufs.delete(data);
  }
  function meshBuffer(arr) {
    const v = gl.createVertexArray(), b = gl.createBuffer();
    gl.bindVertexArray(v); gl.bindBuffer(gl.ARRAY_BUFFER, b);
    gl.bufferData(gl.ARRAY_BUFFER, arr, gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 36, 0);
    gl.enableVertexAttribArray(1); gl.vertexAttribPointer(1, 3, gl.FLOAT, false, 36, 12);
    gl.enableVertexAttribArray(2); gl.vertexAttribPointer(2, 3, gl.FLOAT, false, 36, 24);
    gl.bindVertexArray(null);
    return { vao: v, buf: b, n: arr.length / 9 };
  }
  function decalBuffer(arr) {
    if (!arr || !arr.length) return null;
    const v = gl.createVertexArray(), b = gl.createBuffer();
    gl.bindVertexArray(v); gl.bindBuffer(gl.ARRAY_BUFFER, b);
    gl.bufferData(gl.ARRAY_BUFFER, arr, gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 32, 0);
    gl.enableVertexAttribArray(1); gl.vertexAttribPointer(1, 3, gl.FLOAT, false, 32, 12);
    gl.enableVertexAttribArray(2); gl.vertexAttribPointer(2, 2, gl.FLOAT, false, 32, 24);
    gl.bindVertexArray(null);
    return { vao: v, buf: b, n: arr.length / 8 };
  }
  function setCarDecal(key, img) {
    if (!gl) return;
    if (!img) {
      const old = decalTexs.get(key);
      if (old) { gl.deleteTexture(old); decalTexs.delete(key); }
      return;
    }
    let tex = decalTexs.get(key);
    if (!tex) { tex = gl.createTexture(); decalTexs.set(key, tex); }
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE, img);
    gl.generateMipmap(gl.TEXTURE_2D);
    texParams(gl.TEXTURE_2D, gl.LINEAR, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
  }
  function setDecal(img) { setCarDecal('me', img); }
  // a probe car's parts on the GPU (probes.js data): each part's vertices (position, normal: floats; colour and
  // class: bytes) and its triangles
  const probeBufs = new WeakMap();
  function probeBuffers(d) {
    let B = probeBufs.get(d);
    if (B) return B;
    B = {};
    for (const pt of d.parts) {
      const nv = pt.P.length / 3, ab = new ArrayBuffer(nv * 28), f = new Float32Array(ab), u8 = new Uint8Array(ab);
      for (let i = 0; i < nv; i++) {
        f.set([pt.P[3 * i], pt.P[3 * i + 1], pt.P[3 * i + 2], pt.N[3 * i], pt.N[3 * i + 1], pt.N[3 * i + 2]], i * 7);
        u8.set(pt.C.subarray(4 * i, 4 * i + 4), i * 28 + 24);
      }
      const v = gl.createVertexArray(), b = gl.createBuffer(), e = gl.createBuffer();
      gl.bindVertexArray(v);
      gl.bindBuffer(gl.ARRAY_BUFFER, b); gl.bufferData(gl.ARRAY_BUFFER, ab, gl.STATIC_DRAW);
      gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 28, 0);
      gl.enableVertexAttribArray(1); gl.vertexAttribPointer(1, 3, gl.FLOAT, false, 28, 12);
      gl.enableVertexAttribArray(2); gl.vertexAttribPointer(2, 4, gl.UNSIGNED_BYTE, true, 28, 24);
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, e); gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, pt.X, gl.STATIC_DRAW);
      gl.bindVertexArray(null);
      B[pt.key] = { vao: v, n: pt.X.length, part: pt };
    }
    if (d.decal && d.decal.X && d.decal.X.length) {
      const dc = d.decal, nv = dc.P.length / 3, f = new Float32Array(nv * 8);
      for (let i = 0; i < nv; i++) {
        f.set([dc.P[3 * i], dc.P[3 * i + 1], dc.P[3 * i + 2], dc.N[3 * i], dc.N[3 * i + 1], dc.N[3 * i + 2], dc.UV[2 * i], dc.UV[2 * i + 1]], i * 8);
      }
      const v = gl.createVertexArray(), b = gl.createBuffer(), e = gl.createBuffer();
      gl.bindVertexArray(v);
      gl.bindBuffer(gl.ARRAY_BUFFER, b); gl.bufferData(gl.ARRAY_BUFFER, f, gl.STATIC_DRAW);
      gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 32, 0);
      gl.enableVertexAttribArray(1); gl.vertexAttribPointer(1, 3, gl.FLOAT, false, 32, 12);
      gl.enableVertexAttribArray(2); gl.vertexAttribPointer(2, 2, gl.FLOAT, false, 32, 24);
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, e); gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, dc.X, gl.STATIC_DRAW);
      gl.bindVertexArray(null);
      B.decal = { vao: v, n: dc.X.length };
    }
    const em = new Float32Array(48);
    d.em.forEach((c, i) => { if (c) em.set(c, i * 3); });
    B.em = em;
    probeBufs.set(d, B);
    return B;
  }
  // rotation (column-major mat3, world) of the body's axes M turned by r (a body-axes 3x3: columns its x, y, z)
  const turned = (M, r) => {
    const col = v => [M[0][0] * v[0] + M[1][0] * v[1] + M[2][0] * v[2], M[0][1] * v[0] + M[1][1] * v[1] + M[2][1] * v[2], M[0][2] * v[0] + M[1][2] * v[1] + M[2][2] * v[2]];
    return new Float32Array([...col(r[0]), ...col(r[1]), ...col(r[2])]);
  };
  // a rotation about a unit axis (body axes) by a: its columns
  function axisRot(ax, a) {
    const [x, y, z] = ax, c = Math.cos(a), s = Math.sin(a), t = 1 - c;
    return [[t * x * x + c, t * x * y + s * z, t * x * z - s * y], [t * x * y - s * z, t * y * y + c, t * y * z + s * x], [t * x * z + s * y, t * y * z - s * x, t * z * z + c]];
  }
  const rmul = (a, b) => [0, 1, 2].map(j => [0, 1, 2].map(i => a[0][i] * b[j][0] + a[1][i] * b[j][1] + a[2][i] * b[j][2]));
  const atBody = (c, v) => [0, 1, 2].map(i => c.p[i] + c.M[0][i] * v[0] + c.M[1][i] * v[1] + c.M[2][i] * v[2]);
  // the probe cars in the list: their parts placed by the car's state (c.probe: lod, steer, lights, the relative
  // wind's yaw, the propeller's and the light bar's phase), the model's middle on the physics' centre of gravity
  function drawProbes(G, VP, eye, sun, s, cars) {
    let u = null;
    for (const c of cars) {
      if (c.hidden || !c.probe) continue;
      const S = CarPhys.SPECS[c.kind], d = Probes.get(c.kind, c.probe.lod) || Probes.get(c.kind, 1 - c.probe.lod);
      if (!d || !S) continue;
      if (!u) {
        gl.useProgram(carProg); u = carProg.u;
        carUniforms(u, VP, eye, sun, s);
        gl.disable(gl.CULL_FACE);
      }
      const B = probeBuffers(d), st = c.probe, off = [S.cgFront - S.model.hubF, 0, -S.cgH];
      const pc = c.color.map(v => v / 255);
      gl.uniform3fv(u.paint, new Float32Array([...pc, ...pc, ...(st.accent || [0.9, 0.6, 0.12])]));
      gl.uniform1fv(u.lit, st.lit); gl.uniform3fv(u.em, B.em); gl.uniform1f(u.glass, st.glass === false ? 0 : 1);
      gl.uniform3f(u.up, ...c.M[2]); gl.uniform1f(u.wr, d.wheelR || S.wheelR || 0.38);
      // (each part's pivot's height in the model, its origin on the ground: CAR_FS's height over the ground)
      const draw = (key, R, at) => {
        const b = B[key];
        if (!b) return;
        gl.uniform1f(u.pz, b.part.pivot[2]);
        gl.uniformMatrix3fv(u.R, false, R); gl.uniform3f(u.org, ...toBox(G, at));
        gl.bindVertexArray(b.vao); gl.drawElements(gl.TRIANGLES, b.n, gl.UNSIGNED_INT, 0);
      };
      const R0 = mat3(c.M), piv = k => B[k] ? B[k].part.pivot : [0, 0, 0], body = v => atBody(c, [v[0] + off[0], v[1] + off[1], v[2] + off[2]]);
      draw('body', R0, body([0, 0, 0]));
      const dTex = c.decal && !noDecals ? decalTexs.get(c.decal === true ? 'me' : c.decal) : null;
      if (dTex && B.decal && decalProg) {
        gl.useProgram(decalProg);
        const du = decalProg.u;
        gl.uniformMatrix4fv(du.VP, false, VP); gl.uniform3f(du.eye, ...eye); gl.uniform3f(du.sunDir, ...sun); gl.uniform1f(du.s, s);
        gl.uniformMatrix3fv(du.R, false, R0); gl.uniform3f(du.org, ...toBox(G, body([0, 0, 0])));
        gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, dTex); gl.uniform1i(du.tex, 0);
        gl.bindVertexArray(B.decal.vao); gl.drawElements(gl.TRIANGLES, B.decal.n, gl.UNSIGNED_INT, 0);
        gl.useProgram(carProg);
      }
      // the wheels on the physics' wheels (their suspension), steered and rolling
      const names = ['FL', 'FR', 'RL', 'RR'];
      c.wheels.forEach((w, i) => {
        const nm = names[i], at = w.c;
        draw('hub_' + nm, wheelMat(c.M, w.steer, 0), at);
        const sp = B['spin_' + nm];
        if (sp) {
          const dd = [0, 1, 2].map(k => sp.part.pivot[k] - piv('hub_' + nm)[k]);
          draw('spin_' + nm, wheelMat(c.M, w.steer, -w.spin), [at[0] + dd[0], at[1] + dd[1], at[2] + dd[2]]);
        }
      });
      // the steering wheel, ~2.5x the road wheels' turn
      if (B.steering) draw('steering', turned(c.M, axisRot(d.steerAxis, -2.5 * (st.steer || 0))), body(piv('steering')));
      // the anemometer: the vane into the wind over the car, the propeller turning in it
      if (B.vane) {
        const yr = axisRot([0, 0, 1], (st.vaneYaw || 0) - d.vaneYaw0), vp = piv('vane');
        draw('vane', turned(c.M, yr), body(vp));
        if (B.prop) {
          const pp = piv('prop'), rel = [pp[0] - vp[0], pp[1] - vp[1], pp[2] - vp[2]];
          const rr = [0, 1, 2].map(i => yr[0][i] * rel[0] + yr[1][i] * rel[1] + yr[2][i] * rel[2]);
          draw('prop', turned(c.M, rmul(yr, axisRot(d.propAxis, st.prop || 0))), body([vp[0] + rr[0], vp[1] + rr[1], vp[2] + rr[2]]));
        }
      }
    }
    if (u) { gl.useProgram(meshProg); gl.enable(gl.CULL_FACE); }
  }
  function carMeshes(kind, color, simple=false) {
    // (built again once the car's model has come in: carmesh.js)
    // (tagged with their classes and finishes for CAR_FS while there is carmProg to draw them)
    const key = `${kind}/${color.join(',')}/${!simple && CarMesh.ready && CarMesh.ready(kind) ? 'model' : 'code'}${carmProg ? '/t' : ''}`;
    if (!meshes.has(key)) {
      const m = CarMesh.build(CarPhys.SPECS[kind], kind, color, !!carmProg, simple);
      meshes.set(key, { body: meshBuffer(m.body), wheel: meshBuffer(m.wheel), decal: decalBuffer(m.decal), wheelVis: m.wheelVis || null });
    }
    return meshes.get(key);
  }

  function targets(w, h) {
    if (gb.w === w && gb.h === h) return;
    gb.w = w; gb.h = h;
    for (const [t, fmt, f, ty] of [[gb.col, gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE], [gb.dist, gl.R32F, gl.RED, gl.FLOAT], [gb.light, gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE]]) {
      gl.bindTexture(gl.TEXTURE_2D, t);
      gl.texImage2D(gl.TEXTURE_2D, 0, fmt, w, h, 0, f, ty, null);
      texParams(gl.TEXTURE_2D, gl.NEAREST, gl.CLAMP_TO_EDGE);
    }
    gl.bindRenderbuffer(gl.RENDERBUFFER, gb.depth);
    gl.renderbufferStorage(gl.RENDERBUFFER, gl.DEPTH_COMPONENT24, w, h);
    gl.bindFramebuffer(gl.FRAMEBUFFER, gb.fbo);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, gb.col, 0);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT1, gl.TEXTURE_2D, gb.dist, 0);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT2, gl.TEXTURE_2D, gb.light, 0);
    gl.framebufferRenderbuffer(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.RENDERBUFFER, gb.depth);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
  }

  // rotation (column-major mat3) from the body's axes M (rows: body x, y, z in world), times a local one
  const mat3 = (M) => new Float32Array([M[0][0], M[0][1], M[0][2], M[1][0], M[1][1], M[1][2], M[2][0], M[2][1], M[2][2]]);
  function wheelMat(M, steer, spin) {
    // body: x fwd, y left, z up; the wheel turns about z by steer, then spins about its axle (y)
    const cs = Math.cos(steer), ss = Math.sin(steer), cp = Math.cos(spin), sp = Math.sin(spin);
    const f = [M[0][0] * cs + M[1][0] * ss, M[0][1] * cs + M[1][1] * ss, M[0][2] * cs + M[1][2] * ss];
    const l = [-M[0][0] * ss + M[1][0] * cs, -M[0][1] * ss + M[1][1] * cs, -M[0][2] * ss + M[1][2] * cs];
    const u = M[2];
    const x = [f[0] * cp - u[0] * sp, f[1] * cp - u[1] * sp, f[2] * cp - u[2] * sp];
    const z = [f[0] * sp + u[0] * cp, f[1] * sp + u[1] * cp, f[2] * sp + u[2] * cp];
    return new Float32Array([...x, ...l, ...z]);
  }

  // where a wheel is drawn: the physics' wheel centre, or with a model car (vis: its wheels' places along and across
  // the body, m from the centre of gravity) there, at the physics' suspension height
  function wheelAt(c, w, vis) {
    if (!vis) return w.c;
    const M = c.M, d = [w.c[0] - c.p[0], w.c[1] - c.p[1], w.c[2] - c.p[2]];
    const bx = d[0] * M[0][0] + d[1] * M[0][1] + d[2] * M[0][2], by = d[0] * M[1][0] + d[1] * M[1][1] + d[2] * M[1][2];
    const bz = d[0] * M[2][0] + d[1] * M[2][1] + d[2] * M[2][2];
    const x = bx > 0 ? vis.xf : vis.xr, y = by > 0 ? vis.half : -vis.half;
    return [0, 1, 2].map(i => c.p[i] + M[0][i] * x + M[1][i] * y + M[2][i] * bz);
  }

  // the detailed map's picture (wimg: worldlink.js drawer's) into the geometry buffer, under the cars
  function mergeWorld(wimg, G, VP, eye, fov, gfx) {
    gl.useProgram(mergeProg); gl.bindVertexArray(vao);
    const u = mergeProg.u;
    gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, wimg.color); gl.uniform1i(u.wCol, 0);
    gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_2D, wimg.depth); gl.uniform1i(u.wDep, 1);
    gl.uniformMatrix4fv(u.invVP, false, L().invert(VP)); gl.uniformMatrix4fv(u.VP, false, VP);
    gl.uniform3f(u.eye, ...eye);
    gl.uniform1f(u.n, wimg.near); gl.uniform1f(u.f, wimg.far);
    gl.uniform1f(u.tanY, Math.tan(fov / 2)); gl.uniform1f(u.aspect, gb.w / gb.h);
    gl.uniform1f(u.mToBox, (wimg.scale || 1) * G.k / 1000);
    gl.uniform1f(u.aoOn, gfx ? 1 : 0);                 // the ambient occlusion: experimental graphics only
    gl.depthFunc(gl.ALWAYS);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    gl.depthFunc(gl.LESS);
  }

  let wildNow = null;                              // (the view, when it has view.wild: wild.js)
  const wildCtx = (view, G, VP, eye, W, H) => ({ gl, vao, gb, s: G.k / 1000, VP, eye, W, H, view, noise: noiseTex, clouds: wildClouds, dust: () => wildDust(view) });
  // the clouds as shown, for the smoke's order with them: the box (first) and its nests, their places in world m
  const wildClouds = () => (!head || !box ? [] : [{ tex: volTex, light: lightTex, box: box.map(v => v * 1000), top: head.ztop, cell: (box[2] - box[0]) * 1000 * boxCell()[0] },
    ...(head.insets || []).slice(0, 4).map((s, i) => ({ tex: insTex[i], box: drawnBox(s, i), top: s.ztop, cell: (s.box[2] - s.box[0]) / s.nx }))]);
  // and the tornado's dust, as cloudUniforms gives it to the cloud pass
  const wildDust = view => { const k = view.tdust === undefined ? 1 : view.tdust; return dsim.alive && dsim.box && k > 0 ? { tex: dsim.tex[dsim.cur], box: dsim.box, k: k * DS.EXT } : null; };
  function drawGeometry(G, VP, eye, sun, cars, wet, showTrees, wimg, fov, tw, lampK, gfx) {
    bldPump();
    // The tile renderer shares this context. Restore write masks before clearing geometry.
    gl.disable(gl.SCISSOR_TEST); gl.colorMask(true,true,true,true); gl.depthMask(true);
    gl.bindFramebuffer(gl.FRAMEBUFFER, gb.fbo);
    gl.drawBuffers([gl.COLOR_ATTACHMENT0, gl.COLOR_ATTACHMENT1, gl.COLOR_ATTACHMENT2]);
    gl.viewport(0, 0, gb.w, gb.h);
    gl.clearBufferfv(gl.COLOR, 0, [0, 0, 0, 0]); gl.clearBufferfv(gl.COLOR, 1, [0, 0, 0, 0]); gl.clearBufferfv(gl.COLOR, 2, [0, 0, 0, 0]);
    gl.clearBufferfv(gl.DEPTH, 0, [1]);
    gl.enable(gl.DEPTH_TEST); gl.disable(gl.BLEND); gl.depthMask(true);
    const s = G.k / 1000;
    // the detailed map in place of chase mode's own roads, trees and buildings
    if (wimg && mergeProg) { mergeWorld(wimg, G, VP, eye, fov, gfx); showTrees = false; }
    if (roads.n && !wimg) {
      gl.useProgram(roadProg);
      const u = roadProg.u;
      gl.uniformMatrix4fv(u.VP, false, VP);
      gl.uniform3f(u.org, ...toBox(G, [roads.origin[0], roads.origin[1], 0]));
      gl.uniform1f(u.s, s);
      gl.uniform3f(u.eye, ...eye); gl.uniform3f(u.sunDir, ...sun); gl.uniform1f(u.wet, wet);
      gl.uniform1f(u.gfx, gfx ? 1 : 0);                // the wet sheen and puddles: experimental graphics only
      gl.bindVertexArray(roads.vao);
      gl.drawArrays(gl.TRIANGLES, 0, roads.n);
    }
    if (trees.count && showTrees) {
      gl.useProgram(treeProg);
      const t = treeProg.u;
      gl.uniformMatrix4fv(t.VP, false, VP);
      gl.uniform3f(t.org, ...toBox(G, [trees.origin[0], trees.origin[1], 0]));
      gl.uniform1f(t.s, s); gl.uniform3f(t.eye, ...eye); gl.uniform3f(t.sunDir, ...sun);
      gl.uniform3f(t.uWind, tw ? tw.u : 0, tw ? tw.v : 0, tw ? tw.gust : 1);
      gl.uniform1f(t.uTime, performance.now() / 1000 % 3600);
      gl.bindVertexArray(trees.vao);
      gl.bindBuffer(gl.ARRAY_BUFFER, trees.inst);
      gl.vertexAttribPointer(3, 4, gl.FLOAT, false, 24, 0); gl.vertexAttribPointer(4, 2, gl.FLOAT, false, 24, 16);
      if (trees.nearCount) gl.drawArraysInstanced(gl.TRIANGLES, 0, trees.near, trees.nearCount);
      const nf = trees.count - trees.nearCount;
      if (nf > 0) {
        const o = trees.nearCount * 24;
        gl.vertexAttribPointer(3, 4, gl.FLOAT, false, 24, o); gl.vertexAttribPointer(4, 2, gl.FLOAT, false, 24, o + 16);
        gl.drawArraysInstanced(gl.TRIANGLES, trees.near, trees.far, nf);
      }
    }
    gl.useProgram(meshProg);
    const u = meshProg.u;
    gl.uniformMatrix4fv(u.VP, false, VP);
    gl.uniform3f(u.eye, ...eye); gl.uniform3f(u.sunDir, ...sun); gl.uniform1f(u.s, s);
    if (blds.n && !wimg) {
      gl.uniformMatrix3fv(u.R, false, I3);
      gl.uniform3f(u.org, ...toBox(G, [blds.origin[0], blds.origin[1], 0]));
      for (const g of blds.live.values()) if (g.n) { gl.bindVertexArray(g.vao); gl.drawArrays(gl.TRIANGLES, 0, g.n); }
    }
    // winter mode's snow and a fire's burnt ground, on all of it but the cars (wildfx.js)
    if (wildNow && window.WildFx) { WildFx.ground(wildCtx(wildNow, G, VP, eye, gb.w, gb.h)); gl.useProgram(meshProg); }
    else if (window.WildFx) WildFx.letGo(gl);
    gl.enable(gl.CULL_FACE);
    for (const c of cars) {
      if (c.hidden) continue;
      if (c.parts) {
        // a figure (walker.js): each part its own mesh, turned and placed
        for (const pt of c.parts) {
          let b = partBufs.get(pt.data);
          if (!b) { b = meshBuffer(pt.data); partBufs.set(pt.data, b); }
          gl.uniformMatrix3fv(u.R, false, mat3(pt.M));
          gl.uniform3f(u.org, ...toBox(G, pt.p));
          gl.bindVertexArray(b.vao); gl.drawArrays(gl.TRIANGLES, 0, b.n);
        }
        continue;
      }
      if (c.probe && carProg && (Probes.get(c.kind, c.probe.lod) || Probes.get(c.kind, 1 - c.probe.lod))) continue;
      const mk = c.probe ? ({ p_sedan: 'sedan', p_van: 'sedan' }[c.kind] || 'suv') : c.kind;
      const m = carMeshes(mk, c.color, c.simple);
      const R0 = mat3(c.M), org0 = toBox(G, c.p);
      // drawn by CAR_FS (carmProg): the car's look, its lights (a probe's own state, else head and tail lights on
      // at night and in heavy rain with the experimental look), its heights over the ground (body: from the centre
      // of gravity; the wheels: from their centres)
      const Sm = CarPhys.SPECS[mk] || {}, mu = carmProg ? carmProg.u : u;
      if (carmProg) {
        gl.useProgram(carmProg); carUniforms(mu, VP, eye, sun, s);
        const lightsOn = carLook.gfx && (carLook.nightK > 0.3 || carLook.rain > 0.35) ? 1 : 0;
        carmLit.fill(0); if (carLook.gfx) { carmLit[4] = carmLit[6] = lightsOn; }
        gl.uniform1fv(mu.lit, carLook.gfx && c.probe && c.probe.lit ? c.probe.lit : carmLit); gl.uniform3fv(mu.em, CARM_EM);
        gl.uniform1f(mu.glass, 1); gl.uniform3f(mu.up, ...c.M[2]); gl.uniform1f(mu.pz, Sm.cgH || 0.6); gl.uniform1f(mu.wr, Sm.wheelR || 0.35);
      }
      gl.uniformMatrix3fv(mu.R, false, R0);
      gl.uniform3f(mu.org, ...org0);
      gl.bindVertexArray(m.body.vao); gl.drawArrays(gl.TRIANGLES, 0, m.body.n);
      const dTex = c.decal && !noDecals ? decalTexs.get(c.decal === true ? 'me' : c.decal) : null;
      if (dTex && m.decal && decalProg) {
        gl.disable(gl.CULL_FACE);
        gl.useProgram(decalProg);
        const du = decalProg.u;
        gl.uniformMatrix4fv(du.VP, false, VP); gl.uniform3f(du.eye, ...eye); gl.uniform3f(du.sunDir, ...sun); gl.uniform1f(du.s, s);
        gl.uniformMatrix3fv(du.R, false, R0); gl.uniform3f(du.org, ...org0);
        gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, dTex); gl.uniform1i(du.tex, 0);
        gl.bindVertexArray(m.decal.vao); gl.drawArrays(gl.TRIANGLES, 0, m.decal.n);
        gl.useProgram(carmProg || meshProg);
        gl.enable(gl.CULL_FACE);
      }
      gl.bindVertexArray(m.wheel.vao);
      if (carmProg) gl.uniform1f(mu.pz, Sm.wheelR || 0.35);
      if (!c.tiny) for (const w of c.wheels) {
        gl.uniformMatrix3fv(mu.R, false, wheelMat(c.M, w.steer, -w.spin));
        gl.uniform3f(mu.org, ...toBox(G, wheelAt(c, w, m.wheelVis)));
        gl.drawArrays(gl.TRIANGLES, 0, m.wheel.n);
      }
      if (carmProg) gl.useProgram(meshProg);
    }
    if (carProg && window.Probes) drawProbes(G, VP, eye, sun, s, cars);
    // the debris in the air and on the ground
    if (debris.n) {
      gl.useProgram(debrisProg);
      gl.uniformMatrix4fv(debrisProg.u.VP, false, VP);
      gl.uniform3f(debrisProg.u.org, ...toBox(G, [debris.origin[0], debris.origin[1], 0]));
      gl.uniform1f(debrisProg.u.s, s); gl.uniform3f(debrisProg.u.eye, ...eye); gl.uniform3f(debrisProg.u.sunDir, ...sun);
      gl.uniform1f(debrisProg.u.big, debris.look ? nearBig(fov) : 0);
      gl.bindVertexArray(debris.vao);
      gl.drawArraysInstanced(gl.TRIANGLES, 0, debris.cube, debris.n);
      if (debris.look) nearDraw(G, VP, eye, sun, s, fov);      // (3.4.11) those large in the picture, in their real shapes
    }
    gdebDraw(G, VP, eye, sun, s, fov);
    gl.disable(gl.CULL_FACE);
    // the lamps' pools of light, at night, added into the light target over what is drawn
    if (lamps.n && lampK > 0.01) {
      gl.drawBuffers([gl.NONE, gl.NONE, gl.COLOR_ATTACHMENT2]);
      gl.useProgram(lampProg);
      gl.uniformMatrix4fv(lampProg.u.VP, false, VP);
      gl.uniform3f(lampProg.u.org, ...toBox(G, [lamps.origin[0], lamps.origin[1], 0]));
      gl.uniform1f(lampProg.u.s, s);
      gl.enable(gl.BLEND); gl.blendFunc(gl.ONE, gl.ONE); gl.depthMask(false); gl.depthFunc(gl.LEQUAL);
      gl.bindVertexArray(lamps.vao);
      gl.drawArraysInstanced(gl.TRIANGLES, 0, 6, lamps.n);
      gl.disable(gl.BLEND); gl.depthMask(true); gl.depthFunc(gl.LESS);
      gl.drawBuffers([gl.COLOR_ATTACHMENT0, gl.COLOR_ATTACHMENT1, gl.COLOR_ATTACHMENT2]);
    }
    gl.disable(gl.DEPTH_TEST);
    gl.bindVertexArray(null);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
  }

  // the box's map picture for a non-plain ground (fetched once per box and map)
  const bmap = { key: '', tex: null, ok: false, busy: false };
  function boxMap(base) {
    const src = base.startsWith('sat') ? 'sat' : 'osm', labels = base === 'satlabels' ? 1 : 0;
    const key = `${box.join(',')}/${src}/${labels}`;
    if (key !== bmap.key && !bmap.busy) {
      bmap.busy = true; bmap.key = key; bmap.ok = false;
      fetch(`/api/volume/ground?x0=${box[0]}&y0=${box[1]}&x1=${box[2]}&y1=${box[3]}&src=${src}&labels=${labels}&px=1536`,
            { headers: window.ChaseAuth ? window.ChaseAuth() : {} })
        .then(r => (r.ok ? r.blob() : Promise.reject(new Error(r.status)))).then(createImageBitmap).then(bmp => {
          if (!bmap.tex) bmap.tex = gl.createTexture();
          gl.bindTexture(gl.TEXTURE_2D, bmap.tex);
          gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, true);
          gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE, bmp);
          gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
          gl.generateMipmap(gl.TEXTURE_2D);
          texParams(gl.TEXTURE_2D, gl.LINEAR, gl.CLAMP_TO_EDGE);
          gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
          bmap.ok = true;
        }).catch(e => console.warn('chase ground map:', e)).finally(() => { bmap.busy = false; });
    }
    return bmap.ok && bmap.key === key ? bmap.tex : Land.coarse();
  }

  // flowO (FLOW_GLSL): the detail's offsets for a box about x, y km and dk km cells, from the model's time alone -- the
  // same on every page, whenever it was opened
  function flowOffsets(x, y, dk, t, dr) {
    const A = [[2, 1, -2], [-2, 2, -1], [1, 2, 2]].map(r => r.map(v => v / 3)), B = [[6, -2, -3], [3, 6, 2], [2, -3, 6]].map(r => r.map(v => v / 7));
    const o = [x - dr[0] * t / 1000, y - dr[1] * t / 1000, 0], z = [o[2], o[0], o[1]], w = [o[1], o[2], o[0]], m = (v, n) => v - n * Math.floor(v / n);
    const at = (M, v, per) => M.map(r => m((r[0] * v[0] + r[1] * v[1] + r[2] * v[2]) / per, 1)), TAU = 2 * Math.PI;
    return new Float32Array([].concat(at(A, z, 5 * dk), at(A, o, 7.6), at(B, o, 2.3), at(A, z, 0.71),
      [m(o[0] / (6.5 * dk), 1), m(o[1] / (6.5 * dk), 1), m(0.0085 * t / (75 * dk), 1)],
      w.map((v, i) => m(0.23 * v + [1, 3, 5][i], TAU)), z.map((v, i) => m(0.61 * v + [2, 0, 4][i], TAU))));
  }
  // the cloud pass's uniforms and textures (3.4.7's, as they were in frame()): for cloudProg, and on the temporal path
  // for its low-res march and its full-res surface pass (a uniform a program has not got is skipped: a null location)
  function cloudUniforms(p, view, G, VPc, eye, wimg, nt) {
    const u = p.u;
    gl.useProgram(p); gl.bindVertexArray(vao);
    gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_3D, volTex); gl.uniform1i(u.vol, 0);
    gl.activeTexture(gl.TEXTURE2); gl.bindTexture(gl.TEXTURE_2D, gndTex); gl.uniform1i(u.gnd, 2);
    gl.uniform1i(u.hasG, head.ground ? 1 : 0);
    if (u.gHi) gl.uniform1f(u.gHi, gMap ? gMap.hi / 1000 * G.k * 1.0001 + 1e-6 : 0);
    // the whole box's ground: the land cover painted, or the map picked (tiles.py ground(), like the 3-D view)
    const coarse = view.base === 'plain' ? Land.coarse() : boxMap(view.base);
    gl.activeTexture(gl.TEXTURE3); gl.bindTexture(gl.TEXTURE_2D, coarse); gl.uniform1i(u.mapTex, 3);
    gl.uniform1i(u.hasMap, coarse ? 1 : 0); gl.uniform1i(u.mapDark, view.base === 'osmdark' ? 1 : 0);
    const d = Land.detail();
    gl.activeTexture(gl.TEXTURE8); gl.bindTexture(gl.TEXTURE_2D, d ? d.tex : null); gl.uniform1i(u.mapTex2, 8);
    gl.uniform1i(u.hasMap2, d ? 1 : 0);
    if (d) {
      const cx = (box[0] + box[2]) / 2, cy = (box[1] + box[3]) / 2;
      gl.uniform4f(u.map2Box, (d.box[0] - cx) * G.k, (d.box[1] - cy) * G.k, (d.box[2] - cx) * G.k, (d.box[3] - cy) * G.k);
    }
    gl.uniformMatrix4fv(u.invVP, false, L().invert(VPc));
    gl.uniform3f(u.eye, ...eye);
    gl.uniform3f(u.size, G.sx, G.sy, G.sz);
    gl.uniform3f(u.toKm, 1 / G.k, 1 / G.k, 1 / G.k);
    gl.uniform3f(u.sunDir, ...view.sun);
    gl.uniform3f(u.litDir, ...litNow.dir); gl.uniform1f(u.litMoon, litNow.k);
    gl.uniform1f(u.density, view.density); gl.uniform1f(u.rain, view.rain);
    gl.uniform1f(u.relief, view.relief);
    gl.uniform1f(u.litSky, skyOn);
    if (u.sunK) { const a = Air.light(view.sun[2]); gl.uniform3fv(u.sunK, a.sun); gl.uniform3f(u.skyK, ...a.sky); gl.uniform1f(u.airGain, a.gain); gl.uniform3fv(u.hazeK, a.haze); gl.uniform3fv(u.airMS, Air.table); }
    if (u.swirl) swirlUniforms(u, view, G, shownT() || 0);
    if (u.nestLit) gl.uniform3f(u.nestLit, view.nestLit === undefined ? NEST_LIT : +view.nestLit, view.nl1 || 0.12, view.nl2 || 0.8);
    gl.uniform1f(u.litNear, view.litNear === undefined ? 1 : view.litNear);
    gl.uniform1f(u.litCubic, view.litCubic === undefined ? 1 : view.litCubic);
    gl.uniform1f(u.cloudContrast, view.contrast || 1); gl.uniform1f(u.toneExpo, view.toneExpo === undefined ? 1 : view.toneExpo);
    if (u.gfxOn) gl.uniform1f(u.gfxOn, view.gfx ? 1 : 0);
    if (u.gndA) gl.uniform1f(u.gndA, p === cloudProg && bl.cls ? 1 : 0);   // (BLOOM_OUT_FS: alpha 0 on the ground)
    if (u.stormTint) gl.uniform1f(u.stormTint, view.stormTint === undefined ? 1 : view.stormTint);
    gl.uniform1i(u.geoWins, wimg ? 1 : 0);
    // the storm's drift over the model's time (the detail carried with it)
    const ft = shownT();
    const ft0 = ft === null ? 0 : ft, dr = (head && head.drift) || [0, 0];
    gl.uniform1f(u.flowT, ft0 % 20);
    if (u.flowO) gl.uniform3fv(u.flowO, flowOffsets((box[0] + box[2]) / 2, (box[1] + box[3]) / 2, Math.max(0.05, (box[2] - box[0]) * boxCell()[0]), ft0, dr));
    gl.uniform2f(u.drift, dr[0], dr[1]);
    gl.uniform1f(u.bounce, view.bounce === undefined ? 1 : view.bounce);
    if (u.nestStep) gl.uniform1f(u.nestStep, view.nestStep === undefined ? 1 : view.nestStep);
    gl.uniform3f(u.texel, ...boxCell());
    // the nests
    const ins = head.insets || [], cx = (box[0] + box[2]) / 2, cy = (box[1] + box[3]) / 2;
    const B = new Float32Array(16), T = new Float32Array(4).fill(1);
    ins.forEach((s, i) => {
      const b = drawnBox(s, i);
      B.set([(b[0] / 1000 - cx) * G.k, (b[1] / 1000 - cy) * G.k, (b[2] / 1000 - cx) * G.k, (b[3] / 1000 - cy) * G.k], 4 * i);
      T[i] = s.ztop / 1000 * G.k;
    });
    for (let i = 0; i < 4; i++) { gl.activeTexture(gl.TEXTURE9 + i); gl.bindTexture(gl.TEXTURE_3D, i < ins.length ? insTex[i] : null); gl.uniform1i(u['ins' + i], 9 + i); }
    gl.uniform1i(u.insN, ins.length); gl.uniform4fv(u.insBox, B); gl.uniform1fv(u.insTop, T);
    const D = new Float32Array(16);
    detBoxes(ins).forEach((q, i) => D.set([(q[0] / 1000 - cx) * G.k, (q[1] / 1000 - cy) * G.k, (q[2] / 1000 - cx) * G.k, (q[3] / 1000 - cy) * G.k], 4 * i));
    gl.uniform4fv(u.detBox, D);
    if (u.winB) {
      const w = winBoxes(ins), W = q => { const a = new Float32Array(16); q.forEach((v, i) => a.set([(v[0] / 1000 - cx) * G.k, (v[1] / 1000 - cy) * G.k, (v[2] / 1000 - cx) * G.k, (v[3] / 1000 - cy) * G.k], 4 * i)); return a; };
      gl.uniform4fv(u.winA, W(w.a)); gl.uniform4fv(u.winB, W(w.b)); gl.uniform1f(u.winK, w.k);
    }
    if (u.detG0) {
      const E = new Float32Array(16), ez = detEase(ins);
      ins.forEach((s, i) => E.set([...detScale((s.box[2] - s.box[0]) / 1000 / s.nx), ez[i]], 4 * i));
      const bw = box[2] - box[0], bc = boxCell(), ce = cellEase(), was = cellFrom || bc, km = c => Math.max(0.05, bw * c[0]);
      gl.uniform3f(u.detG0, ...detScale(bw * (was[0] + (bc[0] - was[0]) * ce))); gl.uniform4fv(u.detG, E);
      const rk = ce < 0.5 ? km(was) : km(bc);
      gl.uniform4f(u.regrid, ce, km(was), Math.abs(2 * ce - 1), rk);
      gl.uniform3f(u.cellWas, ...was); gl.uniform3f(u.reachCell, ...reachCell());
      if (ce < 1) {
        const F = k => flowOffsets((box[0] + box[2]) / 2, (box[1] + box[3]) / 2, k, ft0, dr);
        gl.uniform3fv(u.flowW, F(km(was)).subarray(0, 3));
        const fo = F(km(bc)); fo.set(F(rk).subarray(12, 15), 12); gl.uniform3fv(u.flowO, fo);
      }
      gl.uniform1f(u.nestEase, view.nestEase === undefined ? NEST_EASE : view.nestEase);
    }
    // the far cloud's tiers (units 1 and 15: the cloud pass has nothing else there)
    if (u.farHas) {
      const FB = new Float32Array(8), FT = [1, 1], FC = [1, 1], has = [0, 0];
      farV.forEach((s, i) => {
        const on = !!(view.far && s.head);
        gl.activeTexture(i ? gl.TEXTURE15 : gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_3D, on ? s.tex : null);
        gl.uniform1i(u['farT' + i], i ? 15 : 1);
        if (!on) return;
        const fb = s.head.box;
        FB.set([(fb[0] / 1000 - cx) * G.k, (fb[1] / 1000 - cy) * G.k, (fb[2] / 1000 - cx) * G.k, (fb[3] / 1000 - cy) * G.k], 4 * i);
        FT[i] = s.head.ztop / 1000 * G.k; FC[i] = (fb[2] - fb[0]) / 1000 / s.head.nx; has[i] = 1;
      });
      gl.uniform2i(u.farHas, has[0], has[1]); gl.uniform4fv(u.farBox, FB);
      gl.uniform2f(u.farTop, FT[0], FT[1]); gl.uniform2f(u.farCell, FC[0], FC[1]);
    }
    gl.activeTexture(gl.TEXTURE4); gl.bindTexture(gl.TEXTURE_3D, noiseTex); gl.uniform1i(u.noiseTex, 4);
    // the tornado's dust (unit 14: free in the cloud pass): the simulated field (dustFrame) over its box
    if (u.dustOn) {
      const dk = view.tdust === undefined ? 1 : view.tdust;          // Settings -> Tornado dust (0: none)
      const on = dsim.alive && !!dsim.box && dk > 0;
      gl.activeTexture(gl.TEXTURE14); gl.bindTexture(gl.TEXTURE_3D, on ? dsim.tex[dsim.cur] : null); gl.uniform1i(u.dustTex, 14);
      gl.uniform1i(u.dustOn, on ? 1 : 0);
      if (on) {
        const b = dsim.box;
        gl.uniform4f(u.dustBox, (b[0] / 1000 - cx) * G.k, (b[1] / 1000 - cy) * G.k, (b[2] / 1000 - cx) * G.k, (b[3] / 1000 - cy) * G.k);
        gl.uniform1f(u.dustK, dk * DS.EXT);
        gl.uniform1f(u.dustT, ft0 % 20);
      }
    }
    gl.uniform1f(u.detail, view.detail);
    // the cloud's shape (density): each part 1 unless the view says 0
    for (const n of ['dnFloor', 'dnRho']) if (u[n]) gl.uniform1f(u[n], view[n] === undefined ? 1 : view[n]);
    if (u.dnT) gl.uniform4f(u.dnT, view.t0 || 1.25, view.t1 || 0.6, view.t2 || 0.48, view.t3 || 0.8);
    if (u.baseK) {
      const v = (k, d) => view[k] === undefined ? d : view[k];
      gl.uniform4f(u.baseK, v('b0', 0.28), 0, 0, BASE_TEX && v('baseTex', 1) ? 5.2 : 0);
    }
    gl.uniform1f(u.detailKm, Math.max(0.05, (box[2] - box[0]) * boxCell()[0]));
    if (u.frameSeed) gl.uniform1f(u.frameSeed, view.seed || 0);
    gl.uniform3f(u.kmOrigin, cx, cy, 0);
    gl.uniform1i(u.quality, view.quality);
    if (u.nearStep) {
      const v = (k, d) => view[k] === undefined ? d : view[k];
      gl.uniform4f(u.nearStep, v('n0', 0.04), v('n1', 0.008), v('n2', 1.25), v('n3', 3));
      gl.uniform3f(u.marchA, v('a0', 0.4), v('a1', 2), v('a2', 3));
      gl.uniform4f(u.marchK, v('m0', 0.4), v('m1', 0.4), v('m2', 0.02), v('m3', 0.015));
      gl.uniform4f(u.marchJ, v('j0', 0.3), v('j1', 0), v('j2', 2), v('j3', 1.8));
    }
    gl.activeTexture(gl.TEXTURE5); gl.bindTexture(gl.TEXTURE_3D, lightTex); gl.uniform1i(u.lightTex, 5);
    gl.uniform1i(u.useLight, 1);
    gl.uniform1f(u.hazeKm, view.haze);
    if (u.dustHaze) gl.uniform1f(u.dustHaze, view.dustHaze || 0);
    if (u.snowG) gl.uniform1f(u.snowG, view.wild ? view.wild.snow || 0 : 0);
    gl.activeTexture(gl.TEXTURE6); gl.bindTexture(gl.TEXTURE_2D, gb.col); gl.uniform1i(u.geoA, 6);
    gl.activeTexture(gl.TEXTURE7); gl.bindTexture(gl.TEXTURE_2D, gb.dist); gl.uniform1i(u.geoT, 7);
    gl.uniform1i(u.hasGeo, 1);
    // night, lightning, headlights, the lamps (unit 13: free in the cloud pass)
    if (u.dayK) {
      gl.uniform1f(u.dayK, nt.dayK); gl.uniform1f(u.expo, nt.expo); gl.uniform1f(u.moonK, nt.moonK); gl.uniform1f(u.lampK, nt.lampK);
      gl.uniform3f(u.moonDir, ...nt.moonDir);
      // the towns' glow; the stars (drawStars after this pass: made the first time the sky darkens)
      if (nt.dayK < 0.95) starsMake();
      gl.uniform1f(u.glowZ, nt.glowZ || 0); gl.uniform1fv(u.glowA, nt.glowA || NO_GLOW);
      const fl = view.flash, pa = pw.amb, fa = fl && fl.amb;
      if (fl && fl.I > 0) { const fp = toBox(G, fl.p); gl.uniform4f(u.flashP, fp[0], fp[1], fp[2], fl.I); }
      else gl.uniform4f(u.flashP, 0, 0, 0, 0);
      const f2 = fl && fl.I2 > 0 ? toBox(G, fl.p2) : null;
      if (u.flashP2) gl.uniform4f(u.flashP2, f2 ? f2[0] : 0, f2 ? f2[1] : 0, f2 ? f2[2] : 0, f2 ? fl.I2 : 0);
      gl.uniform3f(u.flashL, fa ? fa[0] : 0, fa ? fa[1] : 0, fa ? fa[2] : 0);
      gl.uniform1f(u.flashSoft, view.flashSoft === undefined ? 16 : view.flashSoft);
      gl.uniform3f(u.flashC, (fa ? fa[0] : 0) + pa[0], (fa ? fa[1] : 0) + pa[1], (fa ? fa[2] : 0) + pa[2]);
      // the power flashes (powerPrep): uploaded only while there are some, and once more to clear them
      // (the low-res march has no ground, so no pwN: its pwM alone lights the cloud)
      if ((u.pwN || u.pwM) && (pw.n || p.pwSet)) {
        gl.uniform1i(u.pwN, pw.n); gl.uniform1i(u.pwM, pw.m);
        if (pw.n) {
          gl.uniform4fv(u.pwP, pw.P, 0, pw.n * 4); gl.uniform3fv(u.pwC, pw.C, 0, pw.n * 3);
          if (u.pwD) gl.uniform4fv(u.pwD, pw.D, 0, pw.m * 4);
          if (u.pwS && pw.m) gl.uniform1fv(u.pwS, pw.S, 0, pw.m);
        }
        pw.set = pw.n; p.pwSet = pw.n;              // (each program keeps its own uniforms)
      }
      const hs = (view.heads || []).slice(0, 4), HP = new Float32Array(16), HD = new Float32Array(12);
      hs.forEach((h, i) => { HP.set([...toBox(G, h.p), h.on], 4 * i); HD.set(h.d, 3 * i); });
      gl.uniform4fv(u.headP, HP); gl.uniform3fv(u.headD, HD); gl.uniform1i(u.headN, hs.length);
      gl.activeTexture(gl.TEXTURE13); gl.bindTexture(gl.TEXTURE_2D, gb.light); gl.uniform1i(u.geoE, 13);
    }
  }

  // ---------------------------------------------------------------- 3.4.8 temporal clouds (the frame's side)
  // cloudtemporal.js (CloudTemporal: the plan, the targets, the resolve) and cloudmotion.js (CloudMotion: the cloud's own
  // motion between frames) drive the split cloud pass (cloudLoSource / surfaceSource).  Either missing, a shader hook
  // missing, a compile error or an error during a frame: the 3.4.7 pass (cloudProg), as with view.temporal 'off'.
  // tc: ok (usable), why (not), ctx / state (CloudTemporal's), lo / surf (the programs), n (frames), prev (last temporal
  // frame's camera, volume and mix bookkeeping, for the resets and the motion), q (the split timer queries), stats.
  const tc = { ok: false, why: 'not initialised', ctx: null, state: null, lo: null, surf: null, n: 0, last: -2, req: null,
               prev: null, q: null, cloudMs: 0, resolveMs: 0, resets: 0, reasons: [], stats: null,
               nestAge: [0, 0, 0, 0], nestOld: [null, null, null, null], flashK: 0, pwN: 0 };
  const TC_GAP_MS = 500;            // ms between temporal frames (and 4x the usual): a hidden tab, a stall
  const TC_FOV = 0.10;              // a fov step this large in a frame (a cut, not the eased zoom: prevVP reprojects that)
  // (fix round 3) init only checks what is cheap: the programs (two cloud-sized ones here, cloudtemporal.js's resolve and
  // stats) are compiled the first time a frame asks for a temporal mode (never with it Off), in the background where
  // KHR_parallel_shader_compile is there (tcCompile polls once a frame; the 3.4.7 pass draws meanwhile, stats reason
  // 'compiling'), else at once on that first frame (a one-time stall).  tc.ready: all of them linked
  function tcInit() {
    try {
      if (typeof CloudTemporal === 'undefined' || !CloudTemporal || typeof CloudTemporal.create !== 'function') { tc.why = 'cloudtemporal.js not loaded'; return; }
      if (typeof CloudMotion === 'undefined') console.warn('chase temporal clouds: cloudmotion.js not loaded; the cloud\'s own motion is not reprojected');
      const units = gl.getParameter(gl.MAX_TEXTURE_IMAGE_UNITS);
      if (!(units >= 16)) { tc.why = `${units} texture units`; return; }
      tc.ok = true; tc.ready = false; tc.job = null; tc.why = 'not compiled';
      cv.addEventListener('webglcontextlost', () => { tc.req = 'context'; tc.prev = null; });
    } catch (e) {
      tc.ok = false; tc.lo = tc.surf = null; tc.why = String(e && e.message || e).slice(0, 200);
      console.warn('chase temporal clouds off:', tc.why);
    }
  }
  // a program's compile and link started, no status asked (the driver may do it in the background)
  function programStart(vs, fs) {
    const p = gl.createProgram(), sh = [[gl.VERTEX_SHADER, vs], [gl.FRAGMENT_SHADER, fs]].map(([t, src]) => {
      const s = gl.createShader(t); gl.shaderSource(s, src); gl.compileShader(s); gl.attachShader(p, s); return s;
    });
    gl.linkProgram(p);
    return { p, sh };
  }
  // ... and once done: its status (an error: the shaders' logs) and its uniforms, as program() makes them
  // (3.4.10) Temporal clouds saved on (init's hint): their compiles start before the main program's, so the driver works on
  // them side by side.  init's own preparation at its end waits for them.  Never with Off
  function hintedPrograms(o) {
    if (o && o.temporal && o.temporal !== 'off' && tc.ok) tcCompile(false);
  }
  function programFinish(h) {
    const p = h.p;
    if (!gl.getProgramParameter(p, gl.LINK_STATUS)) {
      const log = h.sh.map(s => gl.getShaderParameter(s, gl.COMPILE_STATUS) ? '' : gl.getShaderInfoLog(s)).join('') || gl.getProgramInfoLog(p);
      throw new Error(log || 'link failed');
    }
    p.u = {};
    const n = gl.getProgramParameter(p, gl.ACTIVE_UNIFORMS);
    for (let i = 0; i < n; i++) { const a = gl.getActiveUniform(p, i); const nm = a.name.replace(/\[0\]$/, ''); p.u[nm] = gl.getUniformLocation(p, a.name); }
    return p;
  }
  // one step of the lazy compile (called by tcWants on a frame that asks for a temporal mode): true when ready
  function tcCompile(force) {
    if (tc.ready || tc.linked) return true;
    const CT = CloudTemporal;
    try {
      if (!tc.job) {
        const ls = cloudLoSource(), ss = ls && surfaceSource();
        if (!ls || !ss) throw new Error('cloud shader hooks not found');
        const ext = gl.getExtension('KHR_parallel_shader_compile');
        tc.job = { ext, lo: programStart(L().VS, ls), surf: programStart(L().VS, ss),
                   ctx: !force && typeof CT.createAsync === 'function' ? CT.createAsync(gl) : null, t0: performance.now() };
        tc.why = 'compiling';
      }
      const j = tc.job, ext = j.ext;
      if (!force && ext && !(gl.getProgramParameter(j.lo.p, ext.COMPLETION_STATUS_KHR) && gl.getProgramParameter(j.surf.p, ext.COMPLETION_STATUS_KHR))) return false;
      let ctx = j.ctx ? j.ctx.poll() : CT.create(gl);
      // (force: waited for, up to 60 s of the wall clock)
      if (force && !ctx) { for (const t0 = Date.now(); !(ctx = j.ctx.poll()) && Date.now() - t0 < 60000;); ctx = ctx || CT.create(gl); }
      if (!ctx) return false;                        // (cloudtemporal.js's still compiling)
      if (ctx.supported === false) throw new Error(ctx.reason || 'unsupported');
      tc.lo = programFinish(j.lo); tc.surf = programFinish(j.surf);
      for (const h of [j.lo, j.surf]) for (const s of h.sh) gl.deleteShader(s);
      tc.ctx = ctx; tc.state = CT.createState ? CT.createState() : {};
      tc.linked = true; tc.why = 'preparing'; tc.job = null; tc.prepN = 0;
      console.info(`chase temporal clouds: programs linked in ${Math.round(performance.now() - j.t0)} ms${ext ? ' (parallel compile)' : ''}`);
      return true;
    } catch (e) {
      const j = tc.job;
      tc.job = null; tc.ok = false; tc.linked = false; tc.lo = tc.surf = null; tc.why = String(e && e.message || e).slice(0, 200);
      if (j) for (const h of [j.lo, j.surf]) if (h) { gl.deleteProgram(h.p); for (const s of h.sh) gl.deleteShader(s); }
      console.warn('chase temporal clouds off:', tc.why);
      return false;
    }
  }
  // an error during a frame: off for good (this page), the 3.4.7 pass from now on
  // (fix round 4) ANGLE (D3D11) makes a program's real executables at its first draw, keyed on the target's layout, so
  // COMPLETION_STATUS does not cover them (a 16.5 s first temporal frame measured): each program drawn once, before
  // the path is used, into the target formats the frames use -- the low-res march into the RGBA16F x2 MRT, the
  // resolve into its history targets, the surface pass into an RGBA8 target (the bloom's) and the canvas -- at 8 x 8
  // (the canvas: one scissored pixel, cleared again), every sampler on its own unit with a 1-texel texture of its type.
  // The cloud shaders' loops all have constant bounds, so their zero uniforms cost nothing.  tc.warm: {ms, where}
  const TC_WARM = 8, TC_PREP_FRAMES = 2;    // (frames shown with reason 'preparing' before a mid-session warm-up's pause)
  function tcDummies() {
    const t2 = gl.createTexture(), t3 = gl.createTexture(), tcu = gl.createTexture(), rt = gl.createTexture(), fbo = gl.createFramebuffer();
    const px = new Uint8Array([0, 0, 0, 0]);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, t2); gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, 1, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE, px);
    texParams(gl.TEXTURE_2D, gl.NEAREST, gl.CLAMP_TO_EDGE);
    gl.bindTexture(gl.TEXTURE_3D, t3); gl.texImage3D(gl.TEXTURE_3D, 0, gl.RGBA8, 1, 1, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE, px);
    gl.texParameteri(gl.TEXTURE_3D, gl.TEXTURE_MIN_FILTER, gl.NEAREST); gl.texParameteri(gl.TEXTURE_3D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
    gl.bindTexture(gl.TEXTURE_CUBE_MAP, tcu);
    for (let f = 0; f < 6; f++) gl.texImage2D(gl.TEXTURE_CUBE_MAP_POSITIVE_X + f, 0, gl.RGBA8, 1, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE, px);
    gl.texParameteri(gl.TEXTURE_CUBE_MAP, gl.TEXTURE_MIN_FILTER, gl.NEAREST); gl.texParameteri(gl.TEXTURE_CUBE_MAP, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
    gl.bindTexture(gl.TEXTURE_2D, rt); gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, TC_WARM, TC_WARM, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
    texParams(gl.TEXTURE_2D, gl.NEAREST, gl.CLAMP_TO_EDGE);
    gl.bindFramebuffer(gl.FRAMEBUFFER, fbo); gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, rt, 0);
    gl.bindTexture(gl.TEXTURE_2D, null); gl.bindTexture(gl.TEXTURE_3D, null); gl.bindTexture(gl.TEXTURE_CUBE_MAP, null);
    return { t2, t3, tcu, rt, fbo, units: 0 };
  }
  // every sampler of p on a unit of its own (0, 1, ...), a dummy of the sampler's type bound there
  function tcBindDummies(p, d) {
    gl.useProgram(p);
    const n = gl.getProgramParameter(p, gl.ACTIVE_UNIFORMS);
    let unit = 0;
    for (let i = 0; i < n; i++) {
      const a = gl.getActiveUniform(p, i);
      if (!a) continue;
      const tgt = a.type === gl.SAMPLER_3D ? gl.TEXTURE_3D : a.type === gl.SAMPLER_CUBE ? gl.TEXTURE_CUBE_MAP : a.type === gl.SAMPLER_2D ? gl.TEXTURE_2D : 0;
      if (!tgt) continue;
      const loc = gl.getUniformLocation(p, a.name), units = [];
      for (let k = 0; k < (a.size || 1); k++, unit++) {
        gl.activeTexture(gl.TEXTURE0 + unit);
        gl.bindTexture(tgt, tgt === gl.TEXTURE_3D ? d.t3 : tgt === gl.TEXTURE_CUBE_MAP ? d.tcu : d.t2);
        units.push(unit);
      }
      if (units.length > 1) gl.uniform1iv(loc, units); else gl.uniform1i(loc, units[0]);
    }
    d.units = Math.max(d.units, unit);
  }
  function tcWarm(where) {
    const t0 = performance.now(), ctx = tc.ctx, S = TC_WARM;
    let d = null;
    const cc = gl.getParameter(gl.COLOR_CLEAR_VALUE);
    try {
      ctx.frameTargets(S, S, S, S);
      if (ctx.supported === false || !ctx.loFbo) throw new Error('temporal targets: ' + (ctx.reason || 'not made'));
      d = tcDummies();
      gl.disable(gl.BLEND); gl.disable(gl.DEPTH_TEST); gl.disable(gl.CULL_FACE); gl.disable(gl.SCISSOR_TEST);
      // the low-res march: its MRT (RGBA16F x 2)
      gl.bindFramebuffer(gl.FRAMEBUFFER, ctx.loFbo);
      gl.drawBuffers([gl.NONE, gl.COLOR_ATTACHMENT1, gl.COLOR_ATTACHMENT2]);
      gl.viewport(0, 0, S, S);
      tcBindDummies(tc.lo, d);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
      // the resolve: its own targets, as frameTargets made them (a reset: no history read)
      const I = new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);
      const out = ctx.resolve({ cur0: tcLoTex(ctx, 0), cur1: tcLoTex(ctx, 1), gbDist: d.t2, VP: I, prevVP: I, invVP: I,
        eye: [0, 0, 1], prevEye: [0, 0, 1], W: S, H: S, lw: S, lh: S, jitter: [0, 0], plan: { reset: true }, kPerM: 1e-3,
        debug: 'off', diag: false, reactive: null, motion: null }) || {};
      if (!out.col) throw new Error('the warm-up resolve gave no picture');
      // the surface pass: into RGBA8 (the bloom's target, gfx on) and the canvas (gfx off)
      gl.bindFramebuffer(gl.FRAMEBUFFER, d.fbo);
      gl.viewport(0, 0, S, S);
      tcBindDummies(tc.surf, d);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      gl.viewport(0, 0, 1, 1);
      gl.enable(gl.SCISSOR_TEST); gl.scissor(0, 0, 1, 1);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
      gl.clearColor(0, 0, 0, 0); gl.clear(gl.COLOR_BUFFER_BIT);   // (the pixel: the next frame draws the whole canvas)
      gl.disable(gl.SCISSOR_TEST);
      gl.finish();                                   // (the executables made before this returns)
      tc.warm = { ms: Math.round(performance.now() - t0), where };
      tc.linked = false; tc.ready = true; tc.why = '';
      console.info(`chase temporal clouds: warm-up (${where}) ${tc.warm.ms} ms`);
      return true;
    } catch (e) {
      gl.disable(gl.SCISSOR_TEST);
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      tc.linked = false;
      tcDisable(e);
      return false;
    } finally {
      if (cc) gl.clearColor(cc[0], cc[1], cc[2], cc[3]);
      if (d) {
        for (let u = 0; u < Math.max(d.units, 16); u++) {
          gl.activeTexture(gl.TEXTURE0 + u);
          gl.bindTexture(gl.TEXTURE_2D, null); gl.bindTexture(gl.TEXTURE_3D, null); gl.bindTexture(gl.TEXTURE_CUBE_MAP, null);
        }
        gl.activeTexture(gl.TEXTURE0);
        gl.deleteFramebuffer(d.fbo); [d.t2, d.t3, d.tcu, d.rt].forEach(t => gl.deleteTexture(t));
      }
      gl.useProgram(null);
    }
  }
  // the whole preparation at once (init with the setting saved on): compile and link (in parallel where the driver
  // can), then the warm-up
  function tcPrepareNow(where) {
    const t0 = performance.now();
    if (tcCompile(true) && !tc.ready) tcWarm(where);
    if (tc.warm) tc.warm.total = Math.round(performance.now() - t0);
  }
  function tcDisable(e) {
    tc.ok = false; tc.why = String(e && e.message || e).slice(0, 200); tc.prev = null; perf.hold = false; tc.stats = null;
    console.warn('chase temporal clouds off:', e);
    tcRelease(true);
  }
  // the targets' GPU memory given back (Off for a while, or off for good: all of ctx); made again when next wanted
  function tcRelease(all) {
    const ctx = tc.ctx;
    if (!ctx) return;
    try {
      if (!all && typeof ctx.release === 'function') ctx.release();
      else { if (typeof ctx.dispose === 'function') ctx.dispose(); tc.ctx = null; }
    } catch (e) { tc.ctx = null; console.warn('chase temporal clouds: release', e); }
    tc.held = false;
  }
  const TC_RELEASE_FRAMES = 120;    // frames Off before the targets are given back (a photo's single Off frame keeps them)
  function tcWants(view) {
    if (!mainReady() && tc.ready && (!view.temporal || view.temporal === 'off')) { tc.offFor = 0; return tc.modeOn || 'balanced'; }   // (3.4.11)
    if (tc.ok && view.temporal && view.temporal !== 'off') {
      tc.offFor = 0;
      if (tc.ready) return tc.modeOn = String(view.temporal);
      // (mid-session: compiled in the background (reason 'compiling'), then TC_PREP_FRAMES frames with reason
      // 'preparing' -- the HUD warns of the pause -- then the warm-up, the one-time pause, and this frame temporal)
      if (tcCompile(false) && tc.linked && ++tc.prepN > TC_PREP_FRAMES && tcWarm('session')) return String(view.temporal);
      perf.hold = false; tc.stats = null;            // (the 3.4.7 pass meanwhile)
      return null;
    }
    perf.hold = false; tc.stats = null;
    if (tc.held && ++tc.offFor >= TC_RELEASE_FRAMES) { tcRelease(false); tc.prev = null; }
    return null;
  }
  // the split GPU timing: the last pair read when ready (never waiting), and whether this frame takes a new pair
  function tcTiming(view, mode, ext) {
    tc.n++;
    const q = tc.q;
    if (q && perf.dis) q.bad = true;               // (reading the flag clears it, and the result may come frames later)
    if (q && ext) {
      if (gl.getQueryParameter(q.b, gl.QUERY_RESULT_AVAILABLE) && gl.getQueryParameter(q.a, gl.QUERY_RESULT_AVAILABLE)) {
        if (!q.bad) {
          const a = gl.getQueryParameter(q.a, gl.QUERY_RESULT) / 1e6, b = gl.getQueryParameter(q.b, gl.QUERY_RESULT) / 1e6;
          if (a > 0 && a < 500) tc.cloudMs = tc.cloudMs ? 0.7 * tc.cloudMs + 0.3 * a : a;
          if (b > 0 && b < 500) tc.resolveMs = tc.resolveMs ? 0.7 * tc.resolveMs + 0.3 * b : b;
        }
        gl.deleteQuery(q.a); gl.deleteQuery(q.b); tc.q = null;
      }
    }
    return !!(mode && view.temporalDiag && ext && !tc.q && tc.n % 4 === 0 && !gl.getQuery(ext.TIME_ELAPSED_EXT, gl.CURRENT_QUERY));
  }
  // the low-res targets' two textures (cloudtemporal.js: loTex [col, depths]; other spellings taken too)
  function tcLoTex(ctx, i) {
    if (Array.isArray(ctx.loTex)) return ctx.loTex[i];
    return i ? ctx.loTex1 || ctx.loAux || ctx.cur1 : ctx.loTex0 || ctx.loCol || ctx.cur0;
  }
  // what changed since the last temporal frame: full resets (reasons), reactive (regional / partial) signals and the
  // cloud's own motion state (cloudmotion.js, I5.md s.5)
  const tcVel = [0, 1, 2, 3].map(() => [0, 0, 0, 0]);
  function tcInsVel() {
    const ahead = mixSt.tB - mixSt.tIns, late = shareOf(mixSt.fIns) >= 0.5;
    for (let i = 0; i < 4; i++) {
      const q = tcVel[i], v = mixSt.insVel[i];
      q[0] = v[0]; q[1] = v[1]; q[2] = ahead; q[3] = late ? ahead : mixSt.tSrcIns[i] - mixSt.tIns;
    }
    return tcVel;
  }
  // lightning's and the power flashes' light on the picture now, as one number
  function flashLight(view) {
    const fl = view.flash, fa = fl && fl.amb, pa = pw.amb;
    return (fl && fl.I > 0 ? fl.I / 30 : 0) + ((fa ? fa[0] + fa[1] + fa[2] : 0) + pa[0] + pa[1] + pa[2]) / 3;
  }
  // (3.4.10) Off's share of the last picture (view.blend). It is that picture as it stood on the screen, so a flash came
  // up at 77 % and glowed on for four frames after it was over, and a turning view was drawn twice.  None where the
  // flash's light changes, and less and less from 2 pixels of turn a frame, none from 6
  const ob = { k: 0, n: 0, fwd: null, fov: 0 };
  function offBlend(view, H, tcd) {
    const k = flashLight(view), f = view.target.map((v, i) => v - view.eye[i]), l = Math.hypot(...f) || 1;
    const fwd = f.map(v => v / l), was = ob.fwd, seen = 4 * Math.max(1, view.night && view.night.expo || 1);
    const flash = seen * Math.abs(k - ob.k) > 0.01 || pw.n !== ob.n;
    const px = was ? (Math.hypot(fwd[0] - was[0], fwd[1] - was[1], fwd[2] - was[2]) / view.fov + Math.abs(view.fov / ob.fov - 1) / 2) * H : 0;
    ob.k = k; ob.n = pw.n; ob.fwd = fwd; ob.fov = view.fov;
    if (tcd || !(view.blend > 0)) return 0;
    if (!TX.offBlend) return view.blend;
    return flash ? 0 : view.blend * Math.min(1, Math.max(0, (6 - px) / 4));
  }
  function tcInfo(view, G, VPc, eye, W, H, mode, now) {
    const p = tc.prev, reasons = [];
    if (tc.req) { reasons.push(tc.req); tc.req = null; }
    const cut = view.camCut ? view.camCut.n : 0;
    const fwd = view.target.map((v, i) => v - view.eye[i]), fl = Math.hypot(...fwd) || 1;
    for (let i = 0; i < 3; i++) fwd[i] /= fl;
    const key = [view.quality, view.nestStep, view.detail, view.relief, view.density, view.rain, view.stormTint, view.bounce,
                 view.tdust, view.far ? 1 : 0].join('/'); // (dustHaze tints the march's own light: it changes over minutes, the history follows)
    const seqNew = !p || loadSeq !== p.seq;
    // (CloudTemporal.step itself resets on: init, mode, resize, scale, stall, recentre (box), volume, camCut, gfx, an eye
    // jump, a turn, a fov step -- from the fields given it below; these are the ones it cannot see)
    if (p) {
      if (tc.last !== tc.n - 1) reasons.push('resume');           // frames drawn by the 3.4.7 pass in between
      const dtf = now - p.now;
      if (dtf > Math.max(TC_GAP_MS, 4 * (tc.dtAvg || 0))) reasons.push('gap');
      tc.dtAvg = tc.dtAvg ? 0.9 * tc.dtAvg + 0.1 * Math.min(dtf, 2000) : dtf;
      if (p.fov > 0 && Math.abs(view.fov / p.fov - 1) > TC_FOV) reasons.push('fov');
      if (p.dyn !== (view.dynRes === false ? 1 : perf.scale)) reasons.push('dynscale');
      if (p.k !== G.k) reasons.push('recentre');
      if (p.key !== key) reasons.push('settings');
    }
    // reactive: a crossfade without the wind, the light rebuilt, a flash's light changing, nests moved or new
    const xfade = mixSt.dur > 0 && mixSt.f < 1 && !mixSt.warp ? 0.6 : 0;
    const relit = p && (p.lightKey !== lightKey || p.lightB !== mixSt.lightB) ? 0.5 : 0;
    const flashK = flashLight(view);
    // (by what it does to the picture: at night the eye is up to 8 x more open, and the last faint stroke is a bright one)
    const seen = 4 * Math.max(1, view.night && view.night.expo || 1);
    const flash = Math.min(1, seen * Math.abs(flashK - tc.flashK) + (pw.n !== tc.pwN ? Math.min(1, 0.125 * seen) : 0) + (flashK > 0.02 ? 0.25 : 0));
    tc.flashK = flashK; tc.pwN = pw.n;
    const ins = head.insets || [], pIns = p ? p.insets : [];
    if (p && seqNew) {
      const recount = ins.length !== pIns.length;
      for (let i = 0; i < 4; i++) {
        const has = i < ins.length, had = i < pIns.length;
        const moved = has && (!mixSt.insBlend[i] || !!mixSt.insBoxA[i] ||
          (had && (!sameBox((ins[i].own || ins[i]).box, pIns[i].box) || ins[i].ztop !== pIns[i].ztop)));
        if (recount ? has || had : moved || (had && !has)) {
          tc.nestAge[i] = 4;
          // A matched source may have moved to another slot. Cover each original
          // footprint once, including a removed nest with no matching successor.
          tc.nestOld[i] = had ? pIns[i] : null;
        }
      }
    }
    const nestChanged = tc.nestAge.map(a => a > 0 ? 0.6 * a / 4 : 0);
    const nest = Math.max(...nestChanged);
    const oldInsBox = tc.nestOld.map((b, i) => tc.nestAge[i] > 0 ? b : null);
    for (let i = 0; i < 4; i++) if (tc.nestAge[i] > 0) tc.nestAge[i]--;
    // the cloud's own motion since the last frame (R2 s.7, I5.md s.5): only what the shown textures did
    const shown = shownT();
    const elapsed = p && typeof CloudMotion !== 'undefined' ? CloudMotion.textureStep : null;
    const motion = {
      k: G.k, cx: (box[0] + box[2]) / 2, cy: (box[1] + box[3]) / 2, size: [G.sx, G.sy, G.sz], ztopKm: head.ztop / 1000,
      windB: hasWind ? windB : null, wInsB, hasWind, insets: ins.map((s, i) => ({ ...s, box: drawnBox(s.own || s, i) })), insWarp: mixSt.insWarp, insVel: tcInsVel(),
      drift: (head && head.drift) || [0, 0], detail: view.detail,
      dTShown: shown !== null && p && p.shown !== null && !(seqNew && !(mixSt.dur > 0)) ? shown - p.shown : 0,
      dTMain: elapsed && mixSt.warp ? elapsed(mixSt.tMain, p.tMain) : 0,
      dTIns: elapsed ? elapsed(mixSt.tIns, p.tIns) : 0, // insWarp masks new/unmatched nests individually
      insGlide: glide.map((g, i) => p && p.glide ? [g[0] - p.glide[i][0], g[1] - p.glide[i][1]] : [0, 0]),
      vortices: view.vortices || [], prevVortices: p ? p.vort : null, nestChanged, oldInsBox,
    };
    const reactive = { flash, light: relit > 0, xfade: xfade > 0 ? 1 - mixSt.f : 0, nest, mix: seqNew && !!p };
    // Automatic: the GPU time for the clouds' own scale (step -> autoScale).  While the dynamic scale is down it is
    // given a neutral time unless over budget, so the clouds' scale goes down first and comes back up last
    const budgetMs = targetMs(view);
    // (no timer: Safari, Firefox.  The time between frames says when it is too slow, never how much is left: at full rate and
    // full resolution a step up is tried, and autoScale waits longer after each that fails)
    const ms = perf.ext ? perf.ms : perf.ms > 1.24 * budgetMs ? perf.ms : (perf.scale < 1 || perf.ms > 1.06 * budgetMs || now < perf.down + 3 * perf.wait ? 0.9 : 0.7) * budgetMs;
    const gpuMs = !(perf.ms > 0) ? null : perf.scale < 1 && ms <= budgetMs ? 0.9 * budgetMs : ms;
    return {
      mode, cloudScale: view.cloudScale === undefined ? 'mode' : view.cloudScale, W, H, now,
      camCut: view.camCut || null, eye: view.eye, tgt: view.target, box: box.slice(),   // (no fov: its 3 % rule is ours at 10 %)
      volumeReset: !!p && seqNew && !(mixSt.dur > 0), gfx: !!view.gfx, resetReason: reasons.length ? reasons.join('+') : '',
      reactive, loadLevel: view.loadLevel || 0, gpuMs, budgetMs, diag: !!view.temporalDiag,
      debug: view.temporalDebug || 'off', motion, reasons,
      keep: { fwd, key, cut, seqNew, shown },
    };
  }
  // the temporal path's frame: low-res march, resolve, then the full-res surface pass into the target the 3.4.7 pass
  // draws to (bl.fbo or the canvas).  { bloom } as bloomBegin's, or null: nothing drawn, the 3.4.7 pass this frame
  function tcFrame(view, G, V, VPc, eye, W, H, wimg, nt, mode, split) {
    const CT = CloudTemporal, ext = perf.ext;
    let active = null;
    try {
      if (!tc.ctx) {                                 // (released after an error elsewhere, or a dispose-only module)
        const c = CT.create(gl);
        if (!c || c.supported === false) throw new Error('temporal: ' + ((c && c.reason) || 'unsupported'));
        tc.ctx = c;
      }
      const ctx = tc.ctx;
      tc.held = true;
      const now = performance.now();
      const info = tcInfo(view, G, VPc, eye, W, H, mode, now);
      // (Automatic: the clouds' own scale is the first knob: step() runs autoScale; budget() holds the dynamic scale
      // while the clouds' can still go lower)
      const plan = CT.step(tc.state, info);
      if (!plan || !plan.active || !(plan.lw > 0) || !(plan.lh > 0)) {
        tc.prev = null; perf.hold = false;
        tc.stats = Object.assign(tcIdleStats(view), { reasons: plan && plan.reasons || [] });
        return null;
      }
      const lw = plan.lw, lh = plan.lh, j = plan.jitter || [0, 0];
      const lowest = CT.AUTO_LADDER && CT.AUTO_LADDER.length ? Math.min(...CT.AUTO_LADDER) : 0.5;
      perf.hold = mode === 'auto' && (plan.scale || lw / W) > lowest + 1e-3;
      ctx.frameTargets(W, H, lw, lh);
      if (ctx.supported === false || !ctx.loFbo) throw new Error('temporal targets: ' + (ctx.reason || 'not made'));
      gl.disable(gl.BLEND);
      if (split) { tc.q = { a: gl.createQuery(), b: gl.createQuery() }; gl.beginQuery(ext.TIME_ELAPSED_EXT, active = tc.q.a); }
      // the low-res march: the cloud alone with this frame's jitter, stopped at each ray's own full-res gb.dist pixel
      const tJit = plan.jitterNdc || [2 * j[0] / lw, 2 * j[1] / lh];   // texel i's ray: (i + 0.5 + j) / lw of the screen
      const Pj = L().perspective(view.fov, W / H, 0.001, 50);
      Pj[8] += tJit[0]; Pj[9] += tJit[1];
      const VPj = L().mul(Pj, V);
      gl.bindFramebuffer(gl.FRAMEBUFFER, ctx.loFbo);
      gl.drawBuffers([gl.NONE, gl.COLOR_ATTACHMENT1, gl.COLOR_ATTACHMENT2]);
      gl.viewport(0, 0, lw, lh);
      const dbgR = dbgOf(view), lo = dbgR && dbgProg(dbgR, 'lo') || tc.lo;
      cloudUniforms(lo, view, G, VPj, eye, wimg, nt);
      if (lo !== tc.lo) dbgSet(lo, dbgR, view);
      const ul = lo.u;
      // (geoT: gb.dist at full res on unit 7, as cloudUniforms bound it: read at each ray's own pixel)
      gl.uniform2f(ul.tJit, tJit[0], tJit[1]); gl.uniform4f(ul.tRay, j[0], j[1], lw, lh); gl.uniform1f(ul.tSeed, dbgR && dbgR.bits & DBG_OFF.jitter ? 0 : plan.seed || 0);
      gl.uniform2f(ul.tAim, TX.rowAim && lh < H ? 1 : 0, (plan.frame || 0) & 1);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
      if (active) { gl.endQuery(ext.TIME_ELAPSED_EXT); gl.beginQuery(ext.TIME_ELAPSED_EXT, active = tc.q.b); }
      // the resolve (cloudtemporal.js), with the cloud's own motion (cloudmotion.js) and last frame's camera
      const ms = info.motion, CM = typeof CloudMotion !== 'undefined' ? CloudMotion : null;
      const out = ctx.resolve({
        cur0: tcLoTex(ctx, 0), cur1: tcLoTex(ctx, 1), gbDist: gb.dist, VP: VPc, prevVP: tc.prev ? tc.prev.VP : VPc,
        invVP: L().invert(VPc), eye, prevEye: tc.prev ? tc.prev.eye : eye, W, H, lw, lh, jitter: j, plan, kPerM: G.k / 1000,
        debug: info.debug, diag: info.diag, reactive: info.reactive,
        motion: CM ? { state: ms } : null,             // (cloudtemporal.js calls CloudMotion.bind(gl, prog, 6, state))
      }) || {};
      if (active) { gl.endQuery(ext.TIME_ELAPSED_EXT); active = null; }
      if (!out.col) throw new Error('the resolve gave no picture');
      // the surface pass at full resolution, where the 3.4.7 cloud pass drew (no frame blending: the history is the clouds')
      const bloom = bloomBegin(view, W, H);
      if (!bloom) gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      gl.viewport(0, 0, W, H);
      gl.disable(gl.BLEND);
      cloudUniforms(tc.surf, view, G, VPc, eye, wimg, nt);
      const us = tc.surf.u, dbg = info.debug !== 'off' && !!out.debugTex;
      gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_2D, dbg ? out.debugTex : out.col); gl.uniform1i(us.tCol, 1);
      gl.uniform1i(us.tDebug, dbg ? 1 : 0);
      // (fix round 2) the resolve's aux on unit 15 (the surface pass's 16th): its sky / terrain class, when it marks one
      const cls = !dbg && !!out.aux && (CT.AUX_CLASS === true || ctx.auxClass === true);
      gl.activeTexture(gl.TEXTURE15); gl.bindTexture(gl.TEXTURE_2D, out.aux || null); gl.uniform1i(us.tAux, 15);
      gl.uniform1i(us.tCls, cls ? 1 : 0);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
      gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_2D, null);
      gl.activeTexture(gl.TEXTURE15); gl.bindTexture(gl.TEXTURE_2D, null); gl.activeTexture(gl.TEXTURE0);
      if (ctx.endFrame) ctx.endFrame();
      // the bookkeeping for the next frame (unjittered, box units)
      const k = info.keep;
      tc.prev = { glide: glide.map(g => g.slice()), VP: VPc, eye, eyeW: view.eye.slice(), fwd: k.fwd, fov: view.fov, W, H, dyn: view.dynRes === false ? 1 : perf.scale, gfx: !!view.gfx, mode,
                  scaleSet: view.cloudScale, cut: k.cut, box: box.slice(), k: G.k, key: k.key, seq: loadSeq, now,
                  debug: info.debug, lightKey, lightB: mixSt.lightB, insets: (head.insets || []).map(s => ({ box: (s.own || s).box, ztop: s.ztop })),
                  tMain: mixSt.tMain, tIns: mixSt.tIns, shown: k.shown,
                  vort: view.vortices || null };
      tc.last = tc.n;
      if (plan.reset) { tc.resets++; tc.reasons = (plan.reasons || []).slice(0, 8); }
      let cs = {};
      try { cs = (ctx.stats && ctx.stats()) || {}; } catch (_) { cs = {}; }
      tc.stats = Object.assign({}, cs, {
        active: true, fallback: false, mode, lw, lh, W, H, scale: lw / W, cloudMs: tc.cloudMs, resolveMs: tc.resolveMs,
        accept: cs.accept, weight: cs.weight !== undefined ? cs.weight : plan.alphaMin, resets: tc.resets, reasons: tc.reasons,
        vramBytes: cs.vramBytes !== undefined ? cs.vramBytes : CT.vramBytes ? CT.vramBytes(W, H, lw, lh) : 0, debug: info.debug,
        warmupMs: tc.warm ? tc.warm.ms : 0, warmupPause: !!(tc.warm && tc.warm.where === 'session'),
      });
      return { bloom };
    } catch (e) {
      if (active) try { gl.endQuery(ext.TIME_ELAPSED_EXT); } catch (_) { /* none open */ }
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      tcDisable(e);
      return null;
    }
  }
  // the stats with the temporal path asked for but not running (unsupported, failed, or the plan inactive)
  function tcIdleStats(view) {
    return { active: false, fallback: !tc.ok, mode: view.temporal || 'off', reason: tc.why, lw: 0, lh: 0, W: 0, H: 0, scale: 1,
             cloudMs: 0, resolveMs: 0, accept: 0, weight: 0, resets: tc.resets, reasons: tc.reasons, vramBytes: 0,
             preparing: tcPreparing(), warmupMs: tc.warm ? tc.warm.ms : 0, warmupPause: !!(tc.warm && tc.warm.where === 'session') };
  }
  // (fix round 4) false, or 'compiling' / 'preparing' (programs linked, the warm-up's one-time pause coming)
  function tcPreparing() {
    return tc.ok && !tc.ready ? (tc.linked ? 'preparing' : tc.job ? 'compiling' : false) : false;
  }
  function temporalStats() { const p = tcPreparing(); return tc.stats || (!tc.ok ? tcIdleStats({ temporal: 'unsupported' }) : p ? tcIdleStats({ temporal: p }) : null); }
  function temporalPreparing() { return tcPreparing(); }
  function resetTemporal(reason) { tc.req = String(reason || 'api'); }

  // ---------------------------------------------------------------- a frame
  // view: { eye, target, up (world m / unit), fov, sun [x, y, z], scale, density, rain, wet, quality, blend }
  // Sample GPU time asynchronously. Fall back to frame intervals where timer
  // queries are unavailable. Never increase resolution above the user's setting.
  const perf = {scale:1, ms:0, raw:0, gap:0, last:0, change:0, count:0, over:0, pending:null, up:-1e9, down:-1e9, wait:3500, slow:false, jitter:9, at30:false};
  // the time a frame may take: the frame limit's, or a screen's that gives the page no more than 30 a second
  // (no timer: the time between frames is never under the screen's own, so a frame limit over 60 asks for 60)
  const targetMs = view => Math.max(perf.at30 ? 33.4 : perf.ext ? 0 : 16.67, view.frameBudget || 16.67);
  // No timer, and at the lowest resolution still exactly 30 a second, frame after frame: that is the browser's pace (Safari in Low
  // Power Mode, a 30 Hz screen), not the GPU's, and less resolution buys nothing
  function screenAt30(gap) {
    if (!(gap>0 && gap<250)) return;
    perf.jitter = .9*perf.jitter+.1*Math.abs(gap-33.33);
    if (perf.scale<=.625 && perf.jitter<1.5) { if (!perf.at30) { perf.at30=true; perf.down=-1e9; } }       // (and the resolution comes straight back)
    else if (perf.ms>0 && perf.ms<25) perf.at30=false;
  }
  function budget(view) {
    if (perf.ext === undefined) perf.ext = gl.getExtension('EXT_disjoint_timer_query_webgl2');
    const ext=perf.ext, now = performance.now(), target = targetMs(view);
    let ms=0;
    perf.dis = ext ? !!gl.getParameter(ext.GPU_DISJOINT_EXT) : false;   // (read once a frame: reading clears it)
    if (ext && perf.pending && gl.getQueryParameter(perf.pending,gl.QUERY_RESULT_AVAILABLE)) {
      if (!perf.dis) ms=gl.getQueryParameter(perf.pending,gl.QUERY_RESULT)/1e6;
      gl.deleteQuery(perf.pending); perf.pending=null;
    }
    const gap = perf.last ? now-perf.last : 0;
    if (gap>0 && gap<250) perf.gap = perf.gap ? .85*perf.gap+.15*gap : gap;
    if (!ext && gap<250) ms=perf.ms ? Math.min(gap,2*perf.ms) : gap;       // (one long gap is a hitch of the browser's, not the GPU's work)
    perf.last=now;
    // A frame cannot keep the GPU longer than the time between frames; a Mac's timer said 122 ms at 25 frames a second.
    if (ext && ms>0) { perf.raw=ms; ms=Math.min(ms,Math.max(perf.gap,gap)); }
    if (!ext) screenAt30(gap);
    if (ms>0 && ms<500) {
      perf.ms = perf.ms ? .85*perf.ms+.15*ms : ms;
      if (++perf.count >= 8 && now >= perf.change) {
        let direction=perf.ms>target*1.24 ? -1 : perf.ms<target*(ext ? .82 : 1.06) ? 1 : 0;
        const far = perf.ms>target*2.2;              // (a long way over: two steps at once, and with the clouds)
        if (direction<0 && perf.hold && !far) direction=0;   // (3.4.8) Automatic temporal clouds: their own scale goes down first
        if (direction>0 && now < perf.down+perf.wait*(ext ? 1 : 3)) direction=0;      // (no timer: a try in the dark)
        // (view.leastScale, a Mac at 720p: down to half where it is short of 27 frames a second, and back, after 10 s at the least, once 1.56 x the pixels fit)
        const least=perf.slow && far || perf.scale<.625 ? Math.min(.625,view.leastScale || .625) : .625;
        if (perf.scale<.625 && direction>=0) direction=perf.ms<target*1.2 && now>=perf.down+3*perf.wait ? 1 : 0;
        const scale=Math.max(least,Math.min(1,perf.scale+direction*(direction<0 && far ? .25 : .125)));
        if (scale!==perf.scale) {
          // (a step up that did not last: the next one waits twice as long, 5 minutes at the most, or it goes up and down for good)
          if (direction<0) { if (now-perf.up<15000) perf.wait=Math.min(300000,2*perf.wait); perf.down=now; } else perf.up=now;
          perf.scale=scale; perf.count=0; perf.jitter=9; perf.change=now+(direction<0?1200:3500);
        }
      }
    }
    if (perf.up>perf.down && now-perf.up>30000) perf.wait=3500;          // (a step up that lasted: the load is gone)
    // since when the GPU has been over its time with no lower resolution left to go to (a second without a frame: anew)
    const over = gap<1000 && perf.ms>target*1.24 && (view.dynRes===false || perf.scale<=.625);
    perf.over = over ? perf.over || now : 0;
    // Short of time at the lowest resolution for 1.5 s: what is the same work at any resolution (the blends, the clear
    // distances, the dust) is done half as often, or a slow GPU does all of it in every frame.  Until it is back near full
    if (view.dynRes!==false && perf.over && now-perf.over>1500) perf.slow=true; else if (view.dynRes===false || perf.scale>.8) perf.slow=false;
    // and since when it has been drawn at the lowest dynamic resolution, in time there or not (game.js macLines)
    const low = gap<1000 && (view.dynRes===false ? over : perf.scale<=.625 && (!!ext || perf.wait>3500));     // (no timer: only once a step up has failed)
    perf.low = low ? perf.low || now : 0;
    return perf.scale;
  }
  // another size to draw at: the dynamic resolution begins again at the top (or lower: a GPU known to be short of time)
  function budgetAnew(scale = 1) { perf.scale = scale; perf.ms = perf.count = perf.low = perf.over = 0; perf.up = perf.down = -1e9; perf.wait = 3500; perf.at30 = false; perf.jitter = 9; perf.change = performance.now() + 1200; }
  // what the bug report says of the last frame
  let shown = null;
  function drawn() {
    if (!shown) return null;
    const { view, w, h, scale } = shown, d = (view.vortices || []).map(v => Math.hypot(v.x - view.eye[0], v.y - view.eye[1]));
    return { w, h, scale, timer: !!perf.ext, timerMs: perf.raw, frameMs: perf.gap, nests: head && head.insets ? head.insets.length : 0,
             drops: view.precip ? Math.min(40000, Math.round(view.precip.n)) : 0, tornadoKm: d.length ? Math.min(...d) / 1000 : null };
  }
  let historyReady = false;
  function frame(view, cars) {
    if (!gl) return;
    const dbgR = dbgOf(view), dbgV = !!(dbgR && dbgR.code);      // (developer: cloudOff, cloudView)
    if (dbgV) view = { ...view, gfx: false, blend: 0, temporal: 'off' };
    // the picture's size: the window's pixels (Resolution: Window size; at most view.autoLines high, if given), or a fixed height (720p .. 2160p) scaled to fill
    // the window, times the render scale and, with Dynamic resolution, the GPU budget's own scale
    setStill(!!view.still);
    const dyn = budget(view), scale = view.scale * (view.dynRes === false ? 1 : dyn);
    if (perf.slow && view.nestStep > 0) view = { ...view, nestStep: 1.5 * view.nestStep };       // (longer steps in the tornado's nests)
    const resH = +view.res, dpr = resH > 0 ? Math.min(resH / Math.max(1, cv.clientHeight), 2) : Math.min(window.devicePixelRatio || 1, 2, view.autoLines > 0 ? view.autoLines / Math.max(1, cv.clientHeight) : 2);
    const W = Math.max(1, Math.round(cv.clientWidth * dpr * scale));
    const H = Math.max(1, Math.round(cv.clientHeight * dpr * scale));
    if (!cv.clientWidth || !cv.clientHeight || gl.isContextLost()) { historyReady = false; return; }
    // Scale the internal render passes without blanking the visible canvas on GPU budget changes.
    const composite = !!(view.gfx && bl.outProg);
    const outW = composite ? Math.max(1, Math.round(cv.clientWidth * dpr * view.scale)) : W;
    const outH = composite ? Math.max(1, Math.round(cv.clientHeight * dpr * view.scale)) : H;
    const resized = cv.width !== outW || cv.height !== outH;
    if (cv.width !== outW) cv.width = outW;
    if (cv.height !== outH) cv.height = outH;
    const previous = historyReady && !resized && bl.on === composite;
    historyReady = false;
    if (!head || !box) { gl.viewport(0, 0, outW, outH); gl.clearColor(0.4, 0.45, 0.52, 1); gl.clear(gl.COLOR_BUFFER_BIT); return; }
    const ext=perf.ext;
    // (3.4.8) the temporal clouds' mode this frame (null: off or unsupported) and whether this frame times their two
    // passes (view.temporalDiag, every 4th frame) in place of the whole frame
    const tcMode = tcWants(view), tcSplit = tcTiming(view, tcMode, ext);
    const timer=ext && !tcSplit && !perf.pending && !gl.getQuery(ext.TIME_ELAPSED_EXT,gl.CURRENT_QUERY) ? gl.createQuery() : null;
    if (timer) gl.beginQuery(ext.TIME_ELAPSED_EXT,timer);
    try {
    const G = geometry();
    const eye = toBox(G, view.eye), tgt = toBox(G, view.target);
    const V = L().lookAt(eye, tgt, view.up);
    const near = 0.4 * G.k / 1000, far = 40 * G.k;
    const VPr = L().mul(L().perspective(view.fov, W / H, near, far), V);
    const VPc = L().mul(L().perspective(view.fov, W / H, 0.001, 50), V);
    // the detailed map (worldlink.js), drawn first by Three.js in this same context (it leaves the state reset)
    let wimg = null;
    if (view.world) {
      try { wimg = view.world(W, H); } catch (e) { console.warn('chase: detailed map', e); wimg = null; }
    }
    if (wimg && (!wimg.color || !wimg.depth)) wimg = null;
    targets(W, H);
    const nt = view.night || { dayK: 1, expo: 1, moonDir: [0, 0, -1], moonK: 0, lampK: 0 };
    // the cars' look (CAR_FS): the experimental one, the wet, the rain, a lightning flash's light round the eye, the night
    const cfa = view.flash && view.flash.amb;
    carLook = { gfx: view.gfx ? 1 : 0, wet: view.wet || 0, rain: Math.min(1, view.rain || 0),
                flash: cfa ? Math.min(1, (cfa[0] + cfa[1] + cfa[2]) / 3) : 0, nightK: 1 - (nt.dayK === undefined ? 1 : nt.dayK) };
    powerPrep(G, view, eye, W, H, nt.dayK);
    for (const c of cars) if (c.remote && c.p) {
      const distance = Math.hypot(...c.p.map((v,i)=>v-view.eye[i]));
      const pixels = 4.5*H / (2*Math.max(1,distance)*Math.tan(view.fov/2));
      c.simple = pixels < 36;
      c.tiny = pixels < 9;
      if (c.simple && c.probe) c.probe = {...c.probe,lod:1};
    }
    if (!wimg && view.trees !== false) visibleTrees(view,W/H);
    wildNow = view.wild ? view : null;
    drawGeometry(G, VPr, eye, view.sun, cars, view.wet, view.trees !== false, wimg, view.fov, view.treeWind, nt.lampK, !!view.gfx);
    airOn = view.dnRho === undefined ? 1 : +view.dnRho; skyOn = view.litSky === undefined ? 1 : +view.litSky;
    lightDir(view);
    advance(G, litNow.dir, view.density, view.rain, view.loadLevel);
    glideNests();
    dustFrame(view);                               // the tornado's dust: its steps due
    gdebStep(view);                                // and the small debris in the same wind (drawn next frame)
    occUpdate(G, view);                            // how far each ray may skip through clear air
    if (view.far) advanceFar(litNow.dir, view.density, view.rain);
    // (3.4.8) the temporal clouds (view.temporal, tcFrame): the cloud marched at a lower resolution and resolved with
    // its history, the sky and the ground and what is drawn lit at full resolution round it; null: the 3.4.7 pass
    const tcd = tcMode ? tcFrame(view, G, V, VPc, eye, W, H, wimg, nt, tcMode, tcSplit) : null;
    const bloom = tcd ? tcd.bloom : bloomBegin(view, W, H);          // gfx: the picture into bl.fbo, onto the canvas at the end
    bl.tc = !!tcd; bl.cls = TX.edgeBloom && !tcd && !!bloom;
    const keep = offBlend(view, H, tcd);
    if (!tcd) {
    gl.viewport(0, 0, W, H);
    if (previous && (!bloom || !bl.fresh) && keep > 0) {
      gl.enable(gl.BLEND); gl.blendColor(0, 0, 0, 1 - keep);
      // (the alpha written as it is, not blended: at night it is the sky showing, for drawStars)
      gl.blendFuncSeparate(gl.CONSTANT_ALPHA, gl.ONE_MINUS_CONSTANT_ALPHA, gl.ONE, gl.ZERO);
    } else gl.disable(gl.BLEND);
    const cp = dbgR && dbgProg(dbgR, 'main') || mainCloud();
    cloudUniforms(cp, view, G, VPc, eye, wimg, nt);
    if (cp !== cloudProg) dbgSet(cp, dbgR, view);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    }
    gl.viewport(0, 0, W, H);
    if (!dbgV) {
    drawStars(VPc, eye, nt);                       // (first: it reads the cloud pass's alpha and puts it back to 1)
    drawDust(view, G, VPr, eye, W, H);
    if (wildNow && window.WildFx) WildFx.over(wildCtx(view, G, VPr, eye, W, H));
    drawPrecip(view, G, VPr, eye, W, H);
    // (channels are drawn out to 80 km and more, past VPr's far plane; they use no depth buffer)
    drawBolts(view, G, L().mul(L().perspective(view.fov, W / H, near, 50), V), eye, W, H);
    drawPower(VPr, W, H, nt.dayK);
    }
    if (bloom) bloomEnd(view, W, H, nt.dayK);
    dbgEnd();
    historyReady = !dbgV; framesDrawn++; shown = { view, w: W, h: H, scale };
    gl.disable(gl.BLEND);
    return { G, VP: VPc, W, H, renderScale:scale, temporal: tcd ? tc.stats : tcMode || view.temporal && view.temporal !== 'off' ? tcIdleStats(view) : null };
    } finally {
      if (timer) { gl.endQuery(ext.TIME_ELAPSED_EXT); perf.pending=timer; }
    }
  }

  // Where the puffs have blown to: the wind added up frame by frame. The wind
  // now x the time since the page opened moved every puff in every gust, and
  // the eye in the box's units moved them all when the box was recentred.
  const puffs = { last: 0, t: 0, x: 0, y: 0, near: 0 };
  // the dust over the finished picture: view.dust { k 0..1, col, gz (the ground under the eye, world m), wind [u, v] }
  function drawDust(view, G, VP, eye, W, H) {
    const d = view.dust;
    if (!dustProg || !d || d.k < 0.01) return;
    const u = dustProg.u, f = view.target.map((v, i) => v - view.eye[i]), fl = Math.hypot(...f) || 1;
    const fw = f.map(v => v / fl), up = view.up || [0, 0, 1];
    let r = [fw[1] * up[2] - fw[2] * up[1], fw[2] * up[0] - fw[0] * up[2], fw[0] * up[1] - fw[1] * up[0]];
    const rl = Math.hypot(...r) || 1; r = r.map(v => v / rl);
    const uv = [r[1] * fw[2] - r[2] * fw[1], r[2] * fw[0] - r[0] * fw[2], r[0] * fw[1] - r[1] * fw[0]];
    const s = G.k / 1000;
    gl.enable(gl.BLEND); gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
    gl.useProgram(dustProg); gl.bindVertexArray(vao);
    gl.uniformMatrix4fv(u.VP, false, VP); gl.uniform3f(u.eye, ...eye); gl.uniform1f(u.s, s);
    gl.uniform3f(u.right, ...r); gl.uniform3f(u.upv, ...uv);
    const now = performance.now(), dt = Math.max(0, Math.min(0.1, (now - puffs.last) / 1000));
    // (3.4.9) round a tornado the simulated dust is the dust: these, all blown one way by the wind at the eye and drawn
    // over the picture, stood in it as pale blobs going straight on through the circulation
    let nt = 0;
    if (dsim.ok) for (const v of view.vortices || []) if (v.wind >= 29) nt = Math.max(nt, 1 - Math.max(0, Math.min(1, (Math.hypot(v.x - view.eye[0], v.y - view.eye[1]) - 900) / 1100)));
    nt *= Math.min(1, view.tdust === undefined ? 1 : view.tdust);      // (Settings, Tornado dust: 0, nothing in their place)
    puffs.near += (nt - puffs.near) * (1 - Math.exp(-dt / 0.7));
    const k = d.k * (1 - puffs.near);
    puffs.last = now; puffs.t += dt; puffs.x += dt * d.wind[0]; puffs.y += dt * d.wind[1];
    gl.uniform2f(u.drift, puffs.x, puffs.y);
    gl.uniform3f(u.cameraM, view.eye[0] % 260, view.eye[1] % 260, view.eye[2]);
    gl.uniform1f(u.t, puffs.t); gl.uniform1f(u.cube, 260); gl.uniform1f(u.band, 45);
    gl.uniform1f(u.gz, d.gz); gl.uniform1f(u.k, k);
    gl.uniform2f(u.res, W, H); gl.uniform3f(u.col, ...d.col);
    gl.activeTexture(gl.TEXTURE7); gl.bindTexture(gl.TEXTURE_2D, gb.dist); gl.uniform1i(u.geoT, 7);
    gl.drawArraysInstanced(gl.TRIANGLES, 0, 6, k < 0.004 ? 0 : Math.round(5000 * Math.min(1, d.k * 1.5)));
    gl.disable(gl.BLEND);
  }
  // lightning's channels over the finished picture: view.bolts [{ pts: [[x, y, z] world m], I 0..1, w m (the core's
  // half width), A (optional) each point's own share of I }]
  function drawBolts(view, G, VP, eye, W, H) {
    const list = view.bolts;
    if (!boltProg || !list || !list.length) return;
    const V = [];
    for (const b of list) {
      const P = b.pts.map(q => toBox(G, q)), wk = b.w * G.k / 1000;
      // each point's sideways direction, shared by the two pieces that meet there (no notch at a bend)
      const side = [];
      for (let i = 1; i < P.length; i++) {
        const A = P[i - 1], B = P[i], d = [B[0] - A[0], B[1] - A[1], B[2] - A[2]];
        const m = [(A[0] + B[0]) / 2 - eye[0], (A[1] + B[1]) / 2 - eye[1], (A[2] + B[2]) / 2 - eye[2]];
        const s = [d[1] * m[2] - d[2] * m[1], d[2] * m[0] - d[0] * m[2], d[0] * m[1] - d[1] * m[0]], l = Math.hypot(...s) || 1;
        side.push([s[0] / l, s[1] / l, s[2] / l]);
      }
      const joint = (i, own) => {
        const u = side[i - 1], v = side[i];
        if (!u || !v || u[0] * v[0] + u[1] * v[1] + u[2] * v[2] < 0) return own;      // an end, or doubling back
        const s = [u[0] + v[0], u[1] + v[1], u[2] + v[2]], l = Math.hypot(...s) || 1;
        return [s[0] / l, s[1] / l, s[2] / l];
      };
      for (const [hw, a] of [[wk * 9, 0.22 * b.I], [wk, 1.0 * b.I]]) {
        for (let i = 1; i < P.length; i++) {
          const aA = b.A ? a * b.A[i - 1] : a, aB = b.A ? a * b.A[i] : a;
          if (aA + aB < 0.002) continue;
          const A = P[i - 1], B = P[i], s = joint(i - 1, side[i - 1]), e = joint(i, side[i - 1]);
          const q = [[A[0] - s[0] * hw, A[1] - s[1] * hw, A[2] - s[2] * hw, -1], [A[0] + s[0] * hw, A[1] + s[1] * hw, A[2] + s[2] * hw, 1],
                     [B[0] + e[0] * hw, B[1] + e[1] * hw, B[2] + e[2] * hw, 1], [B[0] - e[0] * hw, B[1] - e[1] * hw, B[2] - e[2] * hw, -1]];
          for (const k of [0, 1, 2, 0, 2, 3]) V.push(...q[k], k < 2 ? aA : aB);
        }
      }
    }
    if (!V.length) return;
    gl.useProgram(boltProg); gl.bindVertexArray(bolts.vao);
    gl.bindBuffer(gl.ARRAY_BUFFER, bolts.buf); gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(V), gl.STREAM_DRAW);
    gl.uniformMatrix4fv(boltProg.u.VP, false, VP); gl.uniform3f(boltProg.u.eye, ...eye); gl.uniform2f(boltProg.u.res, W, H);
    gl.activeTexture(gl.TEXTURE7); gl.bindTexture(gl.TEXTURE_2D, gb.dist); gl.uniform1i(boltProg.u.geoT, 7);
    gl.enable(gl.BLEND); gl.blendFunc(gl.ONE, gl.ONE);
    gl.drawArrays(gl.TRIANGLES, 0, V.length / 5);
    gl.disable(gl.BLEND);
  }

  // the rain and snow round the eye, over the finished picture.  view.precip: { n drops / flakes, snow (their
  // share that are flakes), cube m, minD m (none closer: inside the car), wind [u, v] m/s, camV m/s, col }
  // Integrate gusts over each frame so wind changes cannot reposition all drops.
  const fallState = { last: null, t: 0, x: 0, y: 0 };
  function advancePrecip(now, wind) {
    const p = fallState;
    const dt = p.last === null ? 0 : Math.max(0, Math.min(0.1, (now - p.last) / 1000));
    p.last = now;
    p.t += dt;
    p.x += dt * wind[0];
    p.y += dt * wind[1];
    return p;
  }
  function drawPrecip(view, G, VP, eye, W, H) {
    const pr = view.precip;
    if (!pr || pr.n < 1) { fallState.last = null; fallState.t = fallState.x = fallState.y = 0; }   // (dry: the clock back to 0, its precision too)
    if (!precipProg || !pr || pr.n < 1) return;
    const p = precipProg, u = p.u;
    gl.enable(gl.BLEND); gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
    gl.useProgram(p); gl.bindVertexArray(vao);
    gl.uniformMatrix4fv(u.VP, false, VP);
    gl.uniform3f(u.eye, ...eye); gl.uniform1f(u.s, G.k / 1000);
    const phase = advancePrecip(performance.now(), pr.wind);
    gl.uniform1f(u.t, phase.t);
    gl.uniform2f(u.drift, phase.x, phase.y);
    gl.uniform3f(u.cameraM, view.eye[0] % pr.cube, view.eye[1] % pr.cube, view.eye[2] % pr.cube);
    gl.uniform1f(u.cube, pr.cube); gl.uniform1f(u.snow, pr.snow); gl.uniform1f(u.hail, pr.hail || 0); gl.uniform1f(u.minD, pr.minD);
    gl.uniform1f(u.expo, pr.expo || 0.03); gl.uniform1f(u.focal, H * 0.5 / Math.tan(view.fov / 2));
    gl.uniform3f(u.camV, ...pr.camV); gl.uniform3f(u.wind, pr.wind[0], pr.wind[1], 0);
    gl.uniform2f(u.res, W, H); gl.uniform3f(u.col, ...pr.col);
    gl.activeTexture(gl.TEXTURE7); gl.bindTexture(gl.TEXTURE_2D, gb.dist); gl.uniform1i(u.geoT, 7);
    gl.drawArraysInstanced(gl.TRIANGLES, 0, 6, Math.min(40000, Math.round(pr.n)));
  }

  // a world point (m) on the screen (CSS px of the canvas), or null behind the camera
  function project(VP, G, p) {
    const b = toBox(G, p), o = [0, 0, 0, 0];
    for (let r = 0; r < 4; r++) o[r] = VP[r] * b[0] + VP[4 + r] * b[1] + VP[8 + r] * b[2] + VP[12 + r];
    if (o[3] <= 0) return null;
    return [(o[0] / o[3] * 0.5 + 0.5) * cv.clientWidth, (1 - (o[1] / o[3] * 0.5 + 0.5)) * cv.clientHeight];
  }

  // how the picture is moving now (the HUD, testing): carried along the wind or fading, the model times
  const motion = () => ({ warp: mixSt.warp, wind: hasWind, f: mixSt.f, tA: mixSt.tA, tB: mixSt.tB, shown: shownT(),
                          tMain: mixSt.tMain, tIns: mixSt.tIns, insWarp: mixSt.insWarp.slice() });
  // (testing) one level of the shown volume ('vol') or nest i ('ins'), its first channel, after the blend's next step
  function _peek(which, i, k) {
    const t = which === 'vol' ? volTex : insTex[i], h = which === 'vol' ? mixSt.dims || head : head.insets[i];
    gl.bindFramebuffer(gl.FRAMEBUFFER, mixFbo);
    gl.framebufferTextureLayer(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, t, 0, k);
    const px = new Uint8Array(h.nx * h.ny * 4);
    gl.readPixels(0, 0, h.nx, h.ny, gl.RGBA, gl.UNSIGNED_BYTE, px);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    const out = new Uint8Array(h.nx * h.ny);
    for (let j = 0; j < out.length; j++) out[j] = px[4 * j];
    return { nx: h.nx, ny: h.ny, data: out };
  }
  return { init, prepare, mainReady, startLog: () => boot.log, hideDecals: b => { noDecals = !!b; }, frames: () => framesDrawn, cloudDebug, clearDust, debrisWind, debrisSources, gpuMs: () => perf.ext ? perf.ms : 0, lowFor: () => perf.low ? perf.last - perf.low : 0, budgetAnew, overFor: () => perf.over ? perf.last - perf.over : 0, drawn, temporalStats, temporalPreparing, resetTemporal, setVolume, setFar, farInfo: () => farV.map(s => s.head && { box: s.head.box, nx: s.head.nx, ny: s.head.ny, nz: s.head.nz }), blending: () => mixSt.f < 1, motion, _gb: () => gb, _peek,
           _step: () => { mixSt.dirty = true; advance(geometry(), [0.5, 0.3, 0.81], 1, 1); }, setRoads, setTrees, setBuildings, setLamps, setPowerFlashes, setDebris, setDecal, setCarDecal, dropPart, frame, gpuDebris, _gdeb, _dust, _dustTune: o => { Object.assign(DS, o); dsim.windDirty = true; return { ...DS }; }, cloudBase, cloudAt, terrain, project, sample, sampleHail, head: () => head, box: () => box, gl: () => gl };
})();
window.Render = Render;
