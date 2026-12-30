'use strict';
// The picture of winter mode and the grass fires (wild.js view()), drawn by render.js's passes:
//   ground()  onto the geometry pass's colours, before the cars: snow on what faces up, the burnt ground, the smoke's shadow
//   over()    over the finished picture: the fog of falling and blowing snow, the smoke, the flames
// The smoke is the simulation's own (smoke.py): two pictures of it as 3-D textures, each moved by the wind to the moment
// shown and faded one into the other.  A picture comes in over a few frames (pump): its bytes, where there is any (occ),
// then the light in it (lit: optical depth to the sun and straight up, the fire's glow, the storm cloud's shade).  The
// rays go through at a half or a third of the screen's size and are put back round the edges of what is drawn (up).
// Its programs are made the first time they are needed; with neither mode on nothing here runs, and with no smoke none of
// its passes run and its textures are given back.
// (the burnt ground needs the detailed map: with the basic map the ground is not in the geometry pass)
const WildFx = (() => {
  const V = `#version 300 es
  out vec2 q; void main() { q = vec2(gl_VertexID == 1 ? 3.0 : -1.0, gl_VertexID == 2 ? 3.0 : -1.0); gl_Position = vec4(q, 0.0, 1.0); }`;
  const HEAD = `#version 300 es
  precision highp float;
  in vec2 q; uniform sampler2D geoT; uniform vec3 fw, rt, up; uniform vec2 tanF; uniform float s;
  out vec4 o;
  float h21(vec2 p) { p = fract(p * vec2(123.34, 456.21)); p += dot(p, p + 45.32); return fract(p.x * p.y); }
  float vn(vec2 p) { vec2 i = floor(p), f = fract(p); f = f * f * (3.0 - 2.0 * f);
    return mix(mix(h21(i), h21(i + vec2(1, 0)), f.x), mix(h21(i + vec2(0, 1)), h21(i + vec2(1, 1)), f.x), f.y); }
  vec3 ray() { return normalize(fw + rt * q.x * tanF.x + up * q.y * tanF.y); }`;
  // the burn maps round the eye (flames.js): r flame m, g s since the fire came (-99 not yet), b glow
  const RING = `
  uniform sampler2D nearT, farT; uniform vec4 ringN, ringF; uniform int rings;
  float in2(vec2 u) { return min(min(u.x, u.y), min(1.0 - u.x, 1.0 - u.y)); }
  bool ring(vec2 p, out vec4 v) { vec2 a = (p - ringN.xy) * ringN.z, b = (p - ringF.xy) * ringF.z; v = vec4(0.0, -99.0, 0.0, 0.0);
    if (rings == 0 || in2(b) < 0.01) return false; v = in2(a) > 0.01 ? textureLod(nearT, a, 0.0) : textureLod(farT, b, 0.0); return true; }`;
  const GROUND = HEAD + RING + `
  uniform float snow; uniform vec2 eyeN; uniform vec2 scarO, scarN; uniform float scarC, now; uniform int hasScar; uniform sampler2D scarT;
  float burnt(ivec2 c) {
    if (c.x < 0 || c.y < 0 || c.x >= int(scarN.x) || c.y >= int(scarN.y)) return 0.0;
    float a = texelFetch(scarT, c, 0).r; return a >= 0.0 && a <= now ? 1.0 : 0.0; }
  void main() {
    float d = abs(texture(geoT, q * 0.5 + 0.5).r) / s;
    if (d <= 0.0) discard;
    vec3 p = ray() * d;                                   // m from the eye
    vec3 n = normalize(cross(dFdx(p), dFdy(p)));
    float flat_ = smoothstep(0.3, 0.75, abs(n.z));
    vec2 w = p.xy + eyeN;
    vec3 c = vec3(0.0); float a = 0.0;
    if (hasScar == 1) {
      vec2 g = (p.xy - scarO + 26.0 * (vec2(vn(w / 17.0), vn(w / 17.0 + 91.0)) - 0.5)) / scarC - 0.5;
      ivec2 i = ivec2(floor(g)); vec2 f = fract(g);
      float b = mix(mix(burnt(i), burnt(i + ivec2(1, 0)), f.x), mix(burnt(i + ivec2(0, 1)), burnt(i + ivec2(1, 1)), f.x), f.y);
      vec4 v; if (ring(p.xy, v)) b = smoothstep(-1.0, 4.0, v.g);
      a = smoothstep(0.42, 0.55, b) * flat_ * (0.72 + 0.22 * vn(w / 2.3));
      c = vec3(0.075, 0.07, 0.065) * (0.7 + 0.9 * vn(w / 0.7));
    }
    if (snow > 0.0) {
      float near = 1.0 - smoothstep(60.0, 400.0, d);
      float m = vn(w / 5.0) * 0.5 + vn(w / 1.2) * 0.3 + 0.2 * mix(0.5, vn(w / 0.25), near);
      float k = smoothstep(1.0 - snow - 0.25, 1.0 - snow + 0.35, m + 0.25 * snow) * mix(0.25, 1.0, flat_) * 0.93;
      c = mix(c, vec3(0.90, 0.925, 0.965) * (0.93 + 0.07 * m), k); a = max(a, k);
    }
    if (a < 0.004) discard;
    o = vec4(c, a);
  }`;
  const FOG = HEAD + `
  uniform float k, top, eyeZ, t; uniform vec3 col; uniform vec2 drift;
  void main() {
    vec3 r = ray();
    float d = abs(texture(geoT, q * 0.5 + 0.5).r) / s;
    // no geometry: the sky, or the basic map's ground (the plane under the eye)
    float out_ = r.z > 0.002 ? (max(top - eyeZ, 10.0)) / r.z : r.z < -0.002 ? max(eyeZ, 0.5) / -r.z : 1e5;
    if (d <= 0.0) d = out_; else d = min(d, out_ * (r.z > 0.002 ? 1.0 : 1e3));
    vec2 a = vec2(atan(r.y, r.x) * 9.0, r.z * 14.0);
    float gust = 0.8 + 0.4 * vn(a + drift * 0.02) * vn(a * 2.7 - drift * 0.05 + t * 0.2) * 2.0;     // passing thicker and thinner
    o = vec4(col * (0.96 + 0.06 * r.z), 1.0 - exp(-d * k * gust));
  }`;
  // ---------------------------------------------------------------- the smoke
  const COMMON = `
  uniform highp sampler3D qA, qB; uniform sampler2D gndT;
  uniform vec4 bxA, bxB; uniform vec4 lev, code; uniform vec3 nA, nB; uniform vec4 mixK; uniform vec2 windS; uniform float eyeZ;
  // bx: the picture's corner from the eye (m), 1 / its sides; lev: (r-1)/dz0, 1/log2(r), the smoke's top m, its cell m;
  // code: lo x ext, 1/k; mixK: the newer one's share, seconds the older is to be moved on, the newer back
  float gnd(vec2 p) { return textureLod(gndT, (p - bxB.xy) * bxB.zw, 0.0).r - eyeZ; }
  float lvl(float h) { return log2(1.0 + max(h, 0.0) * lev.x) * lev.y; }
  vec2 blow(float h) { return windS * (1.0 + 0.4 * min(h / 1500.0, 1.0)); }
  float inside(vec3 u) { return step(0.0, min(min(u.x, u.y), min(1.0 - u.x, min(1.0 - u.y, 1.0 - u.z)))); }
  vec3 uvA(vec2 p, float h, float k) { return vec3((p - blow(h) * mixK.y - bxA.xy) * bxA.zw, k / nA.z); }
  vec3 uvB(vec2 p, float h, float k) { return vec3((p + blow(h) * mixK.z - bxB.xy) * bxB.zw, k / nB.z); }
  float ext(float c) { return code.x * (exp2(max(c - 1.0, 0.0) * code.y) - 1.0); }
  // over and round the flames the smoke rises off them and the air near the ground is drawn in clear, which its cells
  // (100-400 m) are too wide to hold: the share of it left at a height h there (wild.js lift does the same)
  uniform sampler2D fireT;
  float lift(vec2 u, float h) { return h > 150.0 ? 1.0 : 1.0 - 0.93 * smoothstep(0.01, 0.06, textureLod(fireT, u, 2.0).r) * (1.0 - smoothstep(12.0, 150.0, h)); }`;
  // ---------------------------------------------------------------- what stands before them
  // The storm's cloud and rain (the finest nest there) and the tornado's dust, as the cloud pass shows them less their fine
  // detail: cloud(p) the extinction (1/m) at p (m from the eye), veil() the optical depth along a ray.  The picture's cloud
  // has no depth to test against, so everything drawn over it asks here how much of it is in front.
  // cb: a volume's corner from the eye (m), 1 / its sides; ct: its top, its cell (m); dbx, dstK: the dust's box likewise, its
  // extinction a km at 1 (0: none); vE: the eye's height, the ground's under the dust
  const VEIL = `
  uniform highp sampler3D c0, c1, c2, c3, c4, dstT; uniform vec4 cb[5], dbx; uniform vec2 ct[5], vE; uniform int cN; uniform float dens, rainK, dstK;
  float vStep = 150.0;                                        // a step short enough for the volume last read
  float cl(highp sampler3D t, vec3 u) { vec2 c = textureLod(t, u, 0.0).rg * 255.0;
    float w = c.x < 0.5 ? 0.0 : pow(10.0, (c.x - 1.0) / 40.0 - 3.0), r = c.y < 0.5 ? 0.0 : pow(10.0, (c.y - 1.0) / 40.0 - 3.0);
    return 44.4 * w * smoothstep(0.0, 16.0, c.x) + rainK * 1.2 * r * min(1.0, pow(r / 1.5, 0.9)); }
  // (render.js dustAt, without its billows)
  float dst(vec3 p, float z) {
    float h = max(z - vE.y, 0.0), s = (sqrt(1.0 + 8.0 * h / 1600.0) - 1.0) * 0.5; vec2 u = (p.xy - dbx.xy) * dbx.zw, e = min(u, 1.0 - u);
    if (s > 1.0 || min(e.x, e.y) < 0.0) return 0.0;
    vec4 c = textureLod(dstT, vec3(u, s), 0.0); e = smoothstep(vec2(0.0), vec2(0.14), e); c *= e.x * e.y * (1.0 - smoothstep(0.875, 1.0, s));
    float th = mix(smoothstep(0.8, 3.0, c.r), smoothstep(0.12, 1.45, c.r), smoothstep(32.0, 52.0, length(c.gb)) * (1.0 - smoothstep(100.0, 350.0, h)));
    return mix(0.2, 1.0, 1.0 - smoothstep(120.0, 500.0, h)) * c.r * (0.03 + 0.97 * th) * mix(0.6, 1.0, th) * dstK;
  }
  float cloud(vec3 p) {
    float z = p.z + vE.x, e = 0.0; vStep = 600.0;
    for (int j = 1; j <= cN; j++) {                            // (the nests come finest first, after the box: render.js wildClouds)
      int i = j < cN ? j : 0;
      vec3 u = vec3((p.xy - cb[i].xy) * cb[i].zw, z / ct[i].x);
      if (min(u.x, min(u.y, u.z)) < 0.0 || max(u.x, max(u.y, u.z)) > 1.0) continue;
      e = i == 0 ? cl(c0, u) : i == 1 ? cl(c1, u) : i == 2 ? cl(c2, u) : i == 3 ? cl(c3, u) : cl(c4, u);
      vStep = clamp(2.5 * ct[i].y, 60.0, 600.0); break;
    }
    e *= exp(-z * 1e-3 * (0.096 + 0.0015e-3 * z));
    if (dstK > 0.0) e += dst(p, z);
    return e * dens * 1e-3;
  }
  // from a to b m along r, j 0..1 where in each step; steps as the volume there needs (a funnel is 100-200 m wide)
  float veil(vec3 r, float a, float b, float j) {
    float t = a, x = 0.0, least = (b - a) / 95.0; vStep = 150.0;
    for (int i = 0; i < 96; i++) {
      if (t >= b || x > 6.0) break;
      float ds = min(max(vStep, least), b - t); x += cloud(r * (t + j * ds)) * ds; t += ds;
    }
    return x;
  }`;
  // where there is smoke: a texel for each 8 x 8 x 4 cells, with those next to it
  const OCC = `#version 300 es
  precision highp float; precision highp sampler3D;
  uniform sampler3D q; uniform int layer; out vec4 o;
  void main() {
    ivec3 n = textureSize(q, 0), a = ivec3(ivec2(gl_FragCoord.xy) * 8, layer * 4), lo = max(a - ivec3(8, 8, 4), ivec3(0)), hi = min(a + ivec3(16, 16, 8), n);
    float m = 0.0;
    for (int k = lo.z; k < hi.z; k += 2) for (int j = lo.y; j < hi.y; j += 2) for (int i = lo.x; i < hi.x; i += 2)
      m = max(m, textureLod(q, (vec3(i, j, k) + 1.0) / vec3(n), 0.0).r);
    o = vec4(m > 0.02 ? 1.0 : 0.0);
  }`;
  const LIT = `#version 300 es
  precision highp float; precision highp sampler3D;
  uniform sampler3D q, cloudL; uniform sampler2D glowT, gndT; uniform int layer; uniform vec3 n, sun; uniform vec4 lev, code; uniform vec4 cbox; uniform vec3 at; uniform int hasC;
  out vec4 o;
  float zl(float k) { return (exp2(k / lev.y) - 1.0) / lev.x; }
  float lvl(float h) { return log2(1.0 + max(h, 0.0) * lev.x) * lev.y; }
  float ex(vec3 u) { return code.x * (exp2(max(textureLod(q, u, 0.0).r * 255.0 - 1.0, 0.0) * code.y) - 1.0); }
  float g(vec2 u) { return textureLod(gndT, u, 0.0).r; }
  void main() {
    vec2 side = n.xy * lev.w, u = gl_FragCoord.xy * 2.0 / n.xy;
    float h = zl(float(layer) + 0.5), z = h + g(u), ds = max(0.4 * lev.w, 0.12 * h), t = 0.5 * ds, ts = 0.0, tu = 0.0, td = 0.0;
    for (int i = 0; i < 40; i++) {                              // to the sun
      vec3 p = vec3(u * side, z) + sun * t; vec2 v = p.xy / side; float hp = p.z - g(v);
      if (hp > lev.z || ts > 40.0 || min(v.x, v.y) < 0.0 || max(v.x, v.y) > 1.0) break;
      if (hp < 0.0) { if (hp < -30.0) ts += 20.0; } else ts += ds * ex(vec3(v, lvl(hp) / n.z));
      t += 0.5 * ds; ds *= 1.07; t += 0.5 * ds;
    }
    for (int i = 0; i < 14; i++) {                              // straight up, and down to the ground
      float a = (float(i) + 0.5) / 14.0, k = mix(float(layer) + 0.5, n.z, a * a), dk = 2.0 * a / 14.0 * (n.z - float(layer) - 0.5);
      tu += ex(vec3(u, k / n.z)) * (zl(k + 0.5 * dk) - zl(max(k - 0.5 * dk, 0.0)));
      if (i < 6) td += ex(vec3(u, lvl(h * (float(i) + 0.5) / 6.0) / n.z)) * h / 6.0;
    }
    // the fire's light, from an area of the ground about as wide as this is high over it
    float lod = log2(max(1.0, 1.5 * h / lev.w)), near = textureLod(glowT, u, lod).r, wide = textureLod(glowT, u, lod + 1.5).r;
    float lum = (0.65 * near + 0.35 * wide) * exp(-0.22 * td) / (1.0 + h / 900.0);
    float shade = 1.0;
    if (hasC == 1) {
      vec3 c = vec3((at.xy + u * side - cbox.xy) / (cbox.zw - cbox.xy), z / at.z);
      if (min(c.x, min(c.y, c.z)) > 0.0 && max(c.x, max(c.y, c.z)) < 1.0) shade = 1.0 / (1.0 + 0.12 * (exp2(textureLod(cloudL, c, 0.0).r) - 1.0));
    }
    o = vec4(log2(1.0 + ts), log2(1.0 + tu), lum, shade);
  }`;
  const LIGHT = `
  uniform sampler3D lA, lB;
  vec4 light(vec3 a, vec3 b) { vec4 l = mix(textureLod(lA, a, 0.0), textureLod(lB, b, 0.0), mixK.x); l.xy = exp2(l.xy) - 1.0; return l; }`;
  // the light left on the ground under it, bent forward by the smoke and browned by it
  const SHADOW = `
  vec3 under(vec2 p, float h) {
    float k = lvl(h); vec3 a = uvA(p, h, k), b = uvB(p, h, k);
    if (inside(a) + inside(b) < 0.5) return vec3(1.0);
    vec4 l = light(a, b);
    return pow(0.72 * exp(-0.45 * l.x * vec3(0.82, 1.0, 1.25)) + 0.28 / (1.0 + 0.15 * l.y * vec3(0.85, 1.0, 1.2)), vec3(1.0 / 2.2));
  }`;
  const SHADE = HEAD.replace('precision highp float;', 'precision highp float; precision highp sampler3D;') + COMMON + LIGHT + SHADOW + `
  void main() {
    float d = abs(texture(geoT, q * 0.5 + 0.5).r) / s;
    if (d <= 0.0) discard;
    vec3 p = ray() * d, k = under(p.xy, p.z - gnd(p.xy));
    if (k.g > 0.996) discard;
    o = vec4(k, 1.0);
  }`;
  const MARCH = HEAD.replace('precision highp float;', 'precision highp float; precision highp sampler3D;') + COMMON + VEIL + LIGHT + SHADOW + `
  uniform sampler3D oA, oB, noiseT;
  uniform float div, hazeKm, dayK, expo, pix; uniform int steps, bare; uniform float grow; uniform vec3 sun, amb, drift; uniform vec2 zr, eyeN;
  const mat3 TURN = mat3(0.36, 0.48, -0.8, -0.8, 0.6, 0.0, 0.48, 0.64, 0.6);
  float hg(float c, float g) { return (1.0 - g * g) / (12.566 * pow(1.0 + g * g - 2.0 * g * c, 1.5)); }
  vec3 aces(vec3 x) { return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0.0, 1.0); }
  void main() {
    o = vec4(0.0);
    ivec2 sz = textureSize(geoT, 0), px = min(ivec2(gl_FragCoord.xy * div), sz - 1);
    float g = abs(texelFetch(geoT, px, 0).r) / s;
    vec2 e = (vec2(px) + 0.5) / vec2(sz) * 2.0 - 1.0;
    vec3 r = normalize(fw + rt * e.x * tanF.x + up * e.y * tanF.y), inv = 1.0 / mix(r, vec3(1e-6), lessThan(abs(r), vec3(1e-6)));
    vec2 pad = abs(windS) * 1.4 * max(mixK.y, mixK.z);
    vec3 lo = vec3(min(bxA.xy, bxB.xy) - pad, zr.x), hi = vec3(max(bxA.xy + 1.0 / bxA.zw, bxB.xy + 1.0 / bxB.zw) + pad, zr.y);
    vec3 ta = lo * inv, tb = hi * inv, mn = min(ta, tb), mx = max(ta, tb);
    float t0 = max(0.0, max(mn.x, max(mn.y, mn.z))), t1 = min(mx.x, min(mx.y, mx.z));
    if (g > 0.0) t1 = min(t1, g);
    if (t1 <= t0) return;
    float jit = fract(52.9829189 * fract(dot(floor(gl_FragCoord.xy), vec2(0.06711056, 0.00583715))));
    float low = smoothstep(0.02, 0.45, sun.z), cth = dot(r, sun);
    vec3 SUN = mix(vec3(1.0, 0.55, 0.28) * 2.4, vec3(1.0, 0.95, 0.88) * 3.4, low) * dayK;
    vec3 haze = mix(vec3(0.70, 0.62, 0.55), vec3(0.64, 0.71, 0.80), low) * mix(0.025, 1.0, dayK);
    // (the forward peak held down: even thin smoke has scattered it round)
    float p1 = mix(hg(cth, 0.62), hg(cth, -0.2), 0.25); p1 /= 1.0 + 6.0 * p1;
    float p2 = mix(hg(cth, 0.31), hg(cth, -0.1), 0.25), p3 = hg(cth, 0.1);
    float t = t0, T = 1.0, Tc = 1.0, tc = 0.0, A = 0.0, first = 1.0, ground_ = 1.0; vec3 C = vec3(0.0); vec4 L = vec4(0.0);
    float cell = lev.w, tStart = jit; vec3 sunT = TURN * sun * 70.0; bool above = false;
    for (int i = 0; i < steps; i++) {
      if (t >= t1 || T * Tc < 0.012) break;
      float ds = min(min(5.0 + grow * t, max(0.8 * cell, 1.15 * (t1 - t) / float(steps - i))), t1 - t + 0.01);
      vec3 p = r * (t + ds * tStart);
      float gz_ = gnd(p.xy), h = p.z - gz_;
      // the basic map's ground, which is not in the geometry (coarse here: an eye in a hollow of it starts under it)
      if (h >= 0.0) above = true;
      if (bare == 1 && g <= 0.0 && h < (above && r.z < 0.0 ? 0.0 : -25.0)) {
        ground_ = dot(under(p.xy, 0.0), vec3(0.3, 0.5, 0.2)); break; }
      h = max(h, 0.0);
      float k = lvl(h);
      vec3 a = uvA(p.xy, h, k), b = uvB(p.xy, h, k);
      float ia = inside(a), ib = inside(b);
      if (max(ia * textureLod(oA, a, 0.0).r, ib * textureLod(oB, b, 0.0).r) < 0.5) {
        // nothing within a texel of the coarse map: on by one (8 cells across, 4 levels up or down)
        float dz = 0.7 * (exp2(max(k - 4.0, 0.0) / lev.y) * (exp2(4.0 / lev.y) - 1.0)) / lev.x;
        float hop = max(ds, min(7.0 * cell / max(length(r.xy), 1e-4), dz / max(abs(r.z), 1e-4)));
        if (first < 0.5 && cN > 0) { tc += veil(r, t, t + hop, jit); Tc = exp(-tc); }
        t += hop; continue;
      }
      // the shapes the grid is too coarse for: billows that ride with the wind and rise, less of them far off
      // (turned and bent, or its repeats line up along the front)
      vec3 w = TURN * (vec3(p.xy + eyeN, h) - drift);
      w += 420.0 * (textureLod(noiseT, w / 5300.0, 1.0).gar - 0.5);
      float foot = max(t * pix, 0.35 * ds);
      vec4 n1 = textureLod(noiseT, w / 1400.0, max(0.0, log2(foot * 64.0 / 1400.0)));
      vec3 wv = (n1.gba - 0.5) * vec3(1.5, 1.5, 0.9) * min(1.0, 0.3 + h / 250.0);
      a.xy += wv.xy * cell * bxA.zw; b.xy += wv.xy * cell * bxB.zw; float kz = wv.z * min(k, 1.0); a.z += kz / nA.z; b.z += kz / nB.z;
      float ca = ia * textureLod(qA, a, 0.0).r * 255.0, cb_ = ib * textureLod(qB, b, 0.0).r * 255.0;
      float c = max(ca, cb_);
      if (c > 1.5) {
        vec3 w2 = w.yzx / 370.0 + 0.7 * n1.bga; float l2 = max(0.0, log2(foot * 64.0 / 370.0));
        float n = 1.15 * (n1.b - 0.5) + 0.75 * (textureLod(noiseT, w2, l2).b - 0.5);
        if (t < 900.0) n += 0.5 * (1.0 - t / 900.0) * (textureLod(noiseT, w.zxy / 83.0, max(0.0, log2(foot * 64.0 / 83.0))).b - 0.5);
        float edge = 1.0 - smoothstep(60.0, 190.0, c), add = (n * mix(95.0, 115.0, edge) - 5.0 - 7.0 * edge) * smoothstep(0.0, 50.0, c);
        float x = lift(b.xy, h) * mix(ext(ca + add * step(1.5, ca)), ext(cb_ + add * step(1.5, cb_)), mixK.x), al = 1.0 - exp(-x * ds);
        if (al > 0.0015) {
          if (first > 0.5) {
            first = 0.0; L = light(a, b);
            if (cN > 0) tc += veil(r, 0.0, t + 0.5 * ds, jit);
          } else { L = light(a, b); if (cN > 0) tc += ds > 150.0 ? veil(r, t, t + ds, jit) : cloud(p) * ds; }
          Tc = exp(-tc);
          // lit billows: the detail's own slope toward the sun
          float ns = 1.15 * (textureLod(noiseT, (w + sunT) / 1400.0, max(0.0, log2(foot * 64.0 / 1400.0))).b - 0.5) + 0.75 * (textureLod(noiseT, (w + sunT).yzx / 370.0 + 0.7 * n1.bga, l2).b - 0.5);
          float rel = clamp(1.0 + 2.2 * (n - ns), 0.35, 1.7) , ts = L.x, tu = L.y;
          vec3 br = vec3(0.8, 1.0, 1.28);
          vec3 S = SUN * L.w * rel * 4.0 * (p1 * exp(-ts * br) + 0.5 * p2 * exp(-0.4 * ts * br) + 0.25 * p3 * exp(-0.16 * ts * br));
          S += SUN * L.w * max(sun.z, 0.0) * 0.55 * rel * (1.0 / (1.0 + 0.3 * ts * br) - exp(-0.3 * ts * br));
          S += amb * (0.16 + 0.62 / (1.0 + 0.35 * tu * br));
          // what each scattering takes, more of the blue: grey-white where it is thin or in the sun, brown deep inside
          S *= 0.52 * pow(vec3(0.89, 0.79, 0.67), vec3(1.0 + 1.5 * (1.0 - exp(-0.35 * min(ts, tu + 2.0)))));
          S += vec3(1.0, 0.36, 0.07) * L.z * (0.17 + 0.13 * n) * mix(0.35, 1.0, smoothstep(0.0, 400.0, t));
          S = mix(S, haze, 1.0 - exp(-t * 1e-3 / hazeKm));
          C += Tc * T * al * S; A += Tc * T * al; T *= 1.0 - al;
        }
      } else if (first < 0.5 && cN > 0) { tc += ds > 150.0 ? veil(r, t, t + ds, jit) : cloud(p) * ds; Tc = exp(-tc); }
      t += ds;
    }
    if (A > 0.0) o = vec4(pow(aces(C / A * 0.85 * expo), vec3(1.0 / 2.2)) * A, A);
    o.a = 1.0 - (1.0 - o.a) * mix(1.0, ground_, Tc);
  }`;
  const UP = `#version 300 es
  precision highp float;
  uniform sampler2D src, geoT; uniform float div; out vec4 o;
  float dist(ivec2 p) { float d = abs(texelFetch(geoT, p, 0).r); return d > 0.0 ? log2(d) : 20.0; }
  void main() {
    ivec2 px = ivec2(gl_FragCoord.xy), n = textureSize(src, 0), sz = textureSize(geoT, 0), c = ivec2(gl_FragCoord.xy / div);
    float d = dist(px), W = 0.0, near = 1e9; vec4 C = vec4(0.0), one = vec4(0.0);
    for (int j = -1; j <= 1; j++) for (int i = -1; i <= 1; i++) {
      ivec2 q = clamp(c + ivec2(i, j), ivec2(0), n - 1);
      vec4 v = texelFetch(src, q, 0);
      vec2 f = (vec2(q) + 0.5) * div - gl_FragCoord.xy;
      float e = abs(dist(min(ivec2((vec2(q) + 0.5) * div), sz - 1)) - d), w = exp(-dot(f, f) / (1.1 * div * div)) / (1e-3 + step(0.15, e) * e * e * 400.0 + 1.0);
      C += v * w; W += w;
    }
    o = C / W;
    if (o.a < 0.0015) discard;
  }`;
  // the fire's sprites (near by the flames are a volume: flames.js).  a: offset from the eye (m), half width; b: kind (0 a far flame, 1 an ember), alpha, seed,
  // half height / half width
  const BV = `#version 300 es
  precision highp float; precision highp sampler3D;
  layout(location = 0) in vec4 a; layout(location = 1) in vec4 b;
  uniform mat4 VP; uniform vec3 eye, rt; uniform float s, k; uniform int hasS; uniform vec2 lean;` + COMMON + VEIL + `
  out vec2 v; out float vd; flat out vec4 vb; flat out float see, size;
  void main() {
    int c = int[6](0, 1, 2, 2, 1, 3)[gl_VertexID];
    v = vec2(float(c % 2) * 2.0 - 1.0, float(c / 2) * 2.0 - 1.0);
    float H = a.w * b.w, up = v.y * 0.5 + 0.5;
    vec3 p = a.xyz + rt * v.x * a.w + vec3(b.x < 0.5 ? lean * up * up * 2.0 * H : vec2(0.0), v.y * H);
    float D = length(a.xyz), tau = D * k;
    // the smoke between: a part of it, for a flame shines through, and near the fire the smoke (its cells 100-400 m) stands over it
    if (hasS == 1) for (int i = 0; i < 10; i++) {
      vec3 e = a.xyz * (float(i) + 0.5) / 10.0; float h = max(0.0, e.z - gnd(e.xy)), l = lvl(h); vec3 u = uvB(e.xy, h, l);
      tau += 0.4 * inside(u) * lift(u.xy, h) * ext(textureLod(qB, u, 0.0).r * 255.0) * D / 10.0;
    }
    if (cN > 0 || dstK > 0.0) tau += veil(a.xyz / max(D, 1.0), 0.0, D, 0.5);
    see = exp(-tau) * (b.x < 0.5 ? smoothstep(1350.0, 1500.0, D) : 1.0); vd = length(p) * s; vb = b; size = H;
    gl_Position = see < 0.01 ? vec4(2.0, 2.0, 2.0, 1.0) : VP * vec4(eye + p * s, 1.0);
  }`;
  const BF = `#version 300 es
  precision highp float;
  in vec2 v; in float vd; flat in vec4 vb; flat in float see, size; uniform sampler2D geoT; uniform vec2 res; uniform float s, t, dayK;
  out vec4 o;
  float h21(vec2 p) { p = fract(p * vec2(123.34, 456.21)); p += dot(p, p + 45.32); return fract(p.x * p.y); }
  float vn(vec2 p) { vec2 i = floor(p), f = fract(p); f = f * f * (3.0 - 2.0 * f);
    return mix(mix(h21(i), h21(i + vec2(1, 0)), f.x), mix(h21(i + vec2(0, 1)), h21(i + vec2(1, 1)), f.x), f.y); }
  float fb(vec2 p) { return vn(p) * 0.5 + vn(p * 2.1 + 7.3) * 0.3 + vn(p * 4.3 + 3.1) * 0.2; }
  void main() {
    float g = abs(texture(geoT, gl_FragCoord.xy / res).r), a = vb.y * see * (g > 0.0 ? clamp((g - vd) / (1.5 * s) + 1.0, 0.0, 1.0) : 1.0);
    if (a < 0.004) discard;
    if (vb.x > 0.5) { float e = smoothstep(1.0, 0.0, dot(v, v)) * a; o = vec4(vec3(1.0, 0.55, 0.16) * e * 1.4, e * 0.4); return; }
    // tongues: narrow at the top, torn by what rises through them (the rise, m/s, about as the root of the height)
    float y = v.y * 0.5 + 0.5, m = max(size, 0.4), rise = t * (1.1 + 1.0 / sqrt(m)), sd = vb.z * 57.0;
    float wx = v.x + (fb(vec2(v.x * 1.3 + sd, y * 1.6 - rise * 0.9)) - 0.5) * 1.1 * y;
    float n = fb(vec2(wx * 2.3 + sd, y * 1.9 - rise)), tip = 0.62 + 0.38 * vn(vec2(sd, t * 1.7));
    float body = (1.0 - pow(abs(wx), 1.7) * (0.75 + 1.5 * y)) * (1.0 - y / tip);
    float q = body * 1.25 + (n - 0.52) * (0.55 + 1.3 * y), foot = smoothstep(0.0, 0.16, y - 0.13 * wx * wx - 0.10 * n), e = smoothstep(0.06, 0.34, q) * smoothstep(1.0, 0.8, abs(v.x)) * foot * smoothstep(0.98, 0.70, y + 0.22 * (n - 0.5)) * a;
    if (e < 0.004) discard;
    float hot = clamp((q * 1.05 - 0.35 * y) * (0.55 + 0.45 * smoothstep(0.02, 0.3, y)), 0.0, 1.0);
    vec3 c = mix(vec3(0.62, 0.09, 0.012), vec3(1.0, 0.36, 0.05), smoothstep(0.05, 0.38, hot));
    c = mix(c, vec3(1.0, 0.74, 0.27), smoothstep(0.35, 0.72, hot)); c = mix(c, vec3(1.0, 0.95, 0.72), smoothstep(0.72, 1.05, hot));
    o = vec4(c * e * 1.15, e * mix(0.8, 0.5, y));
  }`;
  // the fire's light on what stands near it: the brightest of its flames, gathered into a few lamps
  const GLOW = HEAD + RING + VEIL + `
  uniform sampler2D albT; uniform vec4 lamp[12]; uniform int lamps; uniform float amt;    // lamp: from the eye m, m of flame
  void main() {
    float d = abs(texture(geoT, q * 0.5 + 0.5).r) / s;
    if (d <= 0.0 || d > 1500.0) discard;
    vec3 p = ray() * d, n = normalize(cross(dFdx(p), dFdy(p))); if (dot(n, p) > 0.0) n = -n;
    float L = 0.0;
    for (int i = 0; i < lamps; i++) { vec3 e = lamp[i].xyz - p; float r2 = dot(e, e) + 9.0; L += lamp[i].w * lamp[i].w * (0.35 + 0.65 * max(0.0, dot(n, e) / sqrt(r2))) / r2; }
    L = amt * L / (1.0 + 0.5 * amt * L);
    vec4 v; float e = ring(p.xy, v) ? v.b * v.b * step(0.0, v.g) * smoothstep(0.5, 0.9, abs(n.z)) : 0.0;
    if (L + e < 0.004) discard;
    o = vec4(vec3(1.1, 0.24, 0.03) * e + L * vec3(1.0, 0.42, 0.11) * (0.10 + pow(texture(albT, q * 0.5 + 0.5).rgb, vec3(0.8))), 0.0);
    if (cN > 0 || dstK > 0.0) o *= exp(-veil(ray(), 0.0, d, 0.5));
  }`;
  let P = null, fbo = null, fboTex = null, scarTex = null, scarKey = -1, bva = null, bbuf = null, failed = false;
  const drift = [0, 0]; let last = 0;
  // programs compiled on the driver's own threads: null until all of a group are done (the drive goes on meanwhile)
  const jobs = {};
  function make(c, name, list) {
    const gl = c.gl, par = gl.getExtension('KHR_parallel_shader_compile');
    const j = jobs[name] || (jobs[name] = Object.entries(list).map(([k, src]) => {
      const p = gl.createProgram();
      src.forEach((t, i) => { const h = gl.createShader(i ? gl.FRAGMENT_SHADER : gl.VERTEX_SHADER); gl.shaderSource(h, t); gl.compileShader(h); gl.attachShader(p, h); });
      gl.linkProgram(p);
      return [k, p];
    }));
    if (par && !j.every(q => gl.getProgramParameter(q[1], par.COMPLETION_STATUS_KHR))) return null;
    delete jobs[name];
    for (const [k, p] of j) {
      if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(k + ': ' + (gl.getAttachedShaders(p).map(h => gl.getShaderInfoLog(h)).join('') || gl.getProgramInfoLog(p)));
      p.u = {};
      for (let i = gl.getProgramParameter(p, gl.ACTIVE_UNIFORMS) - 1; i >= 0; i--) { const n = gl.getActiveUniform(p, i).name; p.u[n.replace('[0]', '')] = gl.getUniformLocation(p, n); }
    }
    return Object.fromEntries(j);
  }
  function ready(c) {
    if (P || failed) return !!P;
    try {
      const gl = c.gl;
      P = make(c, 'base', { ground: [V, GROUND], fog: [V, FOG], bill: [BV, BF], glow: [V, GLOW] });
      if (!P) return false;
      fbo = gl.createFramebuffer(); scarTex = gl.createTexture();
      bva = gl.createVertexArray(); bbuf = gl.createBuffer();
      gl.bindVertexArray(bva); gl.bindBuffer(gl.ARRAY_BUFFER, bbuf);
      for (const i of [0, 1]) { gl.enableVertexAttribArray(i); gl.vertexAttribPointer(i, 4, gl.FLOAT, false, 32, 16 * i); gl.vertexAttribDivisor(i, 1); }
      gl.bindVertexArray(null);
    } catch (e) { failed = true; P = null; console.warn('snow and fire picture:', e.message); }
    return !!P;
  }
  function basis(view, W, H) {
    const f = view.target.map((v, i) => v - view.eye[i]), l = Math.hypot(...f) || 1, fw = f.map(v => v / l), u = view.up || [0, 0, 1];
    let r = [fw[1] * u[2] - fw[2] * u[1], fw[2] * u[0] - fw[0] * u[2], fw[0] * u[1] - fw[1] * u[0]];
    const rl = Math.hypot(...r) || 1; r = r.map(v => v / rl);
    const t = Math.tan(view.fov / 2);
    return { fw, rt: r, up: [r[1] * fw[2] - r[2] * fw[1], r[2] * fw[0] - r[0] * fw[2], r[0] * fw[1] - r[1] * fw[0]], tan: [t * W / H, t] };
  }
  function common(c, p, b) {
    const gl = c.gl, u = p.u;
    gl.useProgram(p); gl.bindVertexArray(c.vao);
    gl.uniform3f(u.fw, ...b.fw); gl.uniform3f(u.rt, ...b.rt); gl.uniform3f(u.up, ...b.up); gl.uniform2f(u.tanF, ...b.tan); gl.uniform1f(u.s, c.s);
    gl.activeTexture(gl.TEXTURE7); gl.bindTexture(gl.TEXTURE_2D, c.gb.dist); gl.uniform1i(u.geoT, 7);
  }
  // ---------------------------------------------------------------- the smoke's textures
  // K.old, K.cur: the pictures shown (the older fading into the newer), K.next: the one coming in
  const K = { old: null, cur: null, next: null, f: 1, over: 5, fbo: null, half: null, at: 0, drift: [0, 0, 0], passes: 0 };
  // (grow: a step's growth a metre from the eye, enough for the steps to reach some 10 km or more through smoke)
  const TIER = [{ div: 3, steps: 48, grow: 0.12 }, { div: 2, steps: 84, grow: 0.075 }, { div: 2, steps: 128, grow: 0.05 }];
  const tier = v => TIER[v.quality ? (+v.nestStep === 1 || v.still ? 2 : 1) : 0];       // (Settings: Cloud smoothing, Tornado detail)
  function tex(gl, target, ifmt, w, h, d, fmt, type, data, filter, mips) {
    const t = gl.createTexture(), wrap = gl.CLAMP_TO_EDGE;
    gl.activeTexture(gl.TEXTURE0); gl.bindTexture(target, t);
    if (d) gl.texImage3D(target, 0, ifmt, w, h, d, 0, fmt, type, data); else gl.texImage2D(target, 0, ifmt, w, h, 0, fmt, type, data);
    if (mips) gl.generateMipmap(target);
    for (const [k, v] of [[gl.TEXTURE_MIN_FILTER, mips ? gl.LINEAR_MIPMAP_LINEAR : filter], [gl.TEXTURE_MAG_FILTER, filter], [gl.TEXTURE_WRAP_S, wrap], [gl.TEXTURE_WRAP_T, wrap], [gl.TEXTURE_WRAP_R, wrap]]) gl.texParameteri(target, k, v);
    return t;
  }
  const drop = (gl, k) => { if (k) for (const t of [k.q, k.occ, k.lit, k.glow, k.gnd]) gl.deleteTexture(t); return null; };
  function letGo(gl) { if (typeof Flames !== 'undefined') Flames.letGo(gl); noSmoke(gl); }
  // (alone while a fire burns without a picture of its smoke yet: its flames keep their textures)
  function noSmoke(gl) {
    if (!K.cur && !K.next) return;
    K.old = drop(gl, K.old); K.cur = drop(gl, K.cur); K.next = drop(gl, K.next); K.f = 1;
    if (K.half) { gl.deleteTexture(K.half.tex); K.half = null; }
  }
  function begin(c, p) {
    const gl = c.gl, gz = c.view.wildGround || (() => c.view.wildGz);
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1); gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false); gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, false);
    const gx = p.nx >> 2, gy = p.ny >> 2, g = new Float32Array(gx * gy);
    let lo = 1e9, hi = -1e9;
    for (let j = 0; j < gy; j++) for (let i = 0; i < gx; i++) {
      const h = gz(p.x0 + (i + 0.5) * p.nx / gx * p.dx, p.y0 + (j + 0.5) * p.ny / gy * p.dx) || 0;
      g[j * gx + i] = h; lo = Math.min(lo, h); hi = Math.max(hi, h);
    }
    const B = gl.UNSIGNED_BYTE, T3 = gl.TEXTURE_3D, T2 = gl.TEXTURE_2D;
    K.next = { p, lo, hi, step: 0, k: 0, lx: p.nx >> 1, ly: p.ny >> 1, ox: Math.ceil(p.nx / 8), oy: Math.ceil(p.ny / 8), oz: Math.ceil(p.nz / 4),
      top: (Math.pow(p.r, p.nz) - 1) / (p.r - 1) * p.dz0,
      q: tex(gl, T3, gl.R8, p.nx, p.ny, p.nz, gl.RED, B, null, gl.LINEAR), glow: tex(gl, T2, gl.R8, p.nx, p.ny, 0, gl.RED, B, p.glow, gl.LINEAR, true),
      gnd: tex(gl, T2, gl.R16F, gx, gy, 0, gl.RED, gl.FLOAT, g, gl.LINEAR) };
    const n = K.next;
    n.occ = tex(gl, T3, gl.R8, n.ox, n.oy, n.oz, gl.RED, B, null, gl.NEAREST); n.lit = tex(gl, T3, gl.RGBA16F, n.lx, n.ly, p.nz, gl.RGBA, gl.HALF_FLOAT, null, gl.LINEAR);
  }
  const lev = p => [(p.r - 1) / p.dz0, 1 / Math.log2(p.r), (Math.pow(p.r, p.nz) - 1) / (p.r - 1) * p.dz0, p.dx];
  function bind(gl, u, unit, target, t) { gl.activeTexture(gl.TEXTURE0 + unit); gl.bindTexture(target, t); if (u) gl.uniform1i(u, unit); }
  // a layer of the picture's own coarse map or light a draw
  function layers(c, prog, t, w, h, from, to, set) {
    const gl = c.gl, u = prog.u;
    if (!K.fbo) K.fbo = gl.createFramebuffer();
    gl.bindFramebuffer(gl.FRAMEBUFFER, K.fbo); gl.viewport(0, 0, w, h);
    gl.useProgram(prog); gl.bindVertexArray(c.vao);
    gl.disable(gl.BLEND); gl.disable(gl.DEPTH_TEST); gl.disable(gl.CULL_FACE);
    set(u);
    for (let k = from; k < to; k++) { gl.framebufferTextureLayer(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, t, 0, k); gl.uniform1i(u.layer, k); gl.drawArrays(gl.TRIANGLES, 0, 3); K.passes++; }
  }
  function lit(c, n, from, to) {
    const gl = c.gl, p = n.p, sun = c.view.sun, cl = c.clouds ? c.clouds()[0] : null;
    layers(c, P.lit, n.lit, n.lx, n.ly, from, to, u => {
      bind(gl, u.q, 0, gl.TEXTURE_3D, n.q); bind(gl, u.glowT, 1, gl.TEXTURE_2D, n.glow); bind(gl, u.gndT, 2, gl.TEXTURE_2D, n.gnd); bind(gl, u.cloudL, 3, gl.TEXTURE_3D, cl && cl.light);
      gl.uniform3f(u.n, p.nx, p.ny, p.nz); gl.uniform3f(u.sun, ...sun); gl.uniform4f(u.lev, ...lev(p)); gl.uniform4f(u.code, p.lo * p.ext, 1 / p.k, 0, 0);
      gl.uniform1i(u.hasC, cl && cl.light ? 1 : 0);
      if (cl) { gl.uniform4f(u.cbox, 0, 0, cl.box[2] - cl.box[0], cl.box[3] - cl.box[1]); gl.uniform3f(u.at, p.x0 - cl.box[0], p.y0 - cl.box[1], cl.top); }
    });
    n.sun = sun.slice();
  }
  // a few frames' work for each new picture, a piece a frame
  function pump(c) {
    const w = c.view.wild, gl = c.gl, pics = w.smoke, now = performance.now();
    if (!pics) { noSmoke(gl); return; }
    if (failed) return;
    if (!P.march) try { const more = make(c, 'smoke', { occ: [V, OCC], lit: [V, LIT], shade: [V, SHADE], march: [V, MARCH], up: [V, UP] }); if (!more) return; P = { ...P, ...more }; }
      catch (e) { failed = true; console.warn('smoke picture:', e.message); return; }
    const dt = Math.min(0.1, (now - K.at) / 1000), newest = pics[pics.length - 1]; K.at = now;
    if (K.cur && K.f < 1) K.f = Math.min(1, K.f + dt / K.over);
    const n = K.next, have = n || K.cur, held = c.gb.fbo;
    if (n) {
      if (n.step === 0) {                                      // its bytes
        const a = n.k, b = Math.min(n.p.nz, a + 10), L = n.p.nx * n.p.ny;
        gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1); gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false); gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, false);
        gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_3D, n.q);
        gl.texSubImage3D(gl.TEXTURE_3D, 0, 0, 0, a, n.p.nx, n.p.ny, b - a, gl.RED, gl.UNSIGNED_BYTE, n.p.q.subarray(a * L, b * L));
        n.k = b; if (b === n.p.nz) { n.step = 1; n.k = 0; }
      } else if (n.step === 1) {
        layers(c, P.occ, n.occ, n.ox, n.oy, 0, n.oz, u => bind(gl, u.q, 0, gl.TEXTURE_3D, n.q)); n.step = 2;
      } else if (n.step === 2) {
        const b = Math.min(n.p.nz, n.k + 8); lit(c, n, n.k, b); n.k = b; if (b === n.p.nz) { n.step = 3; }
      } else if (K.f >= 1 || !K.cur) {                         // shown, once the fade before it is over
        const was = K.cur;
        K.old = drop(gl, K.old); K.old = was; K.cur = n; K.next = null;
        if (was && n.p.t > was.p.t && n.p.t - was.p.t < 120) { K.f = 0; K.over = Math.max(0.3, Math.min(8, (n.p.got - was.p.got) / 1000)); }
        else { K.old = drop(gl, K.old); K.f = 1; }
      }
      gl.bindFramebuffer(gl.FRAMEBUFFER, held);
    } else if (!have || have.p.id !== newest.id) begin(c, newest);
    else if (K.f >= 1 && K.cur.sun.reduce((q, v, i) => q + v * c.view.sun[i], 0) < 0.9998) { lit(c, K.cur, 0, K.cur.p.nz); gl.bindFramebuffer(gl.FRAMEBUFFER, held); }
  }
  // the two pictures, for shade, march and the flames (units 0-6)
  function smokeU(c, p) {
    const gl = c.gl, u = p.u;
    if (!K.cur) { bind(gl, u.qB, 1, gl.TEXTURE_3D, null); bind(gl, u.gndT, 2, gl.TEXTURE_2D, null); if (u.fireT) bind(gl, u.fireT, 14, gl.TEXTURE_2D, null); return; }
    const E = c.view.eye, B = K.cur, A = K.f < 1 && K.old ? K.old : B, wv = c.view.wild.wind, T3 = gl.TEXTURE_3D;
    bind(gl, u.qA, 0, T3, A.q); bind(gl, u.qB, 1, T3, B.q); bind(gl, u.gndT, 2, gl.TEXTURE_2D, B.gnd);
    if (u.fireT) bind(gl, u.fireT, 14, gl.TEXTURE_2D, B.glow);
    if (u.lA) { bind(gl, u.lA, 3, T3, A.lit); bind(gl, u.lB, 4, T3, B.lit); }
    if (u.oA) { bind(gl, u.oA, 5, T3, A.occ); bind(gl, u.oB, 6, T3, B.occ); }
    const bx = k => [k.p.x0 - E[0], k.p.y0 - E[1], 1 / (k.p.nx * k.p.dx), 1 / (k.p.ny * k.p.dx)], gap = Math.min(15, B.p.t - A.p.t);
    gl.uniform4f(u.bxA, ...bx(A)); gl.uniform4f(u.bxB, ...bx(B)); gl.uniform3f(u.nA, A.p.nx, A.p.ny, A.p.nz); gl.uniform3f(u.nB, B.p.nx, B.p.ny, B.p.nz);
    gl.uniform4f(u.lev, ...lev(B.p)); gl.uniform4f(u.code, B.p.lo * B.p.ext, 1 / B.p.k, 0, 0); gl.uniform1f(u.eyeZ, E[2]);
    gl.uniform4f(u.mixK, A === B ? 1 : K.f, A === B ? 0 : gap * K.f, A === B ? 0 : gap * (1 - K.f), 0); gl.uniform2f(u.windS, wv[0], wv[1]);
  }
  // the clouds and the tornado's dust for VEIL: the five volumes' units and the dust's
  function veilU(c, u, at) {
    const gl = c.gl, v = c.view, E = v.eye, cl = c.clouds ? c.clouds() : [], cb = new Float32Array(20), ct = new Float32Array(10).fill(1), d = c.dust ? c.dust() : null;
    const from = b => [b[0] - E[0], b[1] - E[1], 1 / (b[2] - b[0]), 1 / (b[3] - b[1])];
    for (let i = 0; i < 5; i++) {
      const k = cl[i]; bind(gl, u['c' + i], at[i], gl.TEXTURE_3D, k ? k.tex : null);
      if (k) { cb.set(from(k.box), 4 * i); ct[2 * i] = k.top; ct[2 * i + 1] = k.cell || 200; }
    }
    bind(gl, u.dstT, at[5], gl.TEXTURE_3D, d ? d.tex : null);
    gl.uniform4fv(u.cb, cb); gl.uniform2fv(u.ct, ct); gl.uniform1i(u.cN, Math.min(5, cl.length));
    gl.uniform1f(u.dens, v.density === undefined ? 1 : v.density); gl.uniform1f(u.rainK, v.rain === undefined ? 1 : v.rain);
    gl.uniform1f(u.dstK, d ? d.k : 0); if (d) gl.uniform4f(u.dbx, ...from(d.box));
    gl.uniform2f(u.vE, E[2], d ? (v.wildGround || (() => v.wildGz || 0))((d.box[0] + d.box[2]) / 2, (d.box[1] + d.box[3]) / 2) || 0 : 0);
  }
  const fireU = (c, p) => { smokeU(c, p); veilU(c, p.u, [3, 4, 5, 6, 11, 12]); };       // (the flames' and the sprites' other units: 0-2, 7-10, 14)
  function smokeDraw(c, b, dt) {
    const gl = c.gl, v = c.view, w = v.wild, q = tier(v), hw = Math.ceil(c.W / q.div), hh = Math.ceil(c.H / q.div), held = gl.getParameter(gl.FRAMEBUFFER_BINDING);
    const A = K.f < 1 && K.old ? K.old : K.cur, B = K.cur, nt = v.night || { dayK: 1, expo: 1, moonK: 0 }, day = nt.dayK === undefined ? 1 : nt.dayK, E = v.eye;
    K.drift[0] += dt * w.rate * w.wind[0] * 1.15; K.drift[1] += dt * w.rate * w.wind[1] * 1.15; K.drift[2] += dt * w.rate * 3;
    if (!K.half || K.half.w !== hw || K.half.h !== hh) {
      if (K.half) gl.deleteTexture(K.half.tex);
      K.half = { w: hw, h: hh, tex: tex(gl, gl.TEXTURE_2D, gl.RGBA16F, hw, hh, 0, gl.RGBA, gl.HALF_FLOAT, null, gl.NEAREST) };
    }
    if (!K.fbo) K.fbo = gl.createFramebuffer();
    gl.bindFramebuffer(gl.FRAMEBUFFER, K.fbo); gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, K.half.tex, 0);
    gl.viewport(0, 0, hw, hh); gl.disable(gl.BLEND);
    const p = P.march, u = p.u;
    common(c, p, b); smokeU(c, p);
    bind(gl, u.noiseT, 8, gl.TEXTURE_3D, c.noise);
    veilU(c, u, [9, 10, 11, 12, 13, 15]);
    gl.uniform1f(u.div, q.div); gl.uniform1i(u.steps, q.steps); gl.uniform1f(u.grow, q.grow); gl.uniform1i(u.bare, v.world ? 0 : 1);
    gl.uniform1f(u.hazeKm, v.haze > 0 ? v.haze : 180); gl.uniform1f(u.dayK, day); gl.uniform1f(u.expo, nt.expo || 1); gl.uniform1f(u.pix, 2 * b.tan[1] / hh);
    gl.uniform3f(u.sun, ...v.sun); gl.uniform3f(u.drift, ...K.drift); gl.uniform2f(u.eyeN, E[0], E[1]);
    const sky = (0.8 + 15.5 * Math.sqrt(Math.max(v.sun[2], 0))) / 12.96, fl = v.flash && v.flash.amb || [0, 0, 0], nk = nt.moonK || 0;
    gl.uniform3f(u.amb, ...[[0.40, 0.006, 0.010], [0.50, 0.008, 0.011], [0.68, 0.016, 0.013]].map((k, i) => k[0] * sky * day + (k[1] + k[2] * nk) * (1 - day) + fl[i]));
    gl.uniform2f(u.zr, Math.min(A.lo, B.lo) - E[2] - 5, Math.max(A.hi, B.hi) + Math.max(A.top, B.top) - E[2]);
    gl.drawArrays(gl.TRIANGLES, 0, 3); K.passes++;
    gl.bindFramebuffer(gl.FRAMEBUFFER, held); gl.viewport(0, 0, c.W, c.H);
    gl.useProgram(P.up); gl.enable(gl.BLEND); gl.blendFuncSeparate(gl.ONE, gl.ONE_MINUS_SRC_ALPHA, gl.ZERO, gl.ONE);
    bind(gl, P.up.u.src, 0, gl.TEXTURE_2D, K.half.tex); bind(gl, P.up.u.geoT, 7, gl.TEXTURE_2D, c.gb.dist); gl.uniform1f(P.up.u.div, q.div);
    gl.drawArrays(gl.TRIANGLES, 0, 3); K.passes++;
  }
  // c: { gl, vao, gb, s (box units a metre), VP, eye (box), W, H, view, noise, clouds() }; leaves gb.fbo bound
  let flames = null, noFlames = false;                         // the volume's programs, and whether it is on this frame
  function flamesOn(c) {
    if (noFlames || typeof Flames === 'undefined') return false;
    const m = c.view.wild.seg && typeof Wild !== 'undefined' && Wild.burnMap ? Wild.burnMap() : null;
    try {
      if (m && !flames && !(flames = make(c, 'flames', Flames.list(COMMON + VEIL, UP)))) return false;
      const on = Flames.prepare(c, flames, m);
      if (m) { const gl = c.gl; gl.bindFramebuffer(gl.FRAMEBUFFER, c.gb.fbo); gl.viewport(0, 0, c.gb.w, c.gb.h); gl.enable(gl.DEPTH_TEST); }
      return on;
    } catch (e) { noFlames = true; console.warn('flames:', e.message); return false; }
  }
  let lit3 = false;
  function ringU(c, u) {
    const gl = c.gl, F = lit3 ? Flames.S : null;
    gl.uniform1i(u.rings, F ? 1 : 0); bind(gl, u.nearT, 8, gl.TEXTURE_2D, F && F.ring[0]); bind(gl, u.farT, 9, gl.TEXTURE_2D, F && F.ring[1]);
    if (F) { gl.uniform4f(u.ringN, ...F.at2[0]); gl.uniform4f(u.ringF, ...F.at2[1]); }
  }
  function ground(c) {
    const w = c.view.wild;
    if (!w || !ready(c)) return;
    pump(c);
    lit3 = flamesOn(c);
    if (!w.snow && !w.scar && !K.cur) return;
    const gl = c.gl, b = basis(c.view, c.W, c.H), p = P.ground, u = p.u, E = c.view.eye;
    gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
    if (fboTex !== c.gb.col) { gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, c.gb.col, 0); fboTex = c.gb.col; }
    gl.viewport(0, 0, c.gb.w, c.gb.h);
    gl.disable(gl.DEPTH_TEST); gl.disable(gl.CULL_FACE); gl.enable(gl.BLEND);
    if (w.snow || w.scar) {
      common(c, p, b); ringU(c, u);
      gl.uniform1f(u.snow, w.snow || 0); gl.uniform2f(u.eyeN, E[0] % 8192, E[1] % 8192);
      gl.uniform1i(u.hasScar, w.scar ? 1 : 0);
      gl.activeTexture(gl.TEXTURE6); gl.bindTexture(gl.TEXTURE_2D, scarTex); gl.uniform1i(u.scarT, 6);
      if (w.scar) {
        const g = w.scar;
        if (scarKey !== g.key) {
          scarKey = g.key;
          gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
          gl.texImage2D(gl.TEXTURE_2D, 0, gl.R32F, g.nx, g.ny, 0, gl.RED, gl.FLOAT, g.a);
          for (const [k, v] of [[gl.TEXTURE_MIN_FILTER, gl.NEAREST], [gl.TEXTURE_MAG_FILTER, gl.NEAREST], [gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE], [gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE]]) gl.texParameteri(gl.TEXTURE_2D, k, v);
        }
        gl.uniform2f(u.scarO, g.x0 - E[0], g.y0 - E[1]); gl.uniform2f(u.scarN, g.nx, g.ny); gl.uniform1f(u.scarC, g.cell); gl.uniform1f(u.now, w.t);
      }
      gl.blendFuncSeparate(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA, gl.ZERO, gl.ONE);       // (its alpha holds the light)
      gl.drawArrays(gl.TRIANGLES, 0, 3);
    }
    if (K.cur) {                                                                       // the smoke's shadow
      common(c, P.shade, b); smokeU(c, P.shade);
      gl.blendFuncSeparate(gl.ZERO, gl.SRC_COLOR, gl.ZERO, gl.ONE);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
    }
    gl.disable(gl.BLEND); gl.enable(gl.DEPTH_TEST);
    gl.bindFramebuffer(gl.FRAMEBUFFER, c.gb.fbo);
  }
  const rnd = n => { const x = Math.sin(n * 127.1) * 43758.5453; return x - Math.floor(x); };
  // the far flames (beyond the volume's reach), worked out again when wild.js traces the front: [x, y, foot z, height, half width, id]
  const MAX = 600;
  let kept = { seg: null, at: [] };
  function fires(w, E, gz) {
    if (kept.seg === w.seg) return kept.at;
    const out = [];
    for (const g of w.seg || []) {
      const dx = g[2] - g[0], dy = g[3] - g[1], L = Math.hypot(dx, dy), n = Math.max(1, Math.round(L / 18));
      if (L < 0.1 || Math.hypot((g[0] + g[2]) / 2 - E[0], (g[1] + g[3]) / 2 - E[1]) < 1300) continue;
      for (let i = 0; i < n && out.length < MAX; i++) {
        const id = Math.round(g[0] * 3 + g[1] * 7) + i * 13, f = (i + rnd(id)) / n, H = g[4] * (0.6 + 0.8 * rnd(id + 2)), x = g[0] + dx * f, y = g[1] + dy * f;
        if (H > 0.2) out.push([x, y, gz(x, y), H, Math.max(0.3 * H, 10), id]);
      }
    }
    kept = { seg: w.seg, at: out };
    return out;
  }
  function billboards(w, E, gz) {
    const t = performance.now() / 1000, out = [], [u, v] = w.wind || [0, 0];
    const put = (x, y, z, r, kind, al, sd, tall) => { const o = [x - E[0], y - E[1], z - E[2]]; out.push([Math.hypot(...o), ...o, r, kind, al, sd, tall]); };
    for (const [x, y, g, h, wide, id] of fires(w, E, gz)) { const H = h * (0.88 + 0.12 * Math.sin(t * 5 + id)); put(x, y, g + H * 0.5 - 0.3, wide, 0, 0.95, rnd(id + 3), H * 0.5 / wide); }
    let sparks = 0;
    for (const [x, y, h, z] of typeof Flames === 'undefined' ? [] : Flames.S.hot) {
      const d = Math.hypot(x - E[0], y - E[1]);
      if (h < 1.5 || d > 350) continue;
      const id = Math.round(x * 3 + y * 7), g = z === undefined ? gz(x, y) : z;
      for (let q = 0; q < 5 && sparks < 500; q++) {
        sparks++;
        const n = Math.floor(t * (0.16 + 0.12 * rnd(id + q + 20)) + rnd(id + q + 30)), f = t * (0.16 + 0.12 * rnd(id + q + 20)) + rnd(id + q + 30) - n, a = f * 5, up = 3 + 6 * rnd(id + q + 40);
        put(x + 26 * (rnd(id + q + n) - 0.5) + u * a + 1.5 * Math.sin(t * 3 + id + q), y + 26 * (rnd(id + q + n + 50) - 0.5) + v * a + 1.5 * Math.cos(t * 2.3 + id * 1.7 + q), g + h * 0.6 + up * a * (1 - 0.4 * f), 0.05 + 0.0011 * d, 1, 1 - f, 0, 1);
      }
    }
    return out.sort((a, b) => b[0] - a[0]);
  }
  function over(c) {
    const w = c.view.wild;
    if (!w || (!w.fog && !w.seg && !K.cur) || !ready(c)) return;
    const gl = c.gl, b = basis(c.view, c.W, c.H), E = c.view.eye, now = performance.now(), dt = Math.min(0.1, (now - last) / 1000), t = now / 1000 % 3600;
    last = now; drift[0] += dt * w.wind[0]; drift[1] += dt * w.wind[1];
    gl.enable(gl.BLEND);
    if (w.fog) {
      const p = P.fog, u = p.u;
      common(c, p, b);
      gl.uniform1f(u.k, w.fog.k); gl.uniform1f(u.top, w.fog.top); gl.uniform1f(u.eyeZ, E[2] - c.view.wildGz); gl.uniform1f(u.t, t);
      gl.uniform3f(u.col, ...w.fog.col); gl.uniform2f(u.drift, ...drift);
      gl.blendFuncSeparate(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA, gl.ZERO, gl.ONE);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
    }
    if (w.seg) {                                              // its light, under the smoke
      const L = lit3 ? Flames.S.lamps : [];
      if (L.length) {
        const p = P.glow, u = p.u, day = (c.view.night || {}).dayK === undefined ? 1 : c.view.night.dayK, A = new Float32Array(48);
        common(c, p, b); ringU(c, u); veilU(c, u, [3, 4, 5, 6, 11, 12]);
        L.forEach((q, i) => A.set([q[0] - E[0], q[1] - E[1], q[2] - E[2], q[3]], 4 * i));
        gl.uniform4fv(u.lamp, A); gl.uniform1i(u.lamps, L.length); gl.uniform1f(u.amt, (1.1 - 0.75 * day) * (0.93 + 0.07 * Math.sin(t * 9) * Math.sin(t * 5.3)));
        bind(gl, u.albT, 0, gl.TEXTURE_2D, c.gb.col);
        gl.blendFuncSeparate(gl.ONE, gl.ONE, gl.ZERO, gl.ONE);
        gl.drawArrays(gl.TRIANGLES, 0, 3);
      }
    }
    if (K.cur) smokeDraw(c, b, dt);
    if (lit3) Flames.draw(c, fireU, !!K.cur);
    if (w.seg) {
      const list = billboards(w, E, c.view.wildGround || (() => c.view.wildGz));
      if (list.length) {
        const A = new Float32Array(8 * list.length);
        list.forEach((q, i) => A.set(q.slice(1), 8 * i));
        const p = P.bill, u = p.u;
        gl.useProgram(p); gl.bindVertexArray(bva);
        gl.bindBuffer(gl.ARRAY_BUFFER, bbuf); gl.bufferData(gl.ARRAY_BUFFER, A, gl.STREAM_DRAW);
        gl.uniformMatrix4fv(u.VP, false, c.VP); gl.uniform3f(u.eye, ...c.eye); gl.uniform3f(u.rt, ...b.rt);
        gl.uniform1f(u.s, c.s); gl.uniform2f(u.res, c.W, c.H); gl.uniform1f(u.t, t); gl.uniform1f(u.k, w.fog ? 0.5 * w.fog.k : 0.00003);
        gl.uniform1i(u.hasS, K.cur ? 1 : 0); fireU(c, p);
        gl.uniform1f(u.dayK, (c.view.night || {}).dayK === undefined ? 1 : c.view.night.dayK);
        const wv = Math.hypot(...w.wind), tilt = Math.min(0.55, 0.026 * wv) / Math.max(wv, 0.1); gl.uniform2f(u.lean, w.wind[0] * tilt, w.wind[1] * tilt);
        gl.activeTexture(gl.TEXTURE7); gl.bindTexture(gl.TEXTURE_2D, c.gb.dist); gl.uniform1i(u.geoT, 7);
        gl.blendFuncSeparate(gl.ONE, gl.ONE_MINUS_SRC_ALPHA, gl.ZERO, gl.ONE); gl.enable(gl.BLEND);
        gl.drawArraysInstanced(gl.TRIANGLES, 0, 6, list.length);
      }
    }
    gl.disable(gl.BLEND);
  }
  return { ground, over, letGo, _src: { V, GROUND, FOG, OCC, LIT, SHADE, MARCH, UP, BV, BF }, _smoke: K, _billboards: billboards, failed: () => failed || noFlames };
})();
if (typeof window !== 'undefined') window.WildFx = WildFx;
if (typeof module !== 'undefined') module.exports = WildFx;
