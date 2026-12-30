'use strict';
// The fire near the eye, as a volume (wildfx.js draws it over the smoke; wild.js has the fire):
//   burn    where it burns, over the ground: two maps round the eye (0.5 and 3 m a texel) made each frame from the model's
//           arrival times.  Between those (30 m apart) the front goes unevenly, as through patchy fuel; each spot flares up,
//           burns down in its own time and is left glowing.
//   gas     what the flames do: a small patch of burning ground solved as moving gas on the GPU (carried, made to rise by its
//           heat, swelling where it burns, kept incompressible by a pressure solve), periodic, in units of the flame's own
//           height L and sqrt(L / g): flames of any size move alike in those (Froude), so one patch serves them all.
//   march   rays through boxes over the burning cells and tree crowns: the gas's heat there, leaned by the wind, lit by itself
// Nothing here runs without a fire within FAR m.
const Flames = (() => {
  const FAR = 1500, NW = 128;                             // m; the arrival window's cells a side
  const NX = 72, NZ = 64, COLS = 8, U = 24;               // the gas: cells a side, up, slices a row of its atlas, cells to a flame height
  const RINGS = [256, 1536], RN = 512;                    // m a side of the burn maps, texels
  const V = `#version 300 es
  void main() { gl_Position = vec4(gl_VertexID == 1 ? 3.0 : -1.0, gl_VertexID == 2 ? 3.0 : -1.0, 0.0, 1.0); }`;
  const NOISE = `
  float h21(vec2 p) { uvec2 u = uvec2(ivec2(p)) * uvec2(1597334673u, 3812015801u); uint n = (u.x ^ u.y) * 1597334673u; return float((n ^ (n >> 15)) & 0xffffffu) / 16777215.0; }
  float vn(vec2 p) { vec2 i = floor(p), f = fract(p); f = f * f * (3.0 - 2.0 * f);
    return mix(mix(h21(i), h21(i + vec2(1, 0)), f.x), mix(h21(i + vec2(0, 1)), h21(i + vec2(1, 1)), f.x), f.y); }
  vec2 vn2(vec2 p) { return vec2(vn(p), vn(p + 91.7)) - 0.5; }`;
  const BURN = `#version 300 es
  precision highp float;
  uniform highp sampler2D arr; uniform vec4 win; uniform vec2 o, eyeN; uniform float side, now, n; out vec4 c;
  // win: the window's corner from the eye, its cell m, cells; c: flame height m, s since the fire came, glow 0-1
  ` + NOISE + `
  // (the shifts are kept gentler than their own widths, or the front would fold over itself into islands)
  void main() {
    vec2 p = o + gl_FragCoord.xy / n * side, w = p + eyeN;
    vec2 g = (p + 17.0 * vn2(w / 37.0) + 3.0 * vn2(w / 9.0) + 0.7 * vn2(w / 2.3) - win.xy) / win.z - 0.5, f = fract(g); ivec2 i = ivec2(floor(g));
    c = vec4(0.0, -99.0, 0.0, 1.0);
    if (min(i.x, i.y) < 0 || max(i.x, i.y) >= int(win.w) - 1) return;
    vec2 a = mix(mix(texelFetch(arr, i, 0).rg, texelFetch(arr, i + ivec2(1, 0), 0).rg, f.x), mix(texelFetch(arr, i + ivec2(0, 1), 0).rg, texelFetch(arr, i + ivec2(1, 1), 0).rg, f.x), f.y);
    float age = now - a.x; if (age <= 0.0) return;
    float k = 0.6 * vn(w / 3.3) + 0.4 * vn(w / 0.9), res = mix(8.0, 26.0, smoothstep(2.0, 12.0, a.y));       // s it flames
    float on = smoothstep(0.0, 2.5, age) * (1.0 - smoothstep(0.5 * res, 1.6 * res, age + res * (k - 0.5)));
    float late = 0.22 * smoothstep(0.70, 0.84, k) * (1.0 - smoothstep(res, 6.0 * res, age));                    // logs, clumps
    c = vec4(a.y * (0.45 + 1.0 * k) * max(on, late), age, exp(-age / 90.0) * smoothstep(0.48, 0.85, vn(w / 1.3) * 0.6 + 0.4 * k), 1.0);
  }`;
  // ---- the gas, its slices side by side in one picture: xyz the velocity (flame heights a unit of time), w the heat 0-1
  const ATLAS = `#version 300 es
  precision highp float; precision highp int;
  const ivec3 N = ivec3(${NX}, ${NX}, ${NZ}); const int C = ${COLS};
  ivec2 at(ivec3 c) { c.xy = (c.xy % N.xy + N.xy) % N.xy; c.z = clamp(c.z, 0, N.z - 1); return c.xy + ivec2(c.z % C, c.z / C) * N.xy; }
  ivec3 cell() { ivec2 p = ivec2(gl_FragCoord.xy), s = p / N.xy; return ivec3(p - s * N.xy, s.y * C + s.x); }`;
  const STEP = ATLAS + `
  uniform highp sampler2D q; uniform float dt, t; out vec4 o;
  vec4 tri(vec3 p) { vec3 f = fract(p); ivec3 i = ivec3(floor(p));
    #define F(a, b, c) texelFetch(q, at(i + ivec3(a, b, c)), 0)
    return mix(mix(mix(F(0,0,0), F(1,0,0), f.x), mix(F(0,1,0), F(1,1,0), f.x), f.y), mix(mix(F(0,0,1), F(1,0,1), f.x), mix(F(0,1,1), F(1,1,1), f.x), f.y), f.z); }
  float h(ivec2 p, int m) { p = (p % m + m) % m; uvec2 u = uvec2(p) * uvec2(1597334673u, 3812015801u); return float((u.x ^ u.y) * 1597334673u) / 4294967295.0; }
  float pn(vec2 x, int m) { ivec2 i = ivec2(floor(x)); vec2 f = fract(x); f = f * f * (3.0 - 2.0 * f);
    vec4 v = vec4(h(i, m), h(i + ivec2(1, 0), m), h(i + ivec2(0, 1), m), h(i + ivec2(1, 1), m)); v = 0.5 + 0.5 * sin(6.2832 * v + t * (1.1 + 1.7 * v.wzyx));
    return mix(mix(v.x, v.y, f.x), mix(v.z, v.w, f.x), f.y); }
  vec3 vel(ivec3 c) { return texelFetch(q, at(c), 0).xyz; }
  vec3 curl(ivec3 c) { vec3 a = vel(c + ivec3(1,0,0)) - vel(c - ivec3(1,0,0)), b = vel(c + ivec3(0,1,0)) - vel(c - ivec3(0,1,0)), d = vel(c + ivec3(0,0,1)) - vel(c - ivec3(0,0,1));
    return 0.5 * vec3(b.z - d.y, d.x - a.z, a.y - b.x); }
  void main() {
    ivec3 c = cell(); vec4 s = texelFetch(q, at(c), 0);
    s = tri(vec3(c) - s.xyz * dt * ${U}.0);
    // the small eddies the grid wears away, given back (vorticity confinement)
    vec3 w = curl(c), g = 0.5 * vec3(length(curl(c + ivec3(1,0,0))) - length(curl(c - ivec3(1,0,0))), length(curl(c + ivec3(0,1,0))) - length(curl(c - ivec3(0,1,0))), length(curl(c + ivec3(0,0,1))) - length(curl(c - ivec3(0,0,1))));
    s.xyz += dt * 5.0 * cross(g / (length(g) + 1e-4), w);
    s.z += dt * 3.2 * s.w;                                   // it rises by its heat,
    s.w = max(0.0, s.w * exp(-0.55 * dt) - 0.42 * dt);       // burns out as it goes,
    s.xyz *= exp(-dt * (0.12 + 3.0 * smoothstep(0.8, 1.0, float(c.z) / float(N.z))));
    if (c.z < 3) {                                           // and is made at the ground, in clumps that come and go
      vec2 x = vec2(c.xy) / float(N.x); float k = 0.55 * pn(x * 5.0, 5) + 0.45 * pn(x * 12.0, 12);
      s.w = max(s.w, smoothstep(0.36, 0.62, k)); s.z = max(s.z, 0.0);
    }
    o = clamp(s, vec4(-5.0, -5.0, -5.0, 0.0), vec4(5.0, 5.0, 7.0, 1.0));
  }`;
  const DIV = ATLAS + `
  uniform highp sampler2D q; out vec4 o; vec4 a(ivec3 c) { return texelFetch(q, at(c), 0); }
  void main() { ivec3 c = cell(); float dn = c.z == 0 ? 0.0 : a(c - ivec3(0,0,1)).z;
    o = vec4(0.5 * (a(c + ivec3(1,0,0)).x - a(c - ivec3(1,0,0)).x + a(c + ivec3(0,1,0)).y - a(c - ivec3(0,1,0)).y + a(c + ivec3(0,0,1)).z - dn)
      - (c.z < 14 ? 0.05 * a(c).w : 0.0)); }`;                // (the heat it gets makes it swell)
  const PRES = ATLAS + `
  uniform highp sampler2D p, d; out vec4 o; float a(ivec3 c) { return c.z >= N.z ? 0.0 : texelFetch(p, at(c), 0).r; }
  void main() { ivec3 c = cell(); o = vec4((a(c + ivec3(1,0,0)) + a(c - ivec3(1,0,0)) + a(c + ivec3(0,1,0)) + a(c - ivec3(0,1,0)) + a(c + ivec3(0,0,1)) + a(c - ivec3(0,0,1)) - texelFetch(d, at(c), 0).r) / 6.0); }`;
  const PROJ = ATLAS + `
  uniform highp sampler2D q, p; out vec4 o; float a(ivec3 c) { return c.z >= N.z ? 0.0 : texelFetch(p, at(c), 0).r; }
  void main() { ivec3 c = cell(); o = texelFetch(q, at(c), 0);
    o.xyz -= 0.5 * vec3(a(c + ivec3(1,0,0)) - a(c - ivec3(1,0,0)), a(c + ivec3(0,1,0)) - a(c - ivec3(0,1,0)), a(c + ivec3(0,0,1)) - a(c - ivec3(0,0,1)));
    if (c.z == 0) o.z = max(o.z, 0.0); }`;
  // its heat into the volume the rays go through, eight slices a pass
  const FILL = ATLAS + `
  uniform highp sampler2D q; uniform int k;
  ${[...Array(8).keys()].map(i => `layout(location = ${i}) out vec4 o${i};`).join(' ')}
  void main() { ivec2 c = ivec2(gl_FragCoord.xy); ${[...Array(8).keys()].map(i => `o${i} = vec4(texelFetch(q, at(ivec3(c, k + ${i})), 0).a);`).join(' ')} }`;
  // ---- the boxes.  a: the corner from the eye (m), its side, a tree's share of its fire (0: ground); z: the ground at its four
  // corners from the eye; b: its height m, and a tree's height, crown radius, seed
  const BOXV = COMMON => `#version 300 es
  precision highp float; precision highp sampler3D;
  layout(location = 0) in vec4 a; layout(location = 1) in vec4 z; layout(location = 2) in vec4 b;
  uniform mat4 VP; uniform vec3 eye; uniform float s, k; uniform int hasS;` + COMMON + `
  out vec3 vp; flat out vec4 va, vz, vb; flat out float see;
  void main() {
    int i = int[36](0,2,1,1,2,3, 4,5,6,5,7,6, 0,1,4,1,5,4, 2,6,3,3,6,7, 0,4,2,2,4,6, 1,3,5,3,7,5)[gl_VertexID];
    float lo = min(min(z.x, z.y), min(z.z, z.w)), hi = max(max(z.x, z.y), max(z.z, z.w));
    vp = vec3(a.xy + a.z * vec2(i & 1, i >> 1 & 1), (i & 4) == 0 ? lo - 0.3 : hi + b.x);
    vec3 m = vec3(a.xy + 0.5 * a.z, lo + 0.35 * b.x); float D = length(m), tau = D * k;
    if (hasS == 1) for (int j = 0; j < 10; j++) {              // the smoke between: a part of it, for a flame shines through
      vec3 e = m * (float(j) + 0.5) / 10.0; float h = max(0.0, e.z - gnd(e.xy)), l = lvl(h); vec3 u = uvB(e.xy, h, l);
      tau += 0.4 * inside(u) * lift(u.xy, h) * ext(textureLod(qB, u, 0.0).r * 255.0) * D / 10.0;
    }
    if (cN > 0 || dstK > 0.0) tau += veil(m / max(D, 1.0), 0.0, D, 0.5);      // the cloud, rain and tornado dust between
    see = exp(-tau); va = a; vz = z; vb = b;
    gl_Position = see < 0.01 ? vec4(2.0, 2.0, 2.0, 1.0) : VP * vec4(eye + vp * s, 1.0);
  }`;
  const MARCH = `#version 300 es
  precision highp float; precision highp sampler3D;
  in vec3 vp; flat in vec4 va, vz, vb; flat in float see;
  uniform sampler2D geoT, near, far; uniform sampler3D gas; uniform vec4 ringN, ringF; uniform vec2 eyeN, tileN, wind; uniform float s, div, L, t, dayK, pix;
  out vec4 o;` + NOISE + `
  const float K = ${(U / NX).toFixed(5)};
  vec4 burn(vec2 p) { vec2 u = (p - ringN.xy) * ringN.z; return min(min(u.x, u.y), min(1.0 - u.x, 1.0 - u.y)) > 0.01 ? textureLod(near, u, 0.0) : textureLod(far, (p - ringF.xy) * ringF.z, 0.0); }
  void main() {
    vec3 r = normalize(vp), iv = 1.0 / (r + vec3(equal(r, vec3(0.0))) * 1e-6);
    float lo = min(min(vz.x, vz.y), min(vz.z, vz.w)) - 0.3, hi = max(max(vz.x, vz.y), max(vz.z, vz.w)) + vb.x;
    vec3 A = (vec3(va.xy, lo) ) * iv, B = vec3(va.xy + va.z, hi) * iv, mn = min(A, B), mx = max(A, B);
    float t0 = max(max(mn.x, mn.y), max(mn.z, 0.1)), t1 = min(mx.x, min(mx.y, mx.z)), g = abs(texelFetch(geoT, min(ivec2(gl_FragCoord.xy * div), textureSize(geoT, 0) - 1), 0).r) / s;
    bool tree = va.w > 0.0;
    if (g > 0.0) t1 = min(t1, g + (tree ? 0.6 * vb.z : 0.0));    // (a crown is no wall to its own fire)
    if (t1 <= t0) discard;
    float W = length(wind), ds = max((tree ? 0.05 * vb.y : 0.075 * min(L, 16.0)), max(t0 * pix * 2.5, (t1 - t0) / 40.0));
    float x = t0 + 0.6 * ds * fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(0.06711056, 0.00583715))) + 0.618 * fract(t * 7.0));
    vec3 C = vec3(0.0); float T = 1.0;
    vec2 dir = W > 0.1 ? wind / W : vec2(0.0);
    for (int i = 0; i < 72; i++) {
      if (x > t1 || T < 0.02) break;
      float st = ds; vec3 p = r * x; vec2 u = (p.xy - va.xy) / va.z; float H, z, m = 1.0; vec2 q;
      float gust = 0.65 + 0.7 * vn((p.xy + eyeN - wind * t) / 37.0);
      if (tree) {                                              // from all through its crown to well over it
        z = p.z - vz.x - 0.12 * vb.y; H = vb.y * (0.85 + 0.35 * vb.w) * (0.35 + 0.65 * va.w);
        float up = max(z, 0.0); q = p.xy - dir * up * min(0.8, W * gust / (2.6 * sqrt(9.8 * H)));
        float R = vb.z * 1.15, f = length(q - va.xy - 0.5 * va.z + dir * 0.0) / R; m = 1.0 - smoothstep(0.35, 1.05, f + 0.35 * up / H);
        if (z < 0.0) m = 0.0;
      } else {
        z = p.z - mix(mix(vz.x, vz.y, u.x), mix(vz.z, vz.w, u.x), u.y);
        float Hd = max(L, 0.5); q = p.xy - dir * max(z, 0.0) * min(1.3, W * gust / (2.2 * sqrt(9.8 * Hd)));
        H = burn(q).r; m = z < -0.1 ? 0.0 : smoothstep(0.12, 0.5, H);
        st = max(ds * mix(0.4, 1.0, smoothstep(0.0, 0.35 * L, z)), x * pix * 2.0);
      }
      if (m > 0.0 && z < 1.9 * H) {
        float zn = max(z, 0.0) / H, lg = log2(clamp(tree ? 0.55 * vb.y : H, 0.5, 64.0)), l0 = exp2(floor(lg)), fz = fract(lg);
        // (the gas at the flame's own size, between the two nearest powers of two)
        vec2 w = q + tileN; float v = (zn * ${U}.0 + 1.5) / ${NZ}.0;
        float e = mix(textureLod(gas, vec3(w / l0 * K, v), 0.0).r, textureLod(gas, vec3(w / (2.0 * l0) * K + 0.31, v), 0.0).r, fz);
        float fine = textureLod(gas, vec3(w.yx / l0 * 1.7 * K + 0.37, (zn * ${(1.7 * U).toFixed(1)} + 5.0) / ${NZ}.0), 0.0).r;
        float h = (0.78 * e + 0.42 * fine * smoothstep(0.02, 0.25, e)) * m - 0.10 - 0.10 * zn;
        float d = smoothstep(0.0, 0.22, h);
        if (d > 0.004) {
          float hot = clamp(h * 1.28 + 0.07 - 0.16 * zn, 0.0, 1.0), sig = d * 3.0 * mix(0.3, 1.0, smoothstep(0.0, 0.3, zn)) / (tree ? 0.45 * vb.y : max(H, 0.4)), al = 1.0 - exp(-sig * st);
          vec3 c = mix(vec3(0.75, 0.07, 0.006), vec3(1.7, 0.42, 0.04), smoothstep(0.08, 0.36, hot));
          c = mix(c, vec3(2.3, 0.95, 0.15), smoothstep(0.32, 0.66, hot)); c = mix(c, vec3(3.0, 1.75, 0.5), smoothstep(0.66, 0.98, hot));
          C += T * al * c; T *= 1.0 - al;
        }
        // the soot it leaves over it, lit from below
        float so = smoothstep(0.03, 0.2, e * m) * (1.0 - d) * smoothstep(0.5, 1.1, zn) * (1.0 - smoothstep(1.5, 1.9, zn)), al = 1.0 - exp(-so * 1.3 / max(H, 2.0) * st);
        C += T * al * (vec3(0.055, 0.048, 0.044) * (0.2 + 0.8 * dayK) + vec3(0.30, 0.075, 0.012) * exp(-1.6 * zn)); T *= 1.0 - al;
      }
      x += st;
    }
    if (T > 0.996) discard;
    o = vec4(C, 1.0 - T) * see;
  }`;
  const S = { prog: null, fbo: null, gas: [], vol: null, pr: [], div: null, ring: [], arr: null, half: null, va: null, buf: null, cur: 0, pc: 0, at: 0, T: 0, L: 2, key: '', win: null, boxes: [], lamps: [], hot: [], steps: 0, dead: false };
  const mod = (a, n) => a - Math.floor(a / n) * n;
  function tex(gl, w, h, i, f, t, filter, d) {
    const x = gl.createTexture(), k = d ? gl.TEXTURE_3D : gl.TEXTURE_2D;
    gl.activeTexture(gl.TEXTURE0); gl.bindTexture(k, x);
    if (d) gl.texImage3D(k, 0, i, w, h, d, 0, f, t, null); else gl.texImage2D(k, 0, i, w, h, 0, f, t, null);
    gl.texParameteri(k, gl.TEXTURE_MIN_FILTER, filter); gl.texParameteri(k, gl.TEXTURE_MAG_FILTER, filter);
    for (const q of [gl.TEXTURE_WRAP_S, gl.TEXTURE_WRAP_T]) gl.texParameteri(k, q, d ? gl.REPEAT : gl.CLAMP_TO_EDGE);
    if (d) gl.texParameteri(k, gl.TEXTURE_WRAP_R, gl.CLAMP_TO_EDGE);
    return x;
  }
  function setup(gl, P) {
    S.prog = P; S.fbo = gl.createFramebuffer();
    const w = NX * COLS, h = NX * Math.ceil(NZ / COLS), HF = gl.HALF_FLOAT, N = gl.NEAREST;
    S.gas = [0, 1].map(() => tex(gl, w, h, gl.RGBA16F, gl.RGBA, HF, N)); S.pr = [0, 1].map(() => tex(gl, w, h, gl.R16F, gl.RED, HF, N)); S.div = tex(gl, w, h, gl.R16F, gl.RED, HF, N);
    S.vol = tex(gl, NX, NX, gl.R16F, gl.RED, HF, gl.LINEAR, NZ);
    S.layers = [...Array(NZ / 8).keys()].map(j => {
      const f = gl.createFramebuffer(), at = [...Array(8).keys()].map(i => gl.COLOR_ATTACHMENT0 + i); gl.bindFramebuffer(gl.FRAMEBUFFER, f);
      at.forEach((a, i) => gl.framebufferTextureLayer(gl.FRAMEBUFFER, a, S.vol, 0, 8 * j + i)); gl.drawBuffers(at); return f;
    });
    S.ring = RINGS.map(() => tex(gl, RN, RN, gl.RGBA16F, gl.RGBA, HF, gl.LINEAR)); S.arr = tex(gl, NW, NW, gl.RG32F, gl.RG, gl.FLOAT, N);
    for (const x of [...S.gas, ...S.pr]) { target(gl, x, w, h); gl.clearBufferfv(gl.COLOR, 0, [0, 0, 0, 0]); }
    S.va = gl.createVertexArray(); S.buf = gl.createBuffer(); gl.bindVertexArray(S.va); gl.bindBuffer(gl.ARRAY_BUFFER, S.buf);
    for (const i of [0, 1, 2]) { gl.enableVertexAttribArray(i); gl.vertexAttribPointer(i, 4, gl.FLOAT, false, 48, 16 * i); gl.vertexAttribDivisor(i, 1); }
    gl.bindVertexArray(null);
  }
  function letGo(gl) {
    if (!S.prog) return;
    for (const x of [...S.gas, ...S.pr, S.div, S.vol, ...S.ring, S.arr, S.half && S.half.tex]) gl.deleteTexture(x || null);
    for (const f of [S.fbo, ...S.layers]) gl.deleteFramebuffer(f); gl.deleteVertexArray(S.va); gl.deleteBuffer(S.buf);
    Object.assign(S, { prog: null, half: null, key: '', win: null, boxes: [], lamps: [], hot: [] });
  }
  const target = (gl, x, w, h) => { gl.bindFramebuffer(gl.FRAMEBUFFER, S.fbo); gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, x, 0); gl.viewport(0, 0, w, h); };
  const bind = (gl, u, i, x, k) => { gl.activeTexture(gl.TEXTURE0 + i); gl.bindTexture(k || gl.TEXTURE_2D, x); gl.uniform1i(u, i); };
  function gasStep(c, dt) {
    const gl = c.gl, P = S.prog, w = NX * COLS, h = NX * Math.ceil(NZ / COLS);
    const run = (p, to, set) => { gl.useProgram(p); set(p.u); target(gl, to, w, h); gl.drawArrays(gl.TRIANGLES, 0, 3); };
    S.T += dt; S.steps++;
    run(P.step, S.gas[1 - S.cur], u => { bind(gl, u.q, 0, S.gas[S.cur]); gl.uniform1f(u.dt, dt); gl.uniform1f(u.t, S.T); }); S.cur = 1 - S.cur;
    run(P.div, S.div, u => bind(gl, u.q, 0, S.gas[S.cur]));
    for (let i = 0; i < 14; i++) { run(P.pres, S.pr[1 - S.pc], u => { bind(gl, u.p, 0, S.pr[S.pc]); bind(gl, u.d, 1, S.div); }); S.pc = 1 - S.pc; }
    run(P.proj, S.gas[1 - S.cur], u => { bind(gl, u.q, 0, S.gas[S.cur]); bind(gl, u.p, 1, S.pr[S.pc]); }); S.cur = 1 - S.cur;
  }
  function toVolume(gl) {
    const p = S.prog.fill; gl.useProgram(p); bind(gl, p.u.q, 0, S.gas[S.cur]); gl.viewport(0, 0, NX, NX);
    S.layers.forEach((f, i) => { gl.bindFramebuffer(gl.FRAMEBUFFER, f); gl.uniform1i(p.u.k, 8 * i); gl.drawArrays(gl.TRIANGLES, 0, 3); });
  }
  // the arrival times and flame heights round the eye, those to come guessed from the fire's rate next to them
  function arrivals(m, E, a = new Float32Array(2 * NW * NW)) {
    const c = m.cell, lo = (e, o) => o + Math.floor((e - o) / c - NW / 2) * c, x0 = lo(E[0], m.x0), y0 = lo(E[1], m.y0);   // (on the model's own cells)
    for (let j = 0; j < NW; j++) for (let i = 0; i < NW; i++) m.at(x0 + (i + 0.5) * c, y0 + (j + 0.5) * c, a, 2 * (j * NW + i));
    let edge = [];
    for (let k = 0; k < NW * NW; k++) if (a[2 * k] >= 0) edge.push(k);
    for (let r = 0; r < 2; r++) {
      const got = new Map();
      for (const k of edge) {
        const i = k % NW, j = (k - i) / NW, ros = Math.max(0.03, Math.min(6, Math.pow(a[2 * k + 1] / Math.max(m.fk, 0.1), 1 / 0.46)));
        for (const [p, q, l] of [[1, 0, 1], [-1, 0, 1], [0, 1, 1], [0, -1, 1], [1, 1, 1.41], [1, -1, 1.41], [-1, 1, 1.41], [-1, -1, 1.41]]) {
          const e = i + p, f = j + q, n = f * NW + e;
          if (e < 0 || f < 0 || e >= NW || f >= NW || a[2 * n] >= 0) continue;
          const t = Math.max(a[2 * k] + l * c / ros, m.t + 9), was = got.get(n);
          if (!was || t < was[0]) got.set(n, [t, a[2 * k + 1]]);
        }
      }
      edge = []; for (const [n, v] of got) { a[2 * n] = v[0]; a[2 * n + 1] = v[1]; edge.push(n); }
    }
    for (let k = 0; k < NW * NW; k++) if (a[2 * k] < 0) a[2 * k] = m.t + 900;
    return { x: E[0], y: E[1], x0, y0, c, a, t: m.t };
  }
  function window_(gl, m, E) {
    if (S.key === m.key && S.win && Math.hypot(S.win.x - E[0], S.win.y - E[1]) < 300 && m.t - S.win.t < 8) return;
    S.win = arrivals(m, E, S.win ? S.win.a : undefined); S.key = m.key;
    gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, S.arr); gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false); gl.pixelStorei(gl.UNPACK_ALIGNMENT, 4);
    gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, NW, NW, gl.RG, gl.FLOAT, S.win.a);
  }
  // the boxes to go through, [x, y, side, share, z x 4, height, tree's height, crown radius, seed], and the lamps for its light
  function boxes(E, gz, now) {
    const { x0, y0, c, a } = S.win, out = [], zs = new Map(), hs = [];
    const z = (i, j) => { const k = j * 1000 + i; let v = zs.get(k); if (v === undefined) zs.set(k, v = gz(x0 + i * c, y0 + j * c) || 0); return v; };
    for (let j = 1; j < NW - 1; j++) for (let i = 1; i < NW - 1; i++) {
      const x = x0 + i * c, y = y0 + j * c, d = Math.hypot(x + c / 2 - E[0], y + c / 2 - E[1]);
      if (d > FAR) continue;
      let burnt = false, young = false, h = 0; const tail = d < 250 ? 160 : 45;
      for (let q = -1; q <= 1; q++) for (let p = -1; p <= 1; p++) { const k = 2 * ((j + q) * NW + i + p), t = a[k]; if (t <= now) { burnt = true; h = Math.max(h, a[k + 1]); } if (t > now - tail) young = true; }
      if (!burnt || !young || h < 0.15) continue;
      const own = now - a[2 * (j * NW + i)]; if (own > 0 && own < 40) hs.push([x + c / 2, y + c / 2, h]);
      out.push([x, y, c, 0, z(i, j), z(i + 1, j), z(i, j + 1), z(i + 1, j + 1), 1.9 * 1.45 * h, 0, 0, 0]);
    }
    const link = typeof WorldLink !== 'undefined' && WorldLink.burning ? WorldLink.burning(E[0], E[1], 900) : [], trees = [];
    for (const [x, y, g, cr, h, age, sd] of link) {
      const k = Math.min(1, age / 6) * Math.max(0, Math.min(1, (55 + 30 * sd - age) / 20)); if (k < 0.03) continue;
      const r = Math.min(cr, 0.4 * h) + 0.55 * h, H = 2.3 * h; trees.push([x - r, y - r, 2 * r, k, g, g, g, g, H, h, Math.min(cr, 0.4 * h), sd]); hs.push([x, y, h * k, g + 0.6 * h]);
    }
    const far = b => Math.hypot(b[0] + b[2] / 2 - E[0], b[1] + b[2] / 2 - E[1]);
    trees.sort((p, q) => far(p) - far(q)); out.push(...trees.slice(0, 260));
    out.sort((p, q) => far(p) - far(q)); S.boxes = out.slice(0, 900).reverse();
    S.hot = hs;
    const cells = new Map();
    for (const [x, y, h, zz] of hs) { const g = Math.max(18, 0.35 * Math.hypot(x - E[0], y - E[1])), k = `${Math.round(x / g)},${Math.round(y / g)}`, m = cells.get(k) || [0, 0, 0, 0], q = h * h; m[0] += q * x; m[1] += q * y; m[2] += q * (zz === undefined ? gz(x, y) + 0.45 * h : zz); m[3] += q; cells.set(k, m); }
    S.lamps = [...cells.values()].map(m => [m[0] / m[3], m[1] / m[3], m[2] / m[3], 1.6 * Math.sqrt(m[3])]).sort((p, q) => q[3] / (30 + Math.hypot(q[0] - E[0], q[1] - E[1])) - p[3] / (30 + Math.hypot(p[0] - E[0], p[1] - E[1]))).slice(0, 12);
    S.big = hs.length ? hs.map(v => v[2]).sort((p, q) => p - q)[Math.floor(0.8 * hs.length)] : S.big || 2;
  }
  // before the ground's pass: the maps and the gas for this frame.  c as wildfx.js ground(); m: Wild.burnMap()
  function prepare(c, P, m) {
    const gl = c.gl, E = c.view.eye, now = performance.now();
    if (!m) { letGo(gl); return false; }
    if (!S.prog) setup(gl, P);
    gl.disable(gl.BLEND); gl.disable(gl.DEPTH_TEST); gl.disable(gl.CULL_FACE); gl.bindVertexArray(c.vao);
    window_(gl, m, E);
    if (now - (S.boxAt || 0) > 200) { S.boxAt = now; boxes(E, c.view.wildGround || (() => c.view.wildGz), m.t); }
    gl.useProgram(P.burn); const u = P.burn.u, W = S.win;
    bind(gl, u.arr, 0, S.arr); gl.uniform4f(u.win, W.x0 - E[0], W.y0 - E[1], W.c, NW); gl.uniform2f(u.eyeN, mod(E[0], 8192), mod(E[1], 8192)); gl.uniform1f(u.now, m.t); gl.uniform1f(u.n, RN);
    S.at2 = RINGS.map((side, i) => {
      const g = side / RN, ox = Math.floor((E[0] - side / 2) / g) * g - E[0], oy = Math.floor((E[1] - side / 2) / g) * g - E[1];
      gl.uniform2f(u.o, ox, oy); gl.uniform1f(u.side, side); target(gl, S.ring[i], RN, RN); gl.drawArrays(gl.TRIANGLES, 0, 3); return [ox, oy, 1 / side, 0];
    });
    if (S.boxes.length) {
      if (Math.abs(Math.log(S.big / S.L)) > 0.45) S.L = Math.max(0.6, Math.min(48, S.big));
      const warm = S.steps < 60 ? 12 : 1, unit = Math.sqrt(S.L / 9.8), gap = (now - S.at) / 1000;
      if (gap > 0.0145 || warm > 1) { S.at = now; const dt = Math.min(0.06, Math.min(gap, 0.04) / unit); for (let i = 0; i < warm; i++) gasStep(c, warm > 1 ? 0.05 : dt); toVolume(gl); }
    }
    return true;
  }
  // over the picture so far; smokeU(c, prog) gives the smoke's uniforms; held: the picture's framebuffer
  function draw(c, smokeU, hasS) {
    if (!S.prog || !S.boxes.length) return;
    const gl = c.gl, E = c.view.eye, P = S.prog, p = P.box, u = p.u, held = gl.getParameter(gl.FRAMEBUFFER_BINDING), div = c.view.quality ? 2 : 3, w = Math.ceil(c.W / div), h = Math.ceil(c.H / div);
    if (!S.half || S.half.w !== w || S.half.h !== h) { if (S.half) gl.deleteTexture(S.half.tex); S.half = { tex: tex(gl, w, h, gl.RGBA16F, gl.RGBA, gl.HALF_FLOAT, gl.LINEAR), w, h }; }
    target(gl, S.half.tex, w, h); gl.clearBufferfv(gl.COLOR, 0, [0, 0, 0, 0]);
    const A = new Float32Array(12 * S.boxes.length);
    S.boxes.forEach((b, i) => { A.set(b, 12 * i); A[12 * i] -= E[0]; A[12 * i + 1] -= E[1]; for (let k = 4; k < 8; k++) A[12 * i + k] -= E[2]; });
    gl.useProgram(p); gl.bindVertexArray(S.va); gl.bindBuffer(gl.ARRAY_BUFFER, S.buf); gl.bufferData(gl.ARRAY_BUFFER, A, gl.STREAM_DRAW);
    gl.uniform1i(u.hasS, hasS ? 1 : 0); smokeU(c, p); const day = (c.view.night || {}).dayK, per = 128 * NX / U;                 // (m: the coarsest pattern's repeat, a multiple of all the others')
    bind(gl, u.geoT, 7, c.gb.dist); bind(gl, u.near, 8, S.ring[0]); bind(gl, u.far, 9, S.ring[1]); bind(gl, u.gas, 10, S.vol, gl.TEXTURE_3D);
    gl.uniform4f(u.ringN, ...S.at2[0]); gl.uniform4f(u.ringF, ...S.at2[1]); gl.uniform2f(u.eyeN, mod(E[0], 8192), mod(E[1], 8192)); gl.uniform2f(u.tileN, mod(E[0], per * 4), mod(E[1], per * 4));
    gl.uniform2f(u.wind, ...c.view.wild.wind); gl.uniform1f(u.s, c.s); gl.uniform1f(u.div, div); gl.uniform1f(u.L, S.L); gl.uniform1f(u.t, performance.now() / 1000 % 600); gl.uniform1f(u.dayK, day === undefined ? 1 : day);
    gl.uniform1f(u.pix, 2 * Math.tan(c.view.fov / 2) / c.H * div); gl.uniform1f(u.k, 0.00003); gl.uniformMatrix4fv(u.VP, false, c.VP); gl.uniform3f(u.eye, ...c.eye);
    gl.enable(gl.BLEND); gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA); gl.enable(gl.CULL_FACE); gl.cullFace(gl.FRONT); gl.frontFace(gl.CCW); gl.disable(gl.DEPTH_TEST);
    gl.drawArraysInstanced(gl.TRIANGLES, 0, 36, S.boxes.length);
    gl.disable(gl.CULL_FACE); gl.cullFace(gl.BACK);
    gl.bindFramebuffer(gl.FRAMEBUFFER, held); gl.viewport(0, 0, c.W, c.H); gl.useProgram(P.put); gl.bindVertexArray(c.vao);
    gl.blendFuncSeparate(gl.ONE, gl.ONE_MINUS_SRC_ALPHA, gl.ZERO, gl.ONE);
    bind(gl, P.put.u.src, 0, S.half.tex); bind(gl, P.put.u.geoT, 7, c.gb.dist); gl.uniform1f(P.put.u.div, div); gl.drawArrays(gl.TRIANGLES, 0, 3);
  }
  // the half-size fire put back, brightest parts rolled off; up: wildfx.js's own way round the edges
  const TONE = 'if (o.a < 0.0015) discard;';
  const put = up => { if (!up.includes(TONE)) throw new Error('the flames\' tone hook is gone'); return up.replace(TONE, 'if (max(o.a, o.r) < 0.0015) discard; o.rgb = 1.0 - exp(-1.15 * o.rgb);'); };
  return { S, V, list: (COMMON, up) => ({ burn: [V, BURN], step: [V, STEP], div: [V, DIV], pres: [V, PRES], proj: [V, PROJ], fill: [V, FILL], box: [BOXV(COMMON), MARCH], put: [V, put(up)] }), prepare, draw, letGo, arrivals };
})();
if (typeof window !== 'undefined') window.Flames = Flames;
if (typeof module !== 'undefined') module.exports = Flames;
