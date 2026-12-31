'use strict';
// Color tables: built-in defaults and GR2Analyst/GRLevelX .pal tables, turned into
// 256-entry lookup tables for 8-bit codes (value = (code - offset) / scale, code 0 = no data; with an ``asinh`` in the
// product's header, value = asinh * sinh((code - offset) / scale): the Okubo-Weiss products, okubo.py).

const DEFAULT_PALETTES = {
  dbz: { units: 'dBZ', stops: [
    { v: -10, c: [40, 40, 50, 0] }, { v: 0, c: [60, 60, 75, 120] }, { v: 5, c: [100, 100, 120, 200] },
    { v: 10, c: [4, 233, 231, 255] }, { v: 15, c: [1, 159, 244, 255] }, { v: 20, c: [3, 0, 244, 255] },
    { v: 25, c: [2, 253, 2, 255] }, { v: 30, c: [1, 197, 1, 255] }, { v: 35, c: [0, 142, 0, 255] },
    { v: 40, c: [253, 248, 2, 255] }, { v: 45, c: [229, 188, 0, 255] }, { v: 50, c: [253, 149, 0, 255] },
    { v: 55, c: [253, 0, 0, 255] }, { v: 60, c: [212, 0, 0, 255] }, { v: 65, c: [188, 0, 0, 255] },
    { v: 70, c: [248, 0, 253, 255] }, { v: 75, c: [152, 84, 198, 255] }, { v: 80, c: [253, 253, 253, 255] },
  ] },
  vel: { units: 'm/s', stops: [
    { v: -64, c: [255, 0, 255, 255] }, { v: -50, c: [128, 255, 255, 255] }, { v: -40, c: [0, 255, 128, 255] },
    { v: -25, c: [0, 200, 0, 255] }, { v: -10, c: [0, 110, 0, 255] }, { v: -1, c: [70, 100, 70, 255] },
    { v: 0, c: [110, 110, 110, 255] }, { v: 1, c: [100, 70, 70, 255] }, { v: 10, c: [120, 0, 0, 255] },
    { v: 25, c: [220, 0, 0, 255] }, { v: 40, c: [255, 130, 130, 255] }, { v: 50, c: [255, 220, 120, 255] },
    { v: 64, c: [255, 255, 255, 255] },
  ] },
  zdr: { units: 'dB', stops: [
    { v: -2, c: [60, 60, 60, 255] }, { v: -0.5, c: [120, 120, 120, 255] }, { v: 0, c: [160, 160, 160, 255] },
    { v: 0.5, c: [30, 30, 200, 255] }, { v: 1, c: [40, 150, 240, 255] }, { v: 1.5, c: [40, 220, 220, 255] },
    { v: 2, c: [40, 200, 40, 255] }, { v: 2.5, c: [250, 250, 30, 255] }, { v: 3, c: [250, 160, 20, 255] },
    { v: 4, c: [230, 20, 20, 255] }, { v: 5, c: [250, 120, 230, 255] }, { v: 6, c: [255, 255, 255, 255] },
  ] },
  cc: { units: '', stops: [
    { v: 0.2, c: [20, 20, 60, 255] }, { v: 0.6, c: [60, 60, 200, 255] }, { v: 0.75, c: [40, 160, 230, 255] },
    { v: 0.85, c: [40, 200, 60, 255] }, { v: 0.9, c: [200, 230, 40, 255] }, { v: 0.95, c: [250, 170, 30, 255] },
    { v: 0.97, c: [230, 40, 40, 255] }, { v: 1.0, c: [190, 20, 140, 255] }, { v: 1.05, c: [255, 220, 255, 255] },
  ] },
  sw: { units: 'm/s', stops: [
    { v: 0, c: [30, 30, 30, 255] }, { v: 2, c: [90, 90, 90, 255] }, { v: 4, c: [40, 120, 220, 255] },
    { v: 6, c: [40, 200, 80, 255] }, { v: 8, c: [240, 220, 40, 255] }, { v: 10, c: [240, 110, 30, 255] },
    { v: 14, c: [230, 30, 30, 255] }, { v: 20, c: [255, 255, 255, 255] },
  ] },
  thp: { units: 'K', stops: [
    { v: -12, c: [120, 0, 160, 255] }, { v: -8, c: [40, 40, 200, 255] }, { v: -5, c: [30, 130, 230, 255] },
    { v: -3, c: [60, 200, 230, 255] }, { v: -1.5, c: [170, 230, 240, 255] }, { v: -0.5, c: [235, 240, 245, 120] },
    { v: 0, c: [240, 240, 240, 0] }, { v: 0.5, c: [250, 230, 210, 120] }, { v: 2, c: [250, 170, 120, 255] },
    { v: 5, c: [220, 60, 40, 255] },
  ] },
  pprime: { units: 'hPa', stops: [
    { v: -40, c: [255, 255, 255, 255] }, { v: -20, c: [250, 110, 240, 255] }, { v: -10, c: [230, 30, 30, 255] },
    { v: -5, c: [245, 140, 30, 255] }, { v: -2, c: [240, 220, 60, 255] }, { v: -0.5, c: [240, 235, 190, 110] },
    { v: -0.1, c: [240, 240, 240, 0] }, { v: 0.1, c: [240, 240, 240, 0] }, { v: 0.5, c: [190, 225, 245, 110] },
    { v: 2, c: [90, 180, 235, 255] }, { v: 5, c: [40, 90, 210, 255] }, { v: 10, c: [30, 30, 120, 255] },
  ] },
  w: { units: 'm/s', stops: [
    { v: 0, c: [0, 0, 0, 0] }, { v: 2, c: [70, 70, 110, 120] }, { v: 5, c: [60, 120, 220, 255] },
    { v: 10, c: [40, 200, 120, 255] }, { v: 20, c: [240, 230, 40, 255] }, { v: 30, c: [245, 140, 30, 255] },
    { v: 45, c: [230, 30, 30, 255] }, { v: 60, c: [250, 120, 240, 255] }, { v: 80, c: [255, 255, 255, 255] },
  ] },
  uh: { units: 'm2/s2', stops: [
    { v: 0, c: [0, 0, 0, 0] }, { v: 25, c: [90, 90, 120, 140] }, { v: 75, c: [60, 150, 230, 255] },
    { v: 150, c: [60, 220, 90, 255] }, { v: 300, c: [245, 230, 40, 255] }, { v: 500, c: [245, 130, 30, 255] },
    { v: 800, c: [230, 30, 30, 255] }, { v: 1200, c: [250, 110, 240, 255] }, { v: 2000, c: [255, 255, 255, 255] },
  ] },
  wspd: { units: 'm/s', stops: [
    { v: 0, c: [20, 20, 40, 0] }, { v: 5, c: [50, 70, 120, 160] }, { v: 10, c: [40, 140, 210, 255] },
    { v: 15, c: [50, 200, 120, 255] }, { v: 20, c: [240, 230, 40, 255] }, { v: 25, c: [245, 150, 30, 255] },
    { v: 32, c: [230, 30, 30, 255] }, { v: 40, c: [250, 100, 240, 255] }, { v: 55, c: [255, 255, 255, 255] },
  ] },
  vort: { units: '1/s', stops: [
    { v: -0.03, c: [40, 40, 220, 255] }, { v: -0.01, c: [90, 150, 240, 255] }, { v: -0.002, c: [160, 200, 240, 0] },
    { v: 0.002, c: [240, 200, 160, 0] }, { v: 0.01, c: [245, 150, 60, 255] }, { v: 0.03, c: [230, 30, 30, 255] },
    { v: 0.06, c: [255, 120, 255, 255] }, { v: 0.1, c: [255, 255, 255, 255] }, { v: 0.25, c: [110, 255, 255, 255] },
  ] },
  // the vorticity swath (products.VORT_S): evenly in asinh(value / stretch), so a mesocyclone and a tornado both show
  vortmax: { units: '1/s', stretch: 0.005, marks: [0, 0.01, 0.03, 0.1, 0.3, 1], stops: [
    { v: 0.002, c: [240, 200, 160, 0] }, { v: 0.005, c: [240, 190, 90, 170] }, { v: 0.01, c: [245, 150, 60, 255] },
    { v: 0.03, c: [230, 30, 30, 255] }, { v: 0.1, c: [255, 120, 255, 255] }, { v: 0.3, c: [255, 255, 255, 255] },
    { v: 1, c: [110, 255, 255, 255] },
  ] },
  conv: { units: '1/s', stops: [
    { v: -0.04, c: [30, 90, 220, 230] }, { v: -0.01, c: [80, 170, 245, 160] }, { v: -0.0015, c: [180, 220, 250, 0] },
    { v: 0.0015, c: [250, 220, 180, 0] }, { v: 0.006, c: [250, 190, 50, 190] }, { v: 0.015, c: [245, 115, 30, 240] },
    { v: 0.03, c: [225, 25, 30, 255] }, { v: 0.06, c: [245, 100, 235, 255] }, { v: 0.12, c: [255, 255, 255, 255] },
  ] },
  rain: { units: 'log2(1+mm)', stops: [
    { v: 0, c: [0, 0, 0, 0] }, { v: 1, c: [60, 160, 60, 200] }, { v: 3, c: [40, 200, 60, 255] },
    { v: 5, c: [240, 220, 40, 255] }, { v: 6.5, c: [240, 120, 30, 255] }, { v: 8, c: [220, 30, 200, 255] },
  ] },
};

// hurricane runs: the simulated IR in SatPainter's Tropical Tidbits table (irtable.js, -90..+40 C every 0.5 C,
// held flat beyond its ends), the SST, sea-level pressure and the 10 m wind by Saffir-Simpson thresholds
if (window.IR_TT) {
  const hex = h => [parseInt(h.slice(0, 2), 16), parseInt(h.slice(2, 4), 16), parseInt(h.slice(4, 6), 16), 255];
  DEFAULT_PALETTES.ir = { units: '°C', stops: [{ v: -120, c: hex(IR_TT[0]) }]
    .concat(IR_TT.map((h, i) => ({ v: -90 + 0.5 * i, c: hex(h) }))) };
}
// built-in alternatives offered in the colour-table menu (app.js fillPaletteSelect), by family: the IR in College of
// DuPage's table (codir.js: their colorbars/ir.png sampled every 0.5 K, 163-330 K; the same as GOESPainter's)
const BUILTIN_PALETTES = { ir: [] };
if (DEFAULT_PALETTES.ir) BUILTIN_PALETTES.ir.push({ key: 'builtin:ir-tt', name: 'Tropical Tidbits IR', pal: DEFAULT_PALETTES.ir });
if (window.CODIR) {
  const C = window.CODIR, n = C.rgb.length / 3, stops = [];
  for (let i = 0; i < n; i++) {
    const c = [C.rgb[3 * i], C.rgb[3 * i + 1], C.rgb[3 * i + 2], 255];
    if (!i) stops.push({ v: -150, c });                    // held flat past the coldest end
    stops.push({ v: C.k0 + C.step * i - 273.15, c });
  }
  BUILTIN_PALETTES.ir.push({ key: 'builtin:ir-cod', name: 'College of DuPage IR', pal: { units: '°C', stops } });
}
DEFAULT_PALETTES.sst = { units: '°C', stops: [
  { v: 0, c: [40, 20, 90, 255] }, { v: 10, c: [40, 70, 180, 255] }, { v: 18, c: [40, 150, 220, 255] },
  { v: 22, c: [60, 200, 190, 255] }, { v: 25, c: [120, 210, 90, 255] }, { v: 26.5, c: [235, 230, 60, 255] },
  { v: 28, c: [245, 160, 40, 255] }, { v: 29, c: [235, 80, 30, 255] }, { v: 30, c: [200, 20, 40, 255] },
  { v: 31, c: [190, 30, 160, 255] }, { v: 32, c: [255, 210, 255, 255] },
] };
DEFAULT_PALETTES.vis = { units: 'km', stops: [
  { v: 0, c: [255, 0, 200, 255] }, { v: 0.2, c: [215, 25, 40, 255] }, { v: 0.4, c: [245, 90, 30, 255] }, { v: 0.8, c: [250, 170, 40, 255] },
  { v: 1.6, c: [245, 225, 70, 255] }, { v: 3.2, c: [120, 200, 110, 235] }, { v: 6, c: [70, 140, 190, 190] },
  { v: 10, c: [50, 80, 130, 110] }, { v: 16, c: [40, 50, 80, 0] },
] };
DEFAULT_PALETTES.snow = { units: 'cm', stops: [
  { v: 0, c: [120, 140, 160, 0] }, { v: 1, c: [170, 195, 215, 160] }, { v: 5, c: [140, 185, 230, 235] }, { v: 10, c: [70, 130, 215, 255] },
  { v: 20, c: [40, 60, 180, 255] }, { v: 30, c: [110, 40, 170, 255] }, { v: 45, c: [200, 50, 160, 255] }, { v: 60, c: [255, 210, 240, 255] },
] };
DEFAULT_PALETTES.slp = { units: 'hPa', stops: [
  { v: 880, c: [255, 255, 255, 255] }, { v: 900, c: [200, 60, 220, 255] }, { v: 930, c: [200, 30, 40, 255] },
  { v: 960, c: [245, 140, 30, 255] }, { v: 985, c: [240, 225, 60, 255] }, { v: 1000, c: [80, 190, 120, 255] },
  { v: 1008, c: [60, 120, 200, 255] }, { v: 1015, c: [40, 50, 110, 255] }, { v: 1030, c: [20, 20, 40, 255] },
] };
DEFAULT_PALETTES.hwind = { units: 'm/s', stops: [
  { v: 0, c: [20, 30, 60, 0] }, { v: 5, c: [40, 70, 130, 150] }, { v: 10, c: [50, 130, 210, 255] },
  { v: 17.5, c: [60, 200, 110, 255] }, { v: 25.7, c: [240, 230, 50, 255] },
  { v: 32.9, c: [250, 160, 40, 255] }, { v: 42.7, c: [235, 70, 40, 255] }, { v: 49.4, c: [200, 20, 60, 255] },
  { v: 58.1, c: [210, 60, 210, 255] }, { v: 70.5, c: [255, 255, 255, 255] },
] };

// the EF swath (efswath.py): one solid colour per EF band from its lowest 3-s gust (EF0 65 mph = 29 m/s .. EF5
// 201 mph = 89.9 m/s), nothing under EF0; the bands are outlined in white (app.js bandEdges)
DEFAULT_PALETTES.ef = { units: 'm/s', edges: true, efTicks: [
  ['EF0', 29.06, 65], ['EF1', 38.45, 86], ['EF2', 49.62, 111], ['EF3', 60.80, 136], ['EF4', 74.21, 166], ['EF5', 89.86, 201],
], stops: [
  { v: 29.06, c: [110, 215, 255, 255], solid: true }, { v: 38.45, c: [70, 210, 80, 255], solid: true },
  { v: 49.62, c: [250, 235, 50, 255], solid: true }, { v: 60.80, c: [250, 150, 30, 255], solid: true },
  { v: 74.21, c: [230, 30, 30, 255], solid: true }, { v: 89.86, c: [240, 60, 220, 255], solid: true },
] };

// Okubo-Weiss (okubo.py), 1/s2: rotation-dominated (< 0) in blue - violet - white, deformation-dominated (> 0) in yellow -
// red - maroon, nothing near zero.  Every table is the same two ramps over other values: ``lo`` where the colours begin,
// ``hi`` where they end (beyond it the last one goes on).  ``stretch``: colours and legend run evenly in
// asinh(value / stretch), not in the value; ``axis``: the legend's end.  Which table is picked changes nothing in the
// numbers, and none of the values is a tornado threshold.
const OW_ROT = [[73, 87, 102], [115, 153, 170], [130, 217, 232], [0, 221, 238], [0, 170, 255], [0, 102, 255], [52, 52, 255],
                [101, 0, 200], [160, 0, 255], [255, 0, 255], [255, 182, 255], [255, 255, 255]];
const OW_DEF = [[101, 89, 66], [165, 143, 81], [232, 205, 100], [255, 255, 0], [255, 187, 0], [255, 128, 0], [255, 69, 0],
                [255, 0, 0], [192, 0, 0], [144, 0, 0], [101, 0, 0], [66, 0, 0]];
function owPalette(lo, hi, minOnly = false) {
  const n = OW_ROT.length, at = k => lo * (hi / lo) ** (k / (n - 1));
  const alpha = k => (k === 0 ? 90 : k === 1 ? 190 : 255);
  const stops = OW_ROT.map((c, k) => ({ v: -at(k), c: [...c, alpha(k)] })).reverse();
  stops.push({ v: -lo / 3, c: [36, 39, 44, 0] }, { v: lo / 3, c: [36, 39, 44, 0] });
  if (!minOnly) stops.push(...OW_DEF.map((c, k) => ({ v: at(k), c: [...c, alpha(k)] })));
  stops.unshift({ v: -1e9, c: stops[0].c });                       // (stronger still: the last colour, not nothing)
  return { units: '1/s2', stretch: lo / 3, axis: minOnly ? [-hi, 0] : [-hi, hi], stops };
}
const OW_RANGES = [
  ['builtin:ow-env', 'Environmental (to 10⁻⁴ s⁻²)', 2e-7, 1e-4],
  ['builtin:ow-cell', 'Supercell (to 10⁻² s⁻²)', 1e-6, 1e-2],
  ['builtin:ow-tor', 'Tornado (to 1 s⁻²)', 1e-4, 1],
];
DEFAULT_PALETTES.ow = owPalette(1e-6, 1);                          // (a 1 km grid's mesocyclone is about -1e-5, a tornado
DEFAULT_PALETTES.owmin = owPalette(1e-6, 1, true);                 // on a grid of tens of metres -0.01 to -1)
for (const fam of ['ow', 'owmin']) {
  BUILTIN_PALETTES[fam] = OW_RANGES.map(([key, name, lo, hi]) => ({ key, name, pal: owPalette(lo, hi, fam === 'owmin') }));
  BUILTIN_PALETTES[fam].push({ key: 'builtin:ow-custom', name: 'Custom range…', custom: true, pal: DEFAULT_PALETTES[fam] });
}
// the custom range: colours end at ``hi`` 1/s2 and begin four decades under it
function setOwCustom(hi) {
  for (const fam of ['ow', 'owmin']) BUILTIN_PALETTES[fam].find(b => b.custom).pal = owPalette(hi * 1e-4, hi, fam === 'owmin');
}

// which default palette each product uses
const PRODUCT_PALETTE = {
  cref: 'dbz', ref1km: 'dbz', reflow: 'dbz', REF: 'dbz', VEL: 'vel', SRV: 'vel', SW: 'sw', ZDR: 'zdr', RHO: 'cc',
  thp: 'thp', pprime: 'pprime', wmax: 'w', uh25: 'uh', wspd: 'wspd', vort: 'vort', conv: 'conv', rain: 'rain', uhtrack: 'uh', windtrack: 'wspd', vorttrack: 'vortmax',
  ir: 'ir', sst: 'sst', slp: 'slp', vis: 'vis', snow: 'snow', wind10: 'hwind', efswath: 'ef',
  ow: 'ow', ow01: 'ow', ow03: 'ow', ow1km: 'ow', ow3km: 'ow', ow5km: 'ow', owtrack: 'owmin',
};
// GR palette "Product:" keys that fit each family
const PAL_FAMILY = { dbz: ['BR', 'REF', 'DBZ', 'CR'], vel: ['BV', 'SRV', 'VEL', 'SR'], zdr: ['ZDR'], cc: ['CC', 'RHO'], sw: ['SW'] };

function colorAt(stops, v) {
  if (!stops.length) return [0, 0, 0, 0];
  if (v < stops[0].v) return null;
  for (let i = 0; i < stops.length; i++) {
    const s = stops[i];
    const n = stops[i + 1];
    if (!n || v < n.v) {
      if (!n) return s.c;
      if (s.solid) return s.c;
      const c2 = s.c2 || n.c;
      const t = (v - s.v) / Math.max(n.v - s.v, 1e-9);
      return [0, 1, 2, 3].map(k => s.c[k] + (c2[k] - s.c[k]) * t);
    }
  }
  return stops[stops.length - 1].c;
}

// a table's colour at value v; one with a ``stretch`` is run through evenly in asinh(v / stretch)
function palColor(pal, v) {
  if (!pal.stretch) return colorAt(pal.stops, v);
  const f = x => Math.asinh(x / pal.stretch);
  if (!pal.even) pal.even = pal.stops.map(s => ({ ...s, v: f(s.v) }));
  return colorAt(pal.even, f(v));
}

// the value of a code (header.codec's scale and offset, header.asinh)
const codeValue = (code, scale, offset, asinh) =>
  (asinh ? asinh * Math.sinh((code - offset) / scale) : (code - offset) / scale);

// the rain map's values are log2(1 + mm) (products.py)
const rainMm = v => 2 ** v - 1;
// LUT for codes (codeValue); code 0 transparent
function buildLUT(pal, scale, offset, minAlpha = 0, asinh = 0) {
  const lut = new Uint8ClampedArray(256 * 4);
  for (let code = 1; code < 256; code++) {
    const c = palColor(pal, codeValue(code, scale, offset, asinh));
    if (!c) continue;
    lut[code * 4] = c[0];
    lut[code * 4 + 1] = c[1];
    lut[code * 4 + 2] = c[2];
    lut[code * 4 + 3] = Math.max(c[3] === undefined ? 255 : c[3], minAlpha);
  }
  if (offset === 129) {             // velocity / spectrum width: code 1 is range folded (RF), purple as in GR2
    lut[4] = 119; lut[5] = 0; lut[6] = 125; lut[7] = 255;
  }
  return lut;
}

// GR tables in the units the codes carry (GR velocity tables are in knots by default)
function adaptGR(pal, family) {
  let stops = pal.stops.map(s => ({ ...s }));
  const units = (pal.units || '').toLowerCase();
  // a GR Scale: converts m/s into the table's units, so with one the Units: line is only a label
  if (pal.scale && pal.scale !== 1) {
    stops = stops.map(s => ({ ...s, v: s.v / pal.scale }));
  } else if (family === 'vel' && units.includes('mph')) {
    stops = stops.map(s => ({ ...s, v: s.v * 0.44704 }));
  } else if (family === 'vel' && (units.includes('kt') || units.includes('knot') || !units)) {
    stops = stops.map(s => ({ ...s, v: s.v * 0.514444 }));
  }
  return { units: pal.units, stops };
}

function legendGradient(pal, lo, hi, n = 64) {
  const out = [];
  for (let i = 0; i < n; i++) out.push(palColor(pal, legendValue(pal, lo, hi, i / (n - 1))) || [0, 0, 0, 0]);
  return out;
}

// the value a fraction q along a legend from lo to hi, and where on it a value is
function legendValue(pal, lo, hi, q) {
  if (!pal.stretch) return lo + (hi - lo) * q;
  const a = Math.asinh(lo / pal.stretch), b = Math.asinh(hi / pal.stretch);
  return pal.stretch * Math.sinh(a + (b - a) * q);
}
function legendPlace(pal, lo, hi, v) {
  const f = x => (pal.stretch ? Math.asinh(x / pal.stretch) : x);
  return (f(v) - f(lo)) / (f(hi) - f(lo));
}

// a small number as "−2.5 × 10⁻³" with ``digits`` after the point
const sup = n => String(n).replace(/[-0-9]/g, c => (c === '-' ? '⁻' : '⁰¹²³⁴⁵⁶⁷⁸⁹'[+c]));
function sci(v, digits = 1) {
  if (!v) return '0';
  const [m, e] = Math.abs(v).toExponential(digits).split('e');
  return `${v < 0 ? '−' : ''}${m} × 10${sup(+e)}`;
}

// what the pointer reads on an Okubo-Weiss map: the value and which of the two wins there.  Two digits: the 8-bit code
// is good to about 7 %
function owText(v, dx) {
  const kind = Math.abs(v) < 1e-9 ? 'Balanced, or both weak' : v < 0 ? 'Rotation-dominated' : 'Deformation-dominated';
  return `Okubo-Weiss\n${sci(v)} s⁻²\n${kind}\n${dx >= 10 ? Math.round(dx) : +dx.toPrecision(2)} m grid`;
}

window.Colors = { DEFAULT_PALETTES, BUILTIN_PALETTES, PRODUCT_PALETTE, PAL_FAMILY, buildLUT, adaptGR, colorAt, legendGradient,
                  codeValue, rainMm, palColor, legendPlace, sci, sup, owText, owPalette, setOwCustom };
