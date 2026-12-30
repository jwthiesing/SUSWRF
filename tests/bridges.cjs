// Bridges of the detailed map (chase/world/tileworker.js): neighbouring tiles build one deck, with no step where they
// meet, and a footprint of USA Structures that is the deck itself does not become a building over the road.
// node tests/bridges.cjs
'use strict';
const fs = require('fs'), path = require('path'), vm = require('vm'), assert = require('assert');
const file = process.argv[2] || path.resolve(__dirname, '../web/js/chase/world/tileworker.js');
const src = fs.readFileSync(file, 'utf8').replace(/\r\n/g, '\n');
const TX = 3780, TY = 6500, S = 1990, ROW = 995, NT = 16384;
let fail = 0;
async function test(name, fn) {
  try { await fn(); console.log('PASS ' + name); } catch (e) { fail++; console.log('FAIL ' + name + '\n     ' + e.message); }
}
// the world: an east-west road at z = ROW with a bridge from x = a to b (m from tile TX's west side), over a flat
// valley floor at 300 m; the land beyond the bridge's ends is 340 m high
async function build(tx, { a, b, cls = 'tertiary', usa = [] }) {
  const posts = [], X = tx * S - TX * S;
  const layersAt = (x, y) => {
    if (y !== TY) return { empty: true };
    const o = (x - tx) * S, was = X + o, at = (x0, x1, props) => {
      const p = Math.max(x0, was), q = Math.min(x1, was + S);
      return q > p ? [{ type: 2, props, parts: [[p - was, ROW, q - was, ROW]] }] : [];
    };
    return { transportation: { extent: S, features: [...at(-9e4, a, { class: cls }), ...at(a, b, { class: cls, brunnel: 'bridge', layer: 1 }), ...at(b, 9e4, { class: cls })] } };
  };
  const g = { console, TextDecoder, DataView, performance, atob, importScripts() {}, setTimeout: f => setImmediate(f), postMessage: m => posts.push(m),
    OffscreenCanvas: class {
      constructor(w, h) { this.w = w; this.h = h; }
      getContext() {
        let of = null;
        return { drawImage(i) { of = i.of; }, getImageData: () => {
          const d = new Uint8ClampedArray(this.w * this.h * 4);
          for (let i = 0; i < this.w * this.h; i++) {
            const x = (of - TX) * S + (i % this.w) * S / 256, h = 32768 + (x > a + 30 && x < b - 30 ? 300 : 340);
            d[4 * i] = h >> 8; d[4 * i + 1] = h & 255; d[4 * i + 3] = 255;
          }
          return { data: d };
        } };
      } },
    createImageBitmap: async i => ({ ...i, close() {} }),
    fetch: async u => {
      const m = u.match(/terrarium\/14\/(\d+)\//);
      if (m) return { ok: true, status: 200, blob: async () => ({ of: +m[1] }) };
      if (u.includes('USA_Structures')) return { ok: true, status: 200, json: async () => ({ features: usa.map(f => {
        const lon = x => ((TX + x / S) / NT) * 360 - 180, lat = z => Math.atan(Math.sinh(Math.PI * (1 - 2 * (TY + z / S) / NT))) * 180 / Math.PI;
        const [x0, z0, x1, z1] = f.box;
        return { properties: { OCC_CLS: f.occ }, geometry: { type: 'Polygon', coordinates: [[[x0, z0], [x1, z0], [x1, z1], [x0, z1], [x0, z0]].map(([x, z]) => [lon(x), lat(z)])] } };
      }) }) };
      return { ok: false, status: 404 };
    } };
  vm.createContext(g);
  vm.runInContext(src, g);
  g.getVectorLayers = async (url, x, y) => layersAt(x, y);
  g.readFeature = f => f;
  await g.onmessage({ data: { id: 1, tx, ty: TY, lod: 1, tileSize: S, ox: 0, oz: 0, url: '', img: { ids: {}, us: true }, lms: null } });
  const t = posts.find(p => p.type === 'terrain');
  assert(t && t.ok, 'tile failed: ' + (t && t.error));
  const deck = [];                                        // [x, h] along the bridge inside this tile
  for (let o = 0; o < t.segs.length; o += 13) if (t.segs[o + 8] === 1) for (const [i, k] of [[0, 9], [2, 10]]) deck.push([t.segs[o + i] + X, t.segs[o + k]]);
  return { deck: deck.sort((p, q) => p[0] - q[0]), buildings: (posts.find(p => p.type === 'buildings') || { count: 0 }).count };
}
const heightAt = (deck, x) => {
  for (let i = 0; i < deck.length - 1; i++) if (deck[i][0] <= x && deck[i + 1][0] >= x && deck[i + 1][0] > deck[i][0]) return deck[i][1] + (deck[i + 1][1] - deck[i][1]) * (x - deck[i][0]) / (deck[i + 1][0] - deck[i][0]);
  throw new Error('no deck at ' + x);
};

(async () => {
  for (const [len, a] of [[400, 1800], [1600, 1100], [1900, 200], [5000, 900], [9000, -2500]]) {
    await test(`a ${len} m bridge has the same deck on both sides of a tile border`, async () => {
      const [w, e] = await Promise.all([build(TX, { a, b: a + len }), build(TX + 1, { a, b: a + len })]);
      const d = Math.abs(heightAt(w.deck, S) - heightAt(e.deck, S));
      assert(d < 0.05, `a ${d.toFixed(2)} m step at the border`);
    });
  }
  await test('a bridge no longer than a tile is level between level banks', async () => {
    for (const { deck } of await Promise.all([build(TX, { a: 1100, b: 2700 }), build(TX + 1, { a: 1100, b: 2700 })])) {
      const h = deck.map(p => p[1]);
      assert(Math.max(...h) - Math.min(...h) < 0.5, `it sags ${(Math.max(...h) - Math.min(...h)).toFixed(1)} m`);
    }
  });
  await test('a footprint that is the deck is not built', async () => {
    const box = [800, ROW - 6, 1000, ROW + 6];
    assert.equal((await build(TX, { a: 790, b: 1010, usa: [{ box, occ: 'Residential' }, { box, occ: 'Unclassified' }] })).buildings, 0);
  });
  await test('buildings beside a bridge, and a big one it only runs into, stay', async () => {
    const usa = [{ box: [800, ROW + 8, 830, ROW + 30], occ: 'Residential' }, { box: [950, ROW - 60, 1100, ROW + 60], occ: 'Commercial' }];
    assert.equal((await build(TX, { a: 790, b: 1010, usa })).buildings, 2);
  });
  process.exitCode = fail ? 1 : 0;
})();
