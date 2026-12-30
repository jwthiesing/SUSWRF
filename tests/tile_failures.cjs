// Map tiles whose elevation or photo cannot be fetched (chase/world): the worker says so, the page asks again.
// node tests/tile_failures.cjs
'use strict';
const fs = require('fs'), path = require('path'), vm = require('vm'), assert = require('assert');
const src = f => fs.readFileSync(path.resolve(__dirname, '../web/js/chase/world', f), 'utf8').replace(/\r\n/g, '\n');
let fail = 0;
async function test(name, fn) {
  try { await fn(); console.log('PASS ' + name); } catch (e) { fail++; console.log('FAIL ' + name + '\n     ' + (e.stack || e)); }
}
const IDS = { naip: 'a', s2: 'b', cdl: 'c', wc: 'd' };
// one request to the worker, over ground 400 m high and a green photo; dem / photo: the status of those pictures
async function build({ dem = 200, photo = 200, ids = IDS, lod = 1, photoOnly = false }) {
  const posts = [];
  const g = { console, TextDecoder, DataView, performance, atob, importScripts() {}, setTimeout: f => setImmediate(f), postMessage: m => posts.push(m),
    OffscreenCanvas: class {
      constructor(w, h) { this.w = w; this.h = h; }
      getContext() {
        let of = null;
        return { drawImage(b) { of = b.of; }, getImageData: () => {
          const d = new Uint8ClampedArray(this.w * this.h * 4), px = of === 'dem' ? [(400 + 32768) >> 8, (400 + 32768) & 255, 0] : [60, 90, 50];
          for (let i = 0; i < d.length; i += 4) { d.set(px, i); d[i + 3] = 255; }
          return { data: d };
        } };
      } },
    createImageBitmap: async b => ({ ...b, close() {} }),
    fetch: async u => {
      const own = u.endsWith('/3780/6500.png'), of = u.includes('terrarium') ? 'dem' : /planetary|arcgisonline/.test(u) ? 'photo' : 'other';
      const status = of === 'dem' ? (own ? dem : 200) : of === 'photo' ? photo : 404;
      return { ok: status === 200, status, blob: async () => ({ of }) };
    } };
  vm.createContext(g);
  vm.runInContext(src('tileworker.js'), g);
  await g.onmessage({ data: { id: 7, tx: 3780, ty: 6500, lod, tileSize: 1990, ox: 0, oz: 0, url: 'https://t/{z}/{x}/{y}', img: { ids, us: true }, lms: null, photoOnly } });
  return posts;
}
const kinds = posts => posts.map(p => p.type + (p.ok === false ? ' failed' : ''));

(async () => {
  await test('a good tile', async () => {
    const p = await build({});
    assert.deepEqual(kinds(p), ['terrain', 'imagery']);
    assert.equal(p[0].H[0], 400);
  });
  await test('no elevation: the tile fails instead of lying at sea level', async () => {
    const p = await build({ dem: 503 });
    assert.equal(p[0].type, 'terrain');
    assert.equal(p[0].ok, false);
  });
  await test('no photo now: said, to be asked again', async () => {
    for (const lod of [1, 16]) {
      const p = await build({ photo: 503, lod });
      assert.deepEqual(kinds(p), ['terrain', 'imagery failed']);
      assert.equal(p[1].again, true);
    }
    assert.equal((await build({ ids: {} }))[1].again, true);         // (the mosaics not registered yet)
  });
  await test('no photo of the place: not asked again', async () => {
    const p = await build({ photo: 404 });
    assert.deepEqual(kinds(p), ['terrain', 'imagery failed']);
    assert.equal(p[1].again, false);
  });
  await test('asked again: the photo and its trees only', async () => {
    const good = await build({ photoOnly: true });
    assert.deepEqual(kinds(good), ['imagery']);
    assert(good[0].photoOnly && good[0].photo && good[0].mat);
    assert.deepEqual((await build({}))[1].trees, good[0].trees);
    for (const bad of [{ photo: 503 }, { dem: 503 }]) {
      const p = await build({ photoOnly: true, ...bad });
      assert.deepEqual(kinds(p), ['imagery failed']);
      assert(p[0].photoOnly && p[0].again);
    }
  });

  // the page's side, cut out of world.js
  function page() {
    const w = src('world.js'), P = { now: 0, sent: [], photos: 0 };
    const cut = (a, b) => { const i = w.indexOf(a), j = w.indexOf(b, i); assert(i >= 0 && j > i, a); return w.slice(i, j); };
    const code = cut('function photoFailed', '\nfunction applyImagery') + cut('const replyQ = [];', '\nfunction applyTerrain') + cut('function updateTiles', '\n// ----');
    P.run = new Function('P', `
      const performance = { now: () => P.now }, console = { warn() {} }, worker = { postMessage: m => P.sent.push(m) }, tiles = new Map();
      const FAR_RADIUS = 1, FULL_RADIUS = 1, MAX_IN_FLIGHT = 99, MAX_PHOTOS = 2, TILE_SIZE = 1990, IMG = {}, tileUrl = 'u', blankWeights = null;
      let reqId = 0, inFlight = 0, photoBusy = 0, lastTile, detailDirty;
      const tileAt = () => [0, 0], tileOrigin = () => [0, 0], disposeTile = () => {}, landmarksForTile = () => null;
      const applyTerrain = (t, d) => { t.loading = false; t.lod = d.lod; }, applyBuildings = () => {}, applyImagery = t => { t.photoAt = t.photoTries = 0; P.photos++; };
      ${code}
      return { step(ms) { P.now += ms; P.sent.length = 0; updateTiles(0, 0); return P.sent.slice(); },
               reply(d) { worker.onmessage({ data: d }); while (replyQ.length) applyReplies(); }, busy: () => photoBusy, tiles };`)(P);
    return Object.assign(P, P.run);
  }
  await test('the page asks again for a failed photo, later and later, and stops when it has it', async () => {
    const P = page(), first = P.step(1000);
    assert.equal(first.length, 9);
    for (const m of first) {
      P.reply({ type: 'terrain', ok: true, id: m.id, tx: m.tx, ty: m.ty, lod: m.lod });
      P.reply({ type: 'imagery', id: m.id, tx: m.tx, ty: m.ty, lod: m.lod, ...(m.tx || m.ty ? {} : { ok: false, again: true }) });
    }
    assert.equal(P.step(4000).length, 0);
    const waits = [];
    for (let k = 0; k < 8; k++) {
      let ms = 0, got = [];
      while (!got.length) { got = P.step(1000); ms += 1000; assert(ms < 400e3, 'never asked again'); }
      assert.equal(got.length, 1);
      assert.deepEqual([got[0].photoOnly, got[0].tx, got[0].ty, got[0].lod], [true, 0, 0, 1]);
      waits.push(ms / 1000);
      P.reply({ type: 'imagery', photoOnly: true, ok: false, again: true, id: got[0].id, tx: 0, ty: 0, lod: 1 });
    }
    assert(waits[1] > waits[0] && waits.at(-1) === 300, waits.join());
    let got = [];
    while (!got.length) got = P.step(1000);
    P.reply({ type: 'imagery', photoOnly: true, id: got[0].id, tx: 0, ty: 0, lod: 1 });
    assert.equal(P.photos, 9);
    for (let k = 0; k < 400; k++) assert.equal(P.step(1000).length, 0);
    assert.equal(P.busy(), 0);
  });
  await test('a photo the place does not have is not asked for again', async () => {
    const P = page();
    for (const m of P.step(1000)) {
      P.reply({ type: 'terrain', ok: true, id: m.id, tx: m.tx, ty: m.ty, lod: m.lod });
      P.reply({ type: 'imagery', ok: false, again: false, id: m.id, tx: m.tx, ty: m.ty, lod: m.lod });
    }
    for (let k = 0; k < 400; k++) assert.equal(P.step(1000).length, 0);
  });
  process.exitCode = fail ? 1 : 0;
})();
