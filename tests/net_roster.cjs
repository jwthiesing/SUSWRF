// Multiplayer's page side (chase/net.js) and the minimap's product (chase/minimap.js): what is kept, and what is let go.
// node tests/net_roster.cjs
'use strict';
const fs = require('fs'), path = require('path'), vm = require('vm'), assert = require('assert');
const src = f => fs.readFileSync(path.resolve(__dirname, '../web/js/chase', f), 'utf8');
let pass = 0, fail = 0;
async function test(name, fn) {
  try { await fn(); pass++; console.log('PASS ' + name); } catch (e) { fail++; console.log('FAIL ' + name + '\n     ' + (e.stack || e)); }
}
const car = (x, more) => ({ p: [x, 0, 1], v: [0, 0, 0], q: [1, 0, 0, 0], L: [0, 0, 0, 0], sp: [0, 0, 0, 0], st: [0, 0], ...more });
async function net() {
  const P = { now: 5000, answer: {}, posts: [] };
  const w = { addEventListener() {} };
  const c = vm.createContext({ window: w, URLSearchParams, location: { hostname: 'guest', search: '' }, console, performance: { now: () => P.now },
    AbortSignal: { timeout: ms => { const s = { ms }; P.signal = s; return s; } },
    fetch: async (u, o) => {
      P.posts.push([u, JSON.parse(o.body)]);
      if (u.endsWith('/join')) return { ok: true, json: async () => ({ token: 't', id: 1, chat: [{ id: 1 }] }) };
      if (u.endsWith('/chat')) return { ok: true, json: async () => ({ ok: true, msg: P.reply }) };
      if (P.answer === 'silence') return new Promise((_, no) => { o.signal.abort = () => no(new Error('timed out')); });
      if (typeof P.answer === 'number') return { ok: false, status: P.answer, json: async () => { throw new Error('not JSON'); } };
      return { ok: true, json: async () => ({ now: P.now / 1000, hosting: true, players: [], chat: [], spectators: [], ...P.answer }) };
    } });
  vm.runInContext(src('net.js'), c);
  P.net = w.Net;
  await P.net.join('n', 'suv', '#fff', '1');
  P.sync = async (answer, ms = 100) => { P.now += ms; P.answer = answer; await P.net.tick(null, { name: 'n' }); };
  P.player = (x, more, ms = 100) => ({ players: [{ id: 2, name: 'B', kind: 'suv', color: [1, 2, 3], ts: (P.now + ms) / 1000, s: car(x, more) }] });
  return P;
}
function minimap() {
  const P = { now: 10000, asked: [], drawn: [], frames: [{ t: 0, radars: [] }, { t: 60, radars: [] }], fail: false, seq: 0 };
  const cx = cv => ({ createImageData: () => ({ data: [] }), putImageData() {}, save() {}, restore() {}, translate() {}, scale() {}, drawImage: i => P.drawn.push(i) });
  const buf = () => { const h = Buffer.from(JSON.stringify({ codec: [1, 0], patches: [{ nx: 1, ny: 1, offset: 0, x0: 0, y0: 0, x1: 1, y1: 1 }] })); const b = Buffer.alloc(4 + h.length + 1); b.writeUInt32LE(h.length, 0); h.copy(b, 4); return b.buffer.slice(b.byteOffset, b.byteOffset + b.length); };
  const w = {};
  const c = vm.createContext({ window: w, console, performance: { now: () => P.now }, setTimeout: f => { P.later = f; }, Uint8Array, DataView, TextDecoder,
    Colors: { DEFAULT_PALETTES: {}, PRODUCT_PALETTE: {}, buildLUT: () => [0, 0, 0, 255] }, Chase: { st: { run: {} } },
    unpack: b => { const n = new DataView(b).getUint32(0, true); return { header: JSON.parse(new TextDecoder().decode(new Uint8Array(b, 4, n))), data: new Uint8Array(b, 4 + n) }; },
    document: { createElement: () => { const cv = { n: ++P.seq, getContext: () => cx() }; return cv; } },
    fetch: async u => {
      P.asked.push(u);
      if (u === '/api/frames') { if (P.hold) await P.hold; return { ok: true, json: async () => P.frames }; }
      return P.fail ? { ok: false } : { ok: true, arrayBuffer: async () => buf() };
    } });
  vm.runInContext(src('minimap.js'), c);
  P.draw = async product => { P.drawn.length = 0; w.MiniMap.draw(cx(), 0, 0, 100, 0, 0, 10, { base: 'none', product, site: 'nearest', opacity: 1 }); await new Promise(r => setImmediate(r)); await new Promise(r => setImmediate(r)); return P.drawn.slice(); };
  P.mm = w.MiniMap;
  return P;
}
(async () => {
  await test("your own message answered first does not hide a friend's sent just before it", async () => {
    const P = await net();
    P.reply = { id: 3, text: 'mine' };
    await P.net.sendChat('mine');
    await P.sync({ chat: [{ id: 2 }, { id: 3 }] });
    assert.deepEqual(P.net.st.chat.map(m => m.id), [1, 2, 3]);
    assert.equal(P.posts.at(-1)[1].chat, 1, 'the host is asked for everything after the last one read');
    await P.sync({ chat: [{ id: 4 }] });
    assert.equal(P.posts.at(-1)[1].chat, 3);
    P.reply = { id: 5, text: 'mine' };
    await P.net.sendChat('mine');
    assert.deepEqual(P.net.st.chat.map(m => m.id), [1, 2, 3, 4, 5], 'nothing before it missing: shown at once');
  });
  await test('a teleport is a cut, not a flight across the map; a fast car is not one', async () => {
    const P = await net();
    await P.sync(P.player(0)); await P.sync(P.player(80000));
    P.now += 100;
    let o = P.net.others()[0];
    assert.equal(o.p[0], 80000); assert.equal(o.cut, 1);
    await P.sync(P.player(80009, { v: [90, 0, 0] })); await P.sync(P.player(80279, { v: [90, 0, 0] }, 3000), 3000);
    assert.equal(P.net.others()[0].cut, 1);
  });
  await test('the score stays between two states', async () => {
    const P = await net();
    await P.sync(P.player(0, { sc: 123 })); await P.sync(P.player(1, { sc: 124 }));
    assert.equal(P.net.others()[0].sc, 124);
    P.now += 5000;
    assert.equal(P.net.others()[0].sc, 124);
  });
  await test('the host gone for 6 s: nobody left to watch or ride with; a short outage changes nothing', async () => {
    const P = await net();
    await P.sync({ ...P.player(0), spectators: [{ id: 3 }] });
    const failing = async ms => { P.answer = 403; for (const end = P.now + ms; P.now < end;) { P.now += 50; await P.net.tick(null, { name: 'n' }); } };
    await failing(3000);
    assert.equal(P.net.others().length, 1);
    await failing(4000);
    assert.equal(P.net.others().length, 0);
    assert.equal(P.net.st.spectators.length, 0);
    assert.match(P.net.st.err, /reload the page/);
    await P.sync(P.player(5));
    assert.equal(P.net.others().length, 1); assert.equal(P.net.st.err, '');
  });
  await test('a host that never answers is given up on too, but not by a tab that was only asleep', async () => {
    const P = await net(), beat = async ms => { for (const end = P.now + ms; P.now < end;) { P.now += 50; P.net.tick(null, { name: 'n' }); P.net.others(); } await new Promise(r => setImmediate(r)); };
    await P.sync(P.player(0)); P.answer = 'silence';
    await beat(200); const hung = P.signal;
    await beat(6000); hung.abort(); await new Promise(r => setImmediate(r));
    await beat(200);
    assert.equal(P.net.others().length, 0);
    await P.sync(P.player(0), 100); await new Promise(r => setImmediate(r));
    const Q = await net();
    await Q.sync(Q.player(0)); await Q.sync(502); Q.now += 60000;
    assert.equal(Q.net.others().length, 1);        // (a frame drawn before the first tick after the sleep)
    await Q.sync(502, 0);
    assert.equal(Q.net.others().length, 1);
  });
  await test("another run's radar replaces the last one's, also with the same number of frames", async () => {
    const P = minimap();
    await P.draw('cref'); await P.draw('cref');
    const [old] = await P.draw('cref');
    assert(old);
    P.frames = [{ t: 0, radars: [] }, { t: 120, radars: [] }];
    P.mm.reset();
    assert.deepEqual(await P.draw('cref'), []);
    await P.draw('cref');
    const [cv] = await P.draw('cref');
    assert(cv && cv !== old); assert.equal(P.mm.st.data.t, 120);
  });
  await test("an answer about the last run that comes late is dropped", async () => {
    const P = minimap();
    let go; P.hold = new Promise(r => { go = r; });
    await P.draw('cref');
    P.mm.reset(); P.hold = null; go();
    await new Promise(r => setImmediate(r));
    assert.equal(P.mm.st.frames.n, 0);
  });
  await test("a product that fails draws nothing, not the last one under its name, and is asked for again", async () => {
    const P = minimap();
    await P.draw('cref'); await P.draw('cref'); assert.equal((await P.draw('cref')).length, 1);
    P.fail = true;
    await P.draw('windtrack');
    assert.deepEqual(await P.draw('windtrack'), []);
    assert.match(P.mm.label('windtrack'), /not in this frame/);
    P.fail = false; P.later();
    await P.draw('windtrack');
    assert.equal((await P.draw('windtrack')).length, 1);
  });
  console.log(`net_roster: ${pass} passed, ${fail} failed`);
  if (fail) process.exitCode = 1;
})();
