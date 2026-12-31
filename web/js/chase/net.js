'use strict';
// Chase mode's multiplayer (arhtmodelviewer/chase.py): the PC running the viewer hosts; friends on the network or
// over Tailscale open http://<host>:8830/chase and join with the host's code.  Every page sends its car
// up to 20 times a second (WebSocket with HTTP fallback) and gets everyone else's back, stamped with the host's clock; the other
// cars are drawn a little in the past (DELAY), smoothly between the states received, carried on along their
// velocity for a moment when a packet is late.  Every page draws the storm, the roads and the buildings itself
// from what the host serves.
// A page may watch instead of drive (a spectator: join's spectate, or setRole later): no car is sent, its syncs say
// only whom it watches (watch: a player id, or null; sent every time, the host forgets it otherwise), and it reads
// everyone else's cars, the chat and the other spectators (st.spectators) as a driver's page does.
const Net = (() => {
  const RATE = 40, DELAY = 0.15, KEEP = 3;           // ms between syncs, s behind the host's clock, s of states kept
  const local = ['127.0.0.1', 'localhost', '[::1]', '::1'].includes(location.hostname) && !new URLSearchParams(location.search).has('join');
  const st = { token: null, id: null, offset: null, busy: false, last: 0, others: new Map(), hosting: false, code: null,
               urls: [], err: '', rtt: 0, tier: 0, healthyAt: null, joined: false, myDecal: null, chat: [], chatSeq: 0, onChat: null,
               spectating: false, spectators: [] };

  function ingestChat(list) {
    if (!Array.isArray(list) || !list.length) return;
    for (const m of list) {
      if (!m || !m.id || m.id <= st.chatSeq) continue;
      st.chatSeq = m.id;
      st.chat.push(m);
      if (st.chat.length > 80) st.chat.shift();
      if (st.onChat) st.onChat(m);
    }
  }
  window.ChaseAuth = () => (st.token ? { 'X-Chase-Token': st.token } : {});

  async function post(path, body, signal) {
    const r = await fetch(path, { signal, priority: path === '/api/c/sync' ? 'high' : 'auto', method: 'POST', headers: { 'Content-Type': 'application/json', ...window.ChaseAuth() }, body: JSON.stringify(body) });
    let d = null;
    try { d = await r.json(); } catch (e) { d = null; }
    if (!r.ok) throw new Error((d && d.error) || `${r.status}`);
    return d;
  }

  // opts.spectate: in as a spectator (the host wants the boolean true)
  async function join(name, kind, color, code, opts) {
    const body = { name, kind, color, code, decal: st.myDecal };
    if (opts && opts.spectate) body.spectate = true;
    const d = await post('/api/c/join', body);
    disconnect(); st.displayAt=null; prevRTT=null; jitter=0; st.delay=DELAY; st.offset = null; st.others.clear(); st.rtt = 0; st.tier = 0; st.healthyAt = null;
    st.token = d.token; st.id = d.id; st.joined = true; st.spectating = !!d.spectate;
    if (d.chat) ingestChat(d.chat);
    else if (d.chat_seq) st.chatSeq = d.chat_seq;
    if (st.myDecal) sendDecal(st.myDecal).catch(() => {});
    window.addEventListener('pagehide', () => {
      disconnect();
      try { fetch('/api/c/leave', { method: 'POST', keepalive: true, headers: window.ChaseAuth() }); } catch (e) { /* closing */ }
    });
    return d;
  }

  async function sendDecal(dataUrl) {
    st.myDecal = dataUrl || null;
    if (!st.joined) return;
    try { await post('/api/c/decal', { decal: st.myDecal }); } catch (e) { console.warn('chase decal sync:', e); }
  }

  async function sendChat(text) {
    const clean = String(text || '').trim().slice(0, 200);
    if (!clean) return false;
    if (!st.joined) {
      const fake = { id: ++st.chatSeq, pid: st.id || 0, name: 'You', color: [79, 195, 255], text: clean, ts: Date.now() / 1000 };
      st.chat.push(fake);
      if (st.onChat) st.onChat(fake);
      return true;
    }
    const d = await post('/api/c/chat', { text: clean });
    // (one before it still on its way: the next sync brings both, in order)
    if (d && d.msg && d.msg.id === st.chatSeq + 1) ingestChat([d.msg]);
    return !!(d && d.ok);
  }

  function fetchPeerDecal(o, dv) {
    if (o.decalBusy) return;
    if (!dv) {
      o.dv = 0;
      if (window.Render && Render.setCarDecal) Render.setCarDecal(o.id, null);
      return;
    }
    o.decalBusy = true;
    fetch(`/api/c/decal?id=${o.id}`, { headers: window.ChaseAuth() })
      .then(r => (r.ok ? r.json() : null))
      .then(d => {
        o.dv = dv;
        if (d && d.decal && window.Render && Render.setCarDecal) {
          const img = new Image();
          img.onload = () => Render.setCarDecal(o.id, img);
          img.src = d.decal;
        } else if (window.Render && Render.setCarDecal) {
          Render.setCarDecal(o.id, null);
        }
      })
      .catch(() => {})
      .finally(() => { o.decalBusy = false; });
  }

  // the host's switch (this PC only)
  async function host(on, newCode) {
    const d = await post('/api/c/host', { on, new_code: !!newCode });
    st.hosting = d.on; st.code = d.code; st.urls = d.urls || [];
    return d;
  }
  async function hostStatus() {
    try {
      const r = await fetch('/api/c/host');
      if (r.ok) { const d = await r.json(); st.hosting = d.on; st.code = d.code; st.urls = d.urls || []; st.stats = d.stats; st.roster = d.players; st.tunnel = d.tunnel; }
    } catch (e) { /* not this PC */ }
  }

  // driving <-> watching (/api/c/role; a join always makes a new player, so never a re-join): the host drops a new
  // spectator's car at once; a new driver's turns up with its next sync.  Not joined (an old host): only here
  async function setRole(spectate) {
    if (!st.joined) { st.spectating = !!spectate; return { ok: true, spectate: st.spectating }; }
    const d = await post('/api/c/role', { spectate: !!spectate });
    st.spectating = !!(d && d.spectate);
    return d;
  }

  const r2 = v => Math.round(v * 100) / 100, r4 = v => Math.round(v * 1e4) / 1e4;
  // our car out, theirs in; a spectator (car null): only whom it watches (me.watch) and its name
  async function tick(car, me) {
    const now = performance.now();
    if (now - tickAt > 3000) wokeAt = now;              // (the tab was asleep: the host gets a chance to answer first)
    tickAt = now;
    if (!st.joined || now - st.last < RATE) return;
    connect();
    if (st.busy && socket?.readyState !== 1) return;
    st.last = performance.now();
    if (st.spectating || !car) return syncIn({ watch: Number.isInteger(me.watch) ? me.watch : null, name: me.name, chat: st.chatSeq });
    const s = {
      p: car.p.map(r2), q: car.q.map(r4), v: car.v.map(r2),
      st: car.wheels.slice(0, 2).map(w => r4(w.steer)), sp: car.wheels.map(w => r2(w.spin % 1000)), L: car.wheels.map(w => r4(w.L)),
      g: car.gear, b: car.in.brk > 0.1 ? 1 : 0,
    };
    if (me.lb) s.lb = 1;                                 // a probe car's light bar on
    if (me.hl) s.hl = 1;                                 // its headlights on
    // height above the sender's own ground: each page's ground can sit at its own level (the detailed map's
    // offset is taken where that page started, and the basic map is another surface), so heights go by this
    if (Number.isFinite(me.hg)) s.hg = r2(me.hg);
    // on foot: [x, y, height above the ground, yaw, stride phase, gait, down, lean, lean direction, in the air, speed]
    if (me.f) s.f = me.f;
    if (me.pas) s.pas = me.pas;
    if (me.wx) s.wx = me.wx;
    if (me.sc !== undefined) s.sc = Number.isFinite(me.sc) ? Math.round(me.sc) : null;   // the chase score (score.js; null: scoring off)
    return syncIn({ s, name: me.name, kind: me.kind, color: me.color, chat: st.chatSeq });
  }
  // Outbound samples do not wait for a round trip. Only keep send times,
  // never a queue of old vehicle positions.
  let rosterAt = 0, tickAt = 0, wokeAt = 0;            // when the last list of players came in, the last tick, the last wake-up
  let socket = null, retry = 0, seq = 0, accepted = -1, jitter = 0, prevRTT = null;
  const pending = new Map();
  function disconnect() {
    const ws = socket;
    socket = null; pending.clear(); st.pendingAt = null;
    if (ws) ws.close();
    st.transport = 'HTTP';
  }
  function connect() {
    if (typeof WebSocket === 'undefined' || !st.token) return;
    const now = performance.now();
    if (socket && now - (st.pendingAt ?? now) > 6000) { st.err = 'no answer from the host'; disconnect(); retry = now + 15000; }
    if (socket || now < retry) return;
    try {
      const ws = socket = new WebSocket((location.protocol === 'https:' ? 'wss://' : 'ws://') + location.host + '/api/c/socket');
      const timer = setTimeout(() => { if (ws.readyState === 0) ws.close(); }, 5000);
      ws.onopen = () => { clearTimeout(timer); if (socket === ws) st.transport = 'WS'; };
      ws.onmessage = event => {
        if (ws !== socket) return;
        try {
          const d = JSON.parse(event.data), start = pending.get(d.seq);
          if (start === undefined) return;
          for (const id of pending.keys()) if (id <= d.seq) pending.delete(id);
          st.pendingAt = pending.values().next().value ?? null;
          receive(d, start, d.seq);
        } catch (e) { st.err = e.message; }
      };
      ws.onclose = () => {
        clearTimeout(timer);
        if (ws === socket) { disconnect(); retry = performance.now() + 15000; }
      };
    } catch { retry = now + 15000; }
  }
  async function syncIn(body) {
    const t0 = performance.now(), id = ++seq, token = st.token;
    body.seq = id;
    if (!local) body.sky_load = st.tier;
    if (socket?.readyState === 1) {
      if (socket.bufferedAmount > 16384 || pending.size >= 128) return;
      try {
        socket.send(JSON.stringify({...body, token}));
        pending.set(id,t0);
        st.pendingAt ??= t0;
        return;
      } catch { disconnect(); }
    }
    st.busy = true;
    try {
      const d = await post('/api/c/sync', body, AbortSignal.timeout(6000));
      if (token === st.token) receive(d,t0,id);
    } catch (e) { if (id > accepted) st.err = /^(403|not joined)/.test(e.message) ? 'not in this chase any more: reload the page (F5) to join again' : e.message; }
    finally { st.busy = false; }
  }
  function receive(d,t0,id) {
      if (d.discarded || id <= accepted) return;
      accepted = id; rosterAt = performance.now();
      if (d.chat && d.chat.length) ingestChat(d.chat);
      const t1 = performance.now();
      const sample = t1 - t0;
      st.rtt = st.rtt ? 0.8 * st.rtt + 0.2 * sample : sample;
      st.serverMs = d.sync_ms;
      jitter += .15 * (Math.abs(sample - (prevRTT ?? sample)) - jitter);
      prevRTT = sample;
      const desired = Math.min(.65, Math.max(.09, .065 + .0005 * st.rtt + .0015 * jitter));
      st.delay = (st.delay || DELAY) + .12 * (desired - (st.delay || DELAY));
      if (!local) {
        const demand = st.rtt > 350 || sample > 700 ? 2 : st.rtt > 150 ? 1 : 0;
        if (demand > st.tier) {
          st.tier = demand;
          st.healthyAt = null;
        } else if (st.tier && st.rtt < (st.tier === 2 ? 240 : 130)) {
          if (st.healthyAt === null) st.healthyAt = t1;
          if (t1 - st.healthyAt >= 10000) { st.tier--; st.healthyAt = null; }
        } else st.healthyAt = null;
      }
      // Estimate clock offset from the midpoint of each exchange.
      const est = d.now - (t0 + t1) / 2000;
      st.offset = st.offset === null ? est : Math.abs(est - st.offset) > 1 ? est : st.offset + (est - st.offset) * 0.05;
      const seen = new Set();
      for (const p of d.players) {
        seen.add(p.id);
        let o = st.others.get(p.id);
        if (!o) st.others.set(p.id, o = { buf: [], dv: 0 });
        Object.assign(o, { id: p.id, name: p.name, kind: p.kind, color: p.color });
        o.sc = p.s && Number.isFinite(p.s.sc) ? p.s.sc : null;      // their score (null: off, or an older page)
        const dv = p.dv || 0;
        if (dv !== (o.dv || 0)) fetchPeerDecal(o, dv);
        if (jumped(o.buf[o.buf.length - 1], p)) { o.buf.length = 0; o.cut = (o.cut || 0) + 1; }
        if (!o.buf.length || o.buf[o.buf.length - 1].ts < p.ts) o.buf.push({ ts: p.ts, s: p.s });
        while (o.buf.length > 2 && o.buf[1].ts < p.ts - KEEP) o.buf.shift();
      }
      for (const id of [...st.others.keys()]) if (!seen.has(id)) st.others.delete(id);
      st.spectators = Array.isArray(d.spectators) ? d.spectators : [];      // (an older host: none)
      st.err = '';
      if (!d.hosting && !local) st.err = 'The host stopped hosting';

  }

  // farther than any car goes between two states (a teleport, a respawn): not drawn as a flight across the map
  function jumped(a, b) {
    if (!a || !a.s || !b.s || b.ts <= a.ts) return false;
    const v = Math.max(Math.hypot(...a.s.v), Math.hypot(...b.s.v));
    return Math.hypot(b.s.p[0] - a.s.p[0], b.s.p[1] - a.s.p[1]) > 100 + 3 * v * (b.ts - a.ts);
  }
  const lerp = (a, b, t) => a + (b - a) * t;
  // every other car now: { id, name, kind, color, p, q, v, steer[2], spin[4], L[4], brake }
  function others() {
    if (st.offset === null) return [];
    // no answer for as long as the host keeps a silent player (chase.py STALE): nobody is there to watch or ride with
    // (not while tick has yet to run after a sleep: it sets wokeAt)
    const now = performance.now();
    if (st.err && now - tickAt < 3000 && now - Math.max(rosterAt, wokeAt) > 6000) { st.others.clear(); st.spectators = []; }
    const estimate = performance.now() / 1000 + st.offset - (st.delay || DELAY);
    const T = st.displayAt = Math.max(st.displayAt ?? estimate,estimate), out = [];
    for (const o of st.others.values()) {
      const b = o.buf;
      if (!b.length || !b[0].s) continue;
      let i = b.length - 1;
      while (i > 0 && b[i].ts > T) i--;
      const A = b[i], B = b[Math.min(i + 1, b.length - 1)];
      let s;
      if (A === B || T >= B.ts) {                     // past the newest: carried on along its velocity (0.4 s at most)
        const dt = Math.min(0.4, Math.max(0, T - A.ts));
        s = { ...A.s, p: A.s.p.map((v, k) => v + A.s.v[k] * dt) };
      } else {
        const t = Math.max(0, Math.min(1, (T - A.ts) / (B.ts - A.ts)));
        let q2 = B.s.q;
        if (A.s.q.reduce((a, v, k) => a + v * q2[k], 0) < 0) q2 = q2.map(v => -v);
        const q = A.s.q.map((v, k) => lerp(v, q2[k], t)), ql = Math.hypot(...q);
        s = { p: A.s.p.map((v, k) => lerp(v, B.s.p[k], t)), q: q.map(v => v / ql), v: A.s.v.map((v, k) => lerp(v, B.s.v[k], t)),
              st: A.s.st.map((v, k) => lerp(v, B.s.st[k], t)), sp: A.s.sp.map((v, k) => lerp(v, B.s.sp[k] < v - 500 ? B.s.sp[k] + 1000 : B.s.sp[k], t)),
              L: A.s.L.map((v, k) => lerp(v, B.s.L[k], t)), g: B.s.g, b: B.s.b, lb: B.s.lb, hl: B.s.hl, pas: B.s.pas,
              hg: Number.isFinite(A.s.hg) && Number.isFinite(B.s.hg) ? lerp(A.s.hg, B.s.hg, t) : B.s.hg,
              f: A.s.f && B.s.f ? B.s.f.map((v, k) => (k < 3 ? lerp(A.s.f[k], v, t)
                                                     : k === 3 ? A.s.f[3] + Math.atan2(Math.sin(v - A.s.f[3]), Math.cos(v - A.s.f[3])) * t
                                                     : k === 4 && v >= A.s.f[4] ? lerp(A.s.f[4], v, t) : v)) : B.s.f };
      }
      out.push({ id: o.id, name: o.name, kind: o.kind, color: o.color, decal: o.dv > 0 ? o.id : null, cut: o.cut || 0, ...s, sc: o.sc });
    }
    return out;
  }

  // the internet link (a Cloudflare quick tunnel on the host): friends need only a browser
  async function tunnel(on) { st.tunnel = await post('/api/c/tunnel', { on }); return st.tunnel; }

  return { st, local, join, setRole, sendDecal, sendChat, host, hostStatus, tunnel, tick, others };
})();
window.Net = Net;

