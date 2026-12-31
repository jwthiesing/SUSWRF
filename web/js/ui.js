// What the page says and asks in its own look, in place of the browser's boxes: ask() a question, notify() a message,
// the tooltips (every title="..."), and the large windows, which grow out of the button that opened them.
const calm = () => matchMedia('(prefers-reduced-motion: reduce)').matches;

let lastClick = { at: -Infinity, x: 0, y: 0 };
addEventListener('click', e => {
  const r = e.target.getBoundingClientRect();
  lastClick = { at: performance.now(), x: r.left + r.width / 2, y: r.top + r.height / 2 };
}, true);

function openModal(overlay) {
  overlay.classList.remove('hidden');
  const box = overlay.querySelector('.modal-box');
  overlay.setAttribute('role', 'dialog'); overlay.setAttribute('aria-modal', 'true');
  if (!overlay.hasAttribute('aria-labelledby')) overlay.setAttribute('aria-label', overlay.querySelector('.modal-head b').textContent);
  box.tabIndex = -1; box.style.outline = 'none'; box.focus();      // Tab goes on inside it
  const clicked = performance.now() - lastClick.at < 3000;        // (the tornado list also opens by itself)
  box.style.transformOrigin = clicked ? `${lastClick.x - box.offsetLeft}px ${lastClick.y - box.offsetTop}px` : '';
}

// Tab stays in an open window: out of it onto the page behind, and it starts again in the window.
addEventListener('focusin', e => {
  const open = [...document.querySelectorAll('.modal:not(.hidden)')];
  if (open.length && !e.target.closest('.ask') && !open.some(m => m.contains(e.target))) open.at(-1).querySelector('.modal-box').focus();
});

// The browser's boxes stopped the page's keys; so does a question here, and an open drop-down list (its keys come from
// the option, not the select).  What the key does in the question or the list itself still happens.
for (const type of ['keydown', 'keyup']) addEventListener(type, e => {
  if (e.target.tagName === 'OPTION' || document.querySelector('.ask[open]')) e.stopPropagation();
}, true);

// The first paragraph is the question, the rest explains it; `ok` names what the button does.  Resolves to true or false,
// or with a `value` to edit, to the text typed or null.
function ask(text, ok, value) {
  const d = document.createElement('dialog'), [question, ...more] = text.split('\n\n');
  d.className = 'ask';
  d.innerHTML = '<form method="dialog"><b id="askText"></b><div class="ask-buttons"><button type="button">Cancel</button><button class="primary" value="ok"></button></div></form>';
  d.setAttribute('aria-labelledby', 'askText');
  const form = d.firstChild, buttons = form.lastChild, input = value === undefined ? null : document.createElement('input');
  form.firstChild.textContent = question;
  for (const s of more) { const p = document.createElement('p'); p.textContent = s; buttons.before(p); }
  if (input) { input.value = value; input.setAttribute('aria-labelledby', 'askText'); buttons.before(input); }
  buttons.lastChild.textContent = ok;
  buttons.firstChild.onclick = () => d.close();
  document.body.append(d);
  d.showModal();
  if (input) input.select(); else buttons.lastChild.focus();
  return new Promise(done => d.addEventListener('close', () => {
    done(input ? (d.returnValue === 'ok' ? input.value : null) : d.returnValue === 'ok');
    setTimeout(() => d.remove(), 300);                            // once it has faded
  }));
}

// The messages, and the note that SUS-WRF was updated, stack up over the map.
function notesBox() {
  let box = document.getElementById('notes');
  if (!box) {
    box = document.createElement('div');
    box.id = 'notes'; box.popover = 'manual'; box.setAttribute('aria-live', 'assertive');
    document.body.append(box);
  }
  if (box.matches(':popover-open') && document.querySelector('.ask[open]')) box.hidePopover();   // shown again: over the question
  if (!box.matches(':popover-open')) box.showPopover();
  return box;
}

// A message goes by itself after a while (not under the pointer); a long one stays until it is closed.
function notify(text) {
  const box = notesBox(), n = document.createElement('div'), words = document.createElement('span'), x = document.createElement('button');
  for (const old of box.querySelectorAll('.note')) if (old.firstChild.textContent === text) old.remove();
  n.className = 'note';
  words.textContent = text;
  x.innerHTML = ico('x'); x.setAttribute('aria-label', 'Close');
  n.append(words, x);
  let timer = 0;
  const close = () => { clearTimeout(timer); n.classList.add('gone'); setTimeout(() => n.remove(), 200); };
  const wait = () => { if (text.length <= 160) timer = setTimeout(close, 5000 + 40 * text.length); };
  x.onclick = close;
  n.onpointerenter = () => clearTimeout(timer);
  n.onpointerleave = wait;
  box.append(n);
  wait();
}

// ------------------------------------------------------------------ tooltips
// The title is taken off its element while the pointer is on it, or the browser would show its own as well.  Code that sets
// it again meanwhile (the run's figures, every poll) changes what the tooltip says.
const Tips = (() => {
  let host = null, text = '', tip = null, timer = 0, shownAt = -Infinity;
  const own = new MutationObserver(() => { if (host.title) { take(); if (tip) fill(); } });

  function take() { text = host.title; host.removeAttribute('title'); own.takeRecords(); }

  function drop() {
    clearTimeout(timer);
    if (host) { own.disconnect(); if (!host.title) host.title = text; host = null; }
    if (tip) { tip.remove(); tip = null; shownAt = performance.now(); }
  }

  function fill() {
    const [, name, rest] = host.matches('button') && text.match(/^([^:.]{2,40}): (.+)$/s) || [];   // "Ruler (R): click points…"
    tip.textContent = name ? rest[0].toUpperCase() + rest.slice(1) : text;
    if (name) { const b = document.createElement('b'); b.textContent = name; tip.prepend(b); }
  }

  function show(x, y) {
    if (!host.isConnected) { drop(); return; }
    tip = document.createElement('div');
    tip.className = 'tip'; tip.popover = 'manual';
    fill();
    document.body.append(tip);
    tip.showPopover();
    let r = host.getBoundingClientRect();
    if (r.height > 80) r = new DOMRect(x, y, 0, 16);              // a large area: by the pointer
    const w = tip.offsetWidth, h = tip.offsetHeight, keep = (v, max) => Math.max(8, Math.min(v, max - 8));
    const side = host.closest('.tabs.rail') ? 1 : host.closest('#rail') ? -1 : 0, below = r.bottom + 8 + h < innerHeight;
    const left = side > 0 ? r.right + 8 : side < 0 ? r.left - w - 8 : r.left + r.width / 2 - w / 2;
    const top = side ? r.top + r.height / 2 - h / 2 : below ? r.bottom + 8 : r.top - h - 8;
    tip.style.left = keep(left, innerWidth - w) + 'px';
    tip.style.top = keep(top, innerHeight - h) + 'px';
    const from = side ? `${-8 * side}px 0` : `0 ${below ? -8 : 8}px`;
    if (!calm()) tip.animate([{ opacity: 0, translate: from }, {}], { duration: 200, easing: 'cubic-bezier(.22, 1, .36, 1)' });
  }

  addEventListener('pointerover', e => {
    if (host && host.contains(e.target) && !e.target.closest('[title]')) return;
    drop();
    const el = e.target.closest('[title]');
    if (!el || !el.title || e.pointerType === 'touch' || e.buttons || e.target.closest('option')) return;
    host = el;
    take();
    own.observe(host, { attributes: true, attributeFilter: ['title'] });
    timer = setTimeout(show, performance.now() - shownAt < 400 ? 0 : 450, e.clientX, e.clientY);   // from one tool to the next: at once
  }, true);
  for (const type of ['pointerdown', 'wheel', 'keydown', 'blur']) addEventListener(type, drop, { capture: true, passive: true });
  document.documentElement.addEventListener('pointerleave', drop);
  return { of: el => el === host ? text : el.title };
})();
