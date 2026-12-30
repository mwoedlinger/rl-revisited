"use strict";
/* Helpers shared by every experiment: DOM, maths typesetting, random numbers, controls. */

const $ = (sel, el = document) => el.querySelector(sel);
const $$ = (sel, el = document) => [...el.querySelectorAll(sel)];
const esc = s => String(s).replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const clamp = (x, a, b) => Math.min(b, Math.max(a, x));
const sum = a => { let s = 0; for (const x of a) s += x; return s; };
const mean = a => a.length ? sum(a) / a.length : 0;
const std = a => { const m = mean(a); return Math.sqrt(mean(Array.from(a, x => (x - m) ** 2))); };
const range = n => Array.from({ length: n }, (_, i) => i);
const argmax = a => { let b = 0; for (let i = 1; i < a.length; i++) if (a[i] > a[b]) b = i; return b; };
const calm = () => matchMedia("(prefers-reduced-motion: reduce)").matches;

function h(tag, attrs = {}, ...kids) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (k.startsWith("on")) e.addEventListener(k.slice(2), v);
    else if (k === "html") e.innerHTML = v;
    else if (k === "class") e.className = v;
    else if (v === true) e.setAttribute(k, "");
    else if (v !== false && v != null) e.setAttribute(k, v);
  }
  for (const c of kids.flat(Infinity)) if (c != null && c !== false) e.append(c);
  return e;
}

const tex = (s, display = false) => katex.renderToString(s, { displayMode: display, throwOnError: false, strict: false });

/* Light markup for text written in JS: $maths$, **bold**, `code`. */
function tx(s) {
  const keep = [];
  const stash = x => `\u0001${keep.push(x) - 1}\u0001`;
  s = s.replace(/\$([^$]+)\$/g, (_, m) => stash(tex(m))).replace(/`([^`]+)`/g, (_, m) => stash(`<code>${esc(m)}</code>`));
  s = esc(s).replace(/\*\*(.+?)\*\*/g, "<b>$1</b>");
  return s.replace(/\u0001(\d+)\u0001/g, (_, i) => keep[i]);
}

const fmt = (x, d = 2) => {
  if (!isFinite(x)) return x > 0 ? "∞" : x < 0 ? "−∞" : "–";
  const a = Math.abs(x);
  const s = a !== 0 && (a < 0.5 * 10 ** -d || a >= 1e6) ? x.toExponential(1).replace("e", "·10^").replace("+", "") : x.toFixed(d);
  return s.replace(/-/g, "−").replace(/\^(\S+)/, (_, e) => [...e].map(c => ({ "−": "⁻" }[c] || "⁰¹²³⁴⁵⁶⁷⁸⁹"[c])).join(""));
};
const pct = (x, d = 0) => `${(100 * x).toFixed(d)}%`;
const big = x => Math.round(x).toLocaleString("en-US");

/* Small seeded generator (mulberry32) with the distributions the experiments need. */
function RNG(seed = (Math.random() * 2 ** 32) >>> 0) {
  let s = seed >>> 0, spare = null;
  const r = {
    u() { s = (s + 0x6D2B79F5) | 0; let t = Math.imul(s ^ (s >>> 15), 1 | s); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; },
    int(n) { return Math.floor(r.u() * n); },
    n() {
      if (spare !== null) { const v = spare; spare = null; return v; }
      const m = Math.sqrt(-2 * Math.log(1 - r.u())), a = 2 * Math.PI * r.u();
      spare = m * Math.sin(a); return m * Math.cos(a);
    },
    pick(p) { let x = r.u(), i = 0; for (; i < p.length - 1; i++) { x -= p[i]; if (x < 0) break; } return i; },
    gamma(k) { // Marsaglia and Tsang, k >= 1
      const d = k - 1 / 3, c = 1 / Math.sqrt(9 * d);
      for (;;) { const x = r.n(), v = (1 + c * x) ** 3; if (v > 0 && Math.log(1 - r.u()) < 0.5 * x * x + d - d * v + d * Math.log(v)) return d * v; }
    },
    beta(a, b) { const x = r.gamma(a), y = r.gamma(b); return x / (x + y); },
    t(df) { return r.n() / Math.sqrt(2 * r.gamma(df / 2 >= 1 ? df / 2 : 1) / df); },
    shuffle(a) { a = [...a]; for (let i = a.length - 1; i > 0; i--) { const j = r.int(i + 1); [a[i], a[j]] = [a[j], a[i]]; } return a; },
  };
  return r;
}

function softmax(z, out = new Float64Array(z.length)) {
  let m = -Infinity, s = 0;
  for (const x of z) if (x > m) m = x;
  for (let i = 0; i < z.length; i++) s += out[i] = Math.exp(z[i] - m);
  for (let i = 0; i < z.length; i++) out[i] /= s;
  return out;
}

/* ---------- Experiments ---------- */
const LABS = {};
const LAB = (id, def) => { LABS[id] = { id, ...def }; };
let uid = 0;

/* Mount experiment `id` into `el`. Returns a function that stops its loops. */
function mountLab(el, id, caption) {
  const def = LABS[id];
  if (!def) { el.textContent = `Missing experiment: ${id}`; return () => {}; }
  const goals = def.goals || [];
  const list = h("ul", { class: "goals" }, goals.map((g, i) => h("li", { class: Store.goal(id, i) ? "hit" : "", html: tx(g) })));
  const controls = h("div", { class: "controls" }), stats = h("div", { class: "stats" }), view = h("div", { class: "view" });
  const root = h("section", { class: "lab", "aria-label": def.title },
    h("header", {}, h("h3", {}, def.title), h("p", { html: tx(def.task) })), controls, view, stats,
    goals.length ? h("div", { class: "goalbox" }, h("h4", {}, goals.length > 1 ? "Challenges" : "Challenge"), list) : null,
    def.notice ? h("details", { class: "notice" }, h("summary", {}, "What to notice"), h("p", { html: tx(def.notice) })) : null,
    caption ? h("details", { class: "notice" }, h("summary", {}, "Recorded result from the book"),
      h("img", { src: `img/fig_${id}.png`, alt: caption, loading: "lazy" }), h("p", {}, caption)) : null);
  el.replaceChildren(root);
  let alive = true, raf = 0;
  const timers = new Set();
  const ctx = {
    root, view, stats, controls,
    get alive() { return alive; },
    goal(i) {
      if (!alive || Store.goal(id, i)) return;
      Store.setGoal(id, i); list.children[i].classList.add("hit"); toast(`Challenge done: ${def.title}`);
    },
    stat(o) { stats.innerHTML = Object.entries(o).map(([k, v]) => `<div><b>${v}</b><span>${k}</span></div>`).join(""); },
    say(s) { let p = $(".say", root); if (!p) { p = h("p", { class: "say", role: "status" }); stats.before(p); } p.innerHTML = tx(s); },
    loop(fn) { cancelAnimationFrame(raf); const f = () => { if (alive && fn() !== false) raf = requestAnimationFrame(f); }; raf = requestAnimationFrame(f); },
    stop() { cancelAnimationFrame(raf); },
    later(fn, ms) { const t = setTimeout(() => { timers.delete(t); if (alive) fn(); }, ms); timers.add(t); },
    slider(label, min, max, step, value, cb, show = v => v) {
      const i = `f${++uid}`, out = h("output", { for: i }, show(value));
      const input = h("input", { id: i, type: "range", min, max, step, value, oninput: e => { out.textContent = show(+e.target.value); cb(+e.target.value); } });
      const box = h("div", { class: "field" }, h("label", { for: i }, label, out), input);
      controls.append(box);
      return { get v() { return +input.value; }, set v(x) { input.value = x; out.textContent = show(+input.value); }, box };
    },
    seg(label, opts, value, cb) {
      const name = `f${++uid}`;
      const entries = Array.isArray(opts) ? opts.map(o => [o, o]) : Object.entries(opts);
      const box = h("fieldset", { class: "field seg" }, h("legend", {}, label), h("div", {}, entries.map(([k, t]) => {
        const i = `f${++uid}`;
        return [h("input", { type: "radio", name, id: i, value: k, checked: String(k) === String(value), onchange: () => { value = k; cb(k); } }), h("label", { for: i }, t)];
      })));
      controls.append(box);
      return { get v() { return value; } };
    },
    check(label, value, cb) {
      const i = `f${++uid}`, input = h("input", { type: "checkbox", id: i, checked: value, onchange: e => cb(e.target.checked) });
      controls.append(h("div", { class: "field check" }, input, h("label", { for: i }, label)));
      return { get v() { return input.checked; }, set v(x) { input.checked = x; } };
    },
    btn(label, cb, main = false) { const b = h("button", { class: main ? "main" : "", type: "button", onclick: cb }, label); controls.append(b); return b; },
    pane(title) { const p = h("div", { class: "pane" }, title ? h("h4", {}, title) : null, h("div")); view.append(p); return p.lastChild; },
  };
  try { def.build(ctx); } catch (e) { console.error(id, e); ctx.say("This experiment could not start. Reload the page to try again."); }
  return () => { alive = false; cancelAnimationFrame(raf); timers.forEach(clearTimeout); };
}

function toast(s) {
  const t = h("div", { class: "toast", role: "status" }, s);
  document.body.append(t);
  setTimeout(() => t.remove(), 3200);
}
