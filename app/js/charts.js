"use strict";
/* SVG charts, drawn at their own pixel width. Colours are entity slots: 0 red, 1 blue, 2 ochre, 3 violet. */

const COL = c => c === "ink" ? "var(--ink)" : c === "mute" ? "var(--mute)" : `var(--s${c})`;

function ticks(a, b, n = 5) {
  const raw = (b - a) / n, p = 10 ** Math.floor(Math.log10(raw)), step = [1, 2, 5, 10].map(k => k * p).find(s => s >= raw * 0.999) || 10 * p;
  const out = [];
  for (let x = Math.ceil(a / step - 1e-9) * step; x <= b + step * 1e-6; x += step) out.push(Math.abs(x) < step * 1e-9 ? 0 : +x.toPrecision(10));
  return out;
}
const tickText = x => Math.abs(x) >= 1e4 ? `${+(x / 1000).toPrecision(3)}k`.replace("-", "−") : String(+x.toPrecision(4)).replace("-", "−");
const sup = n => (n < 0 ? "⁻" : "") + [...String(Math.abs(n))].map(c => "⁰¹²³⁴⁵⁶⁷⁸⁹"[c]).join("");

/* line/area/dot chart. o = {x:[a,b], y:[a,b], xl, yl, xlog, ylog, h, s:[{n,p:[[x,y]],c,dash,dots,w,area}], v:[{x,t}], hz:[{y,t}], band:[{p:[[x,lo,hi]],c}], xf} */
function Plot(el, first) {
  let o = first;
  const legend = h("div", { class: "legend" }), svg = document.createElementNS("http://www.w3.org/2000/svg", "svg"), tip = h("div", { class: "tip", hidden: true });
  svg.setAttribute("role", "img");
  const box = h("div", { class: "plot" }, legend, svg, tip);
  el.append(box);
  let geo = null;
  function draw() {
    const W = Math.max(240, box.clientWidth || 600), H = o.h || 240, L = 50, R = 14, T = 10, B = 42;
    const lx = o.xlog ? Math.log10 : x => x, ly = o.ylog ? Math.log10 : x => x;
    const s = o.s.filter(q => q.p.length);
    const xs = s.flatMap(q => q.p.map(p => p[0])), ys = s.flatMap(q => q.p.map(p => p[1])).filter(isFinite);
    let [x0, x1] = o.x || [Math.min(...xs), Math.max(...xs)], [y0, y1] = o.y || [Math.min(...ys), Math.max(...ys)];
    if (!isFinite(x0)) [x0, x1] = [o.xlog ? 1 : 0, 10]; if (!isFinite(y0)) [y0, y1] = [o.ylog ? 0.1 : 0, 1];
    if (x0 === x1) x1 = x0 + 1; if (y0 === y1) { y0 -= 0.5; y1 += 0.5; }
    const X = x => L + (lx(x) - lx(x0)) / (lx(x1) - lx(x0)) * (W - L - R), Y = y => H - B - (ly(o.ylog ? Math.max(y, y0) : y) - ly(y0)) / (ly(y1) - ly(y0)) * (H - T - B);
    const cy = y => clamp(Y(y), T - 2, H - B + 2);
    const logT = (a, b) => { const out = [], st = Math.max(1, Math.ceil((Math.log10(b) - Math.log10(a)) / 6)); for (let e = Math.ceil(Math.log10(a) - 1e-9); e <= Math.log10(b) + 1e-9; e += st) out.push(10 ** e); return out; };
    const lt = v => { const e = Math.round(Math.log10(v)); return e >= -2 && e <= 3 ? String(+v.toPrecision(2)) : "10" + sup(e); };
    let g = "";
    for (const t of o.ylog ? logT(y0, y1) : ticks(y0, y1, H < 190 ? 3 : 5)) g += `<line x1="${L}" x2="${W - R}" y1="${Y(t)}" y2="${Y(t)}" class="grid"/><text x="${L - 7}" y="${Y(t) + 4}" text-anchor="end">${o.ylog ? lt(t) : o.yf ? o.yf(t) : tickText(t)}</text>`;
    for (const t of o.xlog ? logT(x0, x1) : ticks(x0, x1, W < 420 ? 4 : 7)) g += `<text x="${X(t)}" y="${H - B + 17}" text-anchor="middle">${o.xlog ? lt(t) : o.xf ? o.xf(t) : tickText(t)}</text>`;
    g += `<line x1="${L}" x2="${W - R}" y1="${H - B}" y2="${H - B}" class="axis"/>`;
    if (o.xl) g += `<text x="${(L + W - R) / 2}" y="${H - 6}" text-anchor="middle" class="al">${esc(o.xl)}</text>`;
    if (o.yl) g += `<text transform="translate(13 ${(T + H - B) / 2}) rotate(-90)" text-anchor="middle" class="al">${esc(o.yl)}</text>`;
    const path = p => { let d = "", pen = false; for (const [x, y] of p) { if (!isFinite(y)) { pen = false; continue; } d += `${pen ? "L" : "M"}${X(x).toFixed(1)} ${cy(y).toFixed(1)}`; pen = true; } return d; };
    for (const b of o.band || []) if (b.p.length) g += `<path d="${path(b.p.map(q => [q[0], q[2]]))}${path(b.p.map(q => [q[0], q[1]]).reverse()).replace("M", "L")}Z" fill="${COL(b.c)}" opacity=".15"/>`;
    for (const q of s) {
      if (q.area) g += `<path d="${path(q.p)}L${X(q.p.at(-1)[0])} ${H - B}L${X(q.p[0][0])} ${H - B}Z" fill="${COL(q.c)}" opacity=".18"/>`;
      if (q.dots) for (const [x, y] of q.p) g += `<circle cx="${X(x).toFixed(1)}" cy="${cy(y).toFixed(1)}" r="${q.dots === true ? 5 : q.dots}" fill="${COL(q.c)}" stroke="var(--panel)" stroke-width="${q.dots === true ? 2 : 0}" opacity="${q.o || 1}"/>`;
      else g += `<path d="${path(q.p)}" fill="none" stroke="${COL(q.c)}" stroke-width="${q.w || 2}" stroke-linejoin="round" ${q.dash ? 'stroke-dasharray="6 5"' : ""} opacity="${q.o || 1}"/>`;
    }
    for (const v of o.v || []) if (v.x >= x0 && v.x <= x1) { const right = X(v.x) > W * 0.7; g += `<line x1="${X(v.x)}" x2="${X(v.x)}" y1="${T}" y2="${H - B}" class="mark"/><text x="${X(v.x) + (right ? -6 : 6)}" y="${T + 11 + (v.dy || 0)}" text-anchor="${right ? "end" : "start"}" class="ml">${esc(v.t || "")}</text>`; }
    for (const z of o.hz || []) if (z.y >= y0 && z.y <= y1) g += `<line x1="${L}" x2="${W - R}" y1="${Y(z.y)}" y2="${Y(z.y)}" class="mark"/><text x="${W - R - 4}" y="${Y(z.y) - 5}" text-anchor="end" class="ml">${esc(z.t || "")}</text>`;
    g += `<g class="cross"></g>`;
    svg.setAttribute("viewBox", `0 0 ${W} ${H}`); svg.setAttribute("height", H); svg.setAttribute("aria-label", `Chart of ${o.yl || "value"} against ${o.xl || "x"}`);
    svg.innerHTML = g;
    const named = o.s.filter(q => q.n);
    legend.innerHTML = named.length > 1 ? named.map(q => `<span><i class="${q.dash ? "dash" : q.dots ? "dot" : ""}" style="--c:${COL(q.c)}"></i>${esc(q.n)}</span>`).join("") : "";
    geo = { X, Y: cy, s, W, L, R };
  }
  svg.addEventListener("pointermove", e => {
    if (!geo) return;
    const b = svg.getBoundingClientRect(), px = (e.clientX - b.left) * geo.W / b.width;
    let best = null;
    for (const q of geo.s) if (q.n) for (const p of q.p) { const d = Math.abs(geo.X(p[0]) - px); if (!best || d < best.d) best = { d, x: p[0] }; }
    if (!best) return;
    const rows = geo.s.filter(q => q.n).map(q => { let m = null; for (const p of q.p) if (!m || Math.abs(p[0] - best.x) < Math.abs(m[0] - best.x)) m = p; return [q, m]; });
    $(".cross", svg).innerHTML = `<line x1="${geo.X(best.x)}" x2="${geo.X(best.x)}" y1="10" y2="${(o.h || 240) - 42}" class="mark"/>` + rows.map(([q, m]) => `<circle cx="${geo.X(m[0])}" cy="${geo.Y(m[1])}" r="4" fill="${COL(q.c)}" stroke="var(--panel)" stroke-width="2"/>`).join("");
    tip.hidden = false;
    tip.innerHTML = `<em>${esc(o.xl || "x")}: ${o.xf ? o.xf(best.x) : fmt(best.x, Number.isInteger(best.x) ? 0 : 2)}</em>` + rows.map(([q, m]) => `<div>${esc(q.n)} <b>${o.yf ? o.yf(m[1]) : fmt(m[1], 3)}</b></div>`).join("");
    const gx = geo.X(best.x) * b.width / geo.W; tip.style.left = `${gx > b.width / 2 ? gx - tip.offsetWidth - 12 : gx + 12}px`;
  });
  svg.addEventListener("pointerleave", () => { tip.hidden = true; const c = $(".cross", svg); if (c) c.innerHTML = ""; });
  const ro = new ResizeObserver(() => { if (box.clientWidth !== geo?.W) draw(); });
  draw(); ro.observe(box);
  return { set(n) { o = { ...o, ...n }; draw(); }, svg };
}

/* Grouped vertical bars. o = {cats, s:[{n,v,c}], y, h, yl, f, base} */
function Bars(el, first) {
  let o = first, seen = 0;
  const legend = h("div", { class: "legend" }), box = h("div", { class: "plot" }), svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.setAttribute("role", "img"); box.append(legend, svg); el.append(box);
  function draw() {
    const W = Math.max(240, box.clientWidth || 600), H = o.h || 210, L = 44, R = 8, T = 18, B = 30; seen = W;
    const all = o.s.flatMap(q => q.v).filter(isFinite), y1 = o.y ? o.y[1] : Math.max(1e-9, ...all) * 1.1, y0 = o.y ? o.y[0] : Math.min(0, ...all) * 1.1;
    const Y = v => T + (y1 - clamp(v, y0, y1)) / (y1 - y0) * (H - T - B), f = o.f || (v => fmt(v, 2));
    const cw = (W - L - R) / o.cats.length, bw = Math.min(44, cw * 0.78 / o.s.length);
    let g = ticks(y0, y1, 4).map(t => `<line x1="${L}" x2="${W - R}" y1="${Y(t)}" y2="${Y(t)}" class="grid"/><text x="${L - 6}" y="${Y(t) + 4}" text-anchor="end">${tickText(t)}</text>`).join("");
    o.cats.forEach((c, i) => {
      const x = L + cw * (i + 0.5);
      o.s.forEach((q, j) => {
        const v = q.v[i]; if (!isFinite(v)) return;
        const a = Y(Math.max(v, 0)), b = Y(Math.min(v, 0)), bx = x + (j - o.s.length / 2) * bw + 1;
        g += `<rect x="${bx}" y="${a}" width="${bw - 2}" height="${Math.max(1, b - a)}" rx="2" fill="${COL(q.c)}"><title>${esc(c)} ${esc(q.n || "")}: ${f(v)}</title></rect>`;
        if (bw > 27 || o.lab) g += `<text x="${bx + bw / 2 - 1}" y="${v >= 0 ? a - 4 : b + 13}" text-anchor="middle" class="ml">${f(v)}</text>`;
      });
      g += `<text x="${x}" y="${H - 9}" text-anchor="middle" class="al">${esc(c)}</text>`;
    });
    g += `<line x1="${L}" x2="${W - R}" y1="${Y(0)}" y2="${Y(0)}" class="axis"/>`;
    svg.setAttribute("viewBox", `0 0 ${W} ${H}`); svg.setAttribute("height", H); svg.setAttribute("aria-label", `Bars: ${o.yl || ""}`); svg.innerHTML = g;
    legend.innerHTML = (o.s.length > 1 ? o.s.map(q => `<span><i class="dot" style="--c:${COL(q.c)}"></i>${esc(q.n)}</span>`).join("") : "") + (o.yl ? `<em>${esc(o.yl)}</em>` : "");
  }
  const ro = new ResizeObserver(() => { if (box.clientWidth !== seen) draw(); });
  draw(); ro.observe(box);
  return { set(n) { o = { ...o, ...n }; draw(); } };
}

/* A grid of cells for gridworlds. cell(r,c) -> {bg, t, cls, label}; click(r,c) optional. */
function Grid(el, rows, cols, cell, click) {
  const g = h("div", { class: "gridw", style: `--cols:${cols}` });
  const cells = range(rows * cols).map(i => {
    const r = Math.floor(i / cols), c = i % cols;
    const e = h(click ? "button" : "div", click ? { type: "button", onclick: () => click(r, c) } : {});
    g.append(e); return e;
  });
  el.append(g);
  const draw = () => cells.forEach((e, i) => {
    const o = cell(Math.floor(i / cols), i % cols) || {};
    e.className = o.cls || ""; e.style.background = o.bg || ""; e.style.color = o.fg || ""; e.textContent = o.t ?? "";
    if (click) e.setAttribute("aria-label", `Row ${Math.floor(i / cols) + 1}, column ${i % cols + 1}${o.label ? ", " + o.label : ""}`);
  });
  draw();
  return { draw };
}
/* Sequential shade: one hue, light to strong. */
const heat = x => `color-mix(in oklab, var(--s1) ${Math.round(clamp(x, 0, 1) * 82)}%, var(--panel))`;
const heatInk = x => x > 0.55 ? "#fff" : "";
