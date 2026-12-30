"use strict";
/* Views, routing, exercises and spaced review. */

const LESSONS = COURSE.slice(0, 14), REF = COURSE[14];
const PARTS = [["Foundations", 1, 4], ["The modern toolbox", 5, 8], ["Playing games", 9, 10], ["Post-training language models", 11, 14]];
const TRACKS = { all: ["Everything, in order", range(14).map(i => i + 1)], games: ["Bot competition first", [1, 4, 5, 8, 9, 10, 7, 2, 3, 6]], llm: ["Language models first", [1, 4, 5, 11, 12, 13, 14, 8]] };
const EXTRA_LABS = { football: "10-3" };
const main = $("#main");
let cleanup = [];
const secId = (n, i) => `${n}-${i}`;
const lessonDone = l => l.sections.filter((_, i) => Store.d.done[secId(l.n, i + 1)]).length;
const labSec = {}; LESSONS.forEach(l => l.sections.forEach((s, i) => { for (const m of s.html.matchAll(/data-lab="(\w+)"/g)) labSec[m[1]] ||= secId(l.n, i + 1); })); Object.assign(labSec, EXTRA_LABS);
const labHash = id => "lab-" + id.replace(/_/g, "-");

function typeset(el) {
  $$(".m", el).forEach(e => { e.innerHTML = tex(e.textContent); });
  $$(".eq", el).forEach(e => { if (!e.firstElementChild) e.innerHTML = tex(e.textContent, true); });
}

/* ---------- exercises ---------- */
const DAY = 864e5, GAPS = [0, 1, 3, 7, 16, 35, 80];
function record(id, ok) {
  const c = Store.d.cards[id] || { b: 0, n: 0, r: 0 };
  c.b = ok ? Math.min(c.b + 1, GAPS.length - 1) : 0; c.n++; c.r += +ok; c.at = Date.now(); c.due = Date.now() + (ok ? GAPS[c.b] * DAY - DAY / 4 : 6e5);
  Store.d.cards[id] = c; Store.save(); badge();
}
const due = () => EX.filter(e => { const c = Store.d.cards[e.id]; return c && c.due <= Date.now(); });

function mountEx(e, onDone) {
  const r = RNG(), box = h("section", { class: "ex" }), fb = h("div", { class: "fb", role: "status" }); let tried = false;
  const finish = (ok, first, why) => { if (first) { record(e.id, ok); } fb.className = `fb ${ok ? "good" : "bad"}`; fb.innerHTML = `<b>${ok ? "Right." : "Not quite."}</b> ${tx(why)}`; onDone?.(ok, first); };
  if (e.t === "mc") {
    const opts = h("div", { class: "options" }); box.append(h("p", { class: "q", html: tx(e.q) }), opts, fb);
    r.shuffle(e.o.map((o, i) => [o, i])).forEach(([o, i]) => opts.append(h("button", { type: "button", html: tx(o), onclick: ev => { const b = ev.currentTarget, ok = i === 0; b.classList.add(ok ? "ok" : "no"); if (ok) { $$("button", opts).forEach(x => { x.disabled = true; }); finish(true, !tried, e.w); } else { b.disabled = true; if (!tried) record(e.id, false); fb.className = "fb bad"; fb.innerHTML = "<b>Not this one.</b> Try again."; if (!tried) onDone?.(false, true); } tried = true; } })));
  } else if (e.t === "num") {
    let p = e.gen(r); const id = `f${++uid}`, q = h("p", { class: "q", html: tx(p.q) }), inp = h("input", { id, type: "text", inputmode: "decimal", autocomplete: "off" });
    const parse = s => { s = s.trim().replace(/−/g, "-").replace(",", "."); const m = s.match(/^(-?[\d.]+(?:e-?\d+)?)\s*(%|\/\s*([\d.]+))?$/i); return m ? +m[1] / (m[2] === "%" ? 100 : m[3] ? +m[3] : 1) : NaN; };
    const again = h("button", { type: "button", hidden: true, onclick: () => { p = e.gen(r); q.innerHTML = tx(p.q); inp.value = ""; fb.className = "fb"; fb.textContent = ""; again.hidden = true; inp.focus(); } }, "New numbers");
    box.append(q, h("form", { class: "row", onsubmit: ev => { ev.preventDefault(); const v = parse(inp.value); if (isNaN(v)) { fb.className = "fb bad"; fb.textContent = "Please enter a number, such as 0.25, 25% or 1/4."; return; } const ok = Math.abs(v - p.a) <= Math.max(Math.abs(p.a) * p.tol, p.abs || 0.0005 * Math.min(1, Math.abs(p.a) * 10)); finish(ok, !tried, p.w); tried = true; again.hidden = false; } }, h("label", { for: id }, "Your answer"), inp, h("button", { class: "main", type: "submit" }, "Check"), again), fb);
  } else if (e.t === "bug") {
    const pre = h("div", { class: "bug" }); box.append(h("p", { class: "q", html: tx(e.q) }), pre, fb);
    e.code.forEach((l, i) => pre.append(h("button", { type: "button", onclick: ev => { const b = ev.currentTarget, ok = i === e.b; b.classList.add(ok ? "ok" : "no"); if (ok) $$("button", pre).forEach(x => { x.disabled = true; }); else b.disabled = true; if (ok) finish(true, !tried, e.w); else { if (!tried) { record(e.id, false); onDone?.(false, true); } fb.className = "fb bad"; fb.innerHTML = "<b>That line is fine.</b> Keep looking."; } tried = true; } }, h("code", {}, l))));
  } else {
    let ord; do ord = r.shuffle(range(e.lines.length)); while (ord.every((x, i) => x === i)); const ol = h("ol", { class: "order" });
    const draw = focus => { ol.replaceChildren(...ord.map((x, i) => h("li", {}, h("span", { html: tx(e.lines[x]) }), h("button", { type: "button", disabled: i === 0, "aria-label": "Move up", onclick: () => { [ord[i - 1], ord[i]] = [ord[i], ord[i - 1]]; draw([i - 1, 0]); } }, "↑"), h("button", { type: "button", disabled: i === ord.length - 1, "aria-label": "Move down", onclick: () => { [ord[i + 1], ord[i]] = [ord[i], ord[i + 1]]; draw([i + 1, 1]); } }, "↓")))); if (focus) { const b = $$("button", ol.children[focus[0]]); (b[focus[1]].disabled ? b[1 - focus[1]] : b[focus[1]]).focus(); } };
    box.append(h("p", { class: "q", html: tx(e.q) }), ol, h("div", { class: "row" }, h("button", { class: "main", type: "button", onclick: ev => { const bad = ord.filter((x, i) => x !== i).length; $$("li", ol).forEach((li, i) => { li.className = ord[i] === i ? "ok" : "no"; }); if (!bad) ev.currentTarget.disabled = true; finish(!bad, !tried, bad ? `${bad} lines are in the wrong place. Rearrange and check again.` : e.w); tried = true; } }, "Check the order")), fb); draw();
  }
  return box;
}

/* ---------- views ---------- */
function home() {
  const track = Store.d.track in TRACKS ? Store.d.track : "all", path = TRACKS[track][1], total = sum(LESSONS.map(l => l.sections.length)), done = sum(LESSONS.map(lessonDone));
  const nextL = path.map(n => LESSONS[n - 1]).find(l => lessonDone(l) < l.sections.length), nextI = nextL ? nextL.sections.findIndex((_, i) => !Store.d.done[secId(nextL.n, i + 1)]) + 1 : 1, nx = nextL ? `#l${nextL.n}-${nextI}` : "#practice";
  main.innerHTML = `<section class="hero"><div class="heroart"><div class="letters" id="letters" role="img" aria-label="Random letters that turn into the word REINFORCEMENT as thirteen small policies learn"></div><h1>Learning,<br>revisited</h1></div>
  <div class="herotext"><p>From Bellman equations to LLM post-training, in 14 lessons you work through by experiment.</p><div class="row"><a class="btn main" href="${nx}">${done ? `Continue: ${esc(nextL ? nextL.sections[nextI - 1].title : "review")}` : "Start with lesson 1"}</a><a class="btn" href="#arena">Train a football bot</a></div>
  <div class="learn"><p id="hero-cap"></p><div class="row"><label for="hero-g">Samples per update</label><select id="hero-g"><option>2</option><option selected>8</option><option>32</option></select><button type="button" id="hero-go">Learn it again</button></div></div></div></section>
  <section class="coursebar"><div><h2>The course</h2><p>${done ? `${done} of ${total} sections done, ${Object.keys(Store.d.goals).length} of ${sum(Object.values(LABS).map(l => (l.goals || []).length))} challenges solved.` : `${total} sections, ${Object.keys(LABS).length} live experiments, ${EX.length} exercises, ${Object.keys(DERIVE).length} derivations. Your progress is saved.`}</p></div><fieldset class="seg"><legend>Route</legend><div>${Object.entries(TRACKS).map(([k, v]) => `<input type="radio" name="track" id="t-${k}" value="${k}" ${k === track ? "checked" : ""}><label for="t-${k}">${v[0]}</label>`).join("")}</div></fieldset><div class="search"><label for="find">Search the course</label><input id="find" type="search" placeholder="For example: clipping, KL, regret"></div></section>
  <div id="found" class="found" hidden></div><div id="map"></div>`;
  const card = (l, k) => { const d = lessonDone(l), n = l.sections.length, next = Math.max(0, l.sections.findIndex((_, i) => !Store.d.done[secId(l.n, i + 1)])); return `<a class="lesson" href="#l${l.n}-${next + 1}"><b>${l.n}</b><span><strong>${esc(l.title)}</strong><em>${(k => `${k} experiment${k === 1 ? "" : "s"}`)([...l.sections.map(s => s.html).join("").matchAll(/data-lab/g)].length)}, ${EX.filter(e => e.s.startsWith(l.n + "-")).length} exercises</em></span><i class="bar" aria-label="${d} of ${n} sections done"><u style="width:${100 * d / n}%"></u></i></a>`; };
  $("#map").innerHTML = track === "all" ? PARTS.map(([t, a, b]) => `<section class="part"><h3>${t}</h3><div>${LESSONS.slice(a - 1, b).map(card).join("")}</div></section>`).join("") : `<section class="part"><h3>${TRACKS[track][0]}</h3><div>${path.map(n => card(LESSONS[n - 1])).join("")}</div></section>` + (path.length < 14 ? `<section class="part"><h3>Afterwards, if you like</h3><div>${LESSONS.filter(l => !path.includes(l.n)).map(card).join("")}</div></section>` : "");
  $$("[name=track]").forEach(i => { i.onchange = () => { Store.d.track = i.value; Store.save(); const y = scrollY; home(); scrollTo(0, y); $(`#t-${i.value}`).focus(); }; });
  const plain = LESSONS.flatMap(l => l.sections.map((s, i) => { const d = h("div", { html: s.html }); return { l, i, s, t: d.textContent.replace(/\s+/g, " ") }; }));
  $("#find").oninput = e => { const q = e.target.value.trim().toLowerCase(), f = $("#found"); f.hidden = q.length < 2; if (f.hidden) return; const hits = plain.map(p => ({ ...p, at: p.t.toLowerCase().indexOf(q), c: p.t.toLowerCase().split(q).length - 1 + (p.s.title.toLowerCase().includes(q) ? 20 : 0) })).filter(p => p.c > 0).sort((a, b) => b.c - a.c).slice(0, 8); f.replaceChildren(...(hits.length ? hits.map(p => h("a", { href: `#l${p.l.n}-${p.i + 1}` }, h("strong", {}, `${p.l.n}. ${p.s.title}`), h("span", {}, p.at >= 0 ? `…${p.t.slice(Math.max(0, p.at - 50), p.at + 90)}…` : ""))) : [h("p", {}, "Nothing found. Try a shorter word.")])); };
  heroRun(8); $("#hero-go").onclick = () => heroRun(+$("#hero-g").value); $("#hero-g").onchange = e => heroRun(+e.target.value);
}

/* The cover, computed: one softmax policy per column, trained by a group-baseline policy gradient. */
let heroTimer = 0;
function heroRun(G) {
  clearInterval(heroTimer); const W = "REINFORCEMENT", AZ = "ABCDEFGHIJKLMNOPQRSTUVWXYZ", r = RNG(), z = range(13).map(() => new Float64Array(26)), hist = []; let steps = 0;
  for (; steps < 4000; steps++) { let worst = 1; const row = []; z.forEach((v, c) => { const p = softmax(v), a = range(G).map(() => r.pick(p)), t = AZ.indexOf(W[c]), rew = a.map(x => +(x === t)), m = mean(rew); row.push([AZ[a[0]], a[0] === t && p[t] > 0.3]); worst = Math.min(worst, p[t]); if (m > 0 && m < 1) a.forEach((x, i) => { for (let k = 0; k < 26; k++) v[k] += 2.5 * (rew[i] - m) / G * ((k === x) - p[k]) * 4; }); }); hist.push(row); if (worst > 0.985) break; }
  const N = 13, el = $("#letters"); if (!el) return; const pick = range(N).map(i => hist[Math.round(i / (N - 1) * (hist.length - 1))]); pick[N - 1] = [...W].map(c => [c, true]);
  const html = i => pick[i].map(([c, ok]) => `<span class="${ok ? "hit" : ""}">${c}</span>`).join(""); el.innerHTML = range(N).map(i => `<div class="${i === N - 1 ? "last" : ""}">${html(i)}</div>`).join(""); const rows = [...el.children]; let k = 0;
  $("#hero-cap").textContent = `This is a real run. Thirteen policies start by guessing letters and are told only right or wrong. They needed ${big(steps)} updates with ${G} samples each. Rows are snapshots, the last one is the most likely word.`;
  if (calm()) return; rows.forEach(x => { x.style.opacity = 0.3; }); heroTimer = setInterval(() => { if (k >= N || !el.isConnected) return clearInterval(heroTimer); rows[k++].style.opacity = 1; }, 95);
}

function lesson(n, i) {
  const l = LESSONS[n - 1], s = l.sections[i - 1], last = i === l.sections.length, id = secId(n, i); Store.d.last = `l${n}-${i}`; Store.save();
  main.innerHTML = `<div class="read"><nav class="side" aria-label="Sections of this lesson"><a class="up" href="#home">All lessons</a><h2>${n}. ${esc(l.short)}</h2><ol>${l.sections.map((x, k) => `<li><a href="#l${n}-${k + 1}" ${k + 1 === i ? 'aria-current="page"' : ""} class="${Store.d.done[secId(n, k + 1)] ? "done" : ""}">${esc(x.title)}</a></li>`).join("")}</ol></nav>
  <article>${i === 1 ? `<h1>${esc(l.title)}</h1><p class="lead">${l.lead}</p>` : ""}<h2 class="sec">${esc(s.title)}</h2><div id="body">${last ? "" : s.html}</div><div id="ex"></div><footer class="next"></footer></article></div>`;
  const body = $("#body");
  if (last) recap(l, s, body);
  typeset(main);
  $$("pre", body).forEach(p => { const b = h("button", { class: "copy", type: "button", onclick: () => navigator.clipboard?.writeText(p.textContent).then(() => { b.textContent = "Copied"; }, () => { b.textContent = "Copy failed"; }) }, "Copy"); const w = h("div", { class: "code" }); p.replaceWith(w); w.append(b, p); });
  $$("[data-derive]", body).forEach(e => mountDerive(e, e.dataset.derive));
  $$("[data-link=arena]", body).forEach(e => { e.innerHTML = `<a class="banner" href="#arena"><strong>Try these choices on a real game</strong><span>In the football arena you set reward, opponents, starts and entropy, then train a bot in seconds.</span></a>`; });
  lazyLabs(body);
  const ex = EX.filter(e => e.s === id), box = $("#ex");
  if (ex.length) box.append(h("h3", { class: "chk" }, "Check yourself"), ...ex.map(e => mountEx(e)));
  const nl = last ? (n < 14 ? `#l${n + 1}-1` : "#practice") : `#l${n}-${i + 1}`, foot = $(".next");
  foot.append(i > 1 ? h("a", { class: "btn", href: `#l${n}-${i - 1}` }, "Back") : h("span"), h("a", { class: "btn main", href: nl, onclick: () => { Store.d.done[id] = 1; Store.save(); } }, last ? (n < 14 ? `Finish and go to lesson ${n + 1}` : "Finish the course") : `Done, next: ${l.sections[i].title}`));
  const cur = $("[aria-current]", main); if (innerWidth < 1000) cur?.parentElement.parentElement.scrollTo({ left: cur.offsetLeft - 40 });
}

function recap(l, s, body) {
  const pts = $$("li", h("div", { html: s.html })).map(x => x.innerHTML), list = h("ul", { class: "recap" });
  body.append(h("p", {}, "Before you look: what are the main points of this lesson? Say or write them down, then compare."), h("label", { for: "notes", class: "lab-l" }, "Your notes (saved)"), h("textarea", { id: "notes", rows: 5, oninput: e => { Store.d.notes[l.n] = e.target.value.slice(0, 4000); Store.save(); } }, Store.d.notes[l.n] || ""), h("button", { type: "button", class: "main", onclick: e => { e.target.remove(); list.hidden = false; } }, `Compare with the ${pts.length} key points`), list);
  list.hidden = true; list.innerHTML = pts.map(p => `<li>${p}</li>`).join("");
  const seen = EX.filter(e => e.s.startsWith(l.n + "-")), weak = seen.filter(e => !(Store.d.cards[e.id]?.b > 0));
  body.append(h("h3", {}, "Exercises of this lesson"), h("p", {}, weak.length ? `${seen.length - weak.length} of ${seen.length} answered correctly so far.` : `All ${seen.length} answered correctly. They will come back for review.`), h("button", { type: "button", onclick: () => session(RNG().shuffle(weak.length ? weak : seen).slice(0, 10), `Lesson ${l.n}`) }, weak.length ? "Practise the open ones" : "Practise again"));
}

function lazyLabs(el) {
  const io = new IntersectionObserver(es => es.forEach(e => { if (e.isIntersecting) { io.unobserve(e.target); cleanup.push(mountLab(e.target, e.target.dataset.lab, e.target.dataset.cap)); } }), { rootMargin: "500px" });
  $$("[data-lab]", el).forEach(e => { e.classList.add("slot"); io.observe(e); }); cleanup.push(() => io.disconnect());
}

function practice() {
  const D = due(), tried = Object.values(Store.d.cards), learned = tried.filter(c => c.b >= 3).length;
  main.innerHTML = `<div class="page"><h1>Practice</h1><p class="lead">Exercises you have answered come back after 1, 3, 7, 16 and 35 days, and sooner if you miss them. Numbers are drawn afresh each time.</p><div class="stats big"><div><b>${D.length}</b><span>due now</span></div><div><b>${tried.length} of ${EX.length}</b><span>seen</span></div><div><b>${learned}</b><span>known for a week or more</span></div></div><div class="row" id="go"></div><h2>By lesson</h2><div class="grid3">${LESSONS.map(l => { const e = EX.filter(x => x.s.startsWith(l.n + "-")), ok = e.filter(x => Store.d.cards[x.id]?.b > 0).length; return `<button type="button" data-l="${l.n}"><strong>${l.n}. ${esc(l.short)}</strong><i class="bar"><u style="width:${100 * ok / e.length}%"></u></i><span>${ok} of ${e.length} right</span></button>`; }).join("")}</div><h2>By kind</h2><div class="grid3">${[["bug", "Find the bug"], ["num", "Calculate"], ["order", "Put in order"]].map(([k, t]) => `<button type="button" data-k="${k}"><strong>${t}</strong><span>${EX.filter(e => e.t === k).length} exercises</span></button>`).join("")}<a class="cardlink" href="#lab-method-map"><strong>Name the algorithm</strong><span>From its data, target and stabiliser</span></a></div></div>`;
  const r = RNG(); $("#go").append(h("button", { class: "main", type: "button", disabled: !D.length, onclick: () => session(r.shuffle(D).slice(0, 12), "Review") }, D.length ? `Review ${Math.min(12, D.length)} now` : "Nothing is due"), h("button", { type: "button", onclick: () => session(r.shuffle(EX).slice(0, 10), "Mixed practice") }, "10 mixed exercises"));
  $$("[data-l]").forEach(b => { b.onclick = () => session(r.shuffle(EX.filter(e => e.s.startsWith(b.dataset.l + "-"))), `Lesson ${b.dataset.l}`); }); $$("[data-k]").forEach(b => { b.onclick = () => session(r.shuffle(EX.filter(e => e.t === b.dataset.k)).slice(0, 10), b.firstChild.textContent); });
}

function session(list, title) {
  stopAll(); let i = 0, right = 0; scrollTo(0, 0);
  const show = () => {
    if (i >= list.length) { main.replaceChildren(h("div", { class: "page narrow" }, h("h1", {}, `${right} of ${list.length}`), h("p", { class: "lead" }, right === list.length ? "Everything right on the first try." : "Right on the first try. The others come back soon."), h("div", { class: "row" }, h("button", { class: "main", type: "button", onclick: route }, "Back"), h("a", { class: "btn", href: "#home" }, "To the course")))); return; }
    const e = list[i], [n, k] = e.s.split("-"), nxt = h("button", { class: "main", type: "button", hidden: true, onclick: () => { i++; show(); scrollTo(0, 0); } }, i + 1 < list.length ? "Next exercise" : "See the result");
    main.replaceChildren(h("div", { class: "page narrow" }, h("p", { class: "count" }, `${title}, ${i + 1} of ${list.length}`), h("i", { class: "bar" }, h("u", { style: `width:${100 * i / list.length}%` })), mountEx(e, (ok, first) => { if (ok && first) right++; nxt.hidden = false; }), h("div", { class: "row" }, nxt, h("a", { class: "btn", href: `#l${n}-${k}` }, `Read again: ${LESSONS[n - 1].sections[k - 1].title}`)), h("button", { type: "button", class: "quiet", onclick: route }, "Stop here")));
  }; show();
}

function labs() {
  main.innerHTML = `<div class="page"><h1>Experiments</h1><p class="lead">All live, all computed in your browser. Each has challenges that tick themselves off.</p>${PARTS.map(([t, a, b]) => `<h2>${t}</h2><div class="grid3">${Object.values(LABS).filter(l => { const n = +labSec[l.id]?.split("-")[0]; return n >= a && n <= b; }).sort((x, y) => parseFloat(labSec[x.id].replace("-", ".")) - parseFloat(labSec[y.id].replace("-", "."))).map(l => { const g = l.goals || [], d = g.filter((_, i) => Store.goal(l.id, i)).length; return `<a class="cardlink" href="#${l.id === "football" ? "arena" : labHash(l.id)}"><strong>${esc(l.title)}</strong><span>Lesson ${labSec[l.id].split("-")[0]}${g.length ? `, ${d} of ${g.length} challenges` : ""}</span><i class="dots">${g.map((_, i) => `<u class="${i < d ? "on" : ""}"></u>`).join("")}</i></a>`; }).join("")}</div>`).join("")}</div>`;
}
function oneLab(id) { const s = labSec[id]?.split("-"); main.innerHTML = `<div class="page wide"><p><a href="#labs">All experiments</a>${s ? ` &nbsp; <a href="#l${s[0]}-${s[1]}">Read lesson ${s[0]}: ${esc(LESSONS[s[0] - 1].sections[s[1] - 1].title)}</a>` : ""}</p><div id="slot"></div></div>`; const cap = LESSONS.flatMap(l => l.sections).map(x => x.html.match(new RegExp(`data-lab="${id}" data-cap="([^"]*)"`))).find(Boolean); cleanup.push(mountLab($("#slot"), id, cap && h("i", { html: cap[1] }).textContent)); }
function arena() { main.innerHTML = `<div class="page wide"><h1>Football arena</h1><p class="lead">Lessons 8 to 10 on one small pitch. Every choice here is one you will face with any new game: what to reward, whom to train against, where to start, how random to stay. The bot is a table trained by an actor-critic, so 200,000 games take only seconds.</p><div id="slot"></div><h2>A way to use it</h2><ol class="plan"><li>Train against Random only. Then hold a tournament and see what your specialist cannot do.</li><li>Train with the pool. Compare the two in the tournament.</li><li>Add the possession bonus and watch the behaviour, not the numbers. Then try the potential.</li><li>Let each bot face a perfect adversary. Raise the entropy bonus and see who becomes harder to exploit.</li><li>Play against your best bot yourself, and look for its habits.</li></ol></div>`; cleanup.push(mountLab($("#slot"), "football")); }
function reference() {
  const terms = new Map(); LESSONS.forEach(l => l.sections.forEach((s, i) => { for (const m of s.html.matchAll(/<(p|li|b)>((?:(?!<\/\1>).)*?<dfn>(.*?)<\/dfn>.*?)<\/\1>/gs)) if (!terms.has(m[3].toLowerCase())) terms.set(m[3].toLowerCase(), [m[3], m[2], `#l${l.n}-${i + 1}`]); }));
  main.innerHTML = `<div class="page"><h1>Reference</h1><nav class="scroll chips">${REF.sections.slice(0, -1).map((s, i) => `<button type="button" data-go="r${i}">${esc(s.title)}</button>`).join("")}<button type="button" data-go="terms">Terms</button></nav>${REF.sections.slice(0, -1).map((s, i) => `<section id="r${i}"><h2>${esc(s.title)}</h2>${s.html}</section>`).join("")}<section id="terms"><h2>Terms</h2><p>Where each term is introduced.</p><dl class="terms">${[...terms.values()].sort((a, b) => a[0].localeCompare(b[0])).map(([t, p, u]) => `<div><dt><a href="${u}">${t}</a></dt><dd>${p}</dd></div>`).join("")}</dl></section><section><h2>Your data</h2><p id="where"></p><div class="row"><button type="button" id="wipe">Delete my progress</button></div></section></div>`;
  typeset(main); $$("[data-go]").forEach(b => { b.onclick = () => $("#" + b.dataset.go).scrollIntoView({ behavior: calm() ? "auto" : "smooth" }); }); $("#where").textContent = Store.where(); const w = $("#wipe"); w.onclick = () => { if (w.dataset.sure) { Store.wipe(); w.textContent = "Deleted"; w.disabled = true; badge(); } else { w.dataset.sure = 1; w.textContent = "Really delete everything?"; } };
}

/* ---------- routing ---------- */
const badge = () => { const n = due().length, b = $("#due"); b.textContent = n || ""; b.hidden = !n; };
const stopAll = () => { cleanup.forEach(f => f()); cleanup = []; clearInterval(heroTimer); };
function route() {
  stopAll(); const k = location.hash.slice(1), m = k.match(/^l(\d+)-(\d+)$/); let tab = "home";
  if (m && LESSONS[m[1] - 1]?.sections[m[2] - 1]) lesson(+m[1], +m[2]);
  else if (k === "practice") { tab = k; practice(); } else if (k === "labs") { tab = k; labs(); } else if (k === "arena") { tab = k; arena(); } else if (k === "reference") { tab = k; reference(); }
  else if (k.startsWith("lab-") && LABS[k.slice(4).replace(/-/g, "_")]) { tab = "labs"; oneLab(k.slice(4).replace(/-/g, "_")); } else home();
  $$("#nav a").forEach(a => a.getAttribute("href") === "#" + tab ? a.setAttribute("aria-current", "page") : a.removeAttribute("aria-current")); scrollTo(0, 0); badge();
}
addEventListener("hashchange", () => { route(); main.focus({ preventScroll: true }); });
Store.onremote = () => { badge(); if (/^#?(home)?$/.test(location.hash)) home(); };
route(); Store.connect();
