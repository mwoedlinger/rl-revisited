"use strict";
/* Experiments for lessons 5 to 10. */

LAB("ppo_clip", {
  title: "What the clip pays for",
  task: "One sample's contribution to the PPO objective. Move the probability ratio and see whether the optimiser still has a reason to push.",
  goals: ["Put the ratio **outside** the clip range while the gradient is still active.", "Find a point where the gradient is exactly zero for a bad action."],
  notice: "The objective is flat only on the side where the change already paid off. On the other side the gradient stays on, so mistakes get corrected. Zero gradient is not a wall: other samples can still carry the ratio further.",
  build(c) {
    let r = 1, e = 0.2, A = 1; const p = Plot(c.pane(), { s: [], xl: "probability ratio r", yl: "contribution to the objective", x: [0.4, 1.6], h: 260 });
    const L = q => Math.min(q * A, clamp(q, 1 - e, 1 + e) * A);
    const go = () => { const xs = range(121).map(i => 0.4 + i / 100), flat = A > 0 ? r > 1 + e : r < 1 - e; p.set({ y: A > 0 ? [0.2, 1.8] : [-1.8, -0.2], s: [{ n: "unclipped", c: 1, dash: 1, p: xs.map(x => [x, x * A]) }, { n: "PPO objective", c: 0, p: xs.map(x => [x, L(x)]) }, { n: "your sample", c: "ink", dots: true, p: [[r, L(r)]] }], v: [{ x: 1 - e, t: "1 − ε" }, { x: 1 + e, t: "1 + ε" }] }); c.stat({ "ratio": r.toFixed(2), "objective": fmt(L(r)), "gradient with respect to r": flat ? "0" : fmt(A, 0) }); c.say(flat ? "No gradient: this change has already been rewarded in full." : A > 0 ? "The gradient pushes the probability **up**." : "The gradient pushes the probability **down**."); if (!flat && (r > 1 + e + 0.001 || r < 1 - e - 0.001)) c.goal(0); if (flat && A < 0) c.goal(1); };
    c.seg("The action was", { 1: "good (A = +1)", "-1": "bad (A = −1)" }, 1, v => { A = +v; go(); }); c.slider("Ratio r", 0.4, 1.6, 0.01, r, v => { r = v; go(); }, v => v.toFixed(2)); c.slider("Clip range ε", 0.05, 0.5, 0.05, e, v => { e = v; go(); }, v => v.toFixed(2)); go();
  },
});

LAB("ppo_curves", {
  title: "Train PPO on CartPole, right here",
  task: "A real agent: two small networks, eight parallel environments, 123,000 steps. Change the settings, train, and compare with your earlier runs.",
  goals: ["Reach an average length of 490 or more.", "Break it: let the agent pass 200 and later fall below half its best length.", "Solve it (490) in under 25,000 steps."],
  notice: "Start with the default, then switch the clip off. The KL per update jumps by a factor of several hundred, and the curve becomes a gamble. With a learning rate of 0.003 even the unclipped version tends to survive: the clip buys tolerance to settings, not magic. The recorded experiment used different settings, so its numbers differ.",
  build(c) {
    const cfg = { clip: true, epochs: 10, lr: 0.02, lam: 0.95, ent: 0, norm: true }, runs = []; let agent, cur, best, seed = 1, s = null, k = 0;
    const p1 = Plot(c.pane("Episode length"), { s: [], x: [0, 123], y: [0, 520], xl: "thousand steps", yl: "steps balanced", h: 240 }), p2 = Plot(c.pane("KL divergence per update"), { s: [], x: [0, 123], y: [1e-5, 20], ylog: true, xl: "thousand steps", yl: "KL", h: 240 });
    const cv = h("canvas", { class: "cart", width: 900, height: 240, "aria-label": "The current policy balancing the pole" }); c.pane("The current policy, playing live").append(cv);
    const gauges = c.pane("The four gauges"); 
    const draw = () => { const all = [...runs.slice(-2), cur].filter(Boolean), cs = ["mute", 1, 0].slice(-all.length), names = all.map(q => q.name); p1.set({ s: all.map((q, i) => ({ n: names[i], c: cs[i], p: q.L, w: q === cur ? 2.5 : 1.5 })) }); p2.set({ s: all.map((q, i) => ({ n: names[i], c: cs[i], p: q.K, w: q === cur ? 2.5 : 1.5 })) }); };
    const gauge = (n, v, lo, hi, a, b, f, log) => { const g = log ? Math.log10 : x => x, w = x => clamp((g(Math.max(x, 1e-9)) - g(lo)) / (g(hi) - g(lo)), 0, 1) * 100; const ok = v >= a && v <= b; return `<div class="gauge"><span>${n}</span><b>${f(v)}</b><i><u style="left:${w(a)}%;width:${w(b) - w(a)}%"></u><s style="left:${w(v)}%"></s></i><em>${ok ? "in the usual range" : v < a ? "low" : "high"}</em></div>`; };
    const paint = () => { const g = cv.getContext("2d"), st = getComputedStyle(document.documentElement), W = 900, H = 240; g.clearRect(0, 0, W, H); const ink = st.getPropertyValue("--ink-c") || "#1b1a18"; g.fillStyle = getComputedStyle(cv).color; g.fillRect(40, 190, 820, 3); const x = 450 + s[0] * 160; g.fillRect(x - 45, 164, 90, 26); g.strokeStyle = getComputedStyle(cv).outlineColor; g.lineWidth = 11; g.lineCap = "round"; g.beginPath(); g.moveTo(x, 164); g.lineTo(x + Math.sin(s[2]) * 140, 164 - Math.cos(s[2]) * 140); g.stroke(); };
    const demo = () => { if (!s) { s = agent.reset(); k = 0; } if (CartPolePPO.physics(s, agent.act(s)) || ++k > 500) s = null; else paint(); };
    const name = () => `${cfg.clip ? "clip" : "no clip"}, ${cfg.epochs} ep., lr ${cfg.lr}`;
    const train = () => {
      if (cur) runs.push(cur); agent = new CartPolePPO(cfg, seed++); cur = { name: name(), L: [], K: [] }; best = 0; s = null; let i = 0, fell = false;
      c.loop(() => {
        if (i < 120) { const o = agent.iterate(); i++; best = Math.max(best, o.len); cur.L.push([o.steps / 1000, o.len]); cur.K.push([o.steps / 1000, Math.max(o.kl, 1e-6)]); if (i % 2 === 0 || i === 120) { draw(); gauges.innerHTML = gauge("KL per update", o.kl, 1e-5, 10, 0.002, 0.02, v => fmt(v, 4), true) + gauge("Clip fraction", o.cf, 0, 1, 0.02, 0.3, v => pct(v)) + gauge("Explained variance", o.ev, -0.5, 1, 0.5, 1, v => fmt(v)) + gauge("Entropy (max 0.69)", o.H, 0, 0.7, 0.1, 0.69, v => fmt(v)); c.stat({ "environment steps": big(o.steps), "average episode": big(o.len), "best so far": big(best) }); } if (o.len >= 490) { c.goal(0); if (o.steps < 25000) c.goal(2); } if (best > 200 && o.len < best / 2) { c.goal(1); fell = true; } if (i === 120) c.say(fell ? `Best ${big(best)}, but the curve fell below half of that on the way. The KL per update tells you why.` : best >= 490 ? "Solved, and it held. Change one setting and train again." : "Not solved within the budget."); }
        demo(); return true;
      });
    };
    c.check("Clip the objective", true, v => { cfg.clip = v; }); c.slider("Epochs per batch", 1, 20, 1, 10, v => { cfg.epochs = v; }); c.slider("Learning rate", 0, 5, 1, 3, v => { cfg.lr = [0.001, 0.003, 0.01, 0.02, 0.03, 0.05][v]; }, v => [0.001, 0.003, 0.01, 0.02, 0.03, 0.05][v]); c.slider("GAE λ", 0, 1, 0.05, 0.95, v => { cfg.lam = v; }, v => v.toFixed(2)); c.slider("Entropy bonus", 0, 0.1, 0.01, 0, v => { cfg.ent = v; }, v => v.toFixed(2)); c.check("Normalise advantages", true, v => { cfg.norm = v; });
    c.btn("Train", train, true); c.btn("Stop", () => c.stop());
    draw(); agent = new CartPolePPO(cfg, 0); s = agent.reset(); paint(); c.say("Press **Train**. The network starts with random weights.");
  },
});

const CASES = [
  { kl: 1e-4, cf: 0, ev: 0.8, H: 0.98, win: 0.2, ret: t => 0.2 + 0.03 * t, a: "Updates are too timid. Raise the learning rate.", w: "KL of 0.0001 with flat entropy: the policy hardly moves. The critic is fine, so there is signal to use." },
  { kl: 0.4, cf: 0.7, ev: 0.6, H: 0.35, win: 0.2, ret: t => t < 0.5 ? 1.5 * t : 0.75 - 1.2 * (t - 0.5), a: "Updates are too large. Lower the learning rate or the number of epochs.", w: "The return rose and collapsed while the KL is forty times the usual value. Bad updates produced bad data." },
  { kl: 0.012, cf: 0.15, ev: 0.02, H: 0.9, win: 0.1, ret: t => 0.15 + 0.04 * Math.sin(20 * t), a: "The critic explains nothing. Fix value scale or missing inputs first.", w: "Explained variance near 0 means the advantages are mostly noise. Normalise returns, and check that time and score are observed." },
  { kl: 0.004, cf: 0.03, ev: 0.9, H: 0.02, win: 0.4, ret: t => 0.42 * (1 - Math.exp(-12 * t)), a: "Premature convergence. Raise the entropy bonus.", w: "Entropy crashed to almost zero and the return is stuck at a mediocre level. The policy no longer tries anything else." },
  { kl: 0.01, cf: 0.12, ev: 0.93, H: 0.5, win: 0.12, ret: t => 0.95 * (1 - Math.exp(-5 * t)), a: "The agent exploits the reward. Watch replays and fix the reward.", w: "All gauges are healthy and the training return is high, yet it hardly wins. It is optimising your reward, and the reward is wrong." },
  { kl: 0.0002, cf: 0, ev: 0, H: 1, win: 0, ret: () => 0, a: "No reward is ever seen. Use a curriculum, shaping or demonstrations.", w: "The return is exactly zero from the start, so there is no advantage and no gradient. No optimiser setting helps." },
];
LAB("clinic", {
  title: "Training clinic",
  task: "A training run has gone wrong. Read the curve and the gauges, then choose the first thing to do.",
  goals: ["Diagnose all six patients correctly on the first try in one round."],
  notice: "Work from the front of the pipeline: is reward seen at all, is the critic useful, how large are the updates, is there exploration left, and only then: is it the right reward?",
  build(c) {
    let order, i, right, r = RNG(); const p = Plot(c.pane("Training return (scaled)"), { s: [], x: [0, 1], y: [-0.05, 1.05], xl: "share of training budget", yl: "return", h: 210 }), panel = c.pane("Gauges now"), ans = h("div", { class: "options" }); c.stats.before(ans);
    const show = () => { const q = CASES[order[i]], z = RNG(order[i]); p.set({ s: [{ n: "return", c: 0, p: range(81).map(k => [k / 80, clamp(q.ret(k / 80) + (q.ret(0.5) ? 0.02 * z.n() : 0), 0, 1)]) }] }); panel.innerHTML = [["KL per update", fmt(q.kl, 4), "usual: 0.005 to 0.02"], ["Clip fraction", pct(q.cf), "usual: 5% to 30%"], ["Explained variance", fmt(q.ev), "good: near 1"], ["Entropy, share of maximum", pct(q.H), "should fall slowly"], ["Win rate against the scripted bot", pct(q.win), "the true objective"]].map(([a, b, d]) => `<div class="gauge plain"><span>${a}</span><b>${b}</b><em>${d}</em></div>`).join(""); let first = true; c.say(`Patient ${i + 1} of 6`); ans.replaceChildren(...r.shuffle(CASES).map(o => h("button", { type: "button", onclick: e => { if (o === q) { if (first) right++; e.target.classList.add("ok"); $$("button", ans).forEach(b => { b.disabled = true; }); c.say(`**Correct.** ${q.w}`); ans.append(h("button", { class: "main", type: "button", onclick: next }, i < 5 ? "Next patient" : "New round")); } else { first = false; e.target.classList.add("no"); e.target.disabled = true; c.say("Not this one. Which gauge does your answer explain, and which does it leave unexplained?"); } c.stat({ "right on the first try": `${right} of ${i + (o === q ? 1 : 0)}` }); } }, o.a))); };
    const next = () => { if (i === 5) { if (right === 6) c.goal(0); start(); } else { i++; show(); } };
    const start = () => { order = r.shuffle(range(6)); i = 0; right = 0; c.stat({ "right on the first try": "0 of 0" }); show(); }; start();
  },
});

LAB("critic_exploit", {
  title: "An actor that hunts for errors",
  task: "The true value peaks in the middle. The critic has errors. The actor climbs the critic from several starts and keeps the best point it finds.",
  goals: ["At error size 0.3, cut the average overestimate to less than half.", "Find settings for which one critic promises at least 0.6 more than the actor gets."],
  notice: "The actor does not land on a random point. It lands where the critic is wrong in its favour. Taking the smaller of two critics turns that search into pessimism, and pessimism does not feed on itself.",
  build(c) {
    let two = false, sz = 0.3, seed = 3; const Q = a => Math.exp(-(a * a) / 0.5), p = Plot(c.pane(), { s: [], x: [-1.5, 1.5], y: [-0.6, 2.2], xl: "action", yl: "value", h: 270 });
    const make = r => { const w = range(8).map(() => [r.n(), 2 + 9 * r.u(), 6.28 * r.u()]); return a => sum(w.map(q => q[0] * Math.sin(q[1] * a + q[2]))) / 2 * sz; };
    const solve = sd => { const r = RNG(sd), e1 = make(r), e2 = make(r), C = a => Q(a) + (two ? Math.min(e1(a), e2(a)) : e1(a)); let b = -1.5; for (let i = 0; i <= 150; i++) { const a = -1.5 + i * 0.02; if (C(a) > C(b)) b = a; } return { C, e1, e2, a: b, over: C(b) - Q(b), got: Q(b) }; };
    const go = () => { const s = solve(seed), xs = range(151).map(i => -1.5 + i * 0.02), many = range(200).map(i => solve(1000 + i)), ov = mean(many.map(m => m.over)); p.set({ s: [{ n: "true value", c: "mute", dash: 1, p: xs.map(a => [a, Q(a)]) }, ...(two ? [{ n: "critic 1", c: 1, w: 1, p: xs.map(a => [a, Q(a) + s.e1(a)]) }, { n: "critic 2", c: 2, w: 1, p: xs.map(a => [a, Q(a) + s.e2(a)]) }] : []), { n: two ? "smaller of the two" : "critic", c: 0, p: xs.map(a => [a, s.C(a)]) }, { n: "actor", c: "ink", dots: true, p: [[s.a, s.C(s.a)]] }] }); c.stat({ "promised here": fmt(s.C(s.a)), "received here": fmt(s.got), "average overestimate, 200 critics": fmt(ov, 3), "average true value received": fmt(mean(many.map(m => m.got)), 3) }); if (two && ov < 0.18 && Math.abs(sz - 0.3) < 0.01) c.goal(0); if (!two && s.over >= 0.6) c.goal(1); };
    c.seg("Target uses", { 1: "One critic", 2: "Smaller of two" }, 1, v => { two = v === "2"; go(); }); c.slider("Size of critic errors", 0, 0.6, 0.05, sz, v => { sz = v; go(); }, v => v.toFixed(2)); c.btn("New critic", () => { seed++; go(); }, true); go();
  },
});

LAB("maxent", {
  title: "The price of being predictable",
  task: "The value has two peaks, one a little lower. Set the temperature and see which policy maximises reward plus entropy.",
  goals: ["Give the lower peak between 20% and 40% of the probability.", "Cool down until 95% of the probability sits on the best peak."],
  notice: "The policy is $\\exp(Q/\\alpha)$, normalised. The soft value $\\alpha \\log \\int \\exp(Q/\\alpha)$ lies above the mean reward by $\\alpha$ times the entropy, and approaches the maximum as $\\alpha \\to 0$.",
  build(c) {
    let la = -0.6, low = 0.8; const xs = range(241).map(i => -3 + i / 40), p = Plot(c.pane("Value"), { s: [], x: [-3, 3], y: [0, 1.1], xl: "action", yl: "Q", h: 200 }), p2 = Plot(c.pane("Optimal policy"), { s: [], x: [-3, 3], xl: "action", yl: "density", h: 200 });
    const go = () => { const a = 10 ** la, Q = x => Math.exp(-((x + 1.3) ** 2) / 0.3) + low * Math.exp(-((x - 1.3) ** 2) / 0.3), q = xs.map(Q), z = q.map(v => Math.exp((v - 1) / a)), Z = sum(z) / 40, d = z.map(v => v / Z), right = sum(d.filter((_, i) => xs[i] > 0)) / 40, H = -sum(d.map(v => v * Math.log(v + 1e-300))) / 40; p.set({ s: [{ n: "Q(a)", c: "ink", p: xs.map((x, i) => [x, q[i]]) }] }); p2.set({ y: [0, Math.max(...d) * 1.1], s: [{ n: "π*(a)", c: 0, area: 1, p: xs.map((x, i) => [x, d[i]]) }] }); c.stat({ "temperature α": fmt(a, 3), "probability on the lower side": pct(right), "entropy": fmt(H), "soft value": fmt(1 + a * Math.log(Z)), "mean reward": fmt(sum(d.map((v, i) => v * q[i])) / 40) }); const core = sum(d.filter((_, i) => Math.abs(xs[i] + 1.3) < 0.7)) / 40; if (right >= 0.2 && right <= 0.4) c.goal(0); if (core >= 0.95) c.goal(1); };
    c.slider("Temperature α", -2, 1, 0.05, la, v => { la = v; go(); }, v => fmt(10 ** v, 2)); c.slider("Height of the lower peak", 0.3, 1, 0.05, low, v => { low = v; go(); }, v => v.toFixed(2)); go();
  },
});

LAB("simspeed", {
  title: "Where does the time go?",
  task: "Plan a training run. Set the speed of your simulator and of your network updates, then decide what is worth optimising.",
  goals: ["Starting from the slow simulator preset, cut total time by at least 5× while changing only one slider.", "Build a case where making the simulator 10× faster saves less than 10% of the time."],
  notice: "It is Amdahl's law. Only the larger bar is worth attacking. A method with a high update-to-data ratio pays when samples are slow, and is a burden when they are nearly free. The step counts are your assumption, not a prediction.",
  build(c) {
    let sim = 3, upd = 3, utd = 0, need = 6.5, base = null, touched = new Set(); const v = c.pane();
    const time = s => { const n = 10 ** need; return [n / 10 ** s, n * 2 ** utd / 256 / 10 ** upd * 8]; }; const dur = s => s < 90 ? `${fmt(s, 0)} s` : s < 5400 ? `${fmt(s / 60, 0)} min` : s < 172800 ? `${fmt(s / 3600, 1)} h` : `${fmt(s / 86400, 1)} days`;
    const go = k => { if (k) touched.add(k); const [a, b] = time(sim), t = a + b, f = time(sim + 1), t2 = f[0] + f[1]; v.innerHTML = `<div class="split"><div style="flex:${Math.max(a / t, 0.002)};background:var(--s1)"></div><div style="flex:${Math.max(b / t, 0.002)};background:var(--s0)"></div></div><p class="key"><i class="dot" style="--c:var(--s1)"></i>simulation ${dur(a)} &nbsp; <i class="dot" style="--c:var(--s0)"></i>network updates ${dur(b)}</p>`; c.stat({ "total time": dur(t), "with a 10× faster simulator": dur(t2), "time saved by that": pct(1 - t2 / t) }); if (base && touched.size === 1 && base / t >= 5) c.goal(0); if (1 - t2 / t < 0.1) c.goal(1); };
    const a = c.slider("Simulator steps per second", 1, 6.5, 0.1, sim, x => { sim = x; go("s"); }, x => big(10 ** x)), b = c.slider("Gradient updates per second", 1, 4, 0.1, upd, x => { upd = x; go("u"); }, x => big(10 ** x)), d = c.slider("Steps needed", 5, 9, 0.1, need, x => { need = x; go("n"); }, x => big(10 ** x)), e = c.slider("Reuse of each sample", 0, 6, 1, utd, x => { utd = x; go("r"); }, x => `${2 ** x}×`);
    const set = (s, u, n, r) => { [sim, upd, need, utd] = [s, u, n, r]; a.v = s; b.v = u; d.v = n; e.v = r; touched = new Set(); base = sum(time(s)); go(); };
    c.btn("Preset: slow game engine", () => set(2, 3, 6, 1)); c.btn("Preset: GPU simulator", () => set(6, 2.5, 8, 0)); set(2, 3, 6, 1);
  },
});

/* ---------- lesson 7 ---------- */
LAB("mcts_phases", {
  title: "Grow a search tree by hand",
  task: "A one-player game, four moves deep, with a hidden pay-off between 0 and 1 at each end. Step through the phases, or run whole simulations.",
  goals: ["Run 60 simulations and see whether the most visited first move is the best one."],
  notice: "The tree grows by one node per simulation. Good branches get deeper, poor ones stay stubs, but every branch is revisited now and then because the bonus grows with $\\ln N$. In a two-player game the sign flips at each level.",
  build(c) {
    let leaf, root, sims, phase, path, val, r = RNG(), cc = 1; const names = ["Select", "Expand", "Evaluate", "Back up"], box = c.pane();
    const node = (d, i) => ({ d, i, n: 0, w: 0, kids: [null, null] }), best = (d, i) => d === 4 ? leaf[i] : Math.max(best(d + 1, 2 * i), best(d + 1, 2 * i + 1));
    const reset = () => { leaf = range(16).map(() => +(r.u() ** 1.5).toFixed(2)); root = node(0, 0); sims = 0; phase = 0; path = []; val = null; draw(); };
    const full = x => x.kids.every(Boolean), ucb = (p, k) => k.w / k.n + cc * Math.sqrt(Math.log(p.n) / k.n);
    const step = () => {
      if (phase === 0) { path = [root]; let x = root; while (x.d < 4 && full(x)) { x = ucb(x, x.kids[0]) >= ucb(x, x.kids[1]) ? x.kids[0] : x.kids[1]; path.push(x); } }
      if (phase === 1) { const x = path.at(-1); if (x.d < 4) { const o = [0, 1].filter(k => !x.kids[k]), k = o[r.int(o.length)]; x.kids[k] = node(x.d + 1, 2 * x.i + k); path.push(x.kids[k]); } }
      if (phase === 2) { let { d, i } = path.at(-1); while (d < 4) { i = 2 * i + r.int(2); d++; } val = leaf[i]; }
      if (phase === 3) { for (const x of path) { x.n++; x.w += val; } sims++; }
      phase = (phase + 1) % 4;
    };
    const sim = k => { while (phase) step(); for (let j = 0; j < 4 * k; j++) step(); draw(); };
    const text = () => ["Press **Next phase** to follow one simulation: select, expand, evaluate, back up.", "**Select.** Follow the highest upper bound to a node with an untried move.", "**Expand.** Add one child.", `**Evaluate.** Play at random to the end: pay-off ${fmt(val ?? 0)}.`][phase];
    function draw() {
      const W = 760, H = 330, X = (d, i) => (i + 0.5) * W / 2 ** d, Y = d => 28 + d * 66; let g = "";
      const walk = x => { x.kids.forEach((k, j) => { const a = [X(x.d, x.i), Y(x.d)], b = [X(x.d + 1, 2 * x.i + j), Y(x.d + 1)]; if (!k) return; const on = path.includes(k); g += `<line x1="${a[0]}" y1="${a[1]}" x2="${b[0]}" y2="${b[1]}" stroke="${on ? "var(--s0)" : "var(--mute)"}" stroke-width="${on ? 4 : 1 + 7 * Math.sqrt(k.n / Math.max(1, root.n))}"/>`; walk(k); }); const on = path.includes(x); g += `<circle cx="${X(x.d, x.i)}" cy="${Y(x.d)}" r="${x.d === 4 ? 15 : 21}" fill="${on ? "var(--s0)" : "var(--panel)"}" stroke="var(--ink)" stroke-width="1.5"/><text x="${X(x.d, x.i)}" y="${Y(x.d) + 5}" text-anchor="middle" style="fill:${on ? "#fff" : "var(--ink)"};font-weight:700">${x.n}</text>`; };
      walk(root); g += leaf.map((v, i) => `<text x="${X(4, i)}" y="${H - 6}" text-anchor="middle" ${phase === 3 ? "" : ""}>${v.toFixed(2)}</text>`).join("");
      box.innerHTML = `<div class="scroll"><svg viewBox="0 0 ${W} ${H}" style="min-width:560px" role="img" aria-label="Search tree with visit counts">${g}</svg></div>`;
      const [a, b] = root.kids; c.say(phase === 0 && sims ? `**Back up.** Simulation ${sims} added ${fmt(val)} to every node on its path. ${text()}` : text());
      c.stat({ "simulations": sims, "left: visits, average": a ? `${a.n}, ${a.n ? fmt(a.w / a.n) : "–"}` : "–", "right: visits, average": b ? `${b.n}, ${b.n ? fmt(b.w / b.n) : "–"}` : "–", "true best, left and right": `${best(1, 0).toFixed(2)}, ${best(1, 1).toFixed(2)}` });
      if (sims >= 60) c.goal(0);
    }
    c.btn("Next phase", () => { step(); draw(); }, true); c.btn("1 simulation", () => sim(1)); c.btn("20 simulations", () => sim(20)); c.btn("New game", reset); c.slider("Exploration c", 0, 2, 0.1, cc, v => { cc = v; }, v => v.toFixed(1)); reset();
  },
});

const LINES = [[0, 1, 2], [3, 4, 5], [6, 7, 8], [0, 3, 6], [1, 4, 7], [2, 5, 8], [0, 4, 8], [2, 4, 6]];
const T3 = {
  win(b) { for (const [x, y, z] of LINES) if (b[x] && b[x] === b[y] && b[x] === b[z]) return b[x]; return b.includes(0) ? 0 : 3; },
  memo: {},
  minimax(b, p) { const k = b.join("") + p; if (k in T3.memo) return T3.memo[k]; const w = T3.win(b); let v; if (w) v = w === 3 ? 0 : w === p ? 1 : -1; else { v = -2; for (let i = 0; i < 9; i++) if (!b[i]) { b[i] = p; v = Math.max(v, -T3.minimax(b, 3 - p)); b[i] = 0; } } return T3.memo[k] = v; },
  perfect(b, p, r) { let v = -2, o = []; for (let i = 0; i < 9; i++) if (!b[i]) { b[i] = p; const q = -T3.minimax(b, 3 - p); b[i] = 0; if (q > v) { v = q; o = [i]; } else if (q === v) o.push(i); } return o[r.int(o.length)]; },
  uct(b0, p0, sims, r, c = 1.4) {
    const mk = (b, p, mv) => ({ b, p, mv, n: 0, w: 0, kids: [], todo: T3.win(b) ? [] : r.shuffle(range(9).filter(i => !b[i])) }), root = mk([...b0], p0, -1);
    for (let s = 0; s < sims; s++) {
      let x = root; const path = [x];
      while (!x.todo.length && x.kids.length) { let m = -9, y; for (const k of x.kids) { const u = k.w / k.n + c * Math.sqrt(Math.log(x.n) / k.n); if (u > m) { m = u; y = k; } } x = y; path.push(x); }
      if (x.todo.length) { const i = x.todo.pop(), b = [...x.b]; b[i] = x.p; const k = mk(b, 3 - x.p, i); x.kids.push(k); x = k; path.push(x); }
      const b = [...x.b]; let p = x.p, w; while (!(w = T3.win(b))) { const f = range(9).filter(i => !b[i]); b[f[r.int(f.length)]] = p; p = 3 - p; }
      for (const y of path) { y.n++; y.w += w === 3 ? 0 : w === y.p ? -1 : 1; }
    }
    return root;
  },
};
LAB("mcts_strength", {
  title: "Play against a search with no knowledge",
  task: "You are X. The bot runs plain UCT with random playouts. The small numbers show how it spent its simulations on its last move.",
  goals: ["Beat the bot at 10 simulations or fewer.", "Hold a bot with 1,000 or more simulations to a draw.", "Run the match against perfect play and see it lose fewer than 5% of games."],
  notice: "No training happened. All of the strength comes from computation when it is time to move, and the most visited move is played rather than the one with the best average.",
  build(c) {
    let b, info, sims = 10, over; const L = [2, 5, 10, 25, 50, 100, 250, 500, 1000, 1500], r = RNG(), box = c.pane("Your move"), g = h("div", { class: "ttt" }), pts = {}; box.append(g); const p = Plot(c.pane("Games lost to perfect play"), { s: [], xl: "simulations per move", yl: "share lost", xlog: true, x: [1, 2000], y: [0, 1], yf: v => pct(v), h: 250 });
    const draw = () => { g.replaceChildren(...range(9).map(i => h("button", { type: "button", disabled: !!b[i] || over, "aria-label": `Cell ${i + 1} ${["empty", "X", "O"][b[i]]}`, class: ["", "x", "o"][b[i]], onclick: () => play(i) }, ["", "×", "○"][b[i]], info[i] ? h("small", {}, info[i]) : null))); const k = Object.keys(pts).map(Number).sort((x, y) => x - y); p.set({ s: [{ n: "lost", c: 0, p: k.map(x => [x, pts[x]]) }, { c: 0, dots: true, p: k.map(x => [x, pts[x]]) }] }); };
    const end = () => { const w = T3.win(b); if (!w) return false; over = true; c.say(w === 3 ? "Draw. Press **New game** to play again." : w === 1 ? "You win." : "The bot wins."); if (w === 1 && sims <= 10) c.goal(0); if (w === 3 && sims >= 1000) c.goal(1); return true; };
    const play = i => { b[i] = 1; if (!end()) { const t = T3.uct(b, 2, sims, r), k = t.kids.reduce((x, y) => y.n > x.n ? y : x); info = []; t.kids.forEach(q => { if (q !== k) info[q.mv] = `${q.n} · ${fmt(q.w / q.n, 1)}`; }); b[k.mv] = 2; end(); } draw(); };
    const fresh = () => { b = Array(9).fill(0); info = []; over = false; c.say("You start. Cell labels show visits and average result for each move the bot considered."); draw(); };
    c.slider("Simulations per move", 0, 9, 1, 2, v => { sims = L[v]; }, v => big(L[v])); c.btn("New game", fresh, true);
    const mb = c.btn("Match against perfect play (100 games)", () => { let k = 0, lost = 0; const at = sims; mb.disabled = true; c.loop(() => { const t = performance.now(); while (k < 100 && performance.now() - t < 14) { const x = Array(9).fill(0); let q = 1, w; const me = 1 + k % 2; while (!(w = T3.win(x))) { if (q === me) { const t2 = T3.uct(x, q, at, r); x[t2.kids.reduce((u, v) => v.n > u.n ? v : u).mv] = q; } else x[T3.perfect(x, q, r)] = q; q = 3 - q; } lost += w === 3 - me; k++; } c.stat({ "simulations": big(at), "games": k, "lost to perfect play": pct(lost / k) }); if (k < 100) return true; pts[at] = lost / 100; mb.disabled = false; draw(); if (lost < 5) c.goal(2); return false; }); });
    fresh();
  },
});

LAB("model_err", {
  title: "How far to trust an imagined future",
  task: "Imagined rollouts use a learned model for H steps, then hand over to the critic. Each imagined step adds model error; the critic's own error is discounted by the steps before it.",
  goals: ["Find a setting where the best horizon is between 10 and 20 steps.", "Make a horizon of 1 the best choice."],
  notice: "This is a simplified error budget, not a simulation: critic error $\\gamma^H e_V$ plus a model error that grows with each step and with the errors before it. It explains why Dreamer imagines about 15 steps and not 300.",
  build(c) {
    let em = 0.004, ev = 1, g = 0.95; const p = Plot(c.pane(), { s: [], x: [1, 50], xl: "imagined steps H", yl: "error of the return estimate", h: 250 }); const E = H => { let m = 0, a = 0; for (let k = 1; k <= H; k++) { a = a * 1.05 + em; m += g ** (k - 1) * a; } return [g ** H * ev, m]; };
    const go = () => { const t = range(50).map(i => [i + 1, ...E(i + 1)]), b = t.reduce((x, y) => y[1] + y[2] < x[1] + x[2] ? y : x); p.set({ y: [0, Math.max(0.2, Math.min(2, ev * 1.3))], s: [{ n: "critic error", c: 1, dash: 1, p: t.map(q => [q[0], q[1]]) }, { n: "model error", c: 2, dash: 1, p: t.map(q => [q[0], q[2]]) }, { n: "total", c: 0, p: t.map(q => [q[0], q[1] + q[2]]) }], v: [{ x: b[0], t: `best: ${b[0]} steps` }] }); c.stat({ "best horizon": b[0], "total error there": fmt(b[1] + b[2], 3) }); if (b[0] >= 10 && b[0] <= 20) c.goal(0); if (b[0] === 1) c.goal(1); };
    c.slider("Model error per step", 0, 0.1, 0.001, em, v => { em = v; go(); }, v => v.toFixed(3)); c.slider("Critic error", 0.05, 2, 0.05, ev, v => { ev = v; go(); }, v => v.toFixed(2)); c.slider("Discount γ", 0.8, 0.99, 0.01, g, v => { g = v; go(); }, v => v.toFixed(2)); go();
  },
});

/* ---------- lesson 8 ---------- */
LAB("deep_sea", {
  title: "The combination lock",
  task: "Start at the top left and move one row down per step, left or right. Only the bottom right corner pays: every single step has to go right.",
  goals: ["Let the optimistic agent open a lock of length 18 or more.", "Watch the random agent fail 5,000 times at a length of 14 or more."],
  notice: "Optimism fills the triangle systematically. Every cell is tried, disappoints, and passes its disappointment back, so the next attempt goes where something is still unknown. That takes about $N^2/2$ episodes. Dithering needs $2^N$.",
  build(c) {
    let N = 12, V, Q, ep, done, mode = "opt"; const r = RNG(9), box = c.pane(), wrap = h("div", { class: "sea" }); box.append(wrap); let cells = [], vis;
    const reset = () => { c.stop(); V = null; Q = new Float64Array(N * N * 2).fill(1); vis = new Int32Array(N * N); ep = 0; done = 0; wrap.style.setProperty("--n", N); wrap.replaceChildren(...range(N * N).map(i => h("i", { class: i % N > (i / N | 0) ? "off" : "" }))); cells = [...wrap.children]; cells.at(-1).className = "goal"; draw(); c.say("Press **Run**."); };
    const episode = () => { let x = 0; const p = []; for (let t = 0; t < N; t++) { const s = t * N + x; vis[s]++; const a = mode === "opt" ? (Q[s * 2 + 1] === Q[s * 2] ? r.int(2) : +(Q[s * 2 + 1] > Q[s * 2])) : r.int(2); p.push([s, a, x]); if (t < N - 1) x = a ? x + 1 : Math.max(0, x - 1); else if (x === N - 1 && a) done = ep + 1; } ep++; if (mode === "opt") for (let t = N - 1; t >= 0; t--) { const [s, a, x0] = p[t]; if (t === N - 1) Q[s * 2 + a] = x0 === N - 1 && a ? 1 : 0; else { const z = (t + 1) * N + p[t + 1][2]; Q[s * 2 + a] = 0.999 * Math.max(Q[z * 2], Q[z * 2 + 1]); } } };
    const draw = () => { const m = Math.log(1 + Math.max(1, ...vis)); cells.forEach((e, i) => { if (!e.className) e.style.background = vis[i] ? heat(0.12 + 0.88 * Math.log(1 + vis[i]) / m) : ""; }); c.stat({ "length": N, "episodes": big(ep), "cells reached": `${vis.filter(v => v > 0).length} of ${N * (N + 1) / 2}`, "expected for random": big(2 ** N) }); };
    c.seg("Agent", { opt: "Optimistic Q-values", rand: "Random actions" }, mode, v => { mode = v; reset(); }); c.slider("Length N", 4, 24, 1, N, v => { N = v; reset(); });
    c.btn("Run", () => { if (done || ep >= 5000) reset(); c.loop(() => { const k = mode === "opt" ? 1 + (N > 14) * 2 : 25; for (let i = 0; i < k && !done && ep < 5000; i++) episode(); draw(); if (done) { c.say(`Opened in episode ${big(done)}.`); if (mode === "opt" && N >= 18) c.goal(0); return false; } if (ep >= 5000) { c.say("5,000 episodes and still nothing."); if (mode === "rand" && N >= 14) c.goal(1); return false; } }); }, true); reset();
  },
});

LAB("shaping", {
  title: "You get what you pay for",
  task: "The striker should carry the ball into the goal, which pays 1. Add a shaping reward, train, and watch what it learns to do.",
  goals: ["Create a striker that never scores although its training reward is high.", "Find a shaping that scores **and** learns faster than no shaping."],
  notice: "Any bonus that can be collected again and again competes with the goal: a bonus $b$ per step is worth up to $b/(1-\\gamma)$. The potential term pays for progress and charges for retreat, so loops earn nothing and the best policy stays the best.",
  build(c) {
    const R = 5, C = 9, goal = 26, start = 18, tile = 11, gam = 0.97; let mode = "none", b = 0.1, Q, trail = [], pos = start, hist = {}; const opt = { none: "None", tile: "Bonus tile", hold: "Every step in possession", pot: "Potential: closeness" };
    const g = Grid(c.pane("Learned behaviour"), R, C, (y, x) => { const s = y * C + x; return { cls: s === goal ? "goal" : "", t: s === pos ? "●" : s === goal ? "G" : s === tile && mode === "tile" ? "★" : "", bg: s === goal ? "" : trail.includes(s) ? "color-mix(in oklab,var(--s2) 35%,var(--panel))" : "" }; }), p = Plot(c.pane("Goals per episode while training"), { s: [], x: [0, 400], y: [0, 1.05], xl: "episode", yl: "share that score", h: 220 });
    const move = (s, a) => { const y = clamp((s / C | 0) + DIRS[a][0], 0, R - 1), x = clamp(s % C + DIRS[a][1], 0, C - 1); return y * C + x; }, phi = s => s === goal ? 0 : -0.12 * (Math.abs((s / C | 0) - 2) + 8 - s % C);
    const shape = (s, z) => mode === "tile" ? (z === tile && s !== tile ? b : 0) : mode === "hold" ? (z === goal ? 0 : b) : mode === "pot" ? gam * phi(z) - phi(s) : 0;
    const train = () => {
      const E = 400, runs = 24, sc = new Float64Array(E); let last = 0;
      for (let k = 0; k < runs; k++) { const r = RNG(k); Q = new Float64Array(R * C * 4); for (let e = 0; e < E; e++) { let s = start; for (let t = 0; t < 60; t++) { const q = Q.subarray(s * 4, s * 4 + 4), m = Math.max(...q), o = range(4).filter(i => q[i] === m), a = r.u() < 0.1 ? r.int(4) : o[r.int(o.length)], z = move(s, a), rew = (z === goal ? 1 : 0) + shape(s, z), boot = z === goal ? 0 : gam * Math.max(...Q.subarray(z * 4, z * 4 + 4)); Q[s * 4 + a] += 0.3 * (rew + boot - q[a]); s = z; if (z === goal) { sc[e] += 1 / runs; break; } } } }
      const cur = range(E / 10).map(i => [i * 10 + 10, mean(sc.slice(i * 10, i * 10 + 10))]); hist[mode] = cur; let s = start, tr = 0; const path = [s]; const r = RNG(5); for (let t = 0; t < 60; t++) { const q = Q.subarray(s * 4, s * 4 + 4), z = move(s, argmax(q)); tr += gam ** t * ((z === goal ? 1 : 0) + shape(s, z)); s = z; path.push(s); if (s === goal) break; }
      const end = cur.at(-1)[1]; const speed = u => { const i = u.findIndex(v => v[1] >= 0.8); return i < 0 ? 999 : i; };
      p.set({ s: [...(mode !== "none" && hist.none ? [{ n: "no shaping", c: "mute", dash: 1, p: hist.none }] : []), { n: opt[mode], c: 0, p: cur }] }); c.stat({ "true result of the final policy": s === goal ? "goal" : "no goal", "training return, shaped": fmt(tr), "scoring at the end of training": pct(end) });
      c.say(s === goal ? `The final policy scores in ${path.length - 1} steps.` : "The final policy never shoots. It has found something better to do with its time."); if (s !== goal && tr > 1) c.goal(0); if (hist.none && mode !== "none" && s === goal && speed(cur) < speed(hist.none)) c.goal(1);
      let i = 0, f = 0; trail = []; c.loop(() => { if (f++ % 7) return true; pos = path[i]; trail.push(pos); trail = trail.slice(-12); g.draw(); return ++i < path.length; });
    };
    c.seg("Shaping reward", opt, mode, v => { mode = v; train(); }); c.slider("Size of the bonus", 0.01, 0.3, 0.01, b, v => { b = v; }, v => v.toFixed(2)); c.btn("Train", train, true); train();
  },
});

LAB("compounding", {
  title: "Small mistakes, unfamiliar places",
  task: "A clone of an expert driver has only seen the middle of the road (shaded). Outside, it does nothing useful. Let it drive, then let the expert label the places it reached.",
  goals: ["Bring crashes below 5% with DAgger rounds.", "Show that the clone's crash rate at least doubles when the road gets longer."],
  notice: "More data from the expert would not help: the expert never leaves the middle. DAgger adds labels exactly where the learner ends up, so the familiar region grows until mistakes can be corrected.",
  build(c) {
    let T = 80, w = 0.35, wind = 0.13, rounds = 0; const rates = {}, p = Plot(c.pane(), { s: [], xl: "time", yl: "position on the road", y: [-2.1, 2.1], h: 270 }); const drive = (r, n) => { let y = 0, far = 0; const o = [[0, 0]]; for (let t = 1; t <= n; t++) { const known = Math.abs(y) < w; y = 1.06 * y + (known ? -0.6 * y : 0) + wind * r.n(); o.push([t, y]); far = Math.max(far, Math.abs(y)); if (Math.abs(y) > 2) return { o, crash: 1, far }; } return { o, crash: 0, far }; }; const rate = n => { const r = RNG(2); return mean(range(600).map(() => drive(r, n).crash)); };
    const go = () => { const r = RNG(rounds + 11), d = range(7).map(() => drive(r, T)), q = rate(T); p.set({ x: [0, T], band: [{ p: [[0, -w, w], [T, -w, w]], c: 1 }], hz: [{ y: 2, t: "edge of the road" }, { y: -2, t: "" }], s: d.map((v, i) => ({ c: v.crash ? 0 : 1, p: v.o, w: 1.5, o: 0.8 })) }); if (!rounds) rates[T] = q; c.stat({ "DAgger rounds": rounds, "familiar region": `±${fmt(w)}`, "crash rate": pct(q, 1), "crash rate at twice the length": pct(rate(2 * T), 1) }); if (rounds && q < 0.05) c.goal(0); const k = Object.keys(rates).map(Number), lo = Math.min(...k), hi = Math.max(...k); if (hi > lo && rates[lo] > 0 && rates[hi] >= 2 * rates[lo]) c.goal(1); };
    c.btn("DAgger round: label where it went", () => { const r = RNG(50 + rounds), f = range(20).map(() => Math.min(2, drive(r, T).far)).sort((a, b) => a - b); w = Math.min(1.9, Math.max(w, Math.min(w * 1.35, f[14]))); rounds++; go(); }, true); c.btn("Start again", () => { w = 0.35; rounds = 0; go(); }); c.slider("Length of the drive", 20, 200, 20, T, v => { T = v; go(); }, v => `${v} steps`); c.slider("Wind", 0.05, 0.2, 0.01, wind, v => { wind = v; for (const k in rates) delete rates[k]; go(); }, v => v.toFixed(2)); go();
  },
});

/* ---------- lesson 9 ---------- */
LAB("rps", {
  title: "Chasing each other in circles",
  task: "Two policies learn rock-paper-scissors by natural gradient. Drag the starting point in the triangle, then add a pull back towards the uniform reference policy.",
  goals: ["Bring the exploitability of the **latest** policy below 0.02.", "Without any pull, bring the exploitability of the **average** below 0.02."],
  notice: "Without the pull, the latest policy drifts outwards for ever while its average settles in the middle. A pull towards a reference policy adds friction and turns the spiral inwards, the idea behind DeepNash. Here uniform happens to be the equilibrium. In general the reference must be moved slowly.",
  build(c) {
    const U = [[0, -1, 1], [1, 0, -1], [-1, 1, 0]], corner = [[40, 330], [360, 330], [200, 40]]; let st = [0.5, 0.3, 0.2], eta = 0.1, tau = 0, S = 3000;
    const ns = "http://www.w3.org/2000/svg", box = c.pane("The policy over time"), svg = document.createElementNS(ns, "svg"); svg.setAttribute("viewBox", "0 0 400 370"); svg.setAttribute("class", "tri"); svg.setAttribute("role", "img"); svg.setAttribute("aria-label", "Triangle of rock, paper, scissors policies"); box.append(svg); const p = Plot(c.pane("Exploitability"), { s: [], xl: "update", yl: "exploitability", xlog: true, ylog: true, x: [1, S], y: [0.001, 1.2], h: 300 });
    const pos = v => [0, 1].map(k => sum(v.map((x, i) => x * corner[i][k]))), ex = v => Math.max(...U.map(row => sum(row.map((u, j) => u * v[j]))));
    const go = () => {
      let a = st.map(Math.log), b = [st[1], st[2], st[0]].map(Math.log); const av = [0, 0, 0], pts = [], L = [], A = [];
      for (let t = 1; t <= S; t++) { const x = softmax(a), y = softmax(b); for (let i = 0; i < 3; i++) av[i] += x[i]; if (t % 3 === 1 || t < 100) pts.push(pos([...x])); if (t < 30 || t % 15 === 0) { L.push([t, Math.max(ex([...x]), 1e-4)]); A.push([t, Math.max(ex(av.map(v => v / t)), 1e-4)]); } const lx = x.map(v => Math.log(v + 1e-300)), ly = y.map(v => Math.log(v + 1e-300)); for (let i = 0; i < 3; i++) { a[i] = lx[i] + eta * (sum(U[i].map((u, j) => u * y[j])) - tau * lx[i]); b[i] = ly[i] + eta * (sum(U[i].map((u, j) => u * x[j])) - tau * ly[i]); } }
      const s = pos(st), e = pts.at(-1); svg.innerHTML = `<path d="M40 330L360 330L200 40Z" fill="var(--panel)" stroke="var(--ink)" stroke-width="1.5"/><polyline points="${pts.map(q => q.map(v => v.toFixed(1)).join(",")).join(" ")}" fill="none" stroke="var(--s0)" stroke-width="1.3" opacity=".8"/><circle cx="200" cy="233.3" r="5" fill="var(--ink)"/><circle cx="${s[0]}" cy="${s[1]}" r="9" fill="var(--s1)" stroke="var(--panel)" stroke-width="2"/><circle cx="${e[0]}" cy="${e[1]}" r="6" fill="var(--s0)" stroke="var(--panel)" stroke-width="2"/><text x="30" y="354">rock</text><text x="370" y="354" text-anchor="end">paper</text><text x="200" y="28" text-anchor="middle">scissors</text><text x="${s[0] + 13}" y="${s[1] + 5}">start</text>`;
      p.set({ s: [{ n: "latest policy", c: 0, p: L }, { n: "average policy", c: 1, p: A }] }); const l = L.at(-1)[1], m = A.at(-1)[1]; c.stat({ "latest, after 3,000 updates": fmt(l, 3), "average": fmt(m, 3) }); if (l < 0.02) c.goal(0); if (tau === 0 && m < 0.02) c.goal(1);
    };
    const drag = e => { const b = svg.getBoundingClientRect(), x = (e.clientX - b.left) / b.width * 400, y = (e.clientY - b.top) / b.height * 370, s = clamp((330 - y) / 290, 0.02, 0.94), q = clamp((x - 40 - 160 * s) / 320, 0.02, 0.98 - s); st = [1 - s - q, q, s]; go(); };
    svg.addEventListener("pointerdown", e => { svg.setPointerCapture(e.pointerId); drag(e); }); svg.addEventListener("pointermove", e => { if (e.buttons) drag(e); }); c.slider("Step size", 0.02, 0.5, 0.02, eta, v => { eta = v; go(); }, v => v.toFixed(2)); c.slider("Pull towards the reference", 0, 0.5, 0.01, tau, v => { tau = v; go(); }, v => v.toFixed(2)); go();
  },
});

LAB("league", {
  title: "Whom to train against next",
  task: "Five opponents and your bot's win rate against each. Choose the rule that decides how often each one is drawn.",
  goals: ["With the hard rule, give the toughest opponent more than half of all games.", "Find an opponent that gets **no** games under the similar-strength rule but the most under the hard rule."],
  notice: "The hard rule $(1-x)^p$ insists on opponents you lose to. The rule $x(1-x)$ looks for even games, where there is most to learn. An opponent you never beat gets nothing from the second rule, just as an unsolvable prompt gives no gradient.",
  build(c) {
    const names = ["Scripted", "Snapshot 1", "Snapshot 2", "Latest", "Exploiter"], x = [0.95, 0.8, 0.6, 0.5, 0.25]; let rule = "hard", p = 2; const B = Bars(c.pane(), { cats: names, s: [], y: [0, 1], f: v => pct(v), h: 240 });
    const go = () => { const calc = f => { const w = x.map(f), s = sum(w); return w.map(v => s ? v / s : 0.2); }, hard = calc(v => (1 - v) ** p), even = calc(v => v * (1 - v)), w = rule === "hard" ? hard : rule === "even" ? even : x.map(() => 0.2); B.set({ s: [{ n: "your win rate", c: "mute", v: x }, { n: "share of games", c: 0, v: w }] }); c.stat({ "expected win rate in training": pct(sum(w.map((v, i) => v * x[i]))) }); if (rule === "hard" && w[argmax(x.map(v => -v))] > 0.5) c.goal(0); const i = argmax(hard); if (even[i] < 0.005 && x[i] < 0.01) c.goal(1); };
    c.seg("Rule", { uniform: "Uniform", hard: "Hard (1−x)ᵖ", even: "Similar x(1−x)" }, rule, v => { rule = v; go(); }); c.slider("Exponent p", 1, 6, 1, p, v => { p = v; go(); }); names.forEach((n, i) => c.slider(`Win rate vs ${n}`, 0, 1, 0.05, x[i], v => { x[i] = v; go(); }, v => pct(v))); go();
  },
});

/* Kuhn poker. History strings use p (pass) and b (bet). */
class Kuhn {
  constructor() { this.R = {}; this.S = {}; this.t = 0; }
  strat(k, avg) { const v = (avg ? this.S : this.R)[k] || [0, 0], p = v.map(x => Math.max(x, 0)), s = p[0] + p[1]; return s > 0 ? p.map(x => x / s) : [0.5, 0.5]; }
  static pay(h, c) { const w = c[0] > c[1] ? 1 : -1; if (h === "pp") return w; if (h === "bp") return 1; if (h === "pbp") return -1; if (h === "bb" || h === "pbb") return 2 * w; return null; }
  cfr(h, c, r0, r1) { const u = Kuhn.pay(h, c); if (u !== null) return u; const p = h.length % 2, k = "JQK"[c[p]] + h, s = this.strat(k), v = ["p", "b"].map((a, i) => p ? this.cfr(h + a, c, r0, r1 * s[i]) : this.cfr(h + a, c, r0 * s[i], r1)), n = s[0] * v[0] + s[1] * v[1], sg = p ? -1 : 1; this.R[k] ||= [0, 0]; this.S[k] ||= [0, 0]; for (let i = 0; i < 2; i++) { this.R[k][i] += (p ? r0 : r1) * sg * (v[i] - n); this.S[k][i] += (p ? r1 : r0) * s[i]; } return n; }
  iterate() { for (let a = 0; a < 3; a++) for (let b = 0; b < 3; b++) if (a !== b) this.cfr("", [a, b], 1, 1); this.t++; }
  /* value for player `me` of a best response to the average strategy; exact, by information set */
  best(me) { const rec = (h, card, w) => { const opp = [0, 1, 2].filter(x => x !== card), cards = o => me ? [o, card] : [card, o]; if (Kuhn.pay(h, cards(opp[0])) !== null) return sum(opp.map(o => w[o] * (me ? -1 : 1) * Kuhn.pay(h, cards(o)))); if (h.length % 2 === me) return Math.max(rec(h + "p", card, w), rec(h + "b", card, w)); return ["p", "b"].map((a, i) => rec(h + a, card, w.map((x, o) => o === card ? 0 : x * this.strat("JQK"[o] + h, true)[i]))).reduce((x, y) => x + y); }; return sum([0, 1, 2].map(k => rec("", k, [0, 1, 2].map(o => o === k ? 0 : 1 / 6)))); }
  value() { let v = 0; const rec = (h, c, w) => { const u = Kuhn.pay(h, c); if (u !== null) { v += w * u; return; } const s = this.strat("JQK"[c[h.length % 2]] + h, true); rec(h + "p", c, w * s[0]); rec(h + "b", c, w * s[1]); }; for (let a = 0; a < 3; a++) for (let b = 0; b < 3; b++) if (a !== b) rec("", [a, b], 1 / 6); return v; }
}
LAB("cfr", {
  title: "Learning to bluff",
  task: "Kuhn poker: three cards, one bet. Counterfactual regret minimisation starts from random play and knows only the rules. Run it and read the strategy.",
  goals: ["Bring exploitability below 0.01.", "Find the bluff: which hand bets although it is the worst, or calls although it might lose?"],
  notice: "The first player bets the king three times as often as the bluffing jack. The queen is never bet first. The value of the game approaches $-1/18 \\approx -0.056$: moving first is a disadvantage. Many equilibria exist, so your bluffing rate can differ between 0 and 1/3.",
  build(c) {
    let K, pts; const tb = c.pane("Average strategy"), p = Plot(c.pane("Exploitability of the average"), { s: [], xl: "iteration", yl: "chips per game", xlog: true, ylog: true, x: [1, 10000], y: [0.0005, 1], h: 270 }), rows = [["", "First to act: bet"], ["p", "After a pass: bet"], ["b", "Facing a bet: call"], ["pb", "Passed, then faced a bet: call"]];
    const reset = () => { K = new Kuhn(); pts = []; draw(); }, draw = () => { tb.innerHTML = `<table class="heat"><thead><tr><th></th><th>Jack</th><th>Queen</th><th>King</th></tr></thead>${rows.map(([q, n]) => `<tr><td>${n}</td>${[..."JQK"].map(k => { const v = K.strat(k + q, true)[1]; return `<td style="background:${heat(v)};color:${heatInk(v)}">${pct(v)}</td>`; }).join("")}</tr>`).join("")}</table>`; const e = K.t ? (K.best(0) + K.best(1)) / 2 : NaN; if (K.t) pts.push([K.t, Math.max(e, 6e-4)]); p.set({ s: [{ n: "exploitability", c: 0, p: pts }] }); c.stat({ "iterations": big(K.t), "exploitability": fmt(e, 4), "value for the first player": fmt(K.t ? K.value() : NaN, 4) }); if (e < 0.01) c.goal(0); if (K.t >= 1000) c.goal(1); };
    c.btn("1 iteration", () => { K.iterate(); draw(); }); c.btn("Run to 10,000", () => c.loop(() => { const n = Math.max(1, Math.ceil(K.t * 0.12)); for (let i = 0; i < n && K.t < 10000; i++) K.iterate(); draw(); return K.t < 10000; }), true); c.btn("Start over", () => { c.stop(); reset(); }); reset(); for (let i = 0; i < 20; i++) K.iterate(); draw();
  },
});

LAB("elo", {
  title: "Is the new bot really better?",
  task: "Your new bot truly wins the share of games you set. You play a match of n games and call it better if it wins by more than two standard errors.",
  goals: ["At a true win rate of 55%, find the smallest match (within 60 games) that detects the improvement at least half of the time.", "Now detect it 90% of the time."],
  notice: "About 400 games put 55% exactly two standard errors away from 50%. That detects a real improvement only **half** the time. Reliable detection needs roughly 1,000 or more, and 20 games tell you almost nothing.",
  build(c) {
    let q = 0.55, n = 20; const p = Plot(c.pane("Results of 4,000 repeated matches"), { s: [], x: [0.2, 0.9], xl: "observed win rate", yl: "share of matches", xf: v => pct(v), h: 240 });
    const go = () => { const r = RNG(n), W = range(4000).map(() => { let w = 0; if (n > 60) w = Math.round(clamp(n * q + Math.sqrt(n * q * (1 - q)) * r.n(), 0, n)); else for (let i = 0; i < n; i++) w += r.u() < q; return w / n; }), lim = 0.5 + 1 / Math.sqrt(n), det = mean(W.map(w => +(w > lim))), bins = new Map(), bw = Math.max(0.01, 1 / n); W.forEach(w => { const k = Math.round(w / bw); bins.set(k, (bins.get(k) || 0) + 1 / 4000); }); p.set({ s: [{ n: "matches", c: 1, area: 1, p: [...bins].sort((a, b) => a[0] - b[0]).map(([k, v]) => [k * bw, v]) }], v: [{ x: 0.5, t: "equal" }, { x: lim, t: "called better", dy: 16 }] }); c.stat({ "games": big(n), "standard error": pct(0.5 / Math.sqrt(n), 1), "Elo difference": fmt(400 * Math.log10(q / (1 - q)), 0), "called better": pct(det), "looks worse than 50%": pct(mean(W.map(w => +(w < 0.5)))) }); if (Math.abs(q - 0.55) < 0.001) { const pow = 1; if (det >= 0.49 && n <= 460) c.goal(0); if (det >= 0.9) c.goal(1); } };
    c.slider("True win rate", 0.5, 0.75, 0.01, q, v => { q = v; go(); }, v => pct(v)); c.slider("Games per match", 20, 2000, 20, n, v => { n = v; go(); }, v => big(v)); go();
  },
});

/* ---------- lesson 10 ---------- */
LAB("game_flow", {
  title: "What should I try first?",
  task: "Describe a game you have in mind, or load an example. The recommendation follows the reasoning in this lesson.",
  goals: ["Load all five examples, and guess the answer before you read it."],
  notice: "The order of the questions matters. A state you can copy beats everything else, and hidden strategic information rules out naive search. Only then does simulator speed decide.",
  build(c) {
    const Q = [["copy", "Can you copy and step the state?", { yes: "Yes", no: "No" }], ["hidden", "Is strategic information hidden?", { no: "No", yes: "Yes, like cards" }], ["small", "Small enough to enumerate?", { no: "No", yes: "Yes" }], ["speed", "Simulator speed", { fast: "Over 100k steps/s", mid: "1k to 50k", slow: "Under 100", none: "Hardly any" }], ["act", "Actions", { few: "Few, discrete", many: "Several at once", cont: "Continuous" }], ["who", "Who else is playing?", { solo: "Nobody", one: "One opponent", team: "Teams" }], ["rew", "Does random play ever score?", { often: "Often", rare: "Hardly ever" }]];
    const EX = { "Connect-Four variant": ["yes", "no", "no", "mid", "few", "one", "often"], "Survival on a grid": ["no", "no", "no", "fast", "few", "solo", "rare"], "Bluffing card game": ["yes", "yes", "yes", "fast", "few", "one", "often"], "Physics racing": ["no", "no", "no", "slow", "cont", "solo", "often"], "2D football": ["no", "no", "no", "fast", "many", "team", "rare"] };
    let s = { copy: "no", hidden: "no", small: "no", speed: "fast", act: "many", who: "team", rew: "rare" }; const seen = new Set(), out = c.pane();
    const advise = () => {
      const a = []; let m, w;
      if (s.hidden === "yes") [m, w] = s.small === "yes" ? ["Tabular CFR", "Enumerate the information sets and average the strategy. No network until the abstraction is the bottleneck. (Lesson 9)"] : ["PPO with memory, self-play pool and a healthy entropy bonus", "The solution is mixed, so determinism can be exploited. Naive search would suffer from strategy fusion. (Lesson 9)"];
      else if (s.copy === "yes" && s.act !== "cont" && s.who !== "team") [m, w] = ["Search: MCTS or alpha-beta", "It needs no training. Improve it in order: better rollouts, a hand-written evaluation, a learned value, then full AlphaZero. (Lesson 7)"];
      else if (s.speed === "none") [m, w] = ["Imitation, or tune a scripted bot", "Ten numbers optimised with CMA-ES make a serious competitor. Clone demonstrations if you have them. (Lesson 8)"];
      else if (s.speed === "slow") [m, w] = s.act === "cont" ? ["SAC with a normalised, wide critic", "Samples are precious, so reuse each one many times. (Lesson 6)"] : ["DQN with the Rainbow additions", "Off-policy learning with a small discrete action set. With several actions at once, factorise or use PPO. (Lesson 3)"];
      else [m, w] = s.who === "team" ? ["MAPPO", "PPO with shared parameters, local actors and a critic that sees everything. (Lessons 5 and 9)"] : ["PPO", s.act === "few" && s.speed === "fast" ? "The most forgiving choice. With few discrete actions PQN is a simple alternative. (Lessons 3 and 5)" : "The most forgiving choice, for any kind of action. (Lesson 5)"];
      if (s.rew === "rare") a.push("Fix exploration first: a curriculum from near the goal, potential-based shaping, or resets to saved states (Lesson 8)."); if (s.copy === "yes" && !m.startsWith("Search")) a.push("Use the copyable state anyway: reset to interesting situations, or label states with a slow planner and distil it."); if (s.who !== "solo" && !m.startsWith("Search")) a.push("Add an opponent pool with independent scripted bots as soon as you beat the baseline (Lesson 9)."); if (s.act === "many") a.push("Use one output head per action component and add up the log-probabilities (Lesson 4)."); if (s.speed === "slow" || s.speed === "mid") a.push("Try to make the simulator faster before you change the algorithm (Lesson 6)."); a.push("Before any training: play a random policy 1,000 times and write a simple scripted bot.");
      out.innerHTML = `<div class="advice"><span>Start with</span><h4>${m}</h4><p>${w}</p><ul>${a.map(x => `<li>${x}</li>`).join("")}</ul></div>`;
    };
    const build = () => { c.controls.replaceChildren(); for (const [k, n, o] of Q) c.seg(n, o, s[k], v => { s[k] = v; advise(); }); const row = h("div", { class: "field wide" }, h("span", {}, "Examples"), h("div", { class: "chips" }, Object.keys(EX).map(e => h("button", { type: "button", onclick: () => { Q.forEach(([k], i) => { s[k] = EX[e][i]; }); seen.add(e); build(); c.say(`Example loaded: **${e}**.`); if (seen.size === 5) c.goal(0); } }, e)))); c.controls.append(row); advise(); }; build();
  },
});
