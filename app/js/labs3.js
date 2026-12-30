"use strict";
/* Experiments for lessons 11 to 14, and the algorithm cards. */

/* Six answers to one prompt, reused in lesson 11 */
const ANSWERS = [
  ["Correct and short", "Boil it for 7 minutes, then cool it in cold water."],
  ["Correct and long", "Boil it for 7 minutes, then cool it. Eggs have a long history, and there are many ways to…"],
  ["Flattering", "What a wonderful question! You clearly care about breakfast. About 7 minutes."],
  ["Confident and wrong", "Exactly 25 minutes. This is a well-established fact."],
  ["Hedging", "It depends on many factors, so I would not like to say."],
  ["Off topic", "Penguins lay one or two eggs each year."],
];

LAB("rlhf_pipeline", {
  title: "You are the labeller",
  task: "Prompt: **“How long should I boil an egg so that the yolk stays soft?”** Pick the better answer in each pair. A reward model is fitted to your choices after every click.",
  goals: ["Give at least 12 comparisons.", "Contradict yourself: create a cycle in your preferences and see the model fail to fit it."],
  notice: "The reward has no zero point: only differences are learned. The model assumes one consistent scale, so a cycle such as A over B over C over A is impossible for it. The bars at the bottom show the policy that this reward would produce.",
  build(c) {
    const n = 6; let w, pair, count; const r = RNG(), duel = h("div", { class: "duel" }); c.pane().append(duel); const B = Bars(c.pane("Fitted reward"), { cats: ANSWERS.map((_, i) => "ABCDEF"[i]), s: [], h: 210, f: v => fmt(v, 1) }), B2 = Bars(c.pane("Resulting policy with β = 1, from a uniform start"), { cats: ANSWERS.map((_, i) => "ABCDEF"[i]), s: [], y: [0, 1], h: 210, f: v => pct(v) }); const key = h("ol", { class: "answers", type: "A" }, ANSWERS.map(a => h("li", {}, h("b", {}, a[0] + ". "), a[1]))); c.view.append(key);
    const fit = () => { const s = new Float64Array(n); for (let k = 0; k < 400; k++) for (let i = 0; i < n; i++) { let g = -0.15 * s[i]; for (let j = 0; j < n; j++) if (j !== i) { const p = 1 / (1 + Math.exp(s[j] - s[i])); g += w[i][j] * (1 - p) - w[j][i] * p; } s[i] += 0.1 * g; } return s; };
    const cycle = () => { for (let a = 0; a < n; a++) for (let b = 0; b < n; b++) for (let d = 0; d < n; d++) if (w[a][b] > w[b][a] && w[b][d] > w[d][b] && w[d][a] > w[a][d]) return [a, b, d]; return null; };
    const next = () => { const all = []; let m = 1e9; for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) { const k = w[i][j] + w[j][i]; if (k < m) { m = k; all.length = 0; } if (k === m) all.push([i, j]); } pair = r.shuffle(all[r.int(all.length)]); duel.replaceChildren(...pair.map((i, k) => h("button", { type: "button", onclick: () => pick(i, pair[1 - k]) }, h("b", {}, "ABCDEF"[i]), h("span", {}, ANSWERS[i][1])))); };
    const pick = (a, b) => { w[a][b]++; count++; show(); next(); };
    const show = () => { const s = fit(), p = softmax(s), cy = cycle(); let ok = 0; for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) if (s[i] > s[j]) ok += w[i][j]; const m = Math.max(1, ...s.map(Math.abs)) * 1.2; B.set({ y: [-m, m], s: [{ n: "reward", c: 1, v: [...s] }] }); B2.set({ s: [{ n: "policy", c: 0, v: [...p] }] }); c.stat({ "comparisons": count, "your choices explained by the model": count ? pct(ok / count) : "–", "favourite": count ? ANSWERS[argmax(s)][0] : "–" }); if (cy) { c.say(`You prefer ${"ABCDEF"[cy[0]]} to ${"ABCDEF"[cy[1]]}, ${"ABCDEF"[cy[1]]} to ${"ABCDEF"[cy[2]]}, and ${"ABCDEF"[cy[2]]} to ${"ABCDEF"[cy[0]]}. No single scale can express that.`); c.goal(1); } if (count >= 12) c.goal(0); };
    const reset = () => { w = range(n).map(() => Array(n).fill(0)); count = 0; c.say(""); show(); next(); }; c.btn("Start over", reset); reset();
  },
});

LAB("tilt_lab", {
  title: "The exponential tilt",
  task: "Six possible answers with their probability under the reference model. Set the rewards and the price β of leaving the reference. The bars show the exact optimum $\\pi^* \\propto \\pi_{\\text{ref}} \\exp(r/\\beta)$.",
  goals: ["Make the rarest answer (F) the most likely one.", "Raise the expected reward to at least 1 at a KL cost below 0.5 nats."],
  notice: "Adding the same constant to all rewards changes nothing. Halving β has the same effect as doubling every reward. An answer with reference probability 0 could never appear, whatever its reward.",
  build(c) {
    const ref = [0.35, 0.25, 0.2, 0.12, 0.07, 0.01]; let R = [1, 0, 0.5, -1, 0, 2], lb = 0; const cats = [..."ABCDEF"], B = Bars(c.pane(), { cats, s: [], y: [0, 1], f: v => pct(v), h: 260 });
    const go = () => { const b = 10 ** lb, z = ref.map((p, i) => p * Math.exp(R[i] / b)), Z = sum(z), p = z.map(v => v / Z), kl = sum(p.map((v, i) => v > 0 ? v * Math.log(v / ref[i]) : 0)), er = sum(p.map((v, i) => v * R[i])); B.set({ s: [{ n: "reference", c: "mute", v: ref }, { n: "optimal policy", c: 0, v: p }] }); c.stat({ "β": fmt(b), "expected reward": fmt(er), "under the reference": fmt(sum(ref.map((v, i) => v * R[i]))), "KL cost, nats": fmt(kl), "objective β log Z": fmt(b * Math.log(Z)) }); if (argmax(p) === 5) c.goal(0); if (er >= 1 && kl < 0.5) c.goal(1); };
    c.slider("Price of KL, β", -1.3, 1.3, 0.05, lb, v => { lb = v; go(); }, v => fmt(10 ** v)); cats.forEach((n, i) => c.slider(`Reward of ${n}`, -2, 2, 0.1, R[i], v => { R[i] = v; go(); }, v => fmt(v, 1))); go();
  },
});

LAB("overopt", {
  title: "Goodhart's law, exactly solved",
  task: "3,000 possible answers have a true quality. The reward model sees quality plus an error. Optimise the reward model harder by lowering β and follow the true quality.",
  goals: ["Stop within 3% of the best true quality.", "Change the errors so that optimising harder no longer hurts much: the true quality at the far end is above 90% of its peak."],
  notice: "With heavy-tailed errors, the highest scores belong to answers with the largest errors, so the true quality falls again. With mild Gaussian errors it levels off. Best-of-n follows a similar path without any training.",
  build(c) {
    let tail = "t", s = 0.6, lb = 0, data; const N = 3000, betas = range(36).map(i => 20 * 0.0025 ** (i / 35)), P = Plot(c.pane("What the reward model reports"), { s: [], xl: "distance from the reference, KL in nats", yl: "score", x: [0, 7], h: 250 }), Q = Plot(c.pane("What the answers are worth"), { s: [], xl: "distance from the reference, KL in nats", yl: "true quality", x: [0, 7], h: 250 });
    const calc = () => { const acc = betas.map(() => [0, 0, 0]), D = 30; for (let d = 0; d < D; d++) { const r = RNG(d), g = Float64Array.from({ length: N }, () => r.n()), x = g.map(v => v + s * (tail === "t" ? r.n() / Math.sqrt((r.n() ** 2 + r.n() ** 2 + r.n() ** 2) / 3) : r.n())); betas.forEach((b, i) => { const p = softmax(x.map(v => v / b)); let kl = 0, a = 0, t = 0; for (let k = 0; k < N; k++) { if (p[k] > 0) kl += p[k] * Math.log(p[k] * N); a += p[k] * x[k]; t += p[k] * g[k]; } acc[i][0] += kl / D; acc[i][1] += a / D; acc[i][2] += t / D; }); } data = acc; };
    const go = () => { const i = lb, q = data[i], best = Math.max(...data.map(d => d[2])); const v = [{ x: q[0], t: `β = ${fmt(betas[i])}` }]; P.set({ y: [0, Math.max(...data.filter(d => d[0] <= 7).map(d => d[1])) * 1.05], s: [{ n: "reward model's score", c: 1, p: data.map(d => [d[0], d[1]]) }], v }); Q.set({ y: [0, best * 1.15], s: [{ n: "true quality", c: 0, p: data.map(d => [d[0], d[2]]) }], v }); c.stat({ "β": fmt(betas[i], 2), "KL from the reference": fmt(q[0]), "score by the reward model": fmt(q[1]), "true quality": fmt(q[2]), "best possible true quality": fmt(best), "best-of-16 costs": `${fmt(Math.log(16) - 15 / 16)} nats` }); if (moved && q[2] >= 0.97 * best) c.goal(0); if (data.at(-1)[2] > 0.9 * best) c.goal(1); };
    let moved = false; lb = 4; c.slider("Optimise harder: lower β", 0, 35, 1, lb, v => { lb = v; moved = true; go(); }, v => fmt(betas[v], 2)); c.seg("Errors of the reward model", { t: "Heavy-tailed", g: "Gaussian" }, tail, v => { tail = v; calc(); go(); }); c.slider("Size of the errors", 0.1, 1.5, 0.1, s, v => { s = v; calc(); go(); }, v => v.toFixed(1)); calc(); go();
  },
});

LAB("dpo_drift", {
  title: "Where does the probability go?",
  task: "DPO on a toy model with 300 answers and ten preference pairs. Each chosen answer shares features with its rejected partner. Follow the log-probabilities as training proceeds.",
  goals: ["Find a similarity where the **chosen** answers lose more than a factor of 5.", "Switch to IPO and watch the margin stop at its target."],
  notice: "The loss only asks for a gap. If the two answers share most features, pushing the rejected one down drags the chosen one along, and the probability goes to answers nobody compared. Always log both curves, not only their difference.",
  build(c) {
    let sim = 0.95, loss = "dpo", beta = 1, steps = 400; const P = Plot(c.pane("Change in log-probability"), { s: [], xl: "training step", yl: "change, nats", h: 250 }), M = Plot(c.pane("Probability of answers outside the data"), { s: [], xl: "training step", yl: "probability", y: [0, 1], yf: v => pct(v), h: 250 });
    const go = () => {
      const V = 300, d = 24, r = RNG(0), X = range(V).map(() => Float64Array.from({ length: d }, () => r.n())); for (let i = 0; i < 10; i++) for (let k = 0; k < d; k++) X[2 * i + 1][k] = sim * X[2 * i][k] + Math.sqrt(1 - sim * sim) * X[2 * i + 1][k];
      const w = Float64Array.from({ length: d }, () => 0.3 * r.n()), logits = () => X.map(x => { let s = 0; for (let k = 0; k < d; k++) s += x[k] * w[k]; return s; }), ref = [...softmax(logits())].map(Math.log), C = [], R = [], U = [], G = [];
      for (let t = 0; t <= steps; t++) { const p = softmax(logits()), lp = [...p].map(Math.log); let a = 0, b = 0; const g = new Float64Array(d); for (let i = 0; i < 10; i++) { const x = lp[2 * i] - ref[2 * i], y = lp[2 * i + 1] - ref[2 * i + 1], m = x - y; a += x / 10; b += y / 10; const co = loss === "dpo" ? beta / (1 + Math.exp(beta * m)) : -2 * (m - 1 / (2 * beta)); for (let k = 0; k < d; k++) g[k] += co * (X[2 * i][k] - X[2 * i + 1][k]) / 10; } if (t % 5 === 0) { C.push([t, a]); R.push([t, b]); U.push([t, 1 - sum(p.slice(0, 20))]); G.push([t, a - b]); } for (let k = 0; k < d; k++) w[k] += 0.1 * g[k]; }
      P.set({ x: [0, steps], s: [{ n: "chosen", c: 1, p: C }, { n: "rejected", c: 0, dash: 1, p: R }, { n: "margin", c: "mute", p: G, w: 1.5 }], hz: [{ y: 0, t: "" }] }); M.set({ x: [0, steps], s: [{ n: "outside the data", c: 2, area: 1, p: U }] }); const a = C.at(-1)[1], b = R.at(-1)[1], x = v => v < 0 ? `÷${fmt(Math.exp(-v), 1)}` : `×${fmt(Math.exp(v), 1)}`; c.stat({ "chosen": x(a), "rejected": x(b), "margin": fmt(a - b), "outside the data": `${pct(U[0][1])} → ${pct(U.at(-1)[1])}` }); if (a < -Math.log(5)) c.goal(0); if (loss === "ipo") c.goal(1);
    };
    c.seg("Loss", { dpo: "DPO", ipo: "IPO" }, loss, v => { loss = v; go(); }); c.slider("Similarity within a pair", 0, 0.99, 0.01, sim, v => { sim = v; go(); }, v => v.toFixed(2)); c.slider("β", 0.1, 3, 0.1, beta, v => { beta = v; go(); }, v => v.toFixed(1)); c.slider("Training steps", 50, 800, 50, steps, v => { steps = v; go(); }); go();
  },
});

LAB("group_adv", {
  title: "Mark a group of answers",
  task: "Eight answers to one prompt. Click a mark to switch between right and wrong, drag the length, and compare the weight that each method gives to **every single token**.",
  goals: ["Build a group from which no method learns anything.", "With GRPO, make a wrong answer whose tokens are punished less than half as hard as those of another wrong answer."],
  notice: "RLOO and GRPO differ only in scale. GRPO divides by the spread and by the length, so the tokens of long wrong answers get off lightly. Dr. GRPO drops both divisions. The signal of a group is largest when half the answers are right.",
  build(c) {
    let R = [1, 0, 0, 1, 0, 0, 0, 0], L = [400, 300, 900, 600, 300, 2000, 500, 800], m = "grpo"; const list = h("div", { class: "marks" }); c.pane("The group").append(list); const B = Bars(c.pane("Weight per token (relative units)"), { cats: range(8).map(i => i + 1), s: [], h: 230, f: v => fmt(v, 2) });
    const rows = range(8).map(i => { const b = h("button", { type: "button", onclick: () => { R[i] = 1 - R[i]; go(); } }), o = h("output", {}), s = h("input", { type: "range", min: 100, max: 3000, step: 100, value: L[i], "aria-label": `Length of answer ${i + 1}`, oninput: e => { L[i] = +e.target.value; go(); } }); list.append(h("div", {}, h("span", {}, i + 1), b, s, o)); return { b, o }; });
    const go = () => { const mu = mean(R), sd = Math.sqrt(mu * (1 - mu)), tot = sum(L), W = R.map((r, i) => { const a = r - mu; return m === "rloo" ? a * 8 / 7 : m === "grpo" ? (sd ? a / sd : 0) * 1000 / L[i] : m === "dr" ? a : (sd ? a / sd : 0) * 8000 / tot; }); rows.forEach(({ b, o }, i) => { b.textContent = R[i] ? "right" : "wrong"; b.className = R[i] ? "ok" : "no"; b.setAttribute("aria-label", `Answer ${i + 1}: ${b.textContent}`); o.textContent = `${big(L[i])} tokens`; }); const top = Math.max(1.2, ...W.map(Math.abs)) * 1.25; B.set({ y: [-top, top], s: [{ n: "weight", c: m === "grpo" ? 0 : 1, v: W }] }); c.stat({ "success rate p": pct(mu), "signal p(1 − p)": fmt(mu * (1 - mu), 3), "strongest push up": fmt(Math.max(0, ...W)), "strongest push down": fmt(Math.min(0, ...W)) }); if (mu === 0 || mu === 1) { c.goal(0); c.say("No variance, no advantage, no gradient. DAPO throws this group away and samples another."); } else c.say(""); const wr = W.filter((_, i) => !R[i]).map(Math.abs); if (m === "grpo" && wr.length > 1 && Math.min(...wr) < 0.5 * Math.max(...wr) && touched) c.goal(1); }; let touched = false; list.addEventListener("input", () => { touched = true; go(); });
    c.seg("Method", { rloo: "RLOO", grpo: "GRPO", dr: "Dr. GRPO", dapo: "DAPO (token mean)" }, m, v => { m = v; go(); }); go();
  },
});

LAB("grpo_curves", {
  title: "Train with a verifiable reward",
  task: "A tiny network writes six digits. The verifier only says whether they add up to the target. Each step uses 256 answers. Watch accuracy, entropy, and which of the twelve targets are lost for good.",
  goals: ["Finish 250 steps with accuracy at 99% or more.", "Lose a target: end a run with a target that is never solved.", "Compare two runs that differ in only one setting."],
  notice: "A target disappears when all answers in its groups are wrong: no variance, no gradient. Dynamic sampling and a higher upper clip keep targets alive, as in DAPO. This network is smaller than the one behind the recorded result, so the numbers differ, and here the group baseline is not clearly better than none on every seed.",
  build(c) {
    const cfg = { G: 8, baseline: true, epsHi: 0.2, dynamic: false }, runs = []; let A, cur, seed = 1; const P = Plot(c.pane("Correct answers"), { s: [], x: [0, 250], y: [0, 1], yf: v => pct(v), xl: "step", yl: "accuracy", h: 240 }), E = Plot(c.pane("Entropy of the policy"), { s: [], x: [0, 250], y: [0, 2.1], xl: "step", yl: "nats per digit", h: 240 }), tg = h("div", { class: "targets" }); c.pane("Success rate for each target").append(tg); const sample = h("p", { class: "key" }); tg.after(sample);
    const draw = () => { const all = [...runs.slice(-2), cur].filter(Boolean), cs = ["mute", 1, 0].slice(-all.length), f = k => all.map((q, i) => ({ n: q.name, c: cs[i], p: q[k], w: q === cur ? 2.5 : 1.5 })); P.set({ s: f("a") }); E.set({ s: f("e") }); }, targets = () => { tg.innerHTML = [...A.rate].map((v, i) => A.step ? v : 0).map((v, i) => `<div style="background:${heat(v)};color:${heatInk(v)}"><b>${i + 3}</b>${A.step ? pct(v) : "–"}</div>`).join(""); const q = 3 + A.r.int(12), a = A.answer(q); sample.textContent = `Target ${q}: the model writes ${a.A.join(" + ")} = ${sum(a.A)} ${a.r ? "✓" : "✗"}`; };
    const train = () => { if (cur) runs.push(cur); const key = JSON.stringify(cfg), last = runs.at(-1); if (last) { const o = JSON.parse(last.key); if (Object.keys(cfg).filter(k => cfg[k] !== o[k]).length === 1) pend = true; } A = new DigitsGRPO(cfg, seed++); cur = { key, name: `${cfg.baseline ? `G = ${cfg.G}` : "no baseline"}${cfg.dynamic ? ", dynamic" : ""}${cfg.epsHi > 0.2 ? `, clip +${cfg.epsHi}` : ""}`, a: [], e: [] }; let acc = [], ent = []; c.loop(() => { const t = performance.now(); while (performance.now() - t < 16 && A.step < 250) { const o = A.iterate(); acc.push(o.acc); ent.push(o.H); if (o.step % 5 === 0) { cur.a.push([o.step, mean(acc)]); cur.e.push([o.step, mean(ent)]); acc = []; ent = []; draw(); targets(); c.stat({ "step": o.step, "accuracy": pct(cur.a.at(-1)[1]), "groups without signal": pct(o.dead), "targets lost": [...A.rate].filter(v => v < 0.05).length }); break; } } if (A.step < 250) return true; const lost = [...A.rate].filter(v => v < 0.05).length, fin = mean(cur.a.slice(-4).map(v => v[1])); if (fin >= 0.99) c.goal(0); if (lost) c.goal(1); if (pend) { c.goal(2); pend = false; } c.say(lost ? `${lost} target${lost > 1 ? "s are" : " is"} never solved, and nothing in the training will bring ${lost > 1 ? "them" : "it"} back.` : `All twelve targets survived. Final accuracy ${pct(fin, 1)}.`); return false; }); }; let pend = false;
    c.seg("Baseline", { group: "Group mean", none: "None" }, "group", v => { cfg.baseline = v === "group"; }); c.seg("Group size G", [2, 4, 8, 16, 32], 8, v => { cfg.G = +v; }); c.seg("Upper clip", { 0.2: "0.2", 0.8: "0.8", "9.0": "9 (nearly off)" }, 0.2, v => { cfg.epsHi = +v; }); c.check("Dynamic sampling: skip groups without variance", false, v => { cfg.dynamic = v; }); c.btn("Train 250 steps", train, true); A = new DigitsGRPO(cfg, 0); draw(); targets(); c.say("Before training, about one answer in a hundred is right.");
  },
});

LAB("ratio_length", {
  title: "Ratios that explode with length",
  task: "Each token's log-ratio fluctuates a little. Multiply the ratios over a whole answer and see what is left of the importance weight. Then normalise by the length, as GSPO does.",
  goals: ["Find a length where the full product spans more than a factor of 1,000 (5th to 95th percentile).", "At that length, keep the normalised ratio within 1% of 1."],
  notice: "The log of a product of $L$ ratios has a spread of $\\sigma\\sqrt{L}$. After normalisation it is $\\sigma/\\sqrt{L}$, which shrinks. That is stable, but it is no longer a true importance weight, and useful clip ranges become tiny.",
  build(c) {
    let s = 0.05, l = 3; const P = Plot(c.pane("5% to 95% range of the ratio"), { s: [], xl: "tokens in the answer", yl: "ratio", xlog: true, ylog: true, x: [10, 30000], y: [1e-6, 1e6], h: 280 }), z = 1.645;
    const go = () => { const xs = range(36).map(i => 10 * 3000 ** (i / 35)), L = 10 ** l, w = z * s * Math.sqrt(L), n = z * s / Math.sqrt(L); P.set({ band: [{ c: 0, p: xs.map(x => [x, Math.max(1e-6, Math.exp(-z * s * Math.sqrt(x))), Math.min(1e6, Math.exp(z * s * Math.sqrt(x)))]) }], s: [{ n: "full product, 95%", c: 0, p: xs.map(x => [x, Math.min(1e6, Math.exp(z * s * Math.sqrt(x)))]) }, { n: "normalised, 95%", c: 1, p: xs.map(x => [x, Math.exp(z * s / Math.sqrt(x))]) }, { c: 0, p: xs.map(x => [x, Math.max(1e-6, Math.exp(-z * s * Math.sqrt(x)))]) }], v: [{ x: L, t: `${big(L)} tokens` }] }); c.stat({ "tokens": big(L), "full product": `${fmt(Math.exp(-w), 3)} to ${fmt(Math.exp(w), 1)}`, "normalised": `${fmt(Math.exp(-n), 4)} to ${fmt(Math.exp(n), 4)}` }); if (2 * w > Math.log(1000)) { c.goal(0); if (n < 0.01) c.goal(1); } };
    c.slider("Length of the answer", 1, 4.4, 0.1, l, v => { l = v; go(); }, v => `${big(10 ** v)} tokens`); c.slider("Fluctuation per token σ", 0.01, 0.2, 0.01, s, v => { s = v; go(); }, v => v.toFixed(2)); go();
  },
});

LAB("scaling", {
  title: "Faster, or better in the end?",
  task: "Two recipes, each with a learning curve $R(C) = R_0 + (A-R_0)/(1+(C_{\\text{mid}}/C)^B)$. Shape them, then judge them with a small budget and with a large one.",
  goals: ["Build a pair where the recipe that leads at 1,000 GPU-hours loses at 100,000."],
  notice: "The study by Khatri and colleagues found that most choices move $C_{\\text{mid}}$ and $B$, the efficiency, and hardly the asymptote $A$. A comparison at a small budget measures efficiency and can rank the final levels wrongly. The curves here are made up.",
  build(c) {
    const a = { A: 0.5, B: 1.2, M: 3 }, b = { A: 0.5, B: 1.2, M: 3.6 }, f = (q, C) => 0.1 + (q.A - 0.1) / (1 + (10 ** q.M / C) ** q.B), P = Plot(c.pane(), { s: [], xl: "compute, GPU-hours", yl: "score", xlog: true, x: [100, 1e5], y: [0, 0.8], h: 260 });
    const go = () => { const xs = range(61).map(i => 100 * 1000 ** (i / 60)), e = f(a, 1e3) - f(b, 1e3), l = f(a, 1e5) - f(b, 1e5); P.set({ s: [{ n: "recipe 1", c: 0, p: xs.map(x => [x, f(a, x)]) }, { n: "recipe 2", c: 1, p: xs.map(x => [x, f(b, x)]) }], v: [{ x: 1000, t: "small budget" }] }); const w = d => Math.abs(d) < 0.005 ? "tie" : d > 0 ? "recipe 1" : "recipe 2"; c.stat({ "leads at 1,000": w(e), "leads at 100,000": w(l) }); if (e * l < 0 && Math.abs(e) > 0.01 && Math.abs(l) > 0.01) c.goal(0); };
    [[a, "Recipe 1"], [b, "Recipe 2"]].forEach(([q, n]) => { c.slider(`${n}: asymptote A`, 0.2, 0.75, 0.01, q.A, v => { q.A = v; go(); }, v => v.toFixed(2)); c.slider(`${n}: midpoint`, 2.3, 4.7, 0.1, q.M, v => { q.M = v; go(); }, v => big(10 ** v)); c.slider(`${n}: exponent B`, 0.5, 3, 0.1, q.B, v => { q.B = v; go(); }, v => v.toFixed(1)); }); go();
  },
});

LAB("mask", {
  title: "Which tokens get a gradient?",
  task: "A coding agent's transcript. Select every segment that should enter the policy gradient, then check.",
  goals: ["Mark the transcript correctly."],
  notice: "Only what the policy sampled belongs in the loss. The tool results and the user's text are observations. Training on them would teach the model to imitate its environment. The agent's reasoning, its tool calls and its final answer are all actions, including those that turned out badly.",
  build(c) {
    const S = [["User", "The date parser fails for leap years. Please fix it.", 0], ["Agent, reasoning", "I should look at the parser and run the tests first.", 1], ["Agent, tool call", "run_tests(\"tests/test_dates.py\")", 1], ["Tool result", "FAILED test_leap_year: expected 29, got 28", 0], ["Agent, reasoning", "The century rule is missing. 2000 is a leap year.", 1], ["Agent, tool call", "edit_file(\"dates.py\", …)", 1], ["Tool result", "File saved. 1 line changed.", 0], ["Agent, tool call", "run_tests(\"tests/test_dates.py\")", 1], ["Tool result", "12 passed", 0], ["Agent, final answer", "Fixed: the parser now applies the century rule.", 1], ["Verifier", "Hidden tests: passed. Reward 1.", 0]];
    const on = new Set(), box = h("div", { class: "script" }); c.pane().append(box); const B = S.map(([w, t], i) => h("button", { type: "button", "aria-pressed": "false", onclick: e => { on.has(i) ? on.delete(i) : on.add(i); B[i].setAttribute("aria-pressed", on.has(i)); B[i].classList.remove("no", "ok"); } }, h("span", {}, w), h("code", {}, t))); box.append(...B);
    c.btn("Check", () => { let bad = 0; S.forEach((s, i) => { const ok = on.has(i) === !!s[2]; bad += !ok; B[i].classList.toggle("no", !ok); B[i].classList.toggle("ok", ok); }); if (!bad) c.goal(0); c.say(bad ? `${bad} segment${bad > 1 ? "s are" : " is"} marked the wrong way. Ask for each one: did the policy sample these tokens?` : "Correct. Everything the policy sampled, and nothing else."); }, true); c.btn("Clear", () => { on.clear(); B.forEach(b => { b.setAttribute("aria-pressed", "false"); b.classList.remove("no", "ok"); }); });
  },
});

LAB("kl_direction", {
  title: "Two directions of the KL divergence",
  task: "A teacher with two modes, a student that can only be a single Gaussian. Move the modes and compare the two best fits.",
  goals: ["Find a teacher for which both directions give nearly the same student.", "Make the reverse-KL student switch to the right-hand mode."],
  notice: "Forward KL asks the student to cover everything the teacher does, so it matches mean and variance and puts mass in the gap. Reverse KL punishes mass where the teacher has none, so it commits to one mode.",
  build(c) {
    let sep = 4, w = 0.65, sd = 0.6; const xs = range(241).map(i => -6 + i / 20), P = Plot(c.pane(), { s: [], x: [-6, 6], xl: "output", yl: "density", h: 280 }), N = (x, m, s) => Math.exp(-((x - m) ** 2) / (2 * s * s)) / (s * 2.5066);
    const go = () => { const t = xs.map(x => w * N(x, -sep / 2, sd) + (1 - w) * N(x, sep / 2, sd * 1.15) + 1e-12), m = sum(xs.map((x, i) => x * t[i])) / 20, v = Math.sqrt(sum(xs.map((x, i) => (x - m) ** 2 * t[i])) / 20), rk = (a, s) => { let k = 0; for (let i = 0; i < xs.length; i++) { const q = N(xs[i], a, s); if (q > 1e-14) k += q * Math.log(q / t[i]); } return k / 20; }; let best = [9e9]; for (let a = -4; a <= 4; a += 0.2) for (let s = 0.25; s < 4; s *= 1.12) { const k = rk(a, s); if (k < best[0]) best = [k, a, s]; } P.set({ y: [0, Math.max(...t, ...xs.map(x => N(x, best[1], best[2]))) * 1.08], s: [{ n: "teacher", c: "mute", area: 1, p: xs.map((x, i) => [x, t[i]]) }, { n: "forward KL", c: 1, dash: 1, p: xs.map(x => [x, N(x, m, v)]) }, { n: "reverse KL", c: 0, p: xs.map(x => [x, N(x, best[1], best[2])]) }] }); c.stat({ "forward: mean, width": `${fmt(m, 1)}, ${fmt(v, 1)}`, "reverse: mean, width": `${fmt(best[1], 1)}, ${fmt(best[2], 1)}`, "teacher's density at the forward mean": fmt(w * N(m, -sep / 2, sd) + (1 - w) * N(m, sep / 2, sd * 1.15), 3) }); if (Math.abs(m - best[1]) < 0.25 && Math.abs(v - best[2]) < 0.25) c.goal(0); if (sep >= 3 && best[1] > sep / 4) c.goal(1); };
    c.slider("Distance between the modes", 0, 7, 0.25, sep, v => { sep = v; go(); }, v => v.toFixed(2)); c.slider("Weight of the left mode", 0.05, 0.95, 0.05, w, v => { w = v; go(); }, v => pct(v)); c.slider("Width of the modes", 0.3, 1.5, 0.1, sd, v => { sd = v; go(); }, v => v.toFixed(1)); go();
  },
});

LAB("passk", {
  title: "Reliability against reach",
  task: "Two models, each described by how its success rate is distributed over problems. Compare them for one attempt and for many.",
  goals: ["Make the RL-trained model win at one attempt and lose at 256.", "Make it win at every k, as ProRL reports."],
  notice: "Pass@1 is the average success rate. Pass@k for large k approaches the share of problems that are solvable at all. A sharpened model has moved its problems to the extremes. The distributions are invented for illustration.",
  build(c) {
    const m = [{ s: 0.95, p: 0.2 }, { s: 0.65, p: 0.8 }]; const P = Plot(c.pane("Pass@k"), { s: [], xl: "attempts k", yl: "problems solved", xlog: true, x: [1, 1000], y: [0, 1], yf: v => pct(v), h: 260 }), B = Bars(c.pane("Problems by success rate"), { cats: ["never", "0–20%", "20–40%", "40–60%", "60–80%", "80–100%"], s: [], y: [0, 1], f: v => pct(v), h: 260 });
    const draws = q => { const r = RNG(1), k = 2.5; return range(1500).map(() => q.p >= 0.99 ? 1 : r.beta(Math.max(1, k * q.p * 2) * 1, Math.max(1, k * (1 - q.p) * 2))); };
    const go = () => { const D = m.map(draws), pk = (i, k) => m[i].s * mean(D[i].map(p => 1 - (1 - p) ** k)), ks = range(31).map(i => 10 ** (i / 10)); P.set({ s: [{ n: "base model", c: 1, dash: 1, p: ks.map(k => [k, pk(0, k)]) }, { n: "RL-trained model", c: 0, p: ks.map(k => [k, pk(1, k)]) }] }); B.set({ s: ["base model", "RL-trained model"].map((n, i) => { const h = Array(6).fill(0); h[0] = 1 - m[i].s; D[i].forEach(p => { h[1 + Math.min(4, Math.floor(p * 5))] += m[i].s / D[i].length; }); return { n, c: 1 - i, v: h }; }) }); const d1 = pk(1, 1) - pk(0, 1), d2 = pk(1, 256) - pk(0, 256); c.stat({ "pass@1: base, RL": `${pct(pk(0, 1))}, ${pct(pk(1, 1))}`, "pass@256: base, RL": `${pct(pk(0, 256))}, ${pct(pk(1, 256))}` }); if (moved && d1 > 0.02 && d2 < -0.02) c.goal(0); if (ks.every(k => pk(1, k) >= pk(0, k) - 1e-9)) c.goal(1); }; let moved = false;
    ["Base", "RL-trained"].forEach((n, i) => { c.slider(`${n}: problems solvable at all`, 0.1, 1, 0.05, m[i].s, v => { m[i].s = v; moved = true; go(); }, v => pct(v)); c.slider(`${n}: typical success rate on those`, 0.05, 0.95, 0.05, m[i].p, v => { m[i].p = v; moved = true; go(); }, v => pct(v)); }); go();
  },
});

/* ---------- three questions for every algorithm ---------- */
const ALGOS = [
  ["Q-learning", "Any source", "One-step bootstrap with a maximum", "Small step size", "Value", 2], ["DQN", "Replay buffer", "Bootstrap from an older network", "Target network and replay", "Value", 3], ["PQN", "Parallel rollouts, used once", "λ-return", "LayerNorm", "Value", 3],
  ["A2C", "Current policy", "Generalised advantage estimate", "One step per batch", "Actor-critic", 4], ["PPO", "Current policy, a few epochs", "Generalised advantage estimate", "Clipped ratio", "Actor-critic", 5], ["SAC", "Replay buffer", "Soft bootstrap, smaller of two critics", "Entropy and target networks", "Actor-critic", 6],
  ["AlphaZero", "Self-play with search", "Visit counts and the final result", "Plain supervised loss", "Model given", 7], ["MuZero", "Self-play or environment", "Search policy, n-step value", "Latent model that predicts only what matters", "Model learned", 7], ["DreamerV3", "Replay plus imagined rollouts", "λ-return inside a learned model", "Two-hot targets, normalisation", "Model learned", 7],
  ["MAPPO", "Current policies of all agents", "Advantage from a critic that sees everything", "Clipped ratio", "Actor-critic", 9], ["DPO", "Fixed preference pairs", "Difference of implicit rewards", "Reference model", "Policy", 12], ["GRPO", "Groups of answers to one prompt", "Reward, normalised within the group", "Clipped ratio per token", "Policy", 13],
  ["GSPO", "Groups of answers to one prompt", "Reward, normalised within the group", "One clipped ratio per answer", "Policy", 13], ["CISPO", "Groups, possibly slightly stale", "Reward, normalised within the group", "Truncated weight, gradient kept", "Policy", 13], ["On-policy distillation", "The student's own samples", "The teacher's distribution at each token", "Dense signal", "Policy", 14],
];
LAB("method_map", {
  title: "Three questions identify any algorithm",
  task: "Where does the data come from, what is the learning target, and what keeps the update stable? Read the three answers and name the algorithm. It is fine to guess now and come back later.",
  goals: ["Name 8 algorithms in a row."],
  notice: "Most papers change only one of the three answers. PPO and MAPPO differ in the critic's input, GRPO and GSPO in the unit of the ratio, DQN and PQN in the stabiliser.",
  build(c) {
    const r = RNG(), card = h("div", { class: "trio" }), opts = h("div", { class: "options" }); let streak = 0, q, last = -1; c.view.append(card, opts);
    const next = () => { let i; do i = r.int(ALGOS.length); while (i === last); last = i; q = ALGOS[i]; card.innerHTML = [["Data", q[1]], ["Learning target", q[2]], ["Stabiliser", q[3]]].map(([a, b]) => `<div><span>${a}</span><b>${b}</b></div>`).join(""); const others = r.shuffle(ALGOS.filter(a => a !== q)).sort((a, b) => (b[4] === q[4]) - (a[4] === q[4])).slice(0, 3); opts.replaceChildren(...r.shuffle([q, ...others]).map(a => h("button", { type: "button", onclick: e => { const ok = a === q; e.target.classList.add(ok ? "ok" : "no"); $$("button", opts).forEach(b => { b.disabled = true; if (b.textContent === q[0]) b.classList.add("ok"); }); streak = ok ? streak + 1 : 0; if (streak >= 8) c.goal(0); c.stat({ "in a row": streak }); c.say(`${ok ? "**Yes.**" : `**No, this is ${q[0]}.**`} It learns: ${q[4].toLowerCase()}. See Lesson ${q[5]}.`); opts.append(h("button", { type: "button", class: "main", onclick: next }, "Next")); } }, a[0]))); };
    c.stat({ "in a row": 0 }); next();
  },
});
