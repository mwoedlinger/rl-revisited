"use strict";
/* Mini football: a one-against-one Markov game on a 7x5 pitch, after Littman (1994).
   Positions are always seen from the attacker's side: "me" plays towards the right. */

const F = { W: 7, H: 5, CAP: 60, S: 35 * 35 * 2, moves: [[0, 1], [1, 0], [0, -1], [-1, 0], [0, 0]] };
F.id = (me, op, ball) => (me * 35 + op) * 2 + ball;              // ball = 1 if I have it
F.flip = p => (p - p % 7) + 6 - p % 7;                            // mirror left and right
F.mirror = a => a === 0 ? 2 : a === 2 ? 0 : a;
/* one move by `who` in absolute coordinates; returns 1 / -1 if left / right side player scores */
F.move = (g, who, a) => {
  const p = g.pos[who], x = p % 7, y = (p / 7) | 0, dx = F.moves[a][1], dy = F.moves[a][0], nx = x + dx, ny = y + dy;
  if (ny < 0 || ny > 4) return 0;
  if (nx > 6 || nx < 0) return g.ball === who && y >= 1 && y <= 3 && (who === 0 ? nx > 6 : nx < 0) ? (who === 0 ? 1 : -1) : 0;
  const q = ny * 7 + nx;
  if (q === g.pos[1 - who]) { if (g.ball === who) g.ball = 1 - who; return 0; }   // running into the opponent loses the ball
  g.pos[who] = q; return 0;
};
F.kick = (r, random) => { if (!random) return { pos: [15, 19], ball: r.int(2), t: 0 }; const a = r.int(35); let b; do b = r.int(35); while (b === a); return { pos: [a, b], ball: r.int(2), t: 0 }; };
F.view = (g, who) => who === 0 ? F.id(g.pos[0], g.pos[1], +(g.ball === 0)) : F.id(F.flip(g.pos[1]), F.flip(g.pos[0]), +(g.ball === 1));
F.step = (g, a0, a1, r) => { const f = r.int(2), a = [a0, a1]; g.t++; return F.move(g, f, a[f]) || F.move(g, 1 - f, a[1 - f]); };   // actions are absolute

/* Scripted bots: state (own view) -> action (own view) */
const xy = p => [p % 7, (p / 7) | 0];
const towards = (me, tx, ty, r) => { const [x, y] = xy(me), o = []; if (tx > x) o.push(0); if (tx < x) o.push(2); if (ty > y) o.push(1); if (ty < y) o.push(3); return o.length ? o[r.int(o.length)] : 4; };
const BOTS = {
  Random: (me, op, ball, r) => r.int(5),
  Sprinter: (me, op, ball, r) => { const [x, y] = xy(me); return ball ? (x === 6 ? (y >= 1 && y <= 3 ? 0 : y < 1 ? 1 : 3) : 0) : towards(me, ...xy(op), r); },
  Dribbler: (me, op, ball, r) => { const [x, y] = xy(me), [ox, oy] = xy(op); if (!ball) return towards(me, Math.max(0, ox - 1), oy, r); if (x === 6 && y >= 1 && y <= 3) return 0; if (oy === y && ox > x && ox - x <= 2) return r.u() < 0.2 ? 4 : y <= 0 ? 1 : y >= 4 ? 3 : r.int(2) ? 1 : 3; return x === 6 ? (y < 1 ? 1 : 3) : 0; },
  Goalkeeper: (me, op, ball, r) => { const [x, y] = xy(me), [ox, oy] = xy(op); if (ball) return ox > x && oy === y ? (y <= 1 ? 1 : y >= 3 ? 3 : r.int(2) ? 1 : 3) : x === 6 && (y < 1 || y > 3) ? (y < 1 ? 1 : 3) : 0; return ox <= 2 ? towards(me, ox, oy, r) : towards(me, 1, clamp(oy, 1, 3), r); },
};
const scripted = name => ({ name, kind: "script", act: (s, r) => { const b = s & 1, q = s >> 1; return BOTS[name]((q / 35) | 0, q % 35, b, r); } });
const learned = (name, z) => { const P = new Float32Array(F.S * 5); const t = new Float64Array(5); for (let s = 0; s < F.S; s++) { softmax(z.subarray(s * 5, s * 5 + 5), t); P.set(t, s * 5); } return { name, kind: "learned", P, act(s, r) { let x = r.u(), k = s * 5; for (let a = 0; a < 4; a++) { x -= P[k + a]; if (x < 0) return a; } return 4; } }; };

F.play = (A, B, n, r, random = false) => { let w = 0, l = 0; for (let i = 0; i < n; i++) { const g = F.kick(r, random), swap = i & 1, X = swap ? B : A, Y = swap ? A : B; let z = 0; while (!z && g.t < F.CAP) z = F.step(g, X.act(F.view(g, 0), r), F.mirror(Y.act(F.view(g, 1), r)), r); if (z) (z > 0) !== !!swap ? w++ : l++; } return { w: w / n, l: l / n, d: 1 - (w + l) / n }; };

/* Best response to a fixed bot by value iteration: how much could a perfect adversary win? */
F.bestResponse = (bot, sweeps = 45) => {
  const r = RNG(0), P = bot.P || (() => { const p = new Float32Array(F.S * 5); for (let s = 0; s < F.S; s++) for (let k = 0; k < 20; k++) p[s * 5 + bot.act(s, r)] += 0.05; return p; })();
  const V = new Float64Array(F.S), z = new Float64Array(F.S * 5), g = { pos: [0, 0], ball: 0, t: 0 }, G = 0.96;
  /* transition table: value of (s, a, b, order) is +-1 or the next state */
  const N = new Int32Array(F.S * 50);
  for (let me = 0; me < 35; me++) for (let op = 0; op < 35; op++) if (me !== op) for (let b = 0; b < 2; b++) { const s = F.id(me, op, b); for (let a = 0; a < 5; a++) for (let o = 0; o < 5; o++) for (let f = 0; f < 2; f++) { g.pos[0] = me; g.pos[1] = op; g.ball = b ? 0 : 1; const ac = [a, F.mirror(o)], e = F.move(g, f, ac[f]) || F.move(g, 1 - f, ac[1 - f]); N[s * 50 + a * 10 + o * 2 + f] = e ? (e > 0 ? -1 : -2) : F.view(g, 0); } }
  for (let k = 0; k < sweeps; k++) for (let s = F.S - 1; s >= 0; s--) { const q = s >> 1, me = (q / 35) | 0, op = q % 35; if (me === op) continue; const os = F.id(F.flip(op), F.flip(me), 1 - (s & 1)); let best = -9; for (let a = 0; a < 5; a++) { let v = 0; for (let o = 0; o < 5; o++) { const p = P[os * 5 + o]; if (!p) continue; for (let f = 0; f < 2; f++) { const n = N[s * 50 + a * 10 + o * 2 + f]; v += p * 0.5 * (n === -1 ? 1 : n === -2 ? -1 : G * V[n]); } } z[s * 5 + a] = v * 60; if (v > best) best = v; } V[s] = best; }
  return learned("Best response", z);
};

/* On-policy actor-critic on a table, with GAE(0.95), entropy bonus and an opponent schedule. */
class Trainer {
  constructor(cfg, seed) { Object.assign(this, { shaping: "none", random: true, ent: 0.02, opp: "pool", lr: 0.2, total: 200000 }, cfg); this.r = RNG(seed); this.z = new Float64Array(F.S * 5); this.V = new Float64Array(F.S); this.games = 0; this.steps = 0; this.pool = []; this.win = new Map(); this.snap(); this.scripts = Object.keys(BOTS).map(scripted); }
  me() { return learned("Your bot", this.z); }
  snap() { const b = this.me(); b.name = `Snapshot ${this.pool.length + 1}`; this.pool.push(b); if (this.pool.length > 12) this.pool.splice(1, 1); }
  rival() {
    const { r } = this; if (this.opp in BOTS) return this.scripts.find(b => b.name === this.opp); if (this.opp === "self") return this.pool.at(-1);
    const c = [...this.scripts.filter(b => b.name !== "Goalkeeper"), ...this.pool]; if (r.u() < 0.35) return this.pool.at(-1); const w = c.map(b => (1.05 - (this.win.get(b.name) ?? 0.5)) ** 2), s = sum(w); return c[r.pick(w.map(x => x / s))];
  }
  phi(s) { const q = s >> 1, me = (q / 35) | 0, op = q % 35; return s & 1 ? 0.05 * (me % 7) : -0.05 * (6 - op % 7); }
  game() {
    const { r, z, V } = this, lr = this.lr * (1 - 0.9 * this.games / this.total), bot = this.rival(), side = r.int(2), g = F.kick(r, this.random && r.u() < 0.7), S = [], A = [], R = [], P = [], p = new Float64Array(5); let e = 0;
    while (!e && g.t < F.CAP) { const s = F.view(g, side); softmax(z.subarray(s * 5, s * 5 + 5), p); const a = r.pick(p), o = F.mirror(bot.act(F.view(g, 1 - side), r)), mine = side ? F.mirror(a) : a; e = side ? F.step(g, bot.act(F.view(g, 0), r), mine, r) : F.step(g, mine, o, r); S.push(s); A.push(a); P.push(Float64Array.from(p)); let rew = e ? ((e > 0) === !side ? 1 : -1) : 0; const n = e ? -1 : F.view(g, side); if (this.shaping === "hold" && s & 1) rew += 0.06; if (this.shaping === "pot") rew += (e ? 0 : 0.97 * this.phi(n)) - this.phi(s); R.push([rew, n]); }
    let G = 0; const last = S.length - 1;
    for (let t = last; t >= 0; t--) { const s = S[t], [rew, n] = R[t], d = rew + (n < 0 ? 0 : 0.97 * V[n]) - V[s]; G = d + (t === last ? 0 : 0.97 * 0.95 * G); const q = P[t], a = A[t], k = s * 5; V[s] += 0.1 * G; let H = 0; for (const x of q) H -= x * Math.log(x + 1e-12); for (let i = 0; i < 5; i++) z[k + i] = clamp(z[k + i] + lr * (G * ((i === a) - q[i]) - this.ent * q[i] * (Math.log(q[i] + 1e-12) + H)), -12, 12); }
    this.games++; this.steps += S.length; const won = e ? +((e > 0) === !side) : 0.5; this.win.set(bot.name, 0.98 * (this.win.get(bot.name) ?? 0.5) + 0.02 * won); if (this.games % 8000 === 0) this.snap();
  }
}

LAB("football", {
  title: "Mini football",
  task: "One against one on a 7 by 5 pitch. Both players move at the same time. Run into your opponent with the ball and you lose it. Score through the three open cells at the end. Design a training set-up, train, then test your bot.",
  goals: ["Win at least 75% against Sprinter **and** 50% against Dribbler.", "Train a specialist: over 90% wins against its only training partner, under 40% against another scripted bot.", "Teach a bot to keep the ball instead of scoring: under 15% wins against Random.", "Beat your own bot, playing yourself.", "Build a bot that a perfect adversary beats less than 70% of the time."],
  notice: "Training against a single opponent gives a specialist. The pool gives a bot that is hard to surprise. The perfect adversary knows your bot's probabilities in every position, so a predictable bot is punished: entropy and a varied pool lower that number, sometimes at the price of fewer wins against weak bots.",
  build(c) {
    const cfg = { opp: "pool", shaping: "none", random: true, ent: 0.05, lr: 0.2 }; let T = null, bot = null, saved = [], cur = null, g = null, human = false, rival = scripted("Dribbler"), r = RNG(), score = [0, 0], tick = 0, hist = {}, wait = 0;
    const pitch = c.pane("On the pitch"), curve = Plot(c.pane("Win rate during training"), { s: [], x: [0, 200], y: [0, 1], yf: v => pct(v), xl: "thousand games", yl: "win rate", h: 270 });
    const field = h("div", { class: "pitch" }), cells = range(35).map(() => { const e = h("i"); field.append(e); return e; }), board = h("p", { class: "key" }), pad = h("div", { class: "pad", hidden: true }, [["↑", 3], ["←", 2], ["•", 4], ["→", 0], ["↓", 1]].map(([t, a]) => h("button", { type: "button", "aria-label": ["right", "down", "left", "up", "stay"][a], onclick: () => turn(a) }, t))); pitch.append(field, board, pad);
    const draw = () => { cells.forEach((e, i) => { const a = g.pos[0] === i, b = g.pos[1] === i; e.className = a ? "a" : b ? "b" : ""; e.textContent = (a && g.ball === 0) || (b && g.ball === 1) ? "⚽︎" : ""; }); board.innerHTML = `<i class="dot" style="--c:var(--s0)"></i>${human ? "You" : bot ? "Your bot" : "Sprinter"} ${score[0]} : ${score[1]} <i class="dot" style="--c:var(--s1)"></i>${esc(rival.name)}`; };
    const over = e => { if (e) { score[e > 0 ? 0 : 1]++; if (human && e > 0 && rival.kind === "learned") c.goal(3); } wait = 5; };
    const turn = a => { if (!human) return; if (wait) { wait = 0; g = F.kick(r); draw(); return; } const e = F.step(g, a, F.mirror(rival.act(F.view(g, 1), r)), r); draw(); if (e || g.t >= F.CAP) { over(e); draw(); c.say(e > 0 ? "Goal for you. Press any direction to continue." : e < 0 ? "Goal against you. Press any direction to continue." : "Time is up. Draw."); } };
    const watch = () => c.loop(() => { if (T && T.games < T.total) train(); if (!human && tick++ % (calm() ? 60 : 14) === 0) { if (wait) { if (!--wait) g = F.kick(r); } else { const me = bot || scripted("Sprinter"), e = F.step(g, me.act(F.view(g, 0), r), F.mirror(rival.act(F.view(g, 1), r)), r); if (e || g.t >= F.CAP) over(e); } draw(); } return true; });
    const train = () => { const t = performance.now(); while (performance.now() - t < 13 && T.games < T.total) { T.game(); if (T.games % 10000 === 0) { bot = T.me(); for (const n of ["Random", "Sprinter", "Dribbler", "Goalkeeper"]) (hist[n] ||= []).push([T.games / 1000, F.play(bot, scripted(n), 200, r).w]); curve.set({ s: Object.keys(hist).map((n, i) => ({ n: `vs ${n}`, c: ["mute", 0, 1, 2][i], p: hist[n] })) }); c.say(`Training: ${big(T.games)} of 200,000 games, ${big(T.steps)} steps.`); break; } } if (T.games >= T.total) finish(); };
    const finish = () => { bot = T.me(); const L = { pool: "Pool", self: "Self-play" }[cfg.opp] || `vs ${cfg.opp}`; bot.name = `${saved.length + 1}. ${L}${cfg.shaping === "none" ? "" : cfg.shaping === "pot" ? ", potential" : ", possession"}`; bot.cfg = { ...cfg }; saved.push(bot); saved = saved.slice(-5); T = null; score = [0, 0]; go.disabled = false; const w = Object.keys(BOTS).map(n => F.play(bot, scripted(n), 600, r).w); c.stat(Object.fromEntries(Object.keys(BOTS).map((n, i) => [`wins vs ${n}`, pct(w[i])]))); if (w[1] >= 0.75 && w[2] >= 0.5) c.goal(0); const own = { Random: 0, Sprinter: 1 }[cfg.opp]; if (own !== undefined && w[own] > 0.9 && Math.min(...w) < 0.4) c.goal(1); if (w[0] < 0.15) c.goal(2); c.say(`**${bot.name}** is trained and saved for the tournament.`); refresh(); };
    const rivals = h("select", { id: "f-rival", onchange: e => { rival = [...Object.keys(BOTS).map(scripted), ...saved][e.target.value]; score = [0, 0]; g = F.kick(r); draw(); } });
    const refresh = () => { const k = rivals.value; rivals.replaceChildren(...[...Object.keys(BOTS).map(n => ({ name: n })), ...saved].map((b, i) => h("option", { value: i }, b.name))); rivals.value = k || 2; };
    c.seg("Train against", { pool: "Opponent pool", self: "Latest self", Sprinter: "Sprinter only", Random: "Random only" }, cfg.opp, v => { cfg.opp = v; }); c.seg("Shaping", { none: "None", pot: "Potential", hold: "Possession bonus" }, cfg.shaping, v => { cfg.shaping = v; }); c.slider("Entropy bonus", 0, 0.2, 0.01, cfg.ent, v => { cfg.ent = v; }, v => v.toFixed(2)); c.slider("Step size", 0.05, 0.8, 0.05, cfg.lr, v => { cfg.lr = v; }, v => v.toFixed(2)); c.check("Random starting positions", true, v => { cfg.random = v; });
    const go = c.btn("Train 200,000 games", () => { T = new Trainer(cfg, (Math.random() * 1e9) | 0); hist = {}; curve.set({ s: [] }); human = false; pad.hidden = true; go.disabled = true; c.say("Training starts from a blank table."); }, true);
    c.controls.append(h("div", { class: "field" }, h("label", { for: "f-rival" }, "Opponent on the pitch"), rivals));
    c.btn("Play yourself", () => { human = !human; pad.hidden = !human; score = [0, 0]; g = F.kick(r); wait = 0; draw(); c.say(human ? "You are red and attack to the right. Use the buttons or the arrow keys, and space to stay." : "Your bot is back on the pitch."); });
    c.btn("Tournament", () => { const all = [...Object.keys(BOTS).map(scripted), ...saved], n = 300, M = all.map((a, i) => all.map((b, j) => i < j ? F.play(a, b, n, r) : null)); all.forEach((_, i) => all.forEach((_, j) => { if (i > j) M[i][j] = { w: M[j][i].l, l: M[j][i].w }; })); const tot = M.map(row => mean(row.filter(Boolean).map(x => x.w - x.l))), o = range(all.length).sort((a, b) => tot[b] - tot[a]); out.innerHTML = `<h4>Win rates, row against column (${n} games each, standard error about 3 points)</h4><div class="scroll"><table class="heat"><thead><tr><th></th>${o.map(j => `<th>${esc(all[j].name)}</th>`).join("")}<th>Net</th></tr></thead>${o.map(i => `<tr><td class="name">${esc(all[i].name)}</td>${o.map(j => i === j ? "<td>–</td>" : `<td style="background:${heat(M[i][j].w)};color:${heatInk(M[i][j].w)}">${pct(M[i][j].w)}</td>`).join("")}<td><b>${fmt(tot[i])}</b></td></tr>`).join("")}</table></div>`; });
    c.btn("Face a perfect adversary", () => { if (!bot) { c.say("Train a bot first."); return; } const b = F.bestResponse(bot), q = F.play(b, bot, 2000, r); c.say(`An adversary that knows **${bot.name}** perfectly wins ${pct(q.w)} of games and loses ${pct(q.l)}.`); if (q.w < 0.7) c.goal(4); });
    const out = h("div", { class: "tour" }); c.stats.after(out);
    const key = e => { if (!c.alive) { removeEventListener("keydown", key); return; } if (!human || e.target.matches("input,select")) return; const a = { ArrowRight: 0, ArrowDown: 1, ArrowLeft: 2, ArrowUp: 3, " ": 4 }[e.key]; if (a !== undefined) { e.preventDefault(); turn(a); } }; addEventListener("keydown", key);
    g = F.kick(r); refresh(); draw(); c.say("Two scripted bots are playing. Choose a set-up and train your own."); watch();
  },
});
