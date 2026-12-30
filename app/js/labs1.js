"use strict";
/* Experiments for lessons 1 to 4. */

LAB("horizon", {
  title: "How far ahead can the agent see?",
  task: "A win pays 1 at the end of the game. Drag the sliders and watch what that win is worth at kick-off.",
  goals: ["A game lasts 3,000 frames. Make the final win worth more than 0.1 at the start **with $\\gamma$ at 0.99 or below**."],
  notice: "The curve is $\\gamma^t$. At the effective horizon $1/(1-\\gamma)$ it has fallen to about $1/e \\approx 0.37$. Action repeat does not change $\\gamma$: it reduces how many times the discount is applied.",
  build(c) {
    let x = 2, T = 3000, k = 1;
    const p = Plot(c.pane(), { s: [], xl: "game frame", yl: "weight of a reward", y: [0, 1], h: 250 });
    const go = () => {
      const g = 1 - 10 ** -x, n = T / k, v = g ** n;
      p.set({ x: [0, T], s: [{ n: "weight", c: 0, p: range(161).map(i => [i * T / 160, g ** (i * n / 160)]) }], v: [{ x: k / (1 - g), t: "effective horizon" }] });
      c.stat({ "discount γ": g.toFixed(4), "decisions per game": big(n), "effective horizon, in decisions": big(1 / (1 - g)), "value of the win at the start": fmt(v, 3) });
      if (T >= 3000 && g <= 0.99001 && v > 0.1) c.goal(0);
    };
    c.slider("Discount γ", 0.5, 4, 0.05, x, v => { x = v; go(); }, v => (1 - 10 ** -v).toFixed(4));
    c.slider("Game length", 100, 5000, 100, T, v => { T = v; go(); }, v => `${big(v)} frames`);
    c.slider("Repeat each action", 1, 20, 1, k, v => { k = v; go(); }, v => `${v} frame${v > 1 ? "s" : ""}`);
    go();
  },
});

LAB("bandit", {
  title: "Five slot machines",
  task: "Each machine pays 1 with a fixed, hidden probability. You have 60 pulls. Then compare yourself with three algorithms on the same machines.",
  goals: ["Use all 60 pulls and finish with less regret than ε-greedy has on average.", "Find an ε and a UCB constant for which UCB ends with less than half the regret of ε-greedy."],
  notice: "With a fixed ε the regret grows in a straight line, because the algorithm keeps paying for random pulls. UCB and Thompson sampling flatten out. The textbook constant for UCB is often too cautious on short runs, so a smaller one does better here.",
  build(c) {
    let r, q, n, w, reg, pulls, eps = 0.1, uc = 1, curves = null;
    const arms = c.pane("Your turn"), chart = c.pane("Average regret of the algorithms (200 runs)"), H = 500;
    const p = Plot(chart, { s: [], xl: "pull", yl: "regret", h: 230 });
    const row = h("div", { class: "arms" }); arms.append(row);
    const draw = () => row.replaceChildren(...range(5).map(a => h("button", { type: "button", disabled: pulls >= 60, onclick: () => pull(a) },
      h("b", {}, n[a] ? pct(w[a] / n[a]) : "?"), h("span", {}, `${n[a]} pull${n[a] === 1 ? "" : "s"}`), pulls >= 60 ? h("em", {}, `true: ${pct(q[a])}`) : null)));
    const stat = () => c.stat({ "pulls left": 60 - pulls, "wins": sum(w), "your regret": fmt(reg, 1), ...(curves ? { "ε-greedy at 60": fmt(curves[0][60], 1), "UCB at 60": fmt(curves[1][60], 1), "Thompson at 60": fmt(curves[2][60], 1) } : {}) });
    const pull = a => { n[a]++; w[a] += r.u() < q[a]; reg += Math.max(...q) - q[a]; pulls++; draw(); stat(); if (pulls === 60 && curves && reg < curves[0][60]) c.goal(0); if (pulls === 60) c.say(`Best machine: number ${argmax(q) + 1}. You gave it ${n[argmax(q)]} of 60 pulls.`); };
    const sim = () => {
      const g = RNG(7), best = Math.max(...q); curves = range(3).map(() => new Float64Array(H + 1));
      for (let k = 0; k < 3; k++) for (let run = 0; run < 200; run++) {
        const N = [0, 0, 0, 0, 0], W = [0, 0, 0, 0, 0]; let R = 0;
        for (let t = 1; t <= H; t++) {
          let a = N.indexOf(0);
          if (k === 2) a = argmax(N.map((m, i) => g.beta(1 + W[i], 1 + m - W[i])));
          else if (a < 0) a = k === 0 ? (g.u() < eps ? g.int(5) : argmax(N.map((m, i) => W[i] / m))) : argmax(N.map((m, i) => W[i] / m + uc * Math.sqrt(Math.log(t) / m)));
          N[a]++; W[a] += g.u() < q[a]; R += best - q[a]; curves[k][t] += R / 200;
        }
      }
      p.set({ x: [0, H], y: [0, Math.max(...curves.map(v => v[H])) * 1.05], s: ["ε-greedy", "UCB", "Thompson"].map((name, k) => ({ n: name, c: k, p: range(H / 5 + 1).map(i => [i * 5, curves[k][i * 5]]) })) });
      if (curves[1][H] < curves[0][H] / 2) c.goal(1);
      stat();
    };
    const fresh = () => { r = RNG(); do q = range(5).map(() => 0.1 + 0.8 * r.u()); while (Math.max(...q) - [...q].sort((a, b) => b - a)[1] < 0.08); n = [0, 0, 0, 0, 0]; w = [0, 0, 0, 0, 0]; reg = 0; pulls = 0; draw(); sim(); c.say(""); };
    c.slider("ε", 0, 0.5, 0.01, eps, v => { eps = v; sim(); }, v => v.toFixed(2));
    c.slider("UCB constant c", 0, 2, 0.05, uc, v => { uc = v; sim(); }, v => v.toFixed(2));
    c.btn("New machines", fresh);
    fresh();
  },
});

/* ---------- gridworld used in lesson 2 ---------- */
const DIRS = [[0, 1], [1, 0], [0, -1], [-1, 0]], ARROW = ["→", "↓", "←", "↑"];

LAB("value_iteration", {
  title: "Watch value flow back from the goal",
  task: "Sweep the maze and see the wavefront spread. Then edit it: pick a tool and click cells. The arrows show the greedy policy.",
  goals: ["Sweep until the largest change is below 0.001.", "Seal off the bottom-left start (S) so that its value stays 0 after convergence."],
  notice: "After $k$ sweeps, only states within $k$ steps of the goal can have value. The largest change shrinks by at least a factor $\\gamma$ per sweep. With slippery moves, put a pit beside the shortest path and watch the policy keep its distance.",
  build(c) {
    const N = 8, G = 7; let V, wall, pit, k, gamma = 0.95, slip = 0, tool = "wall", delta = 1, ratio = 0;
    const init = () => { wall = new Set([9, 10, 11, 19, 27, 37, 45, 53, 52, 30]); pit = new Set(); reset(); };
    const reset = () => { V = new Float64Array(64); k = 0; delta = 1; ratio = 0; draw(); };
    const next = (s, d) => { const r = (s >> 3) + DIRS[d][0], q = (s & 7) + DIRS[d][1], t = r * 8 + q; return r < 0 || r >= N || q < 0 || q >= N || wall.has(t) ? s : t; };
    const end = s => s === G || pit.has(s);
    const val = (s, d) => { let v = 0; for (let j = 0; j < 4; j++) { const p = (j === d ? 1 - slip : 0) + slip / 4; if (!p) continue; const t = next(s, j); v += p * (t === G ? 1 : pit.has(t) ? -1 : gamma * V[t]); } return v; };
    const sweep = () => { const W = new Float64Array(64), old = delta; let m = 0; for (let s = 0; s < 64; s++) if (!wall.has(s) && !end(s)) { W[s] = Math.max(...range(4).map(d => val(s, d))); m = Math.max(m, Math.abs(W[s] - V[s])); } V = W; k++; delta = m; ratio = k > 1 && old ? m / old : 0; draw(); };
    const g = Grid(c.pane(), 8, 8, (r, q) => {
      const s = r * 8 + q;
      if (!V) return {};
      if (wall.has(s)) return { cls: "wall", label: "wall" };
      if (s === G) return { cls: "goal", t: "G", label: "goal" };
      if (pit.has(s)) return { cls: "pit", t: "−1", label: "pit" };
      const qs = range(4).map(d => val(s, d)), v = V[s];
      return { bg: v >= 0 ? heat(v) : "color-mix(in oklab, var(--s0) 25%, var(--panel))", fg: heatInk(v), t: (s === 56 ? "S " : "") + (Math.abs(v) > 1e-6 ? `${ARROW[argmax(qs)]} ${v.toFixed(2).replace("0.", ".")}` : ""), label: `value ${v.toFixed(2)}` };
    }, (r, q) => { const s = r * 8 + q; if (s === G) return; wall.delete(s) || pit.delete(s) || (tool === "wall" ? wall : pit).add(s); reset(); });
    function draw() {
      g?.draw(); c.stat({ "sweeps": k, "largest change": fmt(delta, 4), "shrink factor": ratio ? fmt(ratio, 2) : "–", "value at S": fmt(V[56], 3) });
      if (k && delta < 0.001) { c.goal(0); if (V[56] === 0 && !wall.has(56) && !pit.has(56)) c.goal(1); }
    }
    c.btn("One sweep", () => { c.stop(); sweep(); }, true);
    c.btn("Run", () => { let f = 0; c.loop(() => { if (f++ % 8 === 0) sweep(); return delta >= 1e-4 && k < 400; }); });
    c.btn("Reset values", () => { c.stop(); reset(); }); c.btn("Original maze", () => { c.stop(); init(); });
    c.slider("Discount γ", 0.5, 0.99, 0.01, gamma, v => { gamma = v; reset(); }, v => v.toFixed(2));
    c.slider("Chance of slipping", 0, 0.6, 0.05, slip, v => { slip = v; reset(); }, v => pct(v));
    c.seg("Click places a", { wall: "Wall", pit: "Pit (−1)" }, tool, v => { tool = v; });
    init(); sweep(); sweep(); sweep();
  },
});

LAB("nstep", {
  title: "One step, many steps, or the whole episode?",
  task: "A random walk over 19 states ends with −1 on the left or +1 on the right. Choose how many real rewards to use before bootstrapping, and how fast to learn.",
  goals: ["Get the average error below 0.28.", "Find the best step size for $n=1$ (error below 0.36), then for $n=16$ (below 0.33)."],
  notice: "The left chart shows one run after ten episodes. The right one maps error against step size, averaged over 60 runs. Long returns need smaller steps because their targets are noisier. The minimum sits at intermediate $n$.",
  build(c) {
    const S = 19, truth = range(S).map(i => (2 * i - 18) / 20), runs = range(60).map(i => { const r = RNG(100 + i); return range(10).map(() => { let s = 9; const p = [9]; while (s >= 0 && s < S) { s += r.u() < 0.5 ? 1 : -1; p.push(s); } return p; }); });
    const err = (n, a, count = 60, keep) => { let e = 0; for (let k = 0; k < count; k++) { const v = new Float64Array(S); for (const p of runs[k]) { const T = p.length - 1, z = p[T] === S ? 1 : -1; for (let t = 0; t < T; t++) v[p[t]] += a * ((t + n >= T ? z : v[p[t + n]]) - v[p[t]]); let m = 0; for (let i = 0; i < S; i++) m += (v[i] - truth[i]) ** 2; e += Math.sqrt(m / S) / 10; } if (keep && !k) keep.v = v; } return e / count; };
    const ns = [1, 2, 4, 8, 16, 512]; let i = 0, a = 0.5; let hit = new Set();
    const p1 = Plot(c.pane("Learned values after 10 episodes"), { s: [], xl: "state", yl: "value", y: [-1.2, 1.2], h: 230 }), p2 = Plot(c.pane("Average error by step size"), { s: [], xl: "step size", yl: "error", y: [0.2, 0.6], h: 230 });
    const cache = {}; const curve = n => cache[n] ||= range(20).map(j => [0.05 * (j + 1), err(n, 0.05 * (j + 1), 60)]);
    const go = () => {
      const n = ns[i], o = {}, e = err(n, a, 60, o);
      p1.set({ s: [{ n: "true value", c: "mute", dash: 1, p: truth.map((v, s) => [s + 1, v]) }, { n: "learned", c: 0, p: [...o.v].map((v, s) => [s + 1, v]) }] });
      p2.set({ s: [...(n !== 1 ? [{ n: "n = 1", c: 1, p: curve(1), w: 1.5 }] : []), { n: n > 99 ? "Monte Carlo" : `n = ${n}`, c: 0, p: curve(n) }, { n: "your setting", c: "ink", dots: true, p: [[a, clamp(e, 0.2, 0.6)]] }] });
      c.stat({ "steps before bootstrapping": n > 99 ? "all" : n, "step size": a.toFixed(2), "average error": fmt(e, 3) });
      if (e < 0.28) c.goal(0); if (n === 1 && e < 0.36) hit.add(1); if (n === 16 && e < 0.33) hit.add(16); if (hit.size === 2) c.goal(1);
    };
    c.slider("n", 0, 5, 1, 0, v => { i = v; go(); }, v => ns[v] > 99 ? "Monte Carlo" : ns[v]);
    c.slider("Step size α", 0.05, 1, 0.05, a, v => { a = v; go(); }, v => v.toFixed(2));
    go();
  },
});

LAB("cliff", {
  title: "SARSA and Q-learning at the cliff",
  task: "Each step costs 1, falling costs 100. Both agents explore with the same ε. Train them, then compare the route each believes is best.",
  goals: ["Train with ε = 0 or 0.01 and see the difference in returns nearly vanish.", "Get SARSA's average return at least 10 points above Q-learning's."],
  notice: "Q-learning walks along the edge: that path is optimal for an agent that never slips. SARSA includes its own exploration in the value and learns to keep a margin. Returns are averaged over 40 runs, and the paths come from one of them.",
  build(c) {
    let eps = 0.1; const H = 4, W = 12, E = 300;
    const g = c.pane("Greedy route after training"), ch = c.pane("Return per episode while learning");
    let paths = [new Set(), new Set()];
    const gr = Grid(g, H, W, (r, q) => { const s = r * W + q; if (r === 3 && q > 0 && q < 11) return { cls: "pit", t: "" }; const a = paths[0].has(s), b = paths[1].has(s); return { cls: s === 36 ? "start" : s === 47 ? "goal" : "", t: s === 36 ? "S" : s === 47 ? "G" : a && b ? "◆" : a ? "●" : b ? "■" : "", bg: a && b ? "color-mix(in oklab,var(--s3) 35%,var(--panel))" : a ? "color-mix(in oklab,var(--s1) 40%,var(--panel))" : b ? "color-mix(in oklab,var(--s0) 40%,var(--panel))" : "" }; });
    g.append(h("p", { class: "key" }, "● SARSA   ■ Q-learning   ◆ both   shaded row: cliff"));
    const p = Plot(ch, { s: [], xl: "episode", yl: "return", y: [-120, 0], h: 220 });
    const move = (s, a) => { const r = clamp((s / W | 0) + DIRS[a][0], 0, 3), q = clamp(s % W + DIRS[a][1], 0, 11), t = r * W + q; return r === 3 && q > 0 && q < 11 ? [36, -100] : [t, -1]; };
    const train = () => {
      const res = [], curves = [];
      for (let k = 0; k < 2; k++) {
        const tot = new Float64Array(E);
        for (let run = 0; run < 40; run++) {
          const r = RNG(run), Q = new Float64Array(192);
          const act = s => { if (r.u() < eps) return r.int(4); let m = -1e9, n = 0, b = 0; for (let a = 0; a < 4; a++) { const v = Q[s * 4 + a]; if (v > m) { m = v; n = 1; b = a; } else if (v === m && r.u() < 1 / ++n) b = a; } return b; };
          for (let e = 0; e < E; e++) { let s = 36, a = act(s), R = 0, t = 0; while (s !== 47 && t++ < 2000) { const [z, rew] = move(s, a), b = act(z); const boot = z === 47 ? 0 : k ? Math.max(Q[z * 4], Q[z * 4 + 1], Q[z * 4 + 2], Q[z * 4 + 3]) : Q[z * 4 + b]; Q[s * 4 + a] += 0.5 * (rew + boot - Q[s * 4 + a]); s = z; a = b; R += rew; } tot[e] += R / 40; }
          if (run === 0) { const v = new Set(); let s = 36; for (let i = 0; i < 40 && s !== 47; i++) { v.add(s); s = move(s, argmax(Q.slice(s * 4, s * 4 + 4)))[0]; } paths[k] = v; }
        }
        curves.push(range(E / 5).map(i => [i * 5 + 5, mean(tot.slice(i * 5, i * 5 + 5))])); res.push(mean(tot.slice(-100)));
      }
      gr.draw(); p.set({ s: [{ n: "SARSA", c: 1, p: curves[0] }, { n: "Q-learning", c: 0, p: curves[1] }] });
      c.stat({ "ε": eps.toFixed(2), "SARSA, last 100 episodes": fmt(res[0], 1), "Q-learning, last 100 episodes": fmt(res[1], 1) });
      if (eps <= 0.011 && Math.abs(res[0] - res[1]) < 3) c.goal(0); if (res[0] - res[1] >= 10) c.goal(1);
    };
    c.slider("Exploration ε", 0, 0.3, 0.01, eps, v => { eps = v; }, v => v.toFixed(2)); c.btn("Train both", train, true); train();
  },
});

LAB("dyna", {
  title: "Thinking between the steps",
  task: "The agent finds the goal once. Set how many remembered transitions it replays after each real step, then run episodes one at a time.",
  goals: ["Without replay ($k = 0$), finish two episodes and see that fewer than 5 cells have learned anything.", "Solve the maze in 16 steps or fewer within 4 episodes."],
  notice: "With $k = 0$ each success teaches about one more cell. With replay, the second episode spreads the news over nearly everything seen so far, at no cost in real steps. Right after the first success even replay is slow: it draws memories at random, and few of them lead to the goal. Prioritised replay repairs that.",
  build(c) {
    const R = 6, C = 9, goal = 8, start = 18, walls = new Set([11, 20, 29, 41, 7, 16, 25]); let k = 5, Q, mem, r, eps, hist;
    const reset = () => { Q = new Float64Array(R * C * 4); mem = []; r = RNG(3); eps = 0; hist = []; draw(); };
    const known = s => Math.max(...Q.subarray(s * 4, s * 4 + 4)) > 1e-9;
    const g = Grid(c.pane("What the agent has learned"), R, C, (a, b) => { const s = a * C + b; if (walls.has(s)) return { cls: "wall" }; if (s === goal) return { cls: "goal", t: "G" }; if (!Q) return {}; const q = Q.subarray(s * 4, s * 4 + 4), m = Math.max(...q); return { t: (s === start ? "S" : "") + (m > 1e-9 ? ARROW[argmax(q)] : ""), bg: heat(m), fg: heatInk(m) }; });
    const p = Plot(c.pane("Steps to the goal"), { s: [], xl: "episode", yl: "steps", ylog: true, y: [10, 3000], x: [1, 10], h: 220 });
    const step = (s, a) => { const y = (s / C | 0) + DIRS[a][0], x = s % C + DIRS[a][1], t = y * C + x; return y < 0 || y >= R || x < 0 || x >= C || walls.has(t) ? s : t; };
    const upd = (s, a, z) => { Q[s * 4 + a] += 0.5 * ((z === goal ? 1 : 0.95 * Math.max(...Q.subarray(z * 4, z * 4 + 4))) - Q[s * 4 + a]); };
    const episode = () => {
      let s = start, n = 0; const seen = new Set(mem.map(m => m[0] * 4 + m[1]));
      while (s !== goal && n < 3000) { const q = Q.subarray(s * 4, s * 4 + 4), m = Math.max(...q), best = range(4).filter(a => q[a] === m), a = r.u() < 0.1 ? r.int(4) : best[r.int(best.length)], z = step(s, a); upd(s, a, z); if (!seen.has(s * 4 + a)) { seen.add(s * 4 + a); mem.push([s, a, z]); } for (let i = 0; i < k; i++) upd(...mem[r.int(mem.length)]); s = z; n++; }
      hist.push(n); draw(); if (k === 0 && hist.length === 2 && cells() < 5) c.goal(0); if (hist.length <= 4 && n <= 16) c.goal(1);
    };
    const cells = () => range(R * C).filter(known).length;
    function draw() { g?.draw(); p?.set({ x: [1, Math.max(10, hist.length)], s: [{ n: "steps", c: 0, p: hist.map((n, i) => [i + 1, n]) }, { c: 0, dots: true, p: hist.map((n, i) => [i + 1, n]) }] }); c.stat({ "episodes": hist.length, "real steps so far": big(sum(hist)), "imagined updates": big(sum(hist) * k), "cells with a learned action": cells() }); }
    c.slider("Planning updates k", 0, 50, 1, k, v => { k = v; reset(); }); c.btn("Run one episode", episode, true); c.btn("Start over", reset); reset(); episode();
  },
});

LAB("two_state", {
  title: "The smallest divergence",
  task: "One weight sets both values: $V(s_1)=w$, $V(s_2)=2w$. All rewards are zero, so $w$ should go to 0. Here $s_2$ ends the episode. Choose how often each state is updated.",
  goals: ["Make $w$ grow beyond 50.", "Keep $\\gamma$ at 0.95 or more, and update $s_2$ just often enough that $w$ shrinks. Use a share below 25%."],
  notice: "Per step, updates at $s_1$ multiply $w$ by $1+\\alpha(2\\gamma-1)$, and updates at $s_2$ by $1-4\\alpha$. The stable share of $s_2$ updates is above $(2\\gamma-1)/(2\\gamma+3)$. Visits under the real dynamics, half each, are safe.",
  build(c) {
    let g = 0.95, f = 0, a = 0.05; const p = Plot(c.pane(), { s: [], xl: "update", yl: "weight w", ylog: true, y: [0.001, 1000], x: [0, 150], h: 240 });
    const go = () => { const rate = (1 - f) * (2 * g - 1) - 4 * f, pts = range(151).map(t => [t, clamp((1 + a * rate) ** t, 1e-4, 1e6)]); p.set({ s: [{ n: "w", c: rate > 0 ? 0 : 1, p: pts }], hz: [{ y: 1, t: "start" }] }); const lim = (2 * g - 1) / (2 * g + 3); c.stat({ "growth per update": `×${fmt(1 + a * rate, 3)}`, "after 150 updates": fmt(pts[150][1], 2), "critical share of s₂": g > 0.5 ? pct(lim, 1) : "none" }); c.say(rate > 0 ? "Diverging: each push on $s_1$ raises its own target by more." : "Converging: errors at $s_2$ pull the weight down faster than bootstrapping pushes it up."); if (pts[150][1] > 50) c.goal(0); if (g >= 0.95 && rate < 0 && f < 0.25) c.goal(1); };
    c.slider("Discount γ", 0, 0.99, 0.01, g, v => { g = v; go(); }, v => v.toFixed(2)); c.slider("Share of updates at s₂", 0, 0.6, 0.01, f, v => { f = v; go(); }, v => pct(v)); c.slider("Step size α", 0.01, 0.1, 0.01, a, v => { a = v; go(); }, v => v.toFixed(2)); go();
  },
});

LAB("baird", {
  title: "Baird's counterexample",
  task: "Seven states, linear features, zero reward, no sampling noise at all. Slide the data from off-policy (all states equally) to on-policy (the state the policy actually visits).",
  goals: ["See the values explode past 1,000.", "Find how much on-policy data is needed for the final error to fall below 1, with $\\gamma = 0.99$."],
  notice: "Nothing here is random and the features could represent the right answer, yet the error grows. Lowering $\\gamma$ or using on-policy data removes one corner of the triad.",
  build(c) {
    let mix = 0, g = 0.99, C = 1; const p = Plot(c.pane(), { s: [], xl: "update", yl: "size of the value error", ylog: true, y: [0.01, 1e5], x: [0, 1000], h: 250 });
    const go = () => {
      const X = range(7).map(i => range(8).map(j => i < 6 ? (j === i ? 2 : j === 7 ? 1 : 0) : j === 6 ? 1 : j === 7 ? 2 : 0)), w = [1, 1, 1, 1, 1, 1, 10, 1], d = range(7).map(i => (1 - mix) / 7 + (i === 6 ? mix : 0)), pts = []; let tar = [...w];
      const v = (u, i) => sum(X[i].map((x, j) => x * u[j]));
      for (let t = 0; t <= 1000; t++) { if (t % C === 0) tar = [...w]; const e = Math.sqrt(sum(range(7).map(i => d[i] * v(w, i) ** 2))); if (t % 10 === 0) pts.push([t, clamp(e, 1e-3, 1e9)]); const boot = g * v(tar, 6), dl = range(7).map(i => boot - v(w, i)); for (let j = 0; j < 8; j++) w[j] += 0.07 * sum(range(7).map(i => d[i] * dl[i] * X[i][j])); }
      const e = pts.at(-1)[1]; p.set({ s: [{ n: "value error", c: e > pts[0][1] ? 0 : 1, p: pts }] }); c.stat({ "share of on-policy data": pct(mix), "error at the start": fmt(pts[0][1], 1), "error after 1,000 updates": fmt(e, 2) }); if (e > 1000) c.goal(0); if (g > 0.985 && e < 1) c.goal(1);
    };
    c.slider("On-policy share", 0, 1, 0.01, mix, v => { mix = v; go(); }, v => pct(v)); c.slider("Discount γ", 0.5, 0.99, 0.01, g, v => { g = v; go(); }, v => v.toFixed(2)); c.slider("Refresh target every", 0, 3, 1, 0, v => { C = [1, 10, 50, 200][v]; go(); }, v => `${[1, 10, 50, 200][v]} updates`); go();
  },
});

LAB("maxbias", {
  title: "Why the maximum is too optimistic",
  task: "Every action is worth exactly 0. We only have noisy estimates. Draw some, then vary the number of actions and the noise.",
  goals: ["With noise 1, reach an average bias above 2."],
  notice: "The single estimator picks an action **because** its error is large, then reports that error as value. The double estimator picks with one set of noise and reads the value from another, so the error averages out.",
  build(c) {
    let K = 8, sd = 1; const r = RNG(5), a = c.pane("One draw"), b = c.pane("Average over 4,000 draws"); const p1 = Plot(a, { s: [], xl: "action", yl: "estimate", y: [-4, 4], h: 230 }), p2 = Plot(b, { s: [], xl: "number of actions", yl: "estimated best value", xlog: true, x: [1, 128], h: 230 });
    const avg = k => { let s = 0, d = 0; for (let i = 0; i < 4000; i++) { let m = -9e9, z = 0; for (let j = 0; j < k; j++) { const x = r.n(), y = r.n(); if (x > m) { m = x; z = y; } } s += m; d += z; } return [s / 4000, d / 4000]; };
    const table = [1, 2, 4, 8, 16, 32, 64, 128].map(k => [k, ...avg(k)]);
    const go = () => { const x = range(K).map(() => sd * r.n()), y = range(K).map(() => sd * r.n()), i = argmax(x), [s, d] = avg(K); p1.set({ y: [-4 * sd, 4 * sd], x: [0, K + 1], s: [{ n: "first estimate", c: 0, dots: true, p: x.map((v, j) => [j + 1, v]) }, { n: "second estimate", c: 1, dots: true, p: y.map((v, j) => [j + 1, v]) }], hz: [{ y: 0, t: "true value" }], v: [{ x: i + 1, t: "chosen" }] }); p2.set({ y: [-0.5 * sd, 3 * sd], s: [{ n: "max of one estimate", c: 0, p: table.map(q => [q[0], q[1] * sd]) }, { n: "double estimate", c: 1, p: table.map(q => [q[0], q[2] * sd]) }], v: [{ x: K, t: "" }] }); c.stat({ "this draw, max": fmt(x[i]), "this draw, double": fmt(y[i]), "average bias of max": fmt(s * sd), "average bias of double": fmt(d * sd) }); if (sd === 1 && s > 2) c.goal(0); };
    c.slider("Actions", 1, 128, 1, K, v => { K = v; go(); }); c.slider("Noise", 0.1, 2, 0.1, sd, v => { sd = v; go(); }, v => v.toFixed(1)); c.btn("Draw again", go, true); go();
  },
});

LAB("pg_variance", {
  title: "Choose a baseline",
  task: "Three arms pay about 10, 11 and 12. Each dot is one sample's estimate of the gradient for the best arm. Move the baseline.",
  goals: ["Bring the standard deviation below 1.", "Find a baseline that is **worse** than none at all."],
  notice: "The mean of the dots never moves, because the baseline does not depend on the action. Only the spread does. Any baseline near the average reward works. A wild one hurts, but still does not bias.",
  build(c) {
    let b = 0; const r = RNG(1), q = [10, 11, 12], S = range(400).map(() => { const a = r.int(3); return [a, q[a] + r.n()]; }), sd = z => { const g = S.map(([a, x]) => range(3).map(k => (x - z) * ((k === a) - 1 / 3))); return Math.sqrt(sum(range(3).map(k => std(g.map(v => v[k])) ** 2))); };
    const p1 = Plot(c.pane("400 single-sample gradients"), { s: [], xl: "sample", yl: "gradient, best arm", y: [-12, 12], h: 230 }), p2 = Plot(c.pane("Spread by baseline"), { s: [], xl: "baseline b", yl: "standard deviation", x: [-5, 27], h: 230 }), curve = range(65).map(i => [-5 + i / 2, sd(-5 + i / 2)]);
    const go = () => { const g = S.map(([a, x], i) => [i, (x - b) * ((a === 2) - 1 / 3)]), s = sd(b), m = mean(g.map(v => v[1])); p1.set({ s: [{ n: "samples", c: 1, dots: 2.5, o: 0.55, p: g }], hz: [{ y: m, t: `mean ${fmt(m)}` }] }); p2.set({ y: [0, 15], s: [{ n: "standard deviation", c: 0, p: curve }, { n: "your baseline", c: "ink", dots: true, p: [[b, s]] }] }); c.stat({ "baseline": b.toFixed(1), "mean gradient": fmt(m), "standard deviation": fmt(s), "samples needed, relative to best": `×${fmt((s / sd(11)) ** 2, 0)}` }); if (s < 1) c.goal(0); if (s > sd(0) * 1.02) c.goal(1); };
    c.slider("Baseline b", -5, 27, 0.5, b, v => { b = v; go(); }, v => v.toFixed(1)); go();
  },
});

LAB("gae", {
  title: "How long should the critic be ignored?",
  task: "A 21-state chain with an imperfect critic. The left chart shows how GAE weights each TD error, the right one the price of each λ.",
  goals: ["With critic error at 0.12, choose a λ within 5% of the smallest total error.", "Make the critic so good that λ below 0.5 is best."],
  notice: "Small λ trusts the critic: little noise, more bias. At $\\lambda=1$ the critic's errors cancel completely in the difference between two actions, but every random step of the future adds noise.",
  build(c) {
    let lam = 0.95, ce = 0.12, tab; const g = 0.99, S = 21, grid = [0, 0.3, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 0.98, 1];
    const V = new Float64Array(S); for (let i = 0; i < 4000; i++) for (let s = 1; s < 20; s++) V[s] = 0.5 * (g * (V[s - 1] + V[s + 1]) + (s === 19 ? 1 : 0));
    const calc = () => {
      const r = RNG(4), noise = range(60).map(() => Float64Array.from({ length: S }, (_, i) => i && i < 20 ? ce * r.n() : 0));
      const walks = range(700).map(i => { let s = 10, d = i % 2 ? 1 : -1; const p = [10]; while (s > 0 && s < 20) { s += d; p.push(s); d = r.u() < 0.5 ? 1 : -1; } return p; });
      const truth = g * (V[11] - V[9]);
      tab = grid.map(l => {
        const est = noise.slice(0, 1).map(e => { const o = [[], []]; walks.forEach((p, i) => { let a = 0; for (let t = p.length - 2; t >= 0; t--) { const z = p[t + 1], s = p[t], dl = (z === 20 ? 1 : 0) + g * (V[z] + e[z]) * (z > 0 && z < 20) - V[s] - e[s]; a = dl + g * l * a; } o[i % 2].push(a); }); return o; })[0];
        const biases = noise.map(e => { const v = V.map((x, i) => x + e[i]); let u = new Float64Array(S); for (let k = 0; k < 160; k++) { const n = new Float64Array(S); for (let s = 1; s < 20; s++) n[s] = 0.5 * (g * (v[s - 1] + v[s + 1]) + (s === 19 ? 1 : 0)) - v[s] + g * l * 0.5 * (u[s - 1] + u[s + 1]); u = n; } return g * (v[11] + l * u[11]) - g * (v[9] + l * u[9]) - truth; });
        const b = Math.sqrt(mean(biases.map(x => x * x))), sd = Math.sqrt(std(est[0]) ** 2 + std(est[1]) ** 2); return [l, b, sd, Math.hypot(b, sd / 4)];
      });
    };
    const p1 = Plot(c.pane("Weight of each TD error"), { s: [], xl: "steps into the future", yl: "weight", y: [0, 1], h: 230 }), p2 = Plot(c.pane("Error of the advantage estimate"), { s: [], xl: "λ", yl: "error", h: 230, x: [0, 1] });
    const at = l => { let i = 0; while (i < grid.length - 2 && grid[i + 1] < l) i++; const f = (l - grid[i]) / (grid[i + 1] - grid[i]); return tab[i].map((v, k) => v + f * (tab[i + 1][k] - v)); };
    const go = () => { const m = at(lam), best = tab.reduce((x, y) => y[3] < x[3] ? y : x); p1.set({ s: [{ n: "weight (γλ)ᵏ", c: 0, area: 1, p: range(61).map(k => [k, (g * lam) ** k]) }], v: [{ x: 1 / (1 - g * lam), t: "average reach" }] }); p2.set({ y: [0, Math.max(...tab.map(t => t[2])) * 1.05], s: [{ n: "bias", c: 1, p: tab.map(t => [t[0], t[1]]) }, { n: "noise", c: 2, dash: 1, p: tab.map(t => [t[0], t[2]]) }, { n: "total, 16 samples", c: 0, p: tab.map(t => [t[0], t[3]]) }], v: [{ x: lam, t: "λ" }] }); c.stat({ "λ": lam.toFixed(2), "bias": fmt(m[1], 3), "noise, one sample": fmt(m[2], 3), "total with 16 samples": fmt(m[3], 3) }); if (Math.abs(ce - 0.12) < 0.001 && m[3] <= best[3] * 1.05) c.goal(0); if (best[0] < 0.5) c.goal(1); };
    c.slider("λ", 0, 1, 0.01, lam, v => { lam = v; go(); }, v => v.toFixed(2)); c.slider("Critic error", 0, 0.3, 0.01, ce, v => { ce = v; calc(); go(); }, v => v.toFixed(2)); calc(); go();
  },
});

LAB("collapse", {
  title: "Rescuing a good action from low probability",
  task: "Two actions. The better one starts out very unlikely. Compare how many exact updates each kind of gradient needs, with no sampling noise at all.",
  goals: ["Start the good action at 0.01% and let the natural gradient reach 90% within 20 updates.", "With the same start, see the vanilla gradient fail within 500 updates."],
  notice: "The vanilla softmax gradient is multiplied by $\\pi(a)$, so it is weakest where the policy is most wrong. The natural gradient cancels that factor. An entropy bonus also carries the factor: it **prevents** collapse, but is slow to undo one.",
  build(c) {
    let e = -2, eta = 0.5, ent = 0; const T = 500, p = Plot(c.pane(), { s: [], xl: "update", yl: "probability of the better action", y: [0, 1], x: [0, T], h: 250 });
    const run = nat => { let x = Math.log(10 ** e / (1 - 10 ** e)); const pts = []; for (let t = 0; t <= T; t++) { const a = 1 / (1 + Math.exp(-x)); pts.push([t, a]); const adv = 1 - ent * x; x += nat ? eta * adv : eta * 2 * a * (1 - a) * adv; } return pts; };
    const hit = q => { const i = q.findIndex(v => v[1] >= 0.9); return i < 0 ? `over ${T}` : i; };
    const go = () => { const v = run(false), n = run(true); p.set({ s: [{ n: "vanilla gradient", c: 0, p: v }, { n: "natural gradient", c: 1, p: n }] }); c.stat({ "start": fmt(10 ** e * 100, 2) + "%", "vanilla: updates to 90%": hit(v), "natural: updates to 90%": hit(n) }); if (e <= -3.99) { if (hit(n) <= 20) c.goal(0); if (typeof hit(v) === "string") c.goal(1); } };
    c.slider("Starting probability", -6, -0.31, 0.1, e, v => { e = v; go(); }, v => `${fmt(10 ** v * 100, v < -3 ? 4 : 2)}%`); c.slider("Step size η", 0.05, 2, 0.05, eta, v => { eta = v; go(); }, v => v.toFixed(2)); c.slider("Entropy bonus", 0, 1, 0.05, ent, v => { ent = v; go(); }, v => v.toFixed(2)); go();
  },
});
