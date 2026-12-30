"use strict";
/* A two-layer tanh network with manual gradients and Adam: enough for PPO and GRPO in the page. */

class MLP {
  constructor(sizes, rng, lastGain = 0.01) {
    [this.I, this.H, this.O] = sizes;
    const { I, H, O } = this;
    this.n = I * H + H + H * O + O;
    this.w = new Float64Array(this.n); this.g = new Float64Array(this.n);
    this.m = new Float64Array(this.n); this.v = new Float64Array(this.n); this.t = 0;
    for (let i = 0; i < I * H; i++) this.w[i] = rng.n() * Math.sqrt(2 / I) * 0.8;
    for (let i = 0; i < H * O; i++) this.w[I * H + H + i] = rng.n() * lastGain / Math.sqrt(H);
    this.h = new Float64Array(H); this.o = new Float64Array(O); this.gx = new Float64Array(I);
  }
  forward(x) {
    const { I, H, O, w, h, o } = this, b1 = I * H, w2 = b1 + H, b2 = w2 + H * O;
    for (let j = 0; j < H; j++) { let s = w[b1 + j]; for (let i = 0, k = j * I; i < I; i++) s += w[k + i] * x[i]; h[j] = Math.tanh(s); }
    for (let k = 0; k < O; k++) { let s = w[b2 + k]; for (let j = 0, q = w2 + k * H; j < H; j++) s += w[q + j] * h[j]; o[k] = s; }
    return o;
  }
  /* Accumulate gradients for output gradient `go`, for the last forward pass on x. */
  backward(x, go) {
    const { I, H, O, w, g, h, gx } = this, b1 = I * H, w2 = b1 + H, b2 = w2 + H * O;
    gx.fill(0);
    for (let k = 0; k < O; k++) { g[b2 + k] += go[k]; for (let j = 0, q = w2 + k * H; j < H; j++) g[q + j] += go[k] * h[j]; }
    for (let j = 0; j < H; j++) {
      let s = 0; for (let k = 0; k < O; k++) s += go[k] * w[w2 + k * H + j];
      s *= 1 - h[j] * h[j]; g[b1 + j] += s;
      for (let i = 0, q = j * I; i < I; i++) { g[q + i] += s * x[i]; gx[i] += s * w[q + i]; }
    }
  }
  step(lr, maxNorm = 0.5) { adam(this, lr, maxNorm); }
}
function adam(p, lr, maxNorm = Infinity) {
  let n = 0; for (const x of p.g) n += x * x; n = Math.sqrt(n);
  const c = n > maxNorm ? maxNorm / n : 1; p.t++;
  const a = lr * Math.sqrt(1 - 0.999 ** p.t) / (1 - 0.9 ** p.t);
  for (let i = 0; i < p.w.length; i++) { const g = p.g[i] * c; p.m[i] = 0.9 * p.m[i] + 0.1 * g; p.v[i] = 0.999 * p.v[i] + 0.001 * g * g; p.w[i] -= a * p.m[i] / (Math.sqrt(p.v[i]) + 1e-5); }
  p.g.fill(0);
}

/* ---------- PPO on CartPole ---------- */
class CartPolePPO {
  constructor(cfg, seed) {
    Object.assign(this, { N: 8, T: 128, gamma: 0.99, lam: 0.95, eps: 0.2, epochs: 10, lr: 3e-3, ent: 0, clip: true, norm: true, H: 32 }, cfg);
    const r = this.r = RNG(seed);
    this.pi = new MLP([4, this.H, 2], r, 0.01); this.vf = new MLP([4, this.H, 1], r, 1);
    this.env = range(this.N).map(() => this.reset()); this.len = new Int32Array(this.N); this.recent = []; this.steps = 0;
  }
  reset() { return Float64Array.from({ length: 4 }, () => (this.r.u() - 0.5) * 0.1); }
  static physics(s, a) {
    const f = a ? 10 : -10, c = Math.cos(s[2]), q = Math.sin(s[2]), t = (f + 0.05 * s[3] ** 2 * q) / 1.1;
    const th = (9.8 * q - c * t) / (0.5 * (4 / 3 - 0.1 * c * c / 1.1)), x = t - 0.05 * th * c / 1.1;
    s[0] += 0.02 * s[1]; s[1] += 0.02 * x; s[2] += 0.02 * s[3]; s[3] += 0.02 * th;
    return Math.abs(s[0]) > 2.4 || Math.abs(s[2]) > 0.2095;
  }
  obs(s) { return [s[0], s[1], s[2] * 5, s[3]]; }
  act(s, greedy = false) { const p = softmax(this.pi.forward(this.obs(s))); return greedy ? +(p[1] > p[0]) : +(this.r.u() < p[1]); }
  iterate() {
    const { N, T, r, pi, vf } = this, M = N * T;
    const X = new Array(M), A = new Uint8Array(M), LP = new Float64Array(M), V = new Float64Array(M), D = new Uint8Array(M), B = new Float64Array(M), adv = new Float64Array(M), R = new Float64Array(M), P = new Float64Array(M);
    for (let t = 0; t < T; t++) for (let e = 0; e < N; e++) {
      const i = t * N + e, x = this.obs(this.env[e]), p = softmax(pi.forward(x)), a = +(r.u() < p[1]);
      X[i] = x; A[i] = a; LP[i] = Math.log(p[a]); P[i] = p[1]; V[i] = vf.forward(x)[0];
      const dead = CartPolePPO.physics(this.env[e], a); this.len[e]++;
      const cut = !dead && this.len[e] >= 500;
      if (dead || cut) { D[i] = 1; B[i] = dead ? 0 : vf.forward(this.obs(this.env[e]))[0]; this.recent.push(this.len[e]); this.len[e] = 0; this.env[e] = this.reset(); }
      else if (t === T - 1) B[i] = vf.forward(this.obs(this.env[e]))[0];
    }
    for (let e = 0; e < N; e++) { // GAE; time limits bootstrap, real endings do not
      let g = 0;
      for (let t = T - 1; t >= 0; t--) {
        const i = t * N + e, last = t === T - 1, next = D[i] || last ? B[i] : V[i + N];
        g = 0.1 + this.gamma * next - V[i] + (D[i] ? 0 : this.gamma * this.lam * (last ? 0 : g)); adv[i] = g; R[i] = g + V[i];
      }
    }
    const ev = 1 - std(R.map((x, i) => x - V[i])) ** 2 / (std(R) ** 2 + 1e-9);
    const go = [0, 0];
    for (let ep = 0; ep < this.epochs; ep++) {
      const idx = r.shuffle(range(M));
      for (let b = 0; b < M; b += 256) {
        const mb = idx.slice(b, b + 256), a = mb.map(i => adv[i]), m = mean(a), sd = std(a) + 1e-8;
        for (const i of mb) {
          const ad = this.norm ? (adv[i] - m) / sd : adv[i], p = softmax(pi.forward(X[i])), lp = Math.log(p[A[i]] + 1e-12), ratio = Math.exp(lp - LP[i]);
          const off = this.clip && (ad > 0 ? ratio > 1 + this.eps : ratio < 1 - this.eps);
          const c = off ? 0 : -ad * ratio / mb.length, H = -(p[0] * Math.log(p[0] + 1e-12) + p[1] * Math.log(p[1] + 1e-12));
          for (let k = 0; k < 2; k++) go[k] = c * ((k === A[i]) - p[k]) + this.ent * p[k] * (Math.log(p[k] + 1e-12) + H) / mb.length;
          pi.backward(X[i], go);
          const v = vf.forward(X[i])[0]; vf.backward(X[i], [(v - R[i]) / mb.length]);
        }
        pi.step(this.lr); vf.step(this.lr);
      }
    }
    let kl = 0, cf = 0, H = 0; this.steps += M;
    for (let i = 0; i < M; i++) {
      const p = softmax(pi.forward(X[i])), q1 = clamp(P[i], 1e-9, 1 - 1e-9), p1 = clamp(p[1], 1e-9, 1 - 1e-9);
      kl += q1 * Math.log(q1 / p1) + (1 - q1) * Math.log((1 - q1) / (1 - p1)); H -= p1 * Math.log(p1) + (1 - p1) * Math.log(1 - p1);
      cf += Math.abs((A[i] ? p1 : 1 - p1) / Math.exp(LP[i]) - 1) > this.eps;
    }
    this.recent = this.recent.slice(-20);
    return { steps: this.steps, len: this.recent.length ? mean(this.recent) : 20, kl: kl / M, cf: cf / M, ev, H: H / M };
  }
}

/* ---------- GRPO on "emit six digits that add up to the target" ---------- */
class DigitsGRPO {
  constructor(cfg, seed) {
    Object.assign(this, { G: 8, baseline: true, epsHi: 0.2, epsLo: 0.2, dynamic: false, lr: 4e-3, batch: 256 }, cfg);
    const r = this.r = RNG(seed), E = this.E = 16;
    const table = n => { const p = { w: Float64Array.from({ length: n * E }, () => r.n()), t: 0 }; p.g = new Float64Array(n * E); p.m = new Float64Array(n * E); p.v = new Float64Array(n * E); return p; };
    this.tab = [table(16), table(43), table(6)]; this.net = new MLP([3 * E, 40, 8], r, 0.3); this.x = new Float64Array(3 * E);
    this.rate = new Float64Array(12).fill(0.05); this.step = 0;
  }
  input(q, s, t) { const { E, x, tab } = this; [q, s, t].forEach((k, j) => { for (let i = 0; i < E; i++) x[j * E + i] = tab[j].w[k * E + i]; }); return x; }
  answer(q) { const S = [], A = [], L = []; let s = 0, H = 0; for (let t = 0; t < 6; t++) { const p = softmax(this.net.forward(this.input(q, s, t))), a = this.r.pick(p); S.push(s); A.push(a); L.push(Math.log(p[a])); for (const z of p) H -= z * Math.log(z + 1e-12); s += a; } return { q, S, A, L, r: +(s === q), H: H / 6 }; }
  iterate() {
    const groups = Math.round(this.batch / this.G), kept = []; let seen = [], dead = 0, tries = 0;
    while (kept.length < groups && tries < groups * 4) {
      tries++;
      const q = 3 + this.r.int(12), g = range(this.G).map(() => this.answer(q)), m = mean(g.map(a => a.r));
      this.rate[q - 3] += 0.1 * (m - this.rate[q - 3]); if (seen.length < this.batch) { seen.push(...g); if (m === 0 || m === 1) dead++; }
      if (this.dynamic && (m === 0 || m === 1)) continue;
      const s = Math.sqrt(m * (1 - m)); g.forEach(a => { a.adv = this.baseline ? (a.r - m) / (s + 1e-6) : a.r; }); kept.push(g);
      if (!this.dynamic && kept.length === groups) break;
    }
    const all = kept.flat();
    if (!this.baseline && all.length) { const s = std(all.map(a => a.r)) + 1e-6; all.forEach(a => { a.adv = s > 1e-5 ? a.r / s : 0; }); }
    const n = this.batch * 6, go = new Float64Array(8), { E } = this;
    if (all.some(a => a.adv)) for (let ep = 0; ep < 4; ep++) {
      for (const a of all) if (a.adv) for (let t = 0; t < 6; t++) {
        const x = this.input(a.q, a.S[t], t), p = softmax(this.net.forward(x)), ratio = p[a.A[t]] / Math.exp(a.L[t]);
        if (a.adv > 0 ? ratio > 1 + this.epsHi : ratio < 1 - this.epsLo) continue;
        for (let k = 0; k < 8; k++) go[k] = -a.adv * ratio / n * ((k === a.A[t]) - p[k]);
        this.net.backward(x, go);
        [a.q, a.S[t], t].forEach((k, j) => { for (let i = 0; i < E; i++) this.tab[j].g[k * E + i] += this.net.gx[j * E + i]; });
      }
      this.net.step(this.lr, Infinity); this.tab.forEach(p => adam(p, this.lr));
    }
    this.step++;
    return { step: this.step, acc: mean(seen.map(a => a.r)), H: mean(seen.map(a => a.H)), dead: dead / Math.max(1, seen.length / this.G) };
  }
}
