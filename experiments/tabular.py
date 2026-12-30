"""Tabular experiments for chapters 2, 3, 4 and 8. Writes data/tabular.npz."""

from pathlib import Path

import numpy as np

OUT = Path(__file__).parent / "data"


def grid_values(gamma: float = 0.95) -> dict[str, np.ndarray]:
    """Value-iteration sweeps on an 8x8 maze (reward 1 on entering the goal)."""
    walls = {(1, 1), (1, 2), (1, 3), (2, 3), (3, 3), (4, 5), (5, 5), (6, 5), (6, 4), (3, 6)}
    goal, n = (0, 7), 8
    v = np.zeros((n, n))
    snaps = {}
    for k in range(1, 61):
        new = np.zeros_like(v)
        for r in range(n):
            for c in range(n):
                if (r, c) in walls or (r, c) == goal:
                    continue
                q = []
                for dr, dc in ((0, 1), (1, 0), (0, -1), (-1, 0)):
                    s2 = (r + dr, c + dc)
                    if not (0 <= s2[0] < n and 0 <= s2[1] < n) or s2 in walls:
                        s2 = (r, c)
                    q.append(1.0 if s2 == goal else gamma * v[s2])
                new[r, c] = max(q)
        v = new
        if k in (2, 6, 60):
            snap = v.copy()
            for w in walls:
                snap[w] = np.nan
            snap[goal] = 1.0
            snaps[f"grid_{k}"] = snap
    return snaps


def nstep_walk(reps: int = 60) -> dict[str, np.ndarray]:
    """19-state random walk: RMS error (first 10 episodes) of n-step TD vs step size."""
    n_states, episodes = 19, 10
    true = np.arange(-18, 20, 2) / 20.0
    ns, alphas = [1, 2, 4, 8, 16, 512], np.linspace(0.02, 1.0, 22)
    err = np.zeros((len(ns), len(alphas)))
    for rep in range(reps):
        rng = np.random.default_rng(rep)
        walks = []
        for _ in range(episodes):
            s, path = 9, [9]
            while 0 <= s < n_states:
                s += 1 if rng.random() < 0.5 else -1
                path.append(s)
            walks.append(path)
        for i, n in enumerate(ns):
            v = np.zeros((len(alphas), n_states))  # all step sizes at once
            for path in walks:
                T = len(path) - 1
                final = 1.0 if path[-1] == n_states else -1.0
                for t in range(T):
                    target = final if t + n >= T else v[:, path[t + n]]
                    # S_t is updated only after S_0..S_{t-1}, so this sweep is exactly
                    # the online n-step TD update order.
                    v[:, path[t]] += alphas * (target - v[:, path[t]])
                err[i] += np.sqrt(((v - true) ** 2).mean(1)) / episodes
    return {"walk_err": err / reps, "walk_ns": np.array(ns), "walk_alphas": alphas}


def cliff(runs: int = 60, episodes: int = 400) -> dict[str, np.ndarray]:
    """Cliff walking: online return of SARSA vs Q-learning with epsilon = 0.1."""
    H, W, eps, alpha = 4, 12, 0.1, 0.5
    out = {}
    for name in ("sarsa", "q"):
        total = np.zeros(episodes)
        for run in range(runs):
            rng = np.random.default_rng(run)
            Q = np.zeros((H, W, 4))

            def act(s):
                if rng.random() < eps:
                    return int(rng.integers(4))
                q = Q[s]
                return int(rng.choice(np.flatnonzero(q == q.max())))

            for ep in range(episodes):
                s, a, ret = (3, 0), None, 0
                a = act(s)
                while s != (3, 11):
                    dr, dc = ((-1, 0), (0, 1), (1, 0), (0, -1))[a]
                    s2 = (min(max(s[0] + dr, 0), H - 1), min(max(s[1] + dc, 0), W - 1))
                    r = -1
                    if s2[0] == 3 and 0 < s2[1] < 11:
                        s2, r = (3, 0), -100
                    a2 = act(s2)
                    boot = 0 if s2 == (3, 11) else (Q[s2][a2] if name == "sarsa" else Q[s2].max())
                    Q[s][a] += alpha * (r + boot - Q[s][a])
                    s, a, ret = s2, a2, ret + r
                total[ep] += ret
        out[f"cliff_{name}"] = total / runs
    return out


def max_bias() -> dict[str, np.ndarray]:
    """E[max of noisy Q] vs double estimator when all true action values are 0."""
    rng = np.random.default_rng(0)
    ks = np.array([1, 2, 4, 8, 16, 32, 64])
    single, double = [], []
    for k in ks:
        a, b = rng.normal(size=(2, 40000, k))
        single.append(a.max(1).mean())
        double.append(b[np.arange(40000), a.argmax(1)].mean())
    return {"mb_k": ks, "mb_single": np.array(single), "mb_double": np.array(double)}


def baird(steps: int = 600, alpha: float = 0.01, gamma: float = 0.99) -> dict[str, np.ndarray]:
    """Baird's counterexample: expected semi-gradient updates, off- vs on-policy weighting."""
    X = np.zeros((7, 8))
    for i in range(6):
        X[i, i], X[i, 7] = 2, 1
    X[6, 6], X[6, 7] = 1, 2
    P = np.zeros((7, 7))
    P[:, 6] = 1.0  # target policy always jumps to state 7
    res = {}
    for name, d in (("off", np.full(7, 1 / 7)), ("on", np.eye(7)[6])):
        w = np.array([1, 1, 1, 1, 1, 1, 10, 1.0])
        norms = []
        for _ in range(steps):
            delta = gamma * P @ X @ w - X @ w
            w = w + alpha * 7 * (d * delta) @ X
            norms.append(np.sqrt(((X @ w) ** 2 * d).sum()))
        res[f"baird_{name}"] = np.array(norms)
    return res


def gae_tradeoff(n: int = 20000, critics: int = 400, gamma: float = 0.99) -> dict[str, np.ndarray]:
    """GAE(lambda) estimate of A(s, right) - A(s, left): exact critic bias, sampled std.

    The difference between actions is what drives the policy gradient; a state-dependent
    offset cancels in it, so lambda = 1 is unbiased for any critic.
    """
    rng = np.random.default_rng(1)
    S, start = 21, 10  # chain 0..20, terminal at both ends, reward 1 at the right end
    P = np.zeros((S, S))
    for i in range(1, S - 1):
        P[i, i - 1] = P[i, i + 1] = 0.5
    rbar = P[:, S - 1].copy()
    V = np.linalg.solve(np.eye(S) - gamma * P, rbar)
    noise = rng.normal(0, 0.12, (critics, S))
    noise[:, [0, -1]] = 0
    lams = np.array([0, 0.3, 0.6, 0.8, 0.9, 0.95, 0.98, 1.0])

    def mean_gap(Vh: np.ndarray, lam: float) -> float:
        tail = np.linalg.solve(np.eye(S) - gamma * lam * P, rbar + gamma * P @ Vh - Vh)
        q = gamma * (Vh + lam * tail)
        return q[start + 1] - q[start - 1]

    true = gamma * (V[start + 1] - V[start - 1])
    bias = np.array([[mean_gap(V + e, lam) - true for e in noise] for lam in lams])

    Vh, est = V + noise[0], {}
    for first in (1, -1):
        s, alive = np.full(n, start), np.ones(n, bool)
        g = np.zeros((len(lams), n))
        t = 0
        while alive.any():
            step = np.full(n, first) if t == 0 else rng.choice([-1, 1], n)
            s2 = np.where(alive, s + step, s)
            r = ((s2 == S - 1) & alive).astype(float)
            g += (gamma * lams[:, None]) ** t * np.where(alive, r + gamma * Vh[s2] - Vh[s], 0.0)
            alive &= (s2 != 0) & (s2 != S - 1)
            s, t = s2, t + 1
        est[first] = g
    return {"gae_lam": lams, "gae_bias": np.sqrt((bias**2).mean(1)),
            "gae_std": (est[1] - est[-1]).std(1), "gae_true": np.array(true)}


def pg_variance() -> dict[str, np.ndarray]:
    """Bandit policy gradient: spread of single-sample estimates vs constant baseline."""
    rng = np.random.default_rng(2)
    q = np.array([10.0, 11.0, 12.0])
    p = np.ones(3) / 3
    bs = np.linspace(0, 22, 45)
    a = rng.choice(3, 40000, p=p)
    r = q[a] + rng.normal(size=a.size)
    score = np.eye(3)[a] - p
    std, mean = [], []
    for b in bs:
        g = (r - b)[:, None] * score
        std.append(np.sqrt(g.var(0).sum()))
        mean.append(g[:, 2].mean())
    return {"pg_b": bs, "pg_std": np.array(std), "pg_mean": np.array(mean)}


def deep_sea(reps: int = 20) -> dict[str, np.ndarray]:
    """Episodes until the first reward on an N-step 'deep sea' chain: dithering vs optimism."""
    Ns_r, Ns_o = np.arange(3, 14), np.arange(3, 31, 3)
    rand, opt = [], []
    for N in Ns_r:
        rng = np.random.default_rng(N)
        rand.append(rng.geometric(0.5 ** N, 4000).mean())  # uniform until reward is ever seen
    for N in Ns_o:
        eps_needed = []
        for rep in range(reps):
            rng = np.random.default_rng(rep)
            good = rng.integers(2, size=(N, N))
            Q, cnt = np.full((N, N, 2), 1.0), np.zeros((N, N, 2))
            for ep in range(1, 20000):
                c, found, traj = 0, False, []
                for h in range(N):
                    q = Q[h, c]
                    a = int(rng.choice(np.flatnonzero(q == q.max())))
                    right = a == good[h, c]
                    c2 = min(c + 1, N - 1) if right else max(c - 1, 0)
                    found = h == N - 1 and right and c == N - 1
                    traj.append((h, c, a, c2, float(found)))
                    c = c2
                if found:
                    break
                for h, c0, a, c2, r in reversed(traj):  # deterministic: full backup
                    Q[h, c0, a] = r + (Q[h + 1, c2].max() if h + 1 < N else 0.0)
            eps_needed.append(ep)
        opt.append(np.mean(eps_needed))
    return {"ds_nr": Ns_r, "ds_rand": np.array(rand), "ds_no": Ns_o, "ds_opt": np.array(opt)}


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    res: dict[str, np.ndarray] = {}
    for fn in (grid_values, nstep_walk, cliff, max_bias, baird, gae_tradeoff, pg_variance, deep_sea):
        res |= fn()
        print("done", fn.__name__, flush=True)
    np.savez(OUT / "tabular.npz", **res)
    for k in ("gae_true", "mb_single", "mb_double", "gae_bias", "gae_std", "ds_rand", "ds_opt"):
        print(k, np.round(res[k], 3).tolist())
    print("cliff last100", res["cliff_sarsa"][-100:].mean(), res["cliff_q"][-100:].mean())
    print("baird", res["baird_off"][[0, -1]], res["baird_on"][[0, -1]])
    i = res["pg_std"].argmin()
    print("pg", res["pg_std"][0], res["pg_std"][i], res["pg_b"][i], res["pg_mean"][[0, i]])
