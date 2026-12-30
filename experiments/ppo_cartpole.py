"""Chapter 5: A2C-style, multi-epoch unclipped, and PPO on a self-contained CartPole."""

import math
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from torch import nn

CONFIGS = {  # name: (epochs, clip or None)
    "one epoch": (1, None),
    "ten epochs, no clip": (10, None),
    "ten epochs, clipped (PPO)": (10, 0.2),
}
ENVS, STEPS, ITERS, GAMMA, LAM, LR = 16, 128, 60, 0.99, 0.95, 1e-3


class CartPole:
    """Vectorised CartPole with the standard constants and a 500-step limit."""

    def __init__(self, n: int, rng: np.random.Generator):
        self.n, self.rng = n, rng
        self.s, self.t = rng.uniform(-0.05, 0.05, (n, 4)), np.zeros(n, int)

    def step(self, a: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        x, xd, th, thd = self.s.T
        f = np.where(a == 1, 10.0, -10.0)
        c, s = np.cos(th), np.sin(th)
        tmp = (f + 0.05 * thd**2 * s) / 1.1
        tha = (9.8 * s - c * tmp) / (0.5 * (4 / 3 - 0.1 * c**2 / 1.1))
        xa = tmp - 0.05 * tha * c / 1.1
        self.s = np.stack([x + 0.02 * xd, xd + 0.02 * xa, th + 0.02 * thd, thd + 0.02 * tha], 1)
        self.t += 1
        dead = (np.abs(self.s[:, 0]) > 2.4) | (np.abs(self.s[:, 2]) > 12 * math.pi / 180)
        trunc = (self.t >= 500) & ~dead
        final = self.s.copy()
        done = dead | trunc
        self.s[done] = self.rng.uniform(-0.05, 0.05, (done.sum(), 4))
        self.t[done] = 0
        return final, dead, trunc, done


def run(job: tuple[str, int]) -> tuple[str, int, list[float], list[float]]:
    name, seed = job
    epochs, clip = CONFIGS[name]
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    env = CartPole(ENVS, np.random.default_rng(seed))
    mlp = lambda out: nn.Sequential(nn.Linear(4, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, out))
    pi, vf = mlp(2), mlp(1)
    opt = torch.optim.Adam([*pi.parameters(), *vf.parameters()], lr=LR)
    T = lambda z: torch.as_tensor(z, dtype=torch.float32)
    lens, cur, curve, kls = [20.0], np.zeros(ENVS), [], []
    for _ in range(ITERS):
        O, A, R, L, V, N, D = [], [], [], [], [], [], []
        for _ in range(STEPS):
            o = T(env.s)
            with torch.no_grad():
                d = torch.distributions.Categorical(logits=pi(o))
                a = d.sample()
                v = vf(o)[:, 0]
            final, dead, _, done = env.step(a.numpy())
            with torch.no_grad():
                nv = vf(T(final))[:, 0] * T(~dead)  # bootstrap through time-limit truncation
            cur += 1
            lens += cur[done].tolist()
            cur[done] = 0
            for buf, z in zip((O, A, R, L, V, N, D), (o, a, torch.ones(ENVS), d.log_prob(a), v, nv, T(done))):
                buf.append(z)
        O, A, R, L, V, N, D = map(torch.stack, (O, A, R, L, V, N, D))
        adv, g = torch.zeros_like(R), torch.zeros(ENVS)
        for t in reversed(range(STEPS)):
            g = R[t] + GAMMA * N[t] - V[t] + GAMMA * LAM * (1 - D[t]) * g
            adv[t] = g
        ret = adv + V
        O, A, L, adv, ret = O.flatten(0, 1), A.flatten(), L.flatten(), adv.flatten(), ret.flatten()
        for _ in range(epochs):
            for idx in torch.randperm(len(A)).split(256):
                lp = torch.distributions.Categorical(logits=pi(O[idx])).log_prob(A[idx])
                ad = (adv[idx] - adv[idx].mean()) / (adv[idx].std() + 1e-8)
                ratio = (lp - L[idx]).exp()
                obj = ratio * ad
                if clip:
                    obj = torch.min(obj, ratio.clamp(1 - clip, 1 + clip) * ad)
                loss = -obj.mean() + 0.5 * ((vf(O[idx])[:, 0] - ret[idx]) / 20).pow(2).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
        with torch.no_grad():
            lr = torch.distributions.Categorical(logits=pi(O)).log_prob(A) - L
            kls.append(((lr.exp() - 1) - lr).mean().item())
        curve.append(float(np.mean(lens[-30:])))
    return name, seed, curve, kls


if __name__ == "__main__":
    seeds = 8
    jobs = [(n, s) for n in CONFIGS for s in range(seeds)]
    with ProcessPoolExecutor(6) as ex:
        rows = list(ex.map(run, jobs))
    data = {"steps": np.arange(1, ITERS + 1) * ENVS * STEPS, "names": np.array(list(CONFIGS))}
    for i, n in enumerate(CONFIGS):
        data[f"ret_{i}"] = np.array([r[2] for r in rows if r[0] == n])
        data[f"kl_{i}"] = np.array([r[3] for r in rows if r[0] == n])
        c = data[f"ret_{i}"]
        print(n, "mean@20/40/60", c[:, [19, 39, 59]].mean(0).round(), "min final", c[:, -1].min().round(),
              "KL median/max", np.median(data[f"kl_{i}"]).round(4), data[f"kl_{i}"].max().round(3))
    out = Path(__file__).parent / "data"
    out.mkdir(exist_ok=True)
    np.savez(out / "ppo.npz", **data)
