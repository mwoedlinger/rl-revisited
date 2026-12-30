"""Chapters 11-13: toy reward over-optimisation, DPO drift, and GRPO on a verifiable task."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from torch import nn


def overopt(draws: int = 200, n: int = 4000) -> dict[str, np.ndarray]:
    """Exact KL-regularised optimum pi ~ ref*exp(proxy/beta) under a heavy-tailed proxy error."""
    betas = np.geomspace(20, 0.05, 50)
    kl, proxy, gold = (np.zeros((draws, len(betas))) for _ in range(3))
    for d in range(draws):
        rng = np.random.default_rng(d)
        g = rng.normal(size=n)
        r = g + 0.6 * rng.standard_t(3, size=n)
        for i, b in enumerate(betas):
            z = r / b
            p = np.exp(z - z.max())
            p /= p.sum()
            kl[d, i] = (p * np.log(np.maximum(p * n, 1e-300))).sum()
            proxy[d, i], gold[d, i] = p @ r, p @ g
    return {"oo_kl": kl.mean(0), "oo_proxy": proxy.mean(0), "oo_gold": gold.mean(0)}


def dpo(steps: int = 400, V: int = 300, d: int = 24) -> dict[str, np.ndarray]:
    """DPO on a softmax-linear policy; chosen/rejected responses share most features."""
    torch.manual_seed(0)
    out = {}
    for name, sim in (("similar", 0.95), ("distinct", 0.0)):
        X = torch.randn(V, d)
        for i in range(10):
            X[2 * i + 1] = sim * X[2 * i] + (1 - sim**2) ** 0.5 * X[2 * i + 1]
        w0 = torch.randn(d) * 0.3
        ref = torch.log_softmax(X @ w0, 0)
        w = w0.clone().requires_grad_()
        opt = torch.optim.SGD([w], lr=0.1)
        c, r, hist = torch.arange(0, 20, 2), torch.arange(1, 20, 2), []
        for _ in range(steps):
            lp = torch.log_softmax(X @ w, 0)
            margin = (lp[c] - ref[c]) - (lp[r] - ref[r])
            hist.append([(lp[c] - ref[c]).mean().item(), (lp[r] - ref[r]).mean().item()])
            loss = -nn.functional.logsigmoid(1.0 * margin).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        out[f"dpo_{name}"] = np.array(hist)
    return out


VOC, LEN, TARGETS = 8, 6, 12  # emit 6 digits in 0..7; verifier checks the sum
MAXS = (VOC - 1) * LEN + 1


def grpo_run(job: tuple[str, int, int]) -> tuple[str, int, list[float], list[float]]:
    """Clipped policy gradient on a digits-that-sum-to-target task, 256 samples per step."""
    mode, G, seed = job
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    targets = torch.arange(3, 3 + TARGETS)  # hard under a uniform policy: small sums are rare
    emb_t, emb_s, emb_p = nn.Embedding(64, 32), nn.Embedding(MAXS, 32), nn.Embedding(LEN, 32)
    net = nn.Sequential(nn.Linear(96, 64), nn.Tanh(), nn.Linear(64, VOC))
    params = [p for m in (emb_t, emb_s, emb_p, net) for p in m.parameters()]
    opt = torch.optim.Adam(params, lr=2e-3)

    def logits(tg, sums, pos):
        return net(torch.cat([emb_t(tg), emb_s(sums), emb_p(pos)], -1))

    acc, ent = [], []
    for _ in range(250):
        q = targets[torch.randint(TARGETS, (256 // G,))].repeat_interleave(G)
        with torch.no_grad():
            s, S, A, L, H = torch.zeros(256, dtype=torch.long), [], [], [], []
            for t in range(LEN):
                dist = torch.distributions.Categorical(logits=logits(q, s, torch.full_like(s, t)))
                a = dist.sample()
                S.append(s); A.append(a); L.append(dist.log_prob(a)); H.append(dist.entropy())
                s = s + a
            r = (s == q).float()
        acc.append(r.mean().item())
        ent.append(torch.stack(H).mean().item())
        if mode == "group":
            g = r.view(-1, G)
            adv = ((g - g.mean(1, keepdim=True)) / (g.std(1, unbiased=False, keepdim=True) + 1e-6)).flatten()
        else:  # raw reward, scaled to a comparable size, no baseline
            adv = r / (r.std() + 1e-6)
        S, A, L = torch.stack(S), torch.stack(A), torch.stack(L)
        pos = torch.arange(LEN)[:, None].expand_as(S)
        for _ in range(4):
            lp = torch.distributions.Categorical(logits=logits(q.expand_as(S), S, pos)).log_prob(A)
            ratio = (lp - L).exp()
            loss = -torch.min(ratio * adv, ratio.clamp(0.8, 1.2) * adv).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    return mode, G, acc, ent


if __name__ == "__main__":
    out = Path(__file__).parent / "data"
    out.mkdir(exist_ok=True)
    data = overopt() | dpo()
    i = data["oo_gold"].argmax()
    print("overopt: peak gold", data["oo_gold"][i], "at KL", data["oo_kl"][i], "end", data["oo_gold"][-1], data["oo_kl"][-1])
    print("dpo end", data["dpo_similar"][-1], data["dpo_distinct"][-1])
    confs = [("group", 2), ("group", 8), ("group", 32), ("raw", 8)]
    with ProcessPoolExecutor(5) as ex:
        rows = list(ex.map(grpo_run, [(m, G, s) for m, G in confs for s in range(6)]))
    for m, G in confs:
        a = np.array([r[2] for r in rows if r[:2] == (m, G)])
        e = np.array([r[3] for r in rows if r[:2] == (m, G)])
        data[f"grpo_{m}{G}"], data[f"ent_{m}{G}"] = a, e
        print(m, G, "acc@50/125/250", a[:, [49, 124, 249]].mean(0).round(3), "ent", e[:, -1].mean().round(3))
    np.savez(out / "lm.npz", **data)
