"""Figures. Curves come from experiments/*.py via experiments/data/*.npz."""

import sys
from pathlib import Path

sys.path.insert(0, "/Users/matthias/.claude/skills/educational-book/toolchain")

import matplotlib.pyplot as plt
import numpy as np
from figlib import FILL, INK, LIGHT, MID, FigureBase, finish, grid

DATA = Path(__file__).parent / "experiments" / "data"
STY = [dict(color=INK, ls="-", lw=2), dict(color=MID, ls="--", lw=2), dict(color=LIGHT, ls="-.", lw=2),
       dict(color=INK, ls=":", lw=2)]


def box(ax, x, y, text, w=2.0, h=0.7, fc="white", fs=10, bold=False):
    ax.add_patch(plt.Rectangle((x - w / 2, y - h / 2), w, h, fc=fc, ec=INK, lw=1.2, zorder=2))
    ax.text(x, y, text, ha="center", va="center", fontsize=fs, zorder=3, weight="bold" if bold else "normal")


def arrow(ax, a, b, text="", ls="-", off=(0, 0.12), rad=0.0):
    ax.annotate("", b, a, zorder=1, arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.3, ls=ls,
                                                     connectionstyle=f"arc3,rad={rad}"))
    if text:
        ax.text((a[0] + b[0]) / 2 + off[0], (a[1] + b[1]) / 2 + off[1], text, ha="center", fontsize=9)


def canvas(w, h, xlim, ylim):
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set_xlim(*xlim), ax.set_ylim(*ylim), ax.axis("off")
    return fig, ax


def smooth(y, k=9):
    pad = np.pad(y, (k // 2, k // 2), mode="edge")
    return np.convolve(pad, np.ones(k) / k, "valid")


class Figures(FigureBase):
    def build_all(self) -> dict[str, str]:
        self.t, self.p, self.g, self.l = (np.load(DATA / f"{n}.npz") for n in ("tabular", "ppo", "games", "lm"))
        for f in ("method_map", "value_iteration", "nstep", "cliff", "maxbias", "baird", "pg_variance",
                  "gae", "ppo_clip", "ppo_curves", "maxent", "mcts_phases", "mcts_strength", "deep_sea",
                  "rps", "league", "game_flow", "rlhf_pipeline", "overopt", "dpo_drift", "grpo_curves",
                  "ratio_length", "passk", "kl_direction"):
            getattr(self, f)()
        return self.registry

    def method_map(self):
        fig, ax = canvas(7, 4.7, (0, 10), (0, 6.6))
        box(ax, 5, 6.1, "Is there a usable model or simulator state?", 5.6, fc=FILL)
        box(ax, 1.9, 4.6, "Plan with it", 2.6, bold=True)
        box(ax, 6.6, 4.6, "Learn from samples", 3.0, bold=True)
        box(ax, 1.9, 2.9, "DP, MCTS, AlphaZero\nLearned: MuZero, Dreamer", 3.6, 1.1, fs=9)
        box(ax, 5.1, 2.9, "Value-based\nQ-learning, DQN, PQN", 2.5, 1.1, fs=9)
        box(ax, 8.4, 2.9, "Policy-based\nREINFORCE, PPO, GRPO", 2.9, 1.1, fs=9)
        box(ax, 6.7, 1.0, "Actor-critic\nA2C, PPO, SAC, TD3", 3.4, 1.0, fs=9, fc=FILL)
        arrow(ax, (4, 5.75), (2.2, 4.95), "yes", off=(-0.3, 0.1))
        arrow(ax, (6, 5.75), (6.5, 4.95), "no", off=(0.35, 0))
        arrow(ax, (1.9, 4.25), (1.9, 3.45))
        arrow(ax, (6.2, 4.25), (5.2, 3.45))
        arrow(ax, (7.1, 4.25), (8.2, 3.45))
        arrow(ax, (5.3, 2.35), (6.2, 1.5))
        arrow(ax, (8.2, 2.35), (7.3, 1.5))
        finish(fig, self.path("method_map"))

    def value_iteration(self):
        fig, axes = plt.subplots(1, 3, figsize=(7.5, 2.9))
        cm = plt.get_cmap("Greys").copy()
        cm.set_bad("black")
        for ax, k in zip(axes, (2, 6, 60)):
            v = self.t[f"grid_{k}"]
            ax.imshow(np.ma.masked_invalid(v), cmap=cm, vmin=0, vmax=1.6)
            for r in range(8):
                for c in range(8):
                    if np.isfinite(v[r, c]) and v[r, c] > 0 and (r, c) != (0, 7):
                        ax.text(c, r, f"{v[r, c]:.2f}"[1:] if v[r, c] < 1 else "1", ha="center", va="center", fontsize=6.5)
            ax.text(7, 0, "G", ha="center", va="center", weight="bold")
            ax.set_title(f"sweep {k}" if k < 60 else "converged", fontsize=11)
            ax.set_xticks([]), ax.set_yticks([])
        finish(fig, self.path("value_iteration"))

    def nstep(self):
        fig, ax = plt.subplots(figsize=(6.4, 3.6))
        for n, e, s in zip(self.t["walk_ns"], self.t["walk_err"], [*STY, dict(color=MID, ls="-", lw=1), dict(color=LIGHT, ls="-", lw=3)]):
            lab = {1: "n=1 (TD)", 512: "n=512 (Monte Carlo)"}.get(int(n), f"n={n}")
            ax.plot(self.t["walk_alphas"], e, label=lab, **s)
        ax.set_ylim(0.24, 0.72), ax.set_xlabel(r"step size $\alpha$"), ax.set_ylabel("RMS value error")
        ax.legend(frameon=False, fontsize=8.5, ncol=2, loc="upper center"), grid(ax)
        finish(fig, self.path("nstep"))

    def cliff(self):
        fig, ax = plt.subplots(figsize=(6.4, 3.2))
        ax.plot(smooth(self.t["cliff_sarsa"], 15), label="SARSA", **STY[0])
        ax.plot(smooth(self.t["cliff_q"], 15), label="Q-learning", **STY[1])
        ax.set_ylim(-110, 0), ax.set_xlabel("episode"), ax.set_ylabel("return while learning")
        ax.legend(frameon=False), grid(ax)
        finish(fig, self.path("cliff"))

    def maxbias(self):
        fig, ax = plt.subplots(figsize=(6, 3.1))
        ax.plot(self.t["mb_k"], self.t["mb_single"], marker="o", label="max of one noisy estimate", **STY[0])
        ax.plot(self.t["mb_k"], self.t["mb_double"], marker="s", label="double estimator", **STY[1])
        ax.set_xscale("log", base=2), ax.set_xticks(self.t["mb_k"], [str(k) for k in self.t["mb_k"]])
        ax.set_xlabel("number of actions (all with true value 0)"), ax.set_ylabel("estimated max value")
        ax.legend(frameon=False), grid(ax)
        finish(fig, self.path("maxbias"))

    def baird(self):
        fig, ax = plt.subplots(figsize=(6, 3.1))
        ax.semilogy(self.t["baird_off"], label="off-policy state weighting", **STY[0])
        ax.semilogy(self.t["baird_on"], label="on-policy state weighting", **STY[1])
        ax.set_xlabel("update"), ax.set_ylabel("value error (log scale)")
        ax.legend(frameon=False), grid(ax)
        finish(fig, self.path("baird"))

    def pg_variance(self):
        fig, ax = plt.subplots(figsize=(6, 3.1))
        ax.plot(self.t["pg_b"], self.t["pg_std"], label="std of the gradient estimate", **STY[0])
        ax.plot(self.t["pg_b"], self.t["pg_mean"], label="mean gradient, best action", **STY[1])
        ax.axvline(11, color=LIGHT, lw=1), ax.text(11.3, 4.6, "average\nreward", fontsize=9)
        ax.set_xlabel("baseline b"), ax.legend(frameon=False, fontsize=9, loc="upper center"), grid(ax)
        ax.set_ylim(-0.3, 12)
        finish(fig, self.path("pg_variance"))

    def gae(self):
        fig, ax = plt.subplots(figsize=(6, 3.2))
        x = np.arange(len(self.t["gae_lam"]))
        ax.plot(x, self.t["gae_bias"], marker="o", label="bias (from the critic)", **STY[0])
        ax.plot(x, self.t["gae_std"], marker="s", label="standard deviation (from sampling)", **STY[1])
        ax.set_xticks(x, [f"{v:g}" for v in self.t["gae_lam"]])
        ax.set_xlabel(r"GAE parameter $\lambda$"), ax.set_ylabel("error"), ax.legend(frameon=False), grid(ax)
        finish(fig, self.path("gae"))

    def ppo_clip(self):
        r, e = np.linspace(0.5, 1.5, 200), 0.2
        fig, axes = plt.subplots(1, 2, figsize=(7, 3), sharey=False)
        for ax, A in zip(axes, (1, -1)):
            ax.plot(r, r * A, label="unclipped", **STY[1])
            ax.plot(r, np.minimum(r * A, np.clip(r, 1 - e, 1 + e) * A), label="PPO objective", **STY[0])
            ax.axvline(1, color=LIGHT, lw=0.8), ax.plot(1, A, "o", color=INK)
            ax.set_title("good action (A > 0)" if A > 0 else "bad action (A < 0)", fontsize=11)
            ax.set_xlabel("probability ratio r"), grid(ax)
        axes[0].set_ylabel("contribution to objective"), axes[0].legend(frameon=False, fontsize=9)
        finish(fig, self.path("ppo_clip"))

    def ppo_curves(self):
        fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.4))
        x = self.p["steps"] / 1000
        for i, n in enumerate(self.p["names"]):
            R, K = self.p[f"ret_{i}"], self.p[f"kl_{i}"]
            axes[0].plot(x, R.mean(0), label=str(n), **STY[(1, 3, 0)[i]])
            axes[0].fill_between(x, R.min(0), R.max(0), color=(FILL, "none", LIGHT)[i], alpha=0.35, lw=0)
            axes[1].semilogy(x, np.maximum(np.median(K, 0), 1e-5), **STY[(1, 3, 0)[i]])
        axes[0].set_ylabel("episode length (max 500)"), axes[1].set_ylabel("KL per iteration (median)")
        for ax in axes:
            ax.set_xlabel("thousand environment steps"), grid(ax)
        fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, fontsize=9, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.07))
        finish(fig, self.path("ppo_curves"))

    def maxent(self):
        a = np.linspace(-3, 3, 400)
        q = 1.0 * np.exp(-((a + 1.3) ** 2) / 0.25) + 0.9 * np.exp(-((a - 1.2) ** 2) / 0.5)
        fig, ax = plt.subplots(figsize=(6.4, 3.1))
        ax.fill_between(a, 0, q, color=FILL, alpha=0.6, label="Q(a)")
        for al, s in zip((1.0, 0.25, 0.05), (STY[2], STY[1], STY[0])):
            p = np.exp(q / al)
            ax.plot(a, p / (p.sum() * (a[1] - a[0])), label=rf"policy, $\alpha$={al:g}", **s)
        ax.set_xlabel("action a"), ax.set_ylabel("density / value"), ax.legend(frameon=False, fontsize=9), grid(ax)
        finish(fig, self.path("maxent"))

    def mcts_phases(self):
        fig, axes = plt.subplots(1, 4, figsize=(8, 2.7))
        P = {0: (2, 3), 1: (1, 2), 2: (3, 2), 3: (0.4, 1), 4: (1.6, 1)}
        E = [(0, 1), (0, 2), (1, 3), (1, 4)]
        for i, (ax, title) in enumerate(zip(axes, ("1 Select", "2 Expand", "3 Evaluate", "4 Back up"))):
            ax.set_xlim(-0.3, 3.7), ax.set_ylim(-1.6, 3.5), ax.axis("off"), ax.set_title(title, fontsize=11)
            hot = {(0, 1), (1, 4)}
            nodes = dict(P)
            edges = list(E)
            if i:
                nodes[5] = (1.6, 0)
                edges.append((4, 5))
            for a, b in edges:
                on = (a, b) in hot and i in (0, 3) or (a, b) == (4, 5) and i in (1, 3)
                ax.plot(*zip(nodes[a], nodes[b]), color=INK if on else LIGHT, lw=3 if on else 1.2, zorder=1)
            for k, (x, y) in nodes.items():
                ax.scatter(x, y, s=190, color=INK if k == 5 and i in (1, 2) else "white", edgecolor=INK, zorder=2)
            if i == 2:
                ax.annotate("", (1.6, -0.95), (1.6, -0.25), arrowprops=dict(arrowstyle="-|>", ls="--", color=INK))
                ax.text(1.6, -1.45, "rollout or value net", ha="center", fontsize=8.5)
            if i == 3:
                ax.annotate("", (2.35, 2.75), (2.15, 0.1), arrowprops=dict(arrowstyle="-|>", color=MID, lw=1.6, connectionstyle="arc3,rad=0.25"))
                ax.text(2.75, 0.7, "result", fontsize=9)
        finish(fig, self.path("mcts_phases"))

    def mcts_strength(self):
        s, l, n = self.g["sims"], self.g["loss"], int(self.g["games"])
        fig, ax = plt.subplots(figsize=(6, 3.1))
        ax.errorbar(s, 100 * l, 196 * np.sqrt(l * (1 - l) / n), marker="o", capsize=3, **STY[0])
        ax.set_xscale("log"), ax.set_xticks(s, [str(k) for k in s]), ax.minorticks_off(), ax.set_ylim(-2, 100)
        ax.set_xlabel("simulations per move"), ax.set_ylabel("games lost to perfect play (%)"), grid(ax)
        finish(fig, self.path("mcts_strength"))

    def deep_sea(self):
        fig, ax = plt.subplots(figsize=(6, 3.2))
        ax.semilogy(self.t["ds_nr"], self.t["ds_rand"], marker="o", label="random dithering", **STY[0])
        ax.semilogy(self.t["ds_no"], self.t["ds_opt"], marker="s", label="optimistic values", **STY[1])
        ax.set_xlabel("chain length N"), ax.set_ylabel("episodes to first reward"), ax.legend(frameon=False), grid(ax)
        finish(fig, self.path("deep_sea"))

    def rps(self):
        P = self.g["rps_p"]
        xy = lambda p: (p[..., 1] + p[..., 2] / 2, p[..., 2] * np.sqrt(3) / 2)
        fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.3))
        ax = axes[0]
        ax.plot([0, 1, 0.5, 0], [0, 0, np.sqrt(3) / 2, 0], color=INK, lw=1)
        ax.plot(*xy(P[:3000]), color=MID, lw=0.9)
        ax.plot(*xy(P[0]), "o", color=INK), ax.plot(0.5, np.sqrt(3) / 6, "*", color=INK, ms=13)
        for t, x, y in (("rock", 0, -0.09), ("paper", 1, -0.09), ("scissors", 0.5, 0.9)):
            ax.text(x, y, t, ha="center", fontsize=9)
        ax.set_aspect("equal"), ax.axis("off")
        t = np.arange(1, len(P) + 1)
        axes[1].loglog(t, self.g["rps_last"], label="latest policy", color=MID, lw=1.2)
        axes[1].loglog(t, self.g["rps_avg"], label="average policy", **STY[0])
        axes[1].set_xlabel("self-play update"), axes[1].set_ylabel("exploitability"), axes[1].legend(frameon=False), grid(axes[1])
        finish(fig, self.path("rps"))

    def league(self):
        fig, ax = canvas(7, 3.6, (0, 10), (0, 5))
        box(ax, 1.7, 2.6, "Learner\n(current policy)", 2.6, 1.1, fc=FILL)
        for i in range(4):
            box(ax, 7.4 + 0.12 * i, 3.9 - 0.12 * i, "Past snapshots" if i == 3 else "", 2.9, 0.7)
        box(ax, 7.6, 1.9, "Exploiters", 2.9, 0.7)
        box(ax, 7.6, 0.8, "Scripted bots", 2.9, 0.7)
        arrow(ax, (3.0, 3.0), (5.9, 3.9), "freeze every k updates", off=(-0.2, 0.35))
        for y in (3.0, 1.9, 0.9):
            arrow(ax, (6.0, y), (3.05, 2.55 - (3.0 - y) * 0.12), ls="--")
        ax.text(2.6, 0.7, "sample opponents,\nweighted to hard ones", ha="center", fontsize=9)
        finish(fig, self.path("league"))

    def game_flow(self):
        fig, ax = canvas(7.4, 6.4, (0, 10), (0, 10.4))
        qs = [("Perfect information, and can you copy\nand step the game state cheaply?", "Search first: MCTS,\nadd a learned net later"),
              ("Is there hidden information\nthat opponents can exploit?", "Mixed strategies: self-play\nwith pools, CFR if small"),
              ("Can you simulate millions of\nsteps per hour?", "PPO (or PQN if actions\nare few and discrete)"),
              ("Continuous actions with\nslow simulation?", "SAC with a regularised,\nwide critic"),
              ("Few discrete actions with\nslow simulation?", "Rainbow-style DQN,\nor a world model")]
        for i, (q, a) in enumerate(qs):
            y = 9.7 - 2 * i
            box(ax, 2.9, y, q, 5.2, 1.15, fc=FILL, fs=9), box(ax, 8.0, y, a, 3.7, 1.15, fs=9)
            arrow(ax, (5.5, y), (6.15, y), "yes", off=(0, 0.15))
            arrow(ax, (2.9, y - 0.58), (2.9, y - 1.42 if i < 4 else y - 1.0), "no", off=(0.35, -0.1))
        ax.text(2.9, 0.3, "Scripted bot plus imitation or tuning", ha="center", fontsize=9.5, weight="bold")
        finish(fig, self.path("game_flow"))

    def rlhf_pipeline(self):
        fig, ax = canvas(7.4, 3.5, (0, 11), (0, 5))
        box(ax, 1.4, 4.2, "Pretrained\nmodel", 2.2, 1.0), box(ax, 5.0, 4.2, "SFT model\n(also the reference)", 2.9, 1.0), box(ax, 9.3, 4.2, "Policy", 2.2, 1.0, fc=FILL)
        box(ax, 5.0, 1.0, "Reward model", 2.9, 1.0), box(ax, 1.4, 1.0, "Preference\npairs", 2.2, 1.0)
        arrow(ax, (2.5, 4.2), (3.55, 4.2), "demos", off=(0, 0.2)), arrow(ax, (6.45, 4.2), (8.2, 4.2), "initialise", off=(0, 0.2))
        arrow(ax, (2.5, 1.0), (3.55, 1.0), "fit", off=(0, 0.2))
        arrow(ax, (4.0, 3.7), (1.9, 1.5), "sample, compare", off=(-1.0, 0.1))
        arrow(ax, (6.45, 1.15), (8.9, 3.7), "reward", off=(-0.55, 0.1)), arrow(ax, (9.7, 3.7), (6.45, 0.8), "samples", off=(0.75, -0.4), rad=-0.15)
        arrow(ax, (6.3, 3.7), (8.25, 3.85), "KL penalty", off=(0.1, -0.5), ls="--")
        finish(fig, self.path("rlhf_pipeline"))

    def overopt(self):
        fig, ax = plt.subplots(figsize=(6.2, 3.3))
        kl = self.l["oo_kl"]
        ax.plot(kl, self.l["oo_gold"], label="true reward (left)", **STY[0])
        ax.set_xlabel("KL from the reference policy (nats)"), ax.set_ylabel("true reward"), grid(ax)
        i = self.l["oo_gold"].argmax()
        ax.plot(kl[i], self.l["oo_gold"][i], "o", color=INK)
        b = ax.twinx()
        b.plot(kl, self.l["oo_proxy"], label="proxy reward (right)", **STY[1])
        b.set_ylabel("proxy reward"), b.spines["top"].set_visible(False)
        h = [*ax.get_legend_handles_labels()[0], *b.get_legend_handles_labels()[0]]
        ax.legend(h, [x.get_label() for x in h], frameon=False, loc="lower right")
        finish(fig, self.path("overopt"))

    def dpo_drift(self):
        fig, ax = plt.subplots(figsize=(6, 3.2))
        h = self.l["dpo_similar"]
        ax.plot(h[:, 0], label="chosen", **STY[0]), ax.plot(h[:, 1], label="rejected", **STY[1])
        ax.axhline(0, color=LIGHT, lw=0.8)
        ax.set_xlabel("DPO step"), ax.set_ylabel("log-probability change"), ax.legend(frameon=False), grid(ax)
        finish(fig, self.path("dpo_drift"))

    def grpo_curves(self):
        fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.4))
        for (k, lab), s in zip((("group8", "group baseline, G=8"), ("group2", "group baseline, G=2"), ("raw8", "no baseline")), (STY[0], STY[1], STY[3])):
            axes[0].plot(smooth(self.l[f"grpo_{k}"].mean(0)), label=lab, **s)
            axes[1].plot(smooth(self.l[f"ent_{k}"].mean(0)), **s)
        axes[0].set_ylabel("fraction correct"), axes[1].set_ylabel("policy entropy (nats)"), axes[0].set_ylim(0, 1)
        for ax in axes:
            ax.set_xlabel("training step"), grid(ax)
        fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, fontsize=9, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.07))
        finish(fig, self.path("grpo_curves"))

    def ratio_length(self):
        rng = np.random.default_rng(0)
        x = np.array([1, 10, 100, 1000, 10000])
        sig, tok = 0.05, []
        z = {n: rng.normal(-sig**2 / 2 * n, sig * np.sqrt(n), 20000) for n in x}
        fig, ax = plt.subplots(figsize=(6.2, 3.2))
        for f, lab, s in ((lambda v, n: v, "full sequence ratio", STY[1]), (lambda v, n: v / n, "length-normalised ratio (GSPO)", STY[0])):
            lo, hi = np.array([np.percentile(f(z[n], n), [5, 95]) for n in x]).T / np.log(10)
            ax.plot(x, hi, marker="o", label=lab, **s), ax.plot(x, lo, marker="o", **s)
        ax.set_xscale("log"), ax.set_xlabel("response length (tokens)"), ax.set_ylabel(r"$\log_{10}$ ratio, 5-95% range")
        ax.legend(frameon=False, loc="lower left"), grid(ax)
        finish(fig, self.path("ratio_length"))

    def passk(self):
        rng = np.random.default_rng(3)
        base, sharp = rng.beta(0.45, 1.6, 100000), rng.beta(0.06, 0.055, 100000)
        k = np.unique(np.geomspace(1, 512, 40).astype(int))
        fig, ax = plt.subplots(figsize=(6, 3.2))
        for p, lab, s in ((base, "broad: many problems sometimes solved", STY[1]), (sharp, "sharpened: always or never", STY[0])):
            ax.plot(k, [100 * (1 - (1 - p) ** j).mean() for j in k], label=lab, **s)
        ax.set_xscale("log", base=2), ax.set_xlabel("attempts k"), ax.set_ylabel("pass@k (%)"), ax.set_ylim(0, 102)
        ax.legend(frameon=False, loc="lower right"), grid(ax)
        finish(fig, self.path("passk"))

    def kl_direction(self):
        x = np.linspace(-6, 6, 1201)
        dx = x[1] - x[0]
        n = lambda m, s: np.exp(-((x - m) ** 2) / (2 * s * s)) / (s * np.sqrt(2 * np.pi))
        p = 0.6 * n(-1.8, 0.6) + 0.4 * n(2.0, 0.7)
        m = (p * x).sum() * dx
        fwd = n(m, np.sqrt((p * (x - m) ** 2).sum() * dx))
        cand = [(((q := n(a, b)) * np.log((q + 1e-300) / (p + 1e-300))).sum() * dx, a, b)
                for a in np.linspace(-3, 3, 61) for b in np.linspace(0.3, 2.5, 45)]
        _, a, b = min(cand)
        fig, ax = plt.subplots(figsize=(6.2, 3.1))
        ax.fill_between(x, p, color=FILL, label="teacher")
        ax.plot(x, fwd, label="student, forward KL", **STY[1]), ax.plot(x, n(a, b), label="student, reverse KL", **STY[0])
        ax.set_yticks([]), ax.set_xlabel("output"), ax.legend(frameon=False, fontsize=9), grid(ax)
        finish(fig, self.path("kl_direction"))
