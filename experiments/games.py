"""Chapters 7 and 9: UCT vs a perfect tic-tac-toe player; self-play cycling in RPS."""

import math
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np

LINES = [(0, 1, 2), (3, 4, 5), (6, 7, 8), (0, 3, 6), (1, 4, 7), (2, 5, 8), (0, 4, 8), (2, 4, 6)]
SIMS = [5, 15, 50, 150, 500, 1500]


def winner(b: tuple[int, ...]) -> int:
    for i, j, k in LINES:
        if b[i] and b[i] == b[j] == b[k]:
            return b[i]
    return 0


def moves(b):
    return [i for i in range(9) if not b[i]]


def play(b, m, p):
    return b[:m] + (p,) + b[m + 1:]


@lru_cache(None)
def minimax(b, p) -> int:
    """Game value from the perspective of the player to move."""
    if winner(b):
        return -1
    ms = moves(b)
    return max((-minimax(play(b, m, p), -p) for m in ms), default=0)


class Node:
    __slots__ = ("kids", "n", "w", "untried")

    def __init__(self, b):
        self.kids, self.n, self.w = {}, 0, 0.0
        self.untried = [] if winner(b) else moves(b)


def uct(b, p, sims, rng) -> int:
    root = Node(b)
    for _ in range(sims):
        node, s, q, path = root, b, p, [root]
        while not node.untried and node.kids:
            logn = math.log(node.n)
            m, node = max(node.kids.items(), key=lambda kv: kv[1].w / kv[1].n + 1.4 * math.sqrt(logn / kv[1].n))
            s, q = play(s, m, q), -q
            path.append(node)
        if node.untried:
            m = node.untried.pop(rng.integers(len(node.untried)))
            s, q = play(s, m, q), -q
            node.kids[m] = Node(s)
            node = node.kids[m]
            path.append(node)
        while not winner(s) and moves(s):
            ms = moves(s)
            s, q = play(s, ms[rng.integers(len(ms))], q), -q
        win = winner(s)
        for depth, nd in enumerate(path):
            nd.n += 1
            mover = -p if depth % 2 == 0 else p  # player who moved into this node
            nd.w += 0.5 if win == 0 else float(win == mover)
    return max(root.kids.items(), key=lambda kv: kv[1].n)[0]


def match(args) -> int:
    sims, seed = args
    rng = np.random.default_rng(seed)
    b, p, me = (0,) * 9, 1, 1 if seed % 2 else -1
    while not winner(b) and moves(b):
        if p == me:
            m = uct(b, p, sims, rng)
        else:
            vals = {m: -minimax(play(b, m, p), -p) for m in moves(b)}
            best = max(vals.values())
            m = int(rng.choice([m for m, v in vals.items() if v == best]))
        b, p = play(b, m, p), -p
    return int(winner(b) == -me)


def rps(steps: int = 6000, lr: float = 0.05) -> dict[str, np.ndarray]:
    """Softmax policy-gradient self-play on RPS: last iterate vs time average."""
    M = np.array([[0, -1, 1], [1, 0, -1], [-1, 1, 0]], float)
    soft = lambda z: np.exp(z - z.max()) / np.exp(z - z.max()).sum()
    z1, z2 = np.array([0.6, 0.0, -0.2]), np.array([0.6, 0.0, -0.2])
    P, avg, e_last, e_avg = [], np.zeros(3), [], []
    for t in range(1, steps + 1):
        p1, p2 = soft(z1), soft(z2)
        P.append(p1)
        avg += p1
        e_last.append((M @ p1).max())
        e_avg.append((M @ (avg / t)).max())
        z1, z2 = z1 + lr * (M @ p2), z2 + lr * (M @ p1)  # multiplicative weights
    return {"rps_p": np.array(P), "rps_last": np.array(e_last), "rps_avg": np.array(e_avg)}


if __name__ == "__main__":
    out = Path(__file__).parent / "data"
    out.mkdir(exist_ok=True)
    games = 200
    with ProcessPoolExecutor(5) as ex:
        res = list(ex.map(match, [(s, g) for s in SIMS for g in range(games)], chunksize=20))
    loss = np.array(res).reshape(len(SIMS), games).mean(1)
    r = rps()
    np.savez(out / "games.npz", sims=np.array(SIMS), loss=loss, games=games, **r)
    print("loss", dict(zip(SIMS, loss)))
    print("rps", r["rps_last"][[0, 1000, -1]], r["rps_avg"][[0, 1000, -1]])
