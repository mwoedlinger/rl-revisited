"""Chapter 13 check: are sub-100% GRPO runs explained by entire targets being lost?"""

import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

SRC = (Path(__file__).parent / "lm_toys.py").read_text()


def per_target(seed: int) -> tuple[int, np.ndarray]:
    """Re-run grpo_run for G=8 unchanged, additionally recording accuracy by target."""
    log: list = []
    src, n = re.subn(r"(        acc\.append\(r\.mean\(\)\.item\(\)\))", r"        LOG.append((q.clone(), r.clone()))\n\1", SRC)
    assert n == 1
    ns = {"__name__": "patched", "__file__": __file__, "LOG": log}
    exec(compile(src, "lm_toys_patched", "exec"), ns)
    ns["grpo_run"](("group", 8, seed))
    q = np.concatenate([a.numpy() for a, _ in log[-25:]])
    r = np.concatenate([b.numpy() for _, b in log[-25:]])
    return seed, np.array([r[q == t].mean() for t in range(3, 15)])


if __name__ == "__main__":
    with ProcessPoolExecutor(3) as ex:
        for seed, acc in ex.map(per_target, range(6)):
            print(seed, "mean", acc.mean().round(3), "per target", acc.round(2).tolist())
