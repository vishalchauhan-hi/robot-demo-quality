"""How far off in time are the commands after each repair?

Run from the main project folder:

    uv run python vla/test_repair.py can                     # used for choosing the settings
    uv run python vla/test_repair.py square --seeds 1        # the real test, settings fixed
"""

import argparse
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from demoq.checks import lag
from demoq.data import load

import repair


def true_delay(kind: str, n: int, rng) -> np.ndarray:
    if kind == "healthy":
        return np.zeros(n, int)
    if kind == "constant":
        return np.full(n, rng.integers(3, 11))
    if kind == "drift":  # clocks that run apart
        return np.round(np.linspace(0, rng.integers(5, 11), n)).astype(int)
    while True:  # "jump": a buffer that fills up or is emptied
        a, b = rng.integers(0, 11, 2)
        if abs(a - b) >= 3:
            break
    at = int(rng.uniform(0.2, 0.8) * n)
    return np.where(np.arange(n) < at, a, b)


def windowed(d, usual: int, size: int = 60) -> np.ndarray:
    """The simple alternative: the old check, on a sliding window."""
    n, mid, val = len(d), [], []
    for s in range(0, max(1, n - size + 1), 10):
        part = replace(d, eef_pos=d.eef_pos[s : s + size], act=d.act[s : s + size])
        mid.append(s + size / 2)
        val.append(np.clip(usual - lag(part), 0, repair.MAX_DELAY))
    val = [np.median(val[max(0, i - 2) : i + 3]) for i in range(len(val))]
    return np.round(np.interp(np.arange(n), mid, val)).astype(int)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("task")
    p.add_argument("--seeds", type=int, nargs="+", default=[0])
    p.add_argument("--set", nargs="*", default=[], help="cap=40 change=40 per_step=2")
    a = p.parse_args()
    opts = {k: float(v) for k, v in (x.split("=") for x in a.set)}
    demos = load(a.task)
    for kind in ("healthy", "constant", "jump", "drift"):
        res = {k: [] for k in ("nothing", "one delay", "one, model", "window", "path")}
        for seed in a.seeds:
            order = np.random.default_rng([seed, 11]).permutation(len(demos))
            trusted = [demos[i] for i in order[:40]]
            model, usual = repair.fit(trusted), int(np.median([lag(d) for d in trusted]))
            rng = np.random.default_rng([seed, 5])
            for i in order[40:]:
                n = len(demos[i])
                source = np.maximum(np.arange(n) - true_delay(kind, n, rng), 0)
                bad = replace(demos[i], act=demos[i].act[source])
                paths = {
                    "nothing": np.zeros(n, int),
                    "one delay": np.full(n, np.clip(usual - lag(bad), 0, repair.MAX_DELAY)),
                    "one, model": np.full(n, repair.misfit(bad, model, 40.0).sum(0).argmin()),
                    "window": windowed(bad, usual),
                    "path": repair.find_delay(bad, model, **opts),
                }
                for name, path in paths.items():
                    r = repair.rows(path)
                    off = np.abs(source[r] - np.arange(len(r)))
                    res[name].append((off.mean(), (off <= 1).mean(), len(r) / n))
        print(
            f"\n{a.task}, {kind}: steps off (mean) | recordings under 1 step off | commands within 1 step | kept"
        )
        for name, v in res.items():
            v = np.array(v)
            print(
                f"  {name:10s} {v[:, 0].mean():5.2f}  {(v[:, 0] < 1).mean():6.1%}  {v[:, 1].mean():6.1%}  {v[:, 2].mean():6.1%}"
            )


if __name__ == "__main__":
    main()
