"""Training sets for part 3: the delay changes during a recording.

    uv run python make_changing.py square ch_path 0 --look

  ch_deleted   recordings with a delay are removed
  ch_first     the first repair: one delay for the whole recording
  ch_path      the new repair: a delay for every step (repair.py)

The same detector picks the recordings in all three, so only the treatment differs.
"""

# ruff: noqa: I001  (make_condition must come before demoq: it puts demoq on the path)
from dataclasses import replace

import numpy as np

import make_condition
import repair
from demoq.checks import fit_limits, lag
from demoq.data import load


def changing_delay(kind: str, n: int, rng: np.random.Generator) -> np.ndarray:
    if kind == "drift":
        return np.round(np.linspace(0, rng.integers(5, 11), n)).astype(int)
    while True:
        a, b = rng.integers(0, 11, 2)
        if abs(a - b) >= 3:
            break
    at = int(rng.uniform(0.2, 0.8) * n)
    return np.where(np.arange(n) < at, a, b)


def build(task: str, condition: str, seed: int) -> tuple[list[dict], dict]:
    demos = load(task)
    order = np.random.default_rng([seed, 11]).permutation(len(demos))
    trusted, rest = order[:40], order[40:]
    rng = np.random.default_rng([seed, 23])
    late = rng.permutation(len(rest))[: round(0.7 * len(rest))]
    kind = {int(n): ("jump", "drift")[j % 2] for j, n in enumerate(late)}  # half and half

    healthy = [demos[i] for i in trusted]
    model, usual = repair.fit(healthy), int(np.median([lag(d) for d in healthy]))
    limits = fit_limits(healthy)
    out = [{"i": int(i), "act": demos[i].act} for i in trusted]
    found = false_alarm = 0
    off = {"jump": [], "drift": []}
    for n, i in enumerate(rest):
        d, size = demos[i], len(demos[i])
        source = np.arange(size)
        if n in kind:
            source = np.maximum(source - changing_delay(kind[n], size, rng), 0)
        bad = replace(d, act=d.act[source])
        path = repair.find_delay(bad, model)
        lag_ok = limits["lag_min"] <= lag(bad) <= limits["lag_max"]
        flagged = (path >= 2).mean() >= 0.20 or not lag_ok
        found += flagged and n in kind
        false_alarm += flagged and n not in kind
        rows = np.arange(size)
        if flagged:
            if condition == "ch_deleted":
                continue
            if condition == "ch_first":
                path = np.full(size, max(0, usual - lag(bad)))
            rows = repair.rows(path)
        if n in kind:  # only to report how good the repair is
            off[kind[n]].append(np.abs(source[rows] - np.arange(len(rows))).mean())
        out.append({"i": int(i), "act": bad.act[rows]})
    info = {"late": len(kind), "late_found": int(found), "healthy_flagged": int(false_alarm)}
    if condition != "ch_deleted":
        info |= {f"steps_off_{k}": round(float(np.mean(v)), 3) for k, v in off.items()}
    return out, info


if __name__ == "__main__":
    make_condition.build = build
    make_condition.CONDITIONS = ("ch_deleted", "ch_first", "ch_path")
    make_condition.main()
