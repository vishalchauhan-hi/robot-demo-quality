"""Repair recordings whose commands are stored late, also when the delay changes on the way.

1. From trusted recordings, learn how the gripper answers to commands (a short linear filter).
2. For a doubtful recording, and for every step, ask how well each possible delay explains
   the motion that was really recorded.
3. Find the cheapest path of delays through the recording. Changing the delay costs something,
   so quiet moments, which say nothing about timing, take the delay of their neighbours.
4. Move each command back by the delay found for its step.

The true delay is never read.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

MEMORY = 6  # steps of past commands that explain the motion now
MAX_DELAY = 12


@dataclass
class Model:
    weights: np.ndarray  # (axes, MEMORY)
    noise: np.ndarray  # (axes,) usual size of the unexplained motion


def signals(d) -> tuple[np.ndarray, np.ndarray]:
    """Commands and the motion that should follow them: x, y, z and the fingers."""
    cmd = np.column_stack([d.act[:, :3], d.act[:, 6]])
    width = d.fingers[:, 0] - d.fingers[:, 1]
    move = np.vstack([np.diff(np.column_stack([d.eef_pos, width]), axis=0), np.zeros(4)])
    return cmd, move


def history(x: np.ndarray, shift: int = 0) -> np.ndarray:
    """(T, MEMORY): x[t + shift - j] for j = 0, 1, ... with the ends held."""
    t = np.arange(len(x))[:, None] + shift - np.arange(MEMORY)[None]
    return x[np.clip(t, 0, len(x) - 1)]


def fit(trusted: list) -> Model:
    pairs = [signals(d) for d in trusted]
    weights, noise = [], []
    for a in range(3):
        X = np.vstack([history(c[:, a])[:-1] for c, _ in pairs])
        y = np.concatenate([m[:-1, a] for _, m in pairs])
        w = np.linalg.solve(X.T @ X + 1e-3 * len(X) * np.eye(MEMORY), X.T @ y)
        weights.append(w)
        noise.append(1.4826 * np.median(np.abs(y - X @ w)) + 1e-6)
    return Model(np.array(weights), np.array(noise))


def misfit(d, model: Model, cap: float) -> np.ndarray:
    """(T, delays): how badly each delay explains each step. Capped, because contact with the
    table or the object also makes the motion differ from the command."""
    cmd, move = signals(d)
    out = np.empty((len(cmd), MAX_DELAY + 1))
    for k in range(MAX_DELAY + 1):
        r = [(move[:, a] - history(cmd[:, a], k) @ model.weights[a]) / model.noise[a]
             for a in range(3)]  # fmt: skip
        out[:, k] = np.minimum(np.sum(np.square(r), axis=0), cap)
        out[max(0, len(cmd) - k) :, k] = cap / 2  # the command is not in the file any more
    out[-1] = 0
    return out


def delay_path(cost: np.ndarray, change: float, per_step: float) -> np.ndarray:
    """Cheapest sequence of delays (Viterbi)."""
    n, m = cost.shape
    k = np.arange(m)
    gap = np.abs(k[:, None] - k[None])
    move = change * (gap > 0) + per_step * gap
    total, back = cost[0].copy(), np.zeros((n, m), int)
    for t in range(1, n):
        way = total[:, None] + move
        back[t] = way.argmin(0)
        total = way[back[t], k] + cost[t]
    path = np.empty(n, int)
    path[-1] = total.argmin()
    for t in range(n - 1, 0, -1):
        path[t - 1] = back[t, path[t]]
    return path


def find_delay(d, model: Model, cap: float = 40.0, change: float = 40.0,
               per_step: float = 10.0) -> np.ndarray:  # fmt: skip
    return delay_path(misfit(d, model, cap), change, per_step)


def rows(path: np.ndarray) -> np.ndarray:
    """For each step, the row of the file that holds its command. Steps without one are cut."""
    r = np.arange(len(path)) + path
    keep = r < len(path)
    return r[: np.argmin(keep)] if not keep.all() else r
