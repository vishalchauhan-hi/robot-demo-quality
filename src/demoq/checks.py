"""Automatic quality checks for demonstrations.

Two kinds of problem are treated separately:

* Recording faults (late actions, a stuck object reading). The file is wrong, so the
  demonstration is rejected.
* Clumsy but valid demonstrations. Nothing is broken, so they are ranked from smooth and
  direct to slow and hesitant, and the user decides how many to keep.

No check reads the operator grades.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import rankdata

from .data import Demo

# --- clumsy demonstrations: larger always means worse ---------------------------------


def duration(d: Demo) -> float:
    """Number of steps."""
    return float(len(d))


def detour(d: Demo) -> float:
    """Distance the gripper travelled, in metres."""
    return float(np.linalg.norm(np.diff(d.eef_pos, axis=0), axis=1).sum())


def idle(d: Demo) -> float:
    """Share of steps in which the gripper hardly moves (under 1 mm per step)."""
    return float((np.linalg.norm(np.diff(d.eef_pos, axis=0), axis=1) < 0.001).mean())


def regrasps(d: Demo) -> float:
    """How often the gripper command switches between open and close."""
    return float((np.diff(np.sign(d.act[:, 6])) != 0).sum())


def shake(d: Demo) -> float:
    """Average change in commanded motion from one step to the next."""
    return float(np.linalg.norm(np.diff(d.act[:, :3], axis=0), axis=1).mean())


CLUMSY = {f.__name__: f for f in (duration, detour, idle, regrasps, shake)}


def clumsiness(demos: list[Demo]) -> np.ndarray:
    """Average rank over the five measures, from 0 (cleanest) to 1. All count equally."""
    ranks = [rankdata([f(d) for d in demos]) for f in CLUMSY.values()]
    return (np.mean(ranks, axis=0) - 1) / (len(demos) - 1)


# --- starting angle, for the follow-up in docs/PLAN.md ----------------------------------


def start_angle(d: Demo) -> float:
    """How the object is turned on the table at the start, in degrees from 0 to 360."""
    x, y, z, w = d.obj_quat[1]  # the first frame can be out of date
    return float(np.degrees(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))) % 360)


def angle_group(demos: list[Demo], groups: int = 8) -> np.ndarray:
    return np.array([int(start_angle(d) // (360 / groups)) % groups for d in demos])


# --- recording faults -----------------------------------------------------------------


def lag(d: Demo, max_lag: int = 12) -> int:
    """Delay, in steps, that best lines up the commands with the gripper's real motion.

    A healthy recording already has a small delay, because the arm needs time to respond.
    A command recorded late looks like a shorter, or negative, delay.
    """
    moved = np.diff(d.eef_pos, axis=0)
    act = d.act[:-1, :3]
    best, best_k = -np.inf, 0
    for k in range(-max_lag, max_lag + 1):  # motion follows the command by k steps
        a, m = (act[: len(act) - k], moved[k:]) if k >= 0 else (act[-k:], moved[:k])
        score = np.sum(a * m) / (np.linalg.norm(a) * np.linalg.norm(m) + 1e-9)
        if score > best:
            best, best_k = score, k
    return best_k


def stuck(d: Demo) -> int:
    """Longest run of steps where the object reading is frozen while it is being carried."""
    frozen = np.all(np.diff(d.obj_pos, axis=0) == 0, axis=1)
    moving = np.linalg.norm(np.diff(d.eef_pos, axis=0), axis=1) > 0.002
    closed = d.act[:-1, 6] > 0
    best = run = 0
    for f in frozen & moving & closed:
        run = run + 1 if f else 0
        best = max(best, run)
    return best


def fit_limits(trusted: list[Demo]) -> dict[str, float]:
    """Learn the normal range from recordings that are known to be healthy."""
    lags = [lag(d) for d in trusted]
    return {
        "lag_min": float(np.quantile(lags, 0.01)),
        "lag_max": float(np.quantile(lags, 0.99)),
        "stuck_max": float(np.quantile([stuck(d) for d in trusted], 0.99)),
    }


def broken(d: Demo, limits: dict[str, float]) -> list[str]:
    """Reasons to reject a recording. An empty list means it looks healthy."""
    reasons = []
    if not limits["lag_min"] <= lag(d) <= limits["lag_max"]:
        reasons.append("lag")
    if stuck(d) > limits["stuck_max"]:
        reasons.append("stuck")
    return reasons
