"""Add recording faults to healthy demonstrations, so the checks can be tested on known errors."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from .data import Demo


def late_actions(d: Demo, rng: np.random.Generator) -> Demo:
    """Actions are stored 3 to 10 steps (0.15 to 0.5 s) later than they happened."""
    k = int(rng.integers(3, 11))
    return replace(d, act=np.concatenate([np.repeat(d.act[:1], k, 0), d.act[:-k]]))


def stuck_object(d: Demo, rng: np.random.Generator) -> Demo:
    """The object reading freezes for 1 to 3 seconds, starting around the grasp."""
    grasp = int(np.argmax(d.act[:, 6] > 0))
    start = max(0, grasp + int(rng.integers(-5, 10)))
    end = start + int(rng.integers(20, 61))
    pos, quat = d.obj_pos.copy(), d.obj_quat.copy()
    pos[start:end], quat[start:end] = pos[start], quat[start]
    return replace(d, obj_pos=pos, obj_quat=quat)


FAULTS = {"late actions": late_actions, "stuck object": stuck_object}


def corrupt(demos: list[Demo], share: float, seed: int) -> tuple[list[Demo], list[str]]:
    """Damage a random share of the demonstrations. Returns the new set and the true labels."""
    rng = np.random.default_rng(seed)
    picked = rng.permutation(len(demos))[: round(share * len(demos))]
    out, labels = list(demos), ["healthy"] * len(demos)
    for n, i in enumerate(picked):
        name = list(FAULTS)[n % len(FAULTS)]
        out[i], labels[i] = FAULTS[name](demos[i], rng), name
    return out, labels
