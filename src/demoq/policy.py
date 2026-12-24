"""Behaviour cloning: a network that copies the demonstrations.

It reads the current state and predicts the next few actions at once (action chunking).
"""

from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from .data import Demo
from .sim import HORIZON, Sim


@dataclass(frozen=True)
class Config:
    chunk: int = 32  # actions predicted at once
    replan: int = 16  # actions carried out before predicting again
    width: int = 1024
    lr: float = 3e-4
    updates: int = 6_000
    batch: int = 256


def _axes(quat: np.ndarray) -> np.ndarray:
    """First two columns of the rotation matrix. Unlike quaternions, these never flip sign."""
    q = quat / np.linalg.norm(quat, axis=-1, keepdims=True)
    x, y, z, w = np.moveaxis(q, -1, 0)
    return np.stack(
        [
            1 - 2 * (y * y + z * z), 2 * (x * y + z * w), 2 * (x * z - y * w),
            2 * (x * y - z * w), 1 - 2 * (x * x + z * z), 2 * (y * z + x * w),
        ],
        axis=-1,
    )  # fmt: skip


def features(o) -> np.ndarray:
    """Network input from a demonstration or from one simulator reading. 23 numbers per step."""
    get = o.get if isinstance(o, dict) else lambda k: getattr(o, k)
    parts = [
        get("eef_pos"),
        _axes(get("eef_quat")),
        get("fingers"),
        get("obj_pos"),
        _axes(get("obj_quat")),
        get("obj_pos") - get("eef_pos"),
    ]
    return np.concatenate(parts, axis=-1).astype(np.float32)


def chunks(demos: list[Demo], size: int) -> tuple[np.ndarray, np.ndarray]:
    """Every state paired with the next `size` actions."""
    xs, ys = [], []
    for d in demos:
        padded = np.concatenate([d.act, np.repeat(d.act[-1:], size, 0)])
        xs.append(features(d))
        ys.append(np.stack([padded[t : t + size].ravel() for t in range(len(d))]))
    return np.concatenate(xs), np.concatenate(ys).astype(np.float32)


class Policy(nn.Module):
    def __init__(self, x: np.ndarray, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.register_buffer("mean", torch.tensor(x.mean(0)))
        self.register_buffer("std", torch.tensor(np.maximum(x.std(0), 1e-3)))
        w = cfg.width
        self.net = nn.Sequential(
            nn.Linear(x.shape[1], w), nn.ReLU(),
            nn.Linear(w, w), nn.ReLU(),
            nn.Linear(w, 7 * cfg.chunk), nn.Tanh(),
        )  # fmt: skip

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(((x - self.mean) / self.std).clamp(-5, 5))

    @torch.no_grad()
    def act(self, obs: dict) -> np.ndarray:
        return self(torch.from_numpy(features(obs))[None])[0].numpy().reshape(-1, 7)


def train(demos: list[Demo], cfg: Config, seed: int, save_at=(0.6, 0.8, 1.0)) -> list[Policy]:
    """Train on every demonstration given and return the network at a few points."""
    torch.manual_seed(seed)
    x, y = (torch.from_numpy(v) for v in chunks(demos, cfg.chunk))
    policy = Policy(x.numpy(), cfg)
    opt = torch.optim.AdamW(policy.parameters(), lr=cfg.lr, weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, cfg.updates)
    stops = {round(s * cfg.updates) for s in save_at}
    saved = []
    for step in range(1, cfg.updates + 1):
        idx = torch.randint(len(x), (cfg.batch,))
        loss = (policy(x[idx]) - y[idx]).abs().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        schedule.step()
        if step in stops:
            saved.append(copy.deepcopy(policy))
    return saved


def rollout(policy: Policy, sim: Sim, seed: int, horizon: int = HORIZON, on_step=None) -> dict:
    """Run one trial until success or the time limit, and describe what happened."""
    obs = sim.reset(seed)
    start = obs["obj_pos"].copy()
    lifted = False
    plan: list[np.ndarray] = []
    for t in range(1, horizon + 1):
        if not plan:
            plan = list(policy.act(obs)[: policy.cfg.replan])
        obs = sim.step(plan.pop(0))
        lifted |= bool(obs["obj_pos"][2] - start[2] > 0.04)
        if on_step:
            on_step(sim)
        if sim.success():
            return {"outcome": "success", "steps": t}
    return {"outcome": "lifted, not placed" if lifted else "never lifted", "steps": horizon}
