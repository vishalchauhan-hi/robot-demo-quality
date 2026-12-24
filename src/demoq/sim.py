"""robosuite simulation used to test trained policies on the task the people recorded."""

from __future__ import annotations

import contextlib
import io
import logging
import warnings

import numpy as np

from .data import env_args

logging.disable(logging.WARNING)  # robosuite warns about optional parts we do not use
with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
    warnings.simplefilter("ignore")
    import robosuite
logging.disable(logging.NOTSET)
logging.getLogger("robosuite_logs").setLevel(logging.ERROR)

HORIZON = 400  # 20 seconds at 20 steps per second


class Sim:
    def __init__(self, task: str, render: bool = False):
        args = env_args(task)
        kwargs = dict(args["env_kwargs"])
        if render:
            kwargs["has_offscreen_renderer"] = True
        self.env = robosuite.make(env_name=args["env_name"], **kwargs)

    def reset(self, seed: int) -> dict[str, np.ndarray]:
        """Start a trial. The same seed always gives the same start."""
        self.env.rng = np.random.default_rng(seed)
        np.random.seed(seed)  # robosuite also draws from the global generator
        return self._pick(self.env.reset())

    def step(self, action: np.ndarray) -> dict[str, np.ndarray]:
        return self._pick(self.env.step(np.clip(action, -1, 1))[0])

    def success(self) -> bool:
        return bool(self.env._check_success())

    def frame(self, size: int = 256, camera: str = "agentview") -> np.ndarray:
        return self.env.sim.render(width=size, height=size, camera_name=camera)[::-1]

    @staticmethod
    def _pick(o: dict) -> dict[str, np.ndarray]:
        return {
            "eef_pos": o["robot0_eef_pos"],
            "eef_quat": o["robot0_eef_quat"],
            "fingers": o["robot0_gripper_qpos"],
            "obj_pos": o["object-state"][7:10],
            "obj_quat": o["object-state"][10:14],
        }
