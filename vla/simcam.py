"""The robosuite task with two cameras, used both to make the training images and to test the model."""

import contextlib
import io
import json
import logging
import os
import warnings
from pathlib import Path

# Draw on the processor. Linux inside Windows does not offer the graphics card for this.
# The same drawing is used for training and testing, so the pictures match.
os.environ["MUJOCO_GL"] = "egl"
os.environ["LIBGL_ALWAYS_SOFTWARE"] = "1"
os.environ.setdefault("LP_NUM_THREADS", "1")
import h5py
import numpy as np

logging.disable(logging.WARNING)
with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
    warnings.simplefilter("ignore")
    import robosuite
logging.disable(logging.NOTSET)
logging.getLogger("robosuite_logs").setLevel(logging.ERROR)

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data"  # shared with the rest of the project
CAMERAS = {
    "observation.images.camera1": "agentview",  # fixed, in front of the robot
    "observation.images.camera2": "robot0_eye_in_hand",  # on the wrist
}
SIZE = 256
FPS = 20
SENTENCE = {
    "can": "pick up the can and place it in its bin",
    "square": "pick up the square nut and put it on the square peg",
}


def data_file(task: str) -> Path:
    return DATA / f"{task}_mh.hdf5"


def robot_state(eef_pos, eef_quat, fingers) -> np.ndarray:
    """What the model may know besides the images: gripper place, rotation (6 numbers), fingers.

    The object position is left out on purpose. The model has to find the object in the images.
    """
    x, y, z, w = np.asarray(eef_quat) / np.linalg.norm(eef_quat)
    rot = [1 - 2 * (y * y + z * z), 2 * (x * y + z * w), 2 * (x * z - y * w),
           2 * (x * y - z * w), 1 - 2 * (x * x + z * z), 2 * (y * z + x * w)]  # fmt: skip
    return np.concatenate([eef_pos, rot, fingers]).astype(np.float32)


class CamSim:
    def __init__(self, task: str):
        with h5py.File(data_file(task)) as f:
            args = json.loads(f["data"].attrs["env_args"])
        kwargs = dict(args["env_kwargs"], has_offscreen_renderer=True)
        self.env = robosuite.make(env_name=args["env_name"], **kwargs)
        self.env.reset()

    def show(self, state: np.ndarray) -> dict[str, np.ndarray]:
        """Put the simulator in a recorded state and take the pictures."""
        self.env.sim.set_state_from_flattened(state)
        return self.images()

    def images(self) -> dict[str, np.ndarray]:
        # After a step, positions lag 2 ms behind. Update them, as show() does for the training set.
        self.env.sim.forward()
        r = self.env.sim.render
        return {k: r(width=SIZE, height=SIZE, camera_name=c)[::-1].copy()
                for k, c in CAMERAS.items()}  # fmt: skip

    def reset(self, seed: int) -> dict:
        """Start a trial. The same seed always gives the same start."""
        self.env.rng = np.random.default_rng(seed)
        np.random.seed(seed)
        return self.env.reset()

    def step(self, action: np.ndarray) -> dict:
        return self.env.step(np.clip(action, -1, 1))[0]

    def success(self) -> bool:
        return bool(self.env._check_success())

    def gripper_position(self) -> np.ndarray:
        """Where the gripper is, read straight from the simulator."""
        return self.env.sim.data.site_xpos[self.env.robots[0].eef_site_id["right"]].copy()
