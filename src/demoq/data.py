"""Load the robomimic multi-human demonstrations."""

from __future__ import annotations

import hashlib
import json
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
URL = "https://huggingface.co/datasets/robomimic/robomimic_datasets/resolve/main/v1.5/{}/mh/low_dim_v15.hdf5"
SHA256 = {
    "can": "c4a34c837913446d295c6ca38f2b31888d69812198478af470ecb84a99e9f7d7",
    "square": "da7dee0b6da49feae81dbde8fc6508660788e2131098f72ca44f60528405172d",
}
GRADES = ("worse", "okay", "better")


@dataclass
class Demo:
    name: str
    operator: str  # for example "worse_operator_1"; only used to score the checks
    eef_pos: np.ndarray  # (T, 3) gripper position
    eef_quat: np.ndarray  # (T, 4) gripper rotation, xyzw
    fingers: np.ndarray  # (T, 2) finger positions
    obj_pos: np.ndarray  # (T, 3) object position
    obj_quat: np.ndarray  # (T, 4) object rotation, xyzw
    act: np.ndarray  # (T, 7) motion (3), rotation (3), gripper (1)

    @property
    def grade(self) -> str:
        return self.operator.split("_")[0]

    def __len__(self) -> int:
        return len(self.act)


def path(task: str) -> Path:
    return ROOT / "data" / f"{task}_mh.hdf5"


def download(task: str) -> Path:
    """Fetch one dataset (about 120 MB) and check that it is the expected file."""
    file = path(task)
    if not file.exists():
        file.parent.mkdir(exist_ok=True)
        print(f"downloading {URL.format(task)}")
        urllib.request.urlretrieve(URL.format(task), file)
    if hashlib.sha256(file.read_bytes()).hexdigest() != SHA256[task]:
        raise RuntimeError(f"{file} is not the file these results were made with")
    return file


def env_args(task: str) -> dict:
    with h5py.File(path(task)) as f:
        return json.loads(f["data"].attrs["env_args"])


def load(task: str) -> list[Demo]:
    demos = []
    with h5py.File(path(task)) as f:
        for grade in GRADES:
            for k in (1, 2):
                operator = f"{grade}_operator_{k}"
                for raw in f["mask"][operator][:]:
                    d = f["data"][raw.decode()]
                    obj = d["obs/object"][:]
                    demos.append(
                        Demo(
                            name=raw.decode(),
                            operator=operator,
                            eef_pos=d["obs/robot0_eef_pos"][:],
                            eef_quat=d["obs/robot0_eef_quat"][:],
                            fingers=d["obs/robot0_gripper_qpos"][:],
                            # Columns 0-6 repeat the pose relative to the gripper, and are
                            # out of date in the first frame, so they are not used.
                            obj_pos=obj[:, 7:10],
                            obj_quat=obj[:, 10:14],
                            act=d["actions"][:],
                        )
                    )
    return sorted(demos, key=lambda d: int(d.name.split("_")[1]))
