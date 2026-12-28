"""Two checks: recorded actions solve the task in the test simulator; saved data equals the source."""

import json
import sys

import h5py
import numpy as np
from lerobot.datasets.lerobot_dataset import LeRobotDataset  # before the simulator starts

from simcam import CAMERAS, HERE, SENTENCE, CamSim, data_file, robot_state

task, label = sys.argv[1:3]
sim = CamSim(task)
names = json.loads((HERE / "sets" / label / "recordings.json").read_text())
with h5py.File(data_file(task)) as f:
    ds = LeRobotDataset(f"local/{label}", root=HERE / "sets" / label)
    total = sum(len(f["data"][n]["actions"]) for n in names)
    print("frames in set and in recordings:", len(ds), total)
    start, worst, solved = 0, 0, 0
    picked = range(0, len(names), max(1, len(names) // 6))
    for i, name in enumerate(names):
        d = f["data"][name]
        n = len(d["actions"])
        if i in picked:
            for t in (0, n // 2, n - 1):
                x = ds[start + t]
                o = d["obs"]
                s = robot_state(
                    *(o[f"robot0_{k}"][t] for k in ("eef_pos", "eef_quat", "gripper_qpos"))
                )
                assert np.allclose(x["action"], d["actions"][t], atol=1e-6)
                assert np.allclose(x["observation.state"], s, atol=1e-6)
                assert x["task"] == SENTENCE[task] and int(x["episode_index"]) == i
                drawn = sim.show(d["states"][t])
                for k in CAMERAS:
                    saved = (x[k].permute(1, 2, 0).numpy() * 255).round().astype(int)
                    off = np.abs(saved - drawn[k].astype(int)).max()
                    if off:
                        print("differs:", name, t, k, off, "pixels", (saved != drawn[k]).sum())
                    worst = max(worst, np.abs(saved - drawn[k].astype(int)).max())
            sim.reset(0)
            sim.env.sim.set_state_from_flattened(d["states"][0])
            sim.env.sim.forward()
            ok = False
            for act in d["actions"][:]:
                sim.step(act)
                ok |= sim.success()
            solved += ok
        start += n
    assert worst == 0 and len(ds) == total, f"pictures or lengths differ: {worst}"
    print(f"largest picture difference: {worst} of 255")
    print(f"recorded actions solve the task: {solved} of {len(picked)}")
