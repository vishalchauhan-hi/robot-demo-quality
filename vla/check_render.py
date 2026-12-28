"""Do the pictures belong to the recordings? Compare simulator and file, time it, save samples."""

import sys
import time

import h5py
import numpy as np
from PIL import Image

from simcam import DATA, CamSim, data_file

task = sys.argv[1]
sim = CamSim(task)
with h5py.File(data_file(task)) as f:
    names = sorted(f["data"], key=lambda n: int(n.split("_")[1]))[::25]
    hand, thing, rows, n, spent = 0.0, 0.0, [], 0, 0.0
    for name in names:
        d = f["data"][name]
        states, obs = d["states"][:], d["obs"]
        eef, obj = obs["robot0_eef_pos"][:], obs["object"][:, 7:10]
        picks = np.linspace(0, len(states) - 1, 6).astype(int)
        row = []
        for t in picks:
            t0 = time.perf_counter()
            img = sim.show(states[t])
            spent += time.perf_counter() - t0
            n += 1
            hand = max(hand, np.abs(sim.gripper_position() - eef[t]).max())
            e = sim.env
            body = e.obj_body_id[next(k for k in e.obj_body_id if k.lower().startswith(task))]
            thing = max(thing, np.abs(e.sim.data.body_xpos[body] - obj[t]).max())
            row.append(np.vstack(list(img.values())))
        rows.append(np.hstack(row))
    state = f["data/demo_0/states"][30]
    np.savez(DATA / f"reference_{task}.npz", state=state, **sim.show(state))
    print(f"{task}: {n} frames, {1000 * spent / n:.1f} ms for both pictures")
    print(f"largest difference: gripper {hand * 1000:.3f} mm, object {thing * 1000:.3f} mm")
Image.fromarray(np.vstack(rows[:3])).save(f"check_{task}.png")
