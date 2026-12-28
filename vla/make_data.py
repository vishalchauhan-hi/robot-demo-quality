"""Turn the recordings into a LeRobot dataset with camera pictures.

uv run python make_data.py can
uv run python make_data.py can --demos 6     # small sample for a test
"""

import argparse
import json
import multiprocessing as mp
import threading
import time

import h5py
import numpy as np

from simcam import CAMERAS, FPS, HERE, SENTENCE, SIZE, CamSim, data_file, robot_state

FEATURES = {
    k: {"dtype": "image", "shape": (SIZE, SIZE, 3), "names": ["height", "width", "channels"]}
    for k in CAMERAS
} | {
    "observation.state": {"dtype": "float32", "shape": (11,), "names": None},
    "action": {"dtype": "float32", "shape": (7,), "names": None},
}
PIECE = 40
_sim = None


def _start(task: str) -> None:
    global _sim
    _sim = (task, CamSim(task))


def draw(piece: tuple[str, int]) -> dict:
    """Pictures for a short piece of one recording. Pieces keep all workers busy."""
    name, start = piece
    task, sim = _sim
    with h5py.File(data_file(task)) as f:
        states = f["data"][name]["states"][start : start + PIECE]
    pictures = [sim.show(s) for s in states]
    return {k: np.stack([p[k] for p in pictures]) for k in CAMERAS}


def numbers(task: str, name: str) -> tuple[np.ndarray, np.ndarray]:
    with h5py.File(data_file(task)) as f:
        d = f["data"][name]
        o = [d["obs"][f"robot0_{k}"][:] for k in ("eef_pos", "eef_quat", "gripper_qpos")]
        state = np.stack([robot_state(*x) for x in zip(*o, strict=True)])
        return state, d["actions"][:].astype(np.float32)


def main() -> None:
    from lerobot.datasets.lerobot_dataset import LeRobotDataset  # here, so workers stay small

    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("task", choices=list(SENTENCE))
    p.add_argument("--demos", type=int, default=0, help="0 means all")
    p.add_argument("--workers", type=int, default=22)
    a = p.parse_args()
    with h5py.File(data_file(a.task)) as f:
        names = sorted(f["data"], key=lambda n: int(n.split("_")[1]))
        lengths = {n: len(f["data"][n]["actions"]) for n in names}
    if a.demos:
        names = names[:: len(names) // a.demos][: a.demos]
    label = f"{a.task}_{'small' if a.demos else 'clean'}"
    root = HERE / "sets" / label
    ds = LeRobotDataset.create(f"local/{label}", FPS, FEATURES, root=root, use_videos=False,
                               image_writer_processes=6, image_writer_threads=4)  # fmt: skip
    began, frames = time.time(), 0
    with mp.get_context("spawn").Pool(a.workers, _start, (a.task,)) as pool:
        room = threading.Semaphore(4 * a.workers)  # so finished pictures do not fill the memory

        def pieces():
            for n in names:
                for start in range(0, lengths[n], PIECE):
                    room.acquire()
                    yield n, start

        done = pool.imap(draw, pieces())
        for i, name in enumerate(names):
            state, action = numbers(a.task, name)
            for start in range(0, len(action), PIECE):
                pictures = next(done)
                room.release()
                for j in range(len(pictures[next(iter(CAMERAS))])):
                    t = start + j
                    ds.add_frame({"observation.state": state[t], "action": action[t],
                                  "task": SENTENCE[a.task],
                                  **{k: v[j] for k, v in pictures.items()}})  # fmt: skip
            ds.save_episode()
            frames += len(action)
            if i % 20 == 19 or i == len(names) - 1:
                print(f"{i + 1}/{len(names)} recordings, {frames} frames, "
                      f"{(time.time() - began) / 60:.1f} min", flush=True)  # fmt: skip
    ds.finalize()
    (root / "recordings.json").write_text(json.dumps(names))
    print("DATA_OK", root)


if __name__ == "__main__":
    main()
