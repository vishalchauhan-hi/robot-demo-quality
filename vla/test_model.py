"""Score a trained model: let it do the task from starting positions it was not trained on.

uv run python test_model.py can runs/can_clean_s0/checkpoints/last --trials 100
"""

import argparse
import json
import multiprocessing as mp
import time
from pathlib import Path

import numpy as np

from simcam import DATA, HERE, SENTENCE, CamSim, robot_state

HORIZON = 400  # 20 seconds, the same limit as in the earlier project
REPLAN = 16  # actions carried out before the model looks again, also as before
FIRST_SEED = 2_000_000  # the same test starts as in the earlier project


class Model:
    def __init__(self, folder: Path):
        import torch
        from lerobot.policies.factory import make_pre_post_processors
        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

        self.torch = torch
        self.policy = SmolVLAPolicy.from_pretrained(folder).to("cuda").eval()
        self.before, self.after = make_pre_post_processors(self.policy.config, folder)

    def plan(self, pictures: dict, state: np.ndarray, sentence: str) -> np.ndarray:
        t = self.torch
        batch = {k: t.from_numpy(v).permute(2, 0, 1).float()[None] / 255
                 for k, v in pictures.items()}  # fmt: skip
        batch |= {"observation.state": t.from_numpy(state)[None], "task": [sentence]}
        with t.inference_mode():
            out = self.after(self.policy.predict_action_chunk(self.before(batch)))
        return out[0].float().cpu().numpy()


def trials(job: tuple) -> list[dict]:
    task, folder, seeds, film = job
    import torch

    model, sim, results = Model(folder), CamSim(task), []
    known = np.load(DATA / f"reference_{task}.npz")
    if any((v != known[k]).any() for k, v in sim.show(known["state"]).items()):
        raise RuntimeError("the pictures here differ from the training pictures")
    for seed in seeds:
        torch.manual_seed(seed)  # the model starts each plan from random noise
        o = sim.reset(seed)
        z0, lifted, plan, frames, won = o["object-state"][9], False, [], [], False
        for step in range(1, HORIZON + 1):
            if not len(plan):
                pictures = sim.images()
                if film:
                    frames.append(np.vstack(list(pictures.values())))
                s = robot_state(o["robot0_eef_pos"], o["robot0_eef_quat"], o["robot0_gripper_qpos"])
                plan = model.plan(pictures, s, SENTENCE[task])[:REPLAN]
            o, plan = sim.step(plan[0]), plan[1:]
            lifted |= bool(o["object-state"][9] - z0 > 0.04)
            if won := sim.success():
                break
        results.append({"seed": seed, "success": won, "lifted": lifted, "steps": step})
        if film:
            from PIL import Image

            pages = [Image.fromarray(f) for f in frames]
            pages[0].save(Path(film) / f"{task}_{seed}_{'ok' if won else 'fail'}.gif",
                          save_all=True, append_images=pages[1:], duration=250, loop=0)  # fmt: skip
    return results


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("task", choices=list(SENTENCE))
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--trials", type=int, default=200)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--first-seed", type=int, default=FIRST_SEED)
    p.add_argument("--film", default="", help="folder for short clips of every trial")
    a = p.parse_args()
    folder = a.checkpoint / "pretrained_model"
    if a.film:
        Path(a.film).mkdir(parents=True, exist_ok=True)
    seeds = [a.first_seed + i for i in range(a.trials)]
    n = min(a.workers, a.trials)
    began = time.time()
    with mp.get_context("spawn").Pool(n) as pool:
        parts = pool.map(trials, [(a.task, folder, seeds[i::n], a.film) for i in range(n)])
    r = sorted((x for part in parts for x in part), key=lambda x: x["seed"])
    line = {
        "task": a.task, "checkpoint": str(a.checkpoint.resolve().relative_to(HERE)),
        "trials": len(r), "success": sum(x["success"] for x in r) / len(r),
        "lifted": sum(x["lifted"] for x in r) / len(r),
        "minutes": round((time.time() - began) / 60, 1), "detail": r,
    }  # fmt: skip
    with open(HERE / "scores.jsonl", "a") as f:
        f.write(json.dumps(line) + "\n")
    print("SCORE", {k: v for k, v in line.items() if k != "detail"})


if __name__ == "__main__":
    main()
