"""Make the training set for one condition of the repair test, from the healthy picture set.

    uv run python make_condition.py square repaired 0
    uv run python make_condition.py square repaired 0 --look    # only count, write nothing

40 recordings are set aside as known-healthy. In 70% of the other 260 the commands are stored
3 to 10 steps (0.15 to 0.5 s) too late. Then:

  left_in    train on everything as it is
  deleted    the timing check removes what looks broken
  repaired   the same check, but the delay is measured and the commands are moved back
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
from demoq.checks import broken, fit_limits, lag
from demoq.data import load
from demoq.faults import late_actions

CONDITIONS = ("left_in", "deleted", "repaired")


def build(task: str, condition: str, seed: int) -> tuple[list[dict], dict]:
    """Which recordings to use, with which commands. Never reads the true delay to repair."""
    demos = load(task)
    order = np.random.default_rng([seed, 11]).permutation(len(demos))
    trusted, rest = order[:40], order[40:]
    rng = np.random.default_rng(seed)
    late = set(rng.permutation(len(rest))[: round(0.7 * len(rest))].tolist())
    damaged = [late_actions(demos[i], rng) if n in late else demos[i] for n, i in enumerate(rest)]
    out = [{"i": int(i), "act": demos[i].act} for i in trusted]
    if condition == "left_in":
        out += [{"i": int(i), "act": d.act} for i, d in zip(rest, damaged, strict=True)]
        return out, {"late": len(late)}
    healthy = [demos[i] for i in trusted]
    limits, usual = fit_limits(healthy), int(np.median([lag(d) for d in healthy]))
    flagged = [bool(broken(d, limits)) for d in damaged]
    info = {
        "late": len(late), "late_found": sum(flagged[n] for n in late),
        "healthy_flagged": sum(f for n, f in enumerate(flagged) if n not in late),
    }  # fmt: skip
    errors = []
    for n, (i, d) in enumerate(zip(rest, damaged, strict=True)):
        shift = 0
        if flagged[n]:
            if condition == "deleted":
                continue
            shift = max(0, usual - lag(d))
        if n in late:  # only to report how good the repair is
            true = next(k for k in range(3, 11) if np.array_equal(d.act[k:], demos[i].act[:-k]))
            errors.append(shift - true)
        out.append({"i": int(i), "act": d.act[shift:]})  # the last `shift` pictures are dropped
    if condition == "repaired":
        e = np.abs(errors)
        info |= {"delay_exact": float((e == 0).mean()), "delay_within_1": float((e <= 1).mean())}
    return out, info


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("task", choices=["can", "square"])
    p.add_argument("condition", choices=CONDITIONS)
    p.add_argument("seed", type=int)
    p.add_argument("--look", action="store_true")
    p.add_argument("--limit", type=int, default=0, help="only this many recordings, for a test")
    a = p.parse_args()
    plan, info = build(a.task, a.condition, a.seed)
    info |= {"recordings": len(plan), "frames": sum(len(x["act"]) for x in plan)}
    print(a.task, a.condition, a.seed, json.dumps(info), flush=True)
    if a.look:
        return

    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    from make_data import FEATURES
    from simcam import CAMERAS, FPS, SENTENCE

    source = LeRobotDataset(f"local/{a.task}_clean", root=HERE / "sets" / f"{a.task}_clean")
    raw = source.hf_dataset.with_format(None)
    episode = np.asarray(source.hf_dataset.with_format("numpy")["episode_index"])
    first = np.searchsorted(episode, np.arange(episode.max() + 1))
    label = f"{a.task}_{a.condition}_{a.seed}" + ("_test" if a.limit else "")
    ds = LeRobotDataset.create(f"local/{label}", FPS, FEATURES, root=HERE / "sets" / label,
                               use_videos=False, image_writer_processes=4,
                               image_writer_threads=4)  # fmt: skip
    began = time.time()
    for n, x in enumerate(plan[: a.limit or None]):
        for t, act in enumerate(x["act"]):
            row = raw[int(first[x["i"]] + t)]
            assert row["episode_index"] == x["i"] and row["frame_index"] == t
            ds.add_frame({"observation.state": np.asarray(row["observation.state"], np.float32),
                          "action": act.astype(np.float32), "task": SENTENCE[a.task],
                          **{k: np.asarray(row[k]) for k in CAMERAS}})  # fmt: skip
        ds.save_episode()
        if n % 50 == 49:
            print(f"{n + 1}/{len(plan)}, {(time.time() - began) / 60:.1f} min", flush=True)
    ds.finalize()
    (HERE / "sets" / label / "info.json").write_text(json.dumps(info))
    print("DATA_OK", label)


if __name__ == "__main__":
    main()
