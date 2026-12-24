"""Train one policy and save a short GIF of its first test trials."""

from __future__ import annotations

import argparse

import numpy as np
from PIL import Image

from .data import ROOT, download, load
from .policy import Config, rollout, train
from .run import TEST, choose
from .sim import Sim


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task", default="square", choices=["square", "can"])
    p.add_argument("--condition", default="checks 200")
    p.add_argument("--trials", type=int, default=8)
    p.add_argument("--size", type=int, default=200)
    a = p.parse_args()
    download(a.task)
    policy = train(choose(load(a.task), a.condition, 0), Config(), 0, save_at=(1.0,))[-1]
    sim = Sim(a.task, render=True)
    clips = []
    for i in range(a.trials):
        frames: list[np.ndarray] = []
        n = [0]

        def grab(s: Sim, frames=frames, n=n) -> None:
            n[0] += 1
            if n[0] % 6 == 0:
                frames.append(s.frame(a.size))

        r = rollout(policy, sim, TEST + i, on_step=grab)
        frames.append(sim.frame(a.size))
        frames[-1][:6] = (0, 150, 80) if r["outcome"] == "success" else (200, 60, 40)
        print(f"trial {i}: {r['outcome']} after {r['steps']} steps")
        clips.append(frames)
    longest = max(map(len, clips)) + 8
    clips = [c + [c[-1]] * (longest - len(c)) for c in clips]
    out = ROOT / "docs" / f"{a.task}.gif"
    pages = []
    for row in zip(*clips, strict=True):
        lines = [np.hstack(row[k : k + 4]) for k in range(0, len(row) - len(row) % 4, 4)]
        pages.append(Image.fromarray(np.vstack(lines)))
    # One shared palette without dithering keeps the file small.
    palette = pages[-1].quantize(64)
    pages = [x.quantize(palette=palette, dither=Image.Dither.NONE) for x in pages]
    pages[0].save(out, save_all=True, append_images=pages[1:], duration=120, loop=0, optimize=True)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
