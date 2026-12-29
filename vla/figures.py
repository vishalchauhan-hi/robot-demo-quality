"""Draw the explaining figures (docs/idea.png, test.png, path.png) from one real recording.

Run from the main project folder: uv run python vla/figures.py
"""

from dataclasses import replace
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from demoq.data import load
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

import repair
from report import SEEDS
from report import load as scores

DOCS = Path(__file__).resolve().parents[1] / "docs"
RECORDING = 177  # one Square recording with a clear lift
FRAMES = (0, 30, 55, 75, 100, 130, 162)  # steps shown in docs/frames.jpg
SHOWN = (0, 30, 75, 100, 130, 162)
BLUE, ORANGE, GREY, DARK = "#0072B2", "#D55E00", "#9A9A9A", "#333333"


def late(d, delay):
    """Store the commands `delay` steps too late. Returns the recording and the source rows."""
    source = np.maximum(np.arange(len(d)) - delay, 0)
    return replace(d, act=d.act[source]), source


def idea(d, model) -> None:
    n = len(d)
    bad, _ = late(d, 8)
    fixed = bad.act[repair.rows(repair.find_delay(bad, model))]
    motion = np.diff(d.eef_pos[:, 2])
    up = d.act[:-1, 2]
    motion = motion / (up[1:] @ motion[1:] / (up[1:] @ up[1:]))  # same scale as the command
    time = np.arange(n) / 20

    fig = plt.figure(figsize=(11, 6.6))
    lanes = fig.subplots(3, 1, sharex=True, gridspec_kw={"hspace": 0.32, "top": 0.68, "left": 0.24,
                                                         "right": 0.98, "bottom": 0.09})  # fmt: skip
    strip = plt.imread(DOCS / "frames.jpg")
    side = strip.shape[0]
    width = 0.74 / len(SHOWN)
    rows = [("As it happened", "command and motion agree", d.act[:, 2], DARK),
            ("Stored late", "the command is written down\n0.4 seconds after it was given",
             bad.act[:, 2], ORANGE),
            ("Repaired", "the delay is measured and\nthe commands are moved back", fixed[:, 2], BLUE)]  # fmt: skip
    for ax, (name, note, command, colour) in zip(lanes, rows, strict=True):
        ax.fill_between(time[:-1], motion, color=GREY, alpha=0.35, lw=0)
        ax.plot(time[: len(command)], command, color=colour, lw=2.4)
        ax.axhline(0, color="#CCCCCC", lw=0.8, zorder=0)
        ax.set(ylim=(-0.75, 1.15), xlim=(0, time[-1]), yticks=[])
        ax.spines["left"].set_visible(False)
        ax.text(-0.31, 0.72, name, transform=ax.transAxes, fontsize=15, weight="bold", color=colour)
        ax.text(-0.31, 0.56, note, transform=ax.transAxes, fontsize=11, color=DARK, va="top")
    a, b = time[np.argmax(d.act[:, 2])], time[np.argmax(bad.act[:, 2])]
    lanes[1].annotate(
        "", (b, 1.02), (a, 1.02), arrowprops={"arrowstyle": "->", "color": ORANGE, "lw": 2}
    )
    lanes[1].text(b + 0.12, 1.0, "too late", color=ORANGE, fontsize=12, va="center")
    lanes[0].text(4.75, 0.62, "line: stored command (up or down)", fontsize=11, color=DARK)
    lanes[0].text(4.75, 0.3, "grey area: what the arm really did", fontsize=11, color="#777777")
    lanes[2].set_xlabel("time (seconds)")
    for k, step in enumerate(SHOWN):
        f = FRAMES.index(step)
        ax = fig.add_axes([0.24 + k * width + 0.003, 0.77, width - 0.006, 0.22])
        ax.imshow(strip[:, f * side : (f + 1) * side])
        ax.set(xticks=[], yticks=[])
        for s in ax.spines.values():
            s.set_visible(True)
            s.set_color("#BBBBBB")
        lanes[0].plot(step / 20, 1.15, "v", color=DARK, ms=6, clip_on=False)
        ends = [0.24 + (k + 0.5) * width, 0.24 + 0.74 * step / (n - 1)]
        fig.add_artist(Line2D(ends, [0.765, 0.695], color="#AAAAAA", lw=1))
    fig.savefig(DOCS / "idea.png")


def dots(ax, x, y, groups, step=0.13):
    """Draw recordings as small dots, 20 in a row."""
    colours = [c for c, n in groups for _ in range(n)]
    k = np.arange(len(colours))
    ax.scatter(x + step * (k % 20), y - step * (k // 20), c=colours, s=17, lw=0)


def test() -> None:
    table = scores()
    fig, ax = plt.subplots(figsize=(11, 6.2))
    ax.set(xlim=(0, 14.9), ylim=(-0.4, 7.9), aspect="equal")
    ax.axis("off")
    light = "#C4C4C4"

    def arrow(a, b, bend=0.0):
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=16, lw=1.6, color="#888888",
                                     connectionstyle=f"arc3,rad={bend}"))  # fmt: skip

    ax.text(0.1, 7.55, "300 recordings", fontsize=14, weight="bold", color=DARK)
    dots(ax, 0.2, 5.2, [(DARK, 40), (light, 78), (ORANGE, 182)])
    for y, c, t in ((6.95, DARK, "40 trusted, never damaged"), (6.55, light, "78 healthy"),
                    (6.15, ORANGE, "182 with late commands")):  # fmt: skip
        ax.scatter(0.26, y, c=c, s=45, lw=0)
        ax.text(0.5, y, t, va="center", fontsize=11, color=DARK)
    ax.text(4.55, 7.55, "Three treatments", fontsize=14, weight="bold", color=DARK)
    ax.text(8.35, 7.55, "Same training", fontsize=14, weight="bold", color=DARK)
    ax.text(10.95, 7.55, "Success in the test", fontsize=14, weight="bold", color=DARK)
    rows = [("left_in", "Leave in", [(DARK, 40), (light, 78), (ORANGE, 182)], ORANGE, 6.75),
            ("deleted", "Delete", [(DARK, 40), (light, 78)], "#666666", 4.0),
            ("repaired", "Repair", [(DARK, 40), (light, 78), (BLUE, 182)], BLUE, 2.3)]  # fmt: skip
    ax.add_patch(FancyBboxPatch((8.3, 0.15), 1.75, 6.6, boxstyle="round,pad=0.05,rounding_size=0.15",
                                fc="#F3F3F3", ec="#BBBBBB"))  # fmt: skip
    ax.text(9.17, 3.5, "SmolVLA\n\nlearns from\ntwo cameras\n\n20,000 steps\n\n3 seeds\n\n200 trials\nper model",
            ha="center", va="center", fontsize=11.5, color=DARK)  # fmt: skip
    for key, name, groups, colour, y in rows:
        size = sum(n for _, n in groups)
        mean = 100 * np.mean([table[key, s]["success"] for s in SEEDS])
        ax.text(4.55, y, name, fontsize=13, weight="bold", color=colour)
        ax.text(7.15, y, f"{size}", fontsize=12, color=DARK, ha="right")
        dots(ax, 4.65, y - 0.28, groups, step=0.13)
        mid = y - 0.75
        arrow((3.0, 4.25), (4.4, mid))
        arrow((7.35, mid), (8.15, mid))
        arrow((10.2, mid), (10.85, mid))
        ax.barh(mid, 2.9 * mean / 60, left=10.95, height=0.55, color=colour, alpha=0.35)
        ax.text(11.05, mid, f"{mean:.1f}%", fontsize=15, weight="bold", va="center", color=colour)
    healthy = 2.9 * 100 * np.mean([table["clean", s]["success"] for s in SEEDS]) / 60
    ax.plot([10.95 + healthy] * 2, [0.4, 6.6], ls=":", color=DARK, lw=1.5)
    ax.text(10.95 + healthy, 0.0, "healthy recordings 56.0%", ha="center", fontsize=11, color=DARK)
    fig.savefig(DOCS / "test.png")


def path(d, model) -> None:
    n = len(d)
    true = np.where(np.arange(n) < 70, 2, 8)
    bad, _ = late(d, true)
    cost = repair.misfit(bad, model, 40.0)
    found = repair.find_delay(bad, model)
    fig, ax = plt.subplots(figsize=(9, 3.4))
    im = ax.imshow(cost.T, origin="lower", aspect="auto", cmap="Greys", vmin=0, vmax=40,
                   extent=(0, n / 20, -0.5, repair.MAX_DELAY + 0.5))  # fmt: skip
    t = (np.arange(n) + 0.5) / 20
    ax.step(t, true, where="mid", color=ORANGE, lw=5, alpha=0.55, label="true delay")
    ax.step(t, found, where="mid", color=BLUE, lw=2.2, label="delay found by the repair")
    ax.set(xlabel="time in the recording (seconds)", ylabel="possible delay (steps)")
    bar = fig.colorbar(im, pad=0.015, ticks=[0, 40])
    bar.ax.set_yticklabels(["fits", "does\nnot fit"])
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncols=2, frameon=False)
    fig.savefig(DOCS / "path.png")
    print("example with a jump: mean error", np.abs(found - true).mean().round(2), "steps")


def main() -> None:
    demos = load("square")
    order = np.random.default_rng([0, 11]).permutation(len(demos))
    trusted = [demos[i] for i in order[:41] if i != RECORDING][:40]
    model = repair.fit(trusted)
    idea(demos[RECORDING], model)
    test()
    path(demos[RECORDING], model)


if __name__ == "__main__":
    main()
