"""Turn vla/results/scores.jsonl into the table and figure. Run from the main project folder:

uv run python vla/report.py
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import binomtest
from scipy.stats import t as student

HERE = Path(__file__).resolve().parent
NAMES = {
    "left_in": "damaged, left in",
    "deleted": "damaged, deleted",
    "repaired": "damaged, repaired",
    "clean": "healthy",
}
PAIRS = [("repaired", "deleted"), ("repaired", "left_in"), ("repaired", "clean"),
         ("deleted", "left_in")]  # fmt: skip
SEEDS = (0, 1, 2)
plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
    }
)


def load() -> dict[tuple[str, int], dict]:
    table = {}
    for line in (HERE / "results" / "scores.jsonl").read_text().splitlines():
        r = json.loads(line)
        if r["task"] != "square":
            continue
        run = r["checkpoint"].split("/")[1]  # square_clean_s0 or square_repaired_0_s0
        seed = int(run[-1])
        name = run.removeprefix("square_").removesuffix(f"_s{seed}").removesuffix(f"_{seed}")
        assert (name, seed) not in table and r["trials"] == len(r["detail"])
        table[name, seed] = r
    return table


def interval(values) -> tuple[float, float, float]:
    """Mean and 95% t interval over seeds. With three seeds a bootstrap would be too narrow."""
    v = np.asarray(values, float)
    half = student.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
    return v.mean(), v.mean() - half, v.mean() + half


def main() -> None:
    table = load()
    rate = {c: np.array([100 * table[c, s]["success"] for s in SEEDS]) for c in NAMES}
    out = ["| Training data | Seed 0 | Seed 1 | Seed 2 | Mean | Lifted the nut |", "|" + "---|" * 6]
    for c, name in NAMES.items():
        lifted = 100 * np.mean([table[c, s]["lifted"] for s in SEEDS])
        cells = " | ".join(f"{v:.1f}%" for v in rate[c])
        out.append(f"| {name} | {cells} | {rate[c].mean():.1f}% | {lifted:.1f}% |")
    out += ["", "| Comparison | Seed 0 | Seed 1 | Seed 2 | Mean | 95% interval |", "|" + "---|" * 6]
    for a, b in PAIRS:
        d = rate[a] - rate[b]
        m, lo, hi = interval(d)
        cells = " | ".join(f"{v:+.1f}" for v in d)
        out.append(f"| {a.replace('_', ' ')} minus {b.replace('_', ' ').replace('clean', 'healthy')}"
                   f" | {cells} | {m:+.1f} | {lo:+.1f} to {hi:+.1f} |")  # fmt: skip
    out += ["", "The same 200 starts, repaired against deleted:", "",
            "| Seed | only repaired succeeds | only deleted succeeds | exact sign test |",
            "|---|---|---|---|"]  # fmt: skip
    for s in SEEDS:
        x, y = ({d["seed"]: d["success"] for d in table[c, s]["detail"]} for c in PAIRS[0])
        assert x.keys() == y.keys()
        a, b = sum(x[k] and not y[k] for k in x), sum(y[k] and not x[k] for k in x)
        out.append(f"| {s} | {a} | {b} | p = {binomtest(a, a + b).pvalue:.1g} |")
    text = "# Results on Square\n\nMade by `vla/report.py` from `scores.jsonl`. "
    text += "Success over 200 trials for each model. Differences are in points.\n\n"
    (HERE / "results" / "RESULTS.md").write_text(text + "\n".join(out) + "\n")
    print("\n".join(out))

    fig, ax = plt.subplots(figsize=(7.5, 2.7))
    for y, c in enumerate(NAMES):
        colour = "#0072B2" if c == "repaired" else "#555555"
        ax.barh(y, rate[c].mean(), height=0.55, color=colour, alpha=0.3)
        ax.plot(rate[c], [y] * 3, "o", ms=6, color=colour, alpha=0.8, mew=0)
        ax.text(rate[c].max() + 1.5, y, f"{rate[c].mean():.1f}%", va="center", color=colour)
    ax.set_yticks(range(len(NAMES)), list(NAMES.values()))
    ax.set(xlabel="test success on Square (%)", xlim=(0, 80))
    ax.invert_yaxis()
    fig.savefig(HERE.parent / "docs" / "vla.png")


if __name__ == "__main__":
    main()
