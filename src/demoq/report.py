"""Turn results/runs.jsonl into the tables and figures used in the README."""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import rankdata

from .checks import CLUMSY, angle_group, broken, clumsiness, fit_limits
from .data import GRADES, ROOT, load
from .faults import FAULTS, corrupt
from .run import FOLLOW_UP, OUT, PART_A, PART_B, choose
from .stats import bootstrap, same_policy_p, trials_needed, wilson

PAIRS = [
    ("checks 200", "random 200"),
    ("checks 200", "all"),
    ("checks 200", "shortest 200"),
    ("checks 200", "grades 200"),
    ("random 200", "all"),
    ("checks 100", "random 100"),
    ("checks 100", "all"),
    ("checks 100", "shortest 100"),
    ("checks 100", "grades 100"),
    ("damaged", "all"),
    ("damaged, checked", "damaged"),
    ("damaged, checked", "damaged, random"),
    ("damaged, checked", "all"),
]
FOLLOW_UP_PAIRS = [
    ("balanced 200", "checks 200"),
    ("balanced 200", "random 200"),
    ("balanced 200", "all"),
]
COLOURS = {"better": "#0072B2", "okay": "#999999", "worse": "#D55E00"}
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


def auc(better: np.ndarray, worse: np.ndarray) -> float:
    """Chance that a random `worse` value is larger than a random `better` one."""
    r = rankdata(np.concatenate([better, worse]))[len(better) :]
    return float((r.sum() - len(worse) * (len(worse) + 1) / 2) / (len(better) * len(worse)))


def results() -> dict[tuple[str, str], dict[int, dict]]:
    table: dict = {}
    for line in OUT.read_text().splitlines():
        r = json.loads(line)
        table.setdefault((r["task"], r["condition"]), {})[r["seed"]] = r
    return table


def paired(table, task: str, a: str, b: str):
    """Mean difference a - b in success rate over the seeds both have."""
    x, y = table[task, a], table[task, b]
    seeds = sorted(set(x) & set(y))
    return bootstrap([x[s]["success"] - y[s]["success"] for s in seeds]), len(seeds)


def grade_table(task: str) -> dict[str, float]:
    demos = load(task)
    grade = np.array([d.grade for d in demos])
    values = {name: np.array([f(d) for d in demos]) for name, f in CLUMSY.items()}
    values["all five"] = clumsiness(demos)
    return {k: auc(v[grade == "better"], v[grade == "worse"]) for k, v in values.items()}


def fault_table(task: str, seeds: int = 8) -> dict[str, float]:
    """Share of each kind of recording that the fault checks reject."""
    demos, hits = load(task), {k: [] for k in ("healthy", *FAULTS)}
    for seed in range(seeds):
        order = np.random.default_rng([seed, 11]).permutation(len(demos))
        limits = fit_limits([demos[i] for i in order[:40]])
        damaged, labels = corrupt([demos[i] for i in order[40:]], 0.3, seed)
        for d, label in zip(damaged, labels, strict=True):
            hits[label].append(bool(broken(d, limits)))
    return {k: float(np.mean(v)) for k, v in hits.items()}


def angle_table() -> list[str]:
    """Share of the Square demonstrations each choice keeps, by starting angle of the nut."""
    demos = load("square")
    group = angle_group(demos)
    total = np.bincount(group, minlength=8)
    out = ["| Kept | " + " | ".join(f"{45 * i} to {45 * i + 45}" for i in range(8)) + " |"]
    out.append("|" + "---|" * 9)
    for c in ("checks 200", "grades 200", "balanced 200"):
        share = np.bincount(angle_group(choose(demos, c, 0)), minlength=8) / total
        out.append(f"| {c} | " + " | ".join(f"{v:.0%}" for v in share) + " |")
    # Shuffle the angles to see how often chance alone links them to the score this strongly.
    score, grade = clumsiness(demos), np.array([d.grade for d in demos])
    for g in GRADES:
        score[grade == g] -= score[grade == g].mean()
    rng = np.random.default_rng(0)

    def spread(groups: np.ndarray) -> float:
        return float((np.bincount(groups, score, 8) ** 2 / total).sum())

    p = np.mean([spread(rng.permutation(group)) >= spread(group) for _ in range(5000)])
    out.append(f"\nLink between score and starting angle within grades: permutation p = {p:.3f}.\n")
    return out


def draw_scores() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9, 3), sharey=True)
    for ax, task in zip(axes, ("square", "can"), strict=True):
        demos = load(task)
        score = clumsiness(demos)
        for g in GRADES:
            v = score[[d.grade == g for d in demos]]
            ax.hist(v, bins=np.linspace(0, 1, 21), histtype="stepfilled", alpha=0.25,
                    color=COLOURS[g])  # fmt: skip
            ax.hist(v, bins=np.linspace(0, 1, 21), histtype="step", lw=1.8, color=COLOURS[g],
                    label=f"{g} operators")  # fmt: skip
        ax.set(title=task.capitalize(), xlabel="clumsiness score (0 = cleanest)")
    axes[0].set_ylabel("demonstrations")
    axes[0].legend(frameon=False, fontsize=9)
    fig.savefig(ROOT / "docs" / "scores.png")
    plt.close(fig)


def draw_results(table) -> None:
    order = PART_A + PART_B
    fig, axes = plt.subplots(1, 2, figsize=(10, 5), sharey=True)
    for ax, task in zip(axes, ("square", "can"), strict=True):
        y = 0.0
        ticks = []
        for i, c in enumerate(order):
            y += 1.7 if i in (1, 5, 9) else 1
            ticks.append(y)
            v = [100 * r["success"] for r in table[task, c].values()]
            mean, lo, hi = bootstrap(v)
            how = c.split()[0].strip(",")
            colour = "#0072B2" if how == "checks" or "checked" in c else "#555555"
            ax.plot(v, [y] * len(v), "o", ms=4, color=colour, alpha=0.3, mew=0)
            ax.plot([lo, hi], [y, y], color=colour, lw=2.5)
            ax.plot(mean, y, "o", ms=8, color=colour)
        ax.set(title=task.capitalize(), xlabel="test success (%)", xlim=(0, 102))
        ax.set_yticks(ticks, order)
        ax.grid(axis="x", alpha=0.3)
    axes[0].invert_yaxis()
    fig.savefig(ROOT / "docs" / "results.png")
    plt.close(fig)


def main() -> None:
    table = results()
    draw_scores()
    draw_results(table)
    out = []
    for task in ("square", "can"):
        out.append(f"## {task.capitalize()}\n")
        out.append("| Training data | Demos | Time steps | Success | 95% interval "
                   "| Range over seeds | Seeds |")  # fmt: skip
        out.append("|---|---|---|---|---|---|---|")
        extra = FOLLOW_UP if task == "square" else []
        for c in PART_A + PART_B + extra:
            rows = table[task, c].values()
            v = [100 * r["success"] for r in rows]
            m, lo, hi = bootstrap(v)
            n = np.mean([r["demos"] for r in rows])
            steps = np.mean([r["steps"] for r in rows])
            out.append(f"| {c} | {n:.0f} | {steps:,.0f} | {m:.1f}% | {lo:.1f} to {hi:.1f} "
                       f"| {min(v):.0f} to {max(v):.0f} | {len(v)} |")  # fmt: skip
        out.append("\nPaired differences in percentage points:\n")
        out.append("| Comparison | Difference | 95% interval |")
        out.append("|---|---|---|")
        for a, b in PAIRS + (FOLLOW_UP_PAIRS if extra else []):
            (m, lo, hi), _ = paired(table, task, a, b)
            out.append(f"| {a} vs {b} | {100 * m:+.1f} | {100 * lo:+.1f} to {100 * hi:+.1f} |")
        out.append("\nHow failed trials ended:\n")
        out.append("| Training data | never lifted | lifted, not placed |")
        out.append("|---|---|---|")
        for c in PART_A + PART_B:
            rows = table[task, c].values()
            total = sum(r["trials"] for r in rows)
            share = [sum(r["outcomes"].get(k, 0) for r in rows) / total
                     for k in ("never lifted", "lifted, not placed")]  # fmt: skip
            out.append(f"| {c} | {share[0]:.1%} | {share[1]:.1%} |")
        out.append("\nBetter against worse operators, how well each measure tells them apart:\n")
        out.append("| " + " | ".join(grade_table(task)) + " |")
        out.append("|" + "---|" * 6)
        out.append("| " + " | ".join(f"{v:.2f}" for v in grade_table(task).values()) + " |")
        out.append("\nShare of recordings rejected by the fault checks:\n")
        out.append("| " + " | ".join(fault_table(task)) + " |")
        out.append("|" + "---|" * 3)
        out.append("| " + " | ".join(f"{v:.1%}" for v in fault_table(task).values()) + " |\n")
    out.append("## Starting angle of the nut (Square)\n")
    out += angle_table()
    lo8, hi8 = wilson(8, 10)
    lo6, hi6 = wilson(6, 10)
    out.append("## How many trials are enough?\n")
    out.append(f"8 of 10 is {lo8:.0%} to {hi8:.0%}; 6 of 10 is {lo6:.0%} to {hi6:.0%}; "
               f"Fisher p = {same_policy_p(8, 6, 10):.2f}. Telling 80% from 60% apart needs about "
               f"{trials_needed(0.8, 0.6)} trials each; 80% from 75% needs "
               f"{trials_needed(0.8, 0.75)}.")  # fmt: skip
    text = "# Results\n\nMade by `python -m demoq.report` from `runs.jsonl`.\n\n" + "\n".join(out)
    (ROOT / "results" / "RESULTS.md").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
