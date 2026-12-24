"""Run every condition in docs/PLAN.md. Finished runs are kept, so it can be stopped and resumed."""

from __future__ import annotations

import argparse
import json
import os
import time
from collections import Counter
from multiprocessing import get_context

import numpy as np
import torch

from .checks import angle_group, broken, clumsiness, duration, fit_limits
from .data import ROOT, Demo, download, load
from .faults import corrupt
from .policy import Config, rollout, train

OUT = ROOT / "results" / "runs.jsonl"
VALIDATION, TEST = 1_000_000, 2_000_000  # trial seeds; tuning used 500_000 and up
PART_A = ["all"] + [
    f"{how} {n}" for n in (200, 100) for how in ("checks", "shortest", "random", "grades")
]
PART_B = ["damaged", "damaged, checked", "damaged, random"]
FOLLOW_UP = ["balanced 200"]  # Square only, added after the main results


def choose(demos: list[Demo], condition: str, seed: int) -> list[Demo]:
    """Build the training set for one condition."""
    rng = np.random.default_rng([seed, 11])
    if condition == "all":
        return demos
    if condition in PART_B:
        # Trusted recordings are set aside first, so they are never damaged.
        order = rng.permutation(len(demos))
        trusted, rest = [demos[i] for i in order[:40]], [demos[i] for i in order[40:]]
        damaged, _ = corrupt(rest, 0.3, seed)
        limits = fit_limits(trusted)
        passed = [d for d in damaged if not broken(d, limits)]
        if condition == "damaged":
            return trusted + damaged
        if condition == "damaged, checked":
            return trusted + passed
        keep = rng.permutation(len(damaged))[: len(passed)]
        return trusted + [damaged[i] for i in keep]
    how, n = condition.split()
    n = int(n)
    if how == "random":
        return [demos[i] for i in rng.permutation(len(demos))[:n]]
    if how == "grades":
        wanted = {200: ("better", "okay"), 100: ("better",)}[n]
        return [d for d in demos if d.grade in wanted]
    if how == "balanced":
        # Rank inside each starting angle, so that no angle loses more than the others.
        score, group = clumsiness(demos), angle_group(demos)
        for g in np.unique(group):
            here = np.flatnonzero(group == g)
            order = here[np.argsort(score[here], kind="stable")]
            score[order] = (np.arange(len(here)) + 0.5) / len(here)
        return [demos[i] for i in np.argsort(score, kind="stable")[:n]]
    score = clumsiness(demos) if how == "checks" else np.array([duration(d) for d in demos])
    return [demos[i] for i in np.argsort(score, kind="stable")[:n]]


def one_run(job: tuple) -> dict:
    from .sim import Sim

    task, condition, seed, cfg, trials = job
    torch.set_num_threads(1)
    began = time.time()
    data = choose(load(task), condition, seed)
    policies = train(data, cfg, seed)
    sim = Sim(task)
    val = [
        sum(rollout(p, sim, VALIDATION + i)["outcome"] == "success" for i in range(20))
        for p in policies
    ]
    best = max(range(len(val)), key=lambda i: (val[i], i))  # ties go to the later one
    test = [rollout(policies[best], sim, TEST + i) for i in range(trials)]
    outcomes = Counter(r["outcome"] for r in test)
    won = [r["steps"] for r in test if r["outcome"] == "success"]
    return {
        "task": task,
        "condition": condition,
        "seed": seed,
        "demos": len(data),
        "steps": sum(len(d) for d in data),
        "validation": val,
        "checkpoint": best,
        "trials": trials,
        "outcomes": dict(outcomes),
        "success": outcomes["success"] / trials,
        "median_steps": float(np.median(won)) if won else None,
        "minutes": round((time.time() - began) / 60, 1),
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tasks", nargs="+", default=["square", "can"])
    p.add_argument("--conditions", nargs="+", default=PART_A + PART_B + FOLLOW_UP)
    p.add_argument("--seeds", type=int, default=8)
    p.add_argument("--trials", type=int, default=100)
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) - 4))
    p.add_argument("--quick", action="store_true", help="tiny run to check the installation")
    a = p.parse_args()
    cfg, out = Config(), OUT
    if a.quick:
        cfg, out = Config(updates=100, width=64), OUT.with_name("quick.jsonl")
        a.seeds, a.trials = 1, 2
    for task in a.tasks:
        download(task)
    out.parent.mkdir(exist_ok=True)
    done = set()
    if out.exists() and not a.quick:
        rows = [json.loads(line) for line in out.read_text().splitlines()]
        done = {(r["task"], r["condition"], r["seed"]) for r in rows}
    # Seed by seed, so an interrupted run still has every condition for the first seeds.
    jobs = [
        (t, c, s, cfg, a.trials)
        for t in a.tasks
        for s in range(a.seeds)
        for c in a.conditions
        if (t, c, s) not in done and (t == "square" or c not in FOLLOW_UP)
    ]
    print(f"{len(jobs)} runs to do, {len(done)} already finished", flush=True)
    with get_context("spawn").Pool(a.workers, maxtasksperchild=4) as pool, out.open("a") as f:
        for i, r in enumerate(pool.imap_unordered(one_run, jobs), 1):
            f.write(json.dumps(r) + "\n")
            f.flush()
            print(f"[{i}/{len(jobs)}] {r['task']} | {r['condition']} | seed {r['seed']} | "
                  f"{r['success']:.0%} | {r['minutes']} min", flush=True)  # fmt: skip


if __name__ == "__main__":
    main()
