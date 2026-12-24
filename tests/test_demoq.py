import numpy as np
import pytest

from demoq import data
from demoq.checks import CLUMSY, angle_group, broken, clumsiness, fit_limits, lag, stuck
from demoq.data import Demo
from demoq.faults import corrupt, late_actions, stuck_object
from demoq.policy import Config, _axes, chunks, features, train
from demoq.run import FOLLOW_UP, PART_A, PART_B, choose
from demoq.stats import bootstrap, same_policy_p, trials_needed, wilson

needs_data = pytest.mark.skipif(not data.path("square").exists(), reason="dataset not downloaded")


def fake_demo(seed: int, steps: int = 120, operator: str = "better_operator_1") -> Demo:
    """A made-up recording: smooth random motion that follows the commands one step later."""
    rng = np.random.default_rng(seed)
    act = np.zeros((steps, 7))
    walk = np.cumsum(rng.normal(size=(steps, 3)), axis=0)
    act[:, :3] = np.clip(np.diff(walk, axis=0, prepend=0) * 0.3, -1, 1)
    act[:, 6] = np.where(np.arange(steps) < steps // 3, -1, 1)
    moved = np.concatenate([np.zeros((1, 3)), 0.02 * act[:-1, :3]])
    pos = np.cumsum(moved, axis=0)
    quat = np.tile([0.0, 0, 0, 1], (steps, 1))
    return Demo(f"demo_{seed}", operator, pos, quat, np.zeros((steps, 2)), pos.copy(), quat, act)


@pytest.fixture(scope="module")
def healthy():
    return [fake_demo(i) for i in range(30)]


def test_axes_ignore_quaternion_sign():
    q = np.random.default_rng(0).normal(size=(5, 4))
    np.testing.assert_allclose(_axes(q), _axes(-q))
    np.testing.assert_allclose(_axes(np.array([0.0, 0, 0, 1])), [1, 0, 0, 0, 1, 0])


def test_chunks_are_the_next_actions(healthy):
    d = healthy[0]
    x, y = chunks([d], 4)
    assert x.shape == (len(d), 23)
    np.testing.assert_allclose(y[10].reshape(4, 7), d.act[10:14], atol=1e-6)
    np.testing.assert_allclose(y[-1].reshape(4, 7), np.repeat(d.act[-1:], 4, 0), atol=1e-6)


def test_lag_check_finds_the_added_delay(healthy):
    for d in healthy[:10]:
        shifted = Demo(**{**d.__dict__, "act": np.roll(d.act, 5, axis=0)})
        assert lag(d) - lag(shifted) == 5


def test_stuck_check_ignores_a_resting_object(healthy):
    d = healthy[0]
    assert stuck(d) == 0
    resting = Demo(**{**d.__dict__, "obj_pos": np.zeros_like(d.obj_pos)})
    resting.act = d.act.copy()
    resting.act[:, 6] = -1  # gripper open, so the object is allowed to stay still
    assert stuck(resting) == 0


def test_fault_checks_pass_healthy_and_reject_damaged(healthy):
    limits = fit_limits(healthy[:20])
    rng = np.random.default_rng(0)
    assert not any(broken(d, limits) for d in healthy[20:])
    assert all("lag" in broken(late_actions(d, rng), limits) for d in healthy[20:])
    assert all("stuck" in broken(stuck_object(d, rng), limits) for d in healthy[20:])


def test_corrupt_labels_match_the_changes(healthy):
    out, labels = corrupt(healthy, 0.5, seed=0)
    assert sum(x != "healthy" for x in labels) == 15
    for before, after, label in zip(healthy, out, labels, strict=True):
        assert (before is after) == (label == "healthy")


def test_clumsiness_prefers_the_shorter_of_two_copies():
    short, long = fake_demo(1, 100), fake_demo(1, 300)
    score = clumsiness([short, long])
    assert score[0] < score[1] and len(CLUMSY) == 5


def test_training_lowers_the_error(healthy):
    cfg = Config(updates=200, width=64)
    first, last = train(healthy[:5], cfg, 0, save_at=(0.01, 1.0))
    x, y = chunks(healthy[:5], cfg.chunk)

    def error(policy):
        import torch

        with torch.no_grad():
            return float((policy(torch.from_numpy(x)) - torch.from_numpy(y)).abs().mean())

    assert error(last) < error(first)


def test_statistics():
    lo, hi = wilson(8, 10)
    assert lo == pytest.approx(0.490, abs=0.001) and hi == pytest.approx(0.943, abs=0.001)
    assert same_policy_p(8, 6, 10) > 0.5
    assert 75 <= trials_needed(0.8, 0.6) <= 90
    assert bootstrap([1, 1, 1]) == (1, 1, 1)


@needs_data
def test_conditions_have_the_planned_size():
    demos = data.load("square")
    assert len(demos) == 300 and sum(d.grade == "worse" for d in demos) == 100
    for c in PART_A:
        assert len(choose(demos, c, 0)) == (300 if c == "all" else int(c.split()[1]))
    a, b, c = (choose(demos, name, 0) for name in PART_B)
    assert len(a) == 300 and len(b) == len(c) < 300


@needs_data
def test_grades_never_affect_the_checks():
    demos = data.load("square")
    before = [d.name for d in choose(demos, "checks 200", 0)]
    for d in demos:
        d.operator = "hidden_operator_0"
    assert [d.name for d in choose(demos, "checks 200", 0)] == before


@needs_data
def test_simulator_trials_are_repeatable():
    from demoq.sim import Sim

    sim = Sim("square")
    a = features(sim.reset(3))
    sim.step(np.ones(7))
    np.testing.assert_allclose(features(sim.reset(3)), a, atol=1e-6)


@needs_data
def test_balanced_choice_keeps_every_starting_angle():
    demos = data.load("square")
    kept = choose(demos, FOLLOW_UP[0], 0)
    share = np.bincount(angle_group(kept), minlength=8) / np.bincount(angle_group(demos))
    assert len({d.name for d in kept}) == 200
    assert share.max() - share.min() < 0.06
