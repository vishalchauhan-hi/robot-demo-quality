# robot-demo-quality

Some recordings in a robot dataset are bad. Should we find them and delete them, or can they be repaired?

![One recording as it happened, stored late, and repaired](docs/idea.png)

*One recording from the data: a person moves a simulated robot arm. When the commands are stored 0.4 seconds late (orange), they no longer match what the arm did (grey). The repair measures the delay and moves the commands back (blue).*

## The short answer

| Question | Answer | Test success on Square |
|---|---|---|
| Commands stored late: delete or repair? | **Repair** | 58.2% repaired, 37.3% deleted |
| The same, but the delay changes on the way? | **Repair** | 56.5% repaired, 38.7% deleted |
| Slow or clumsy, but valid: delete? | **Keep** | 70.5% with all 300, 63.4% with the 200 cleanest |

The first two rows use SmolVLA, a vision-language-action model that works from camera pictures. The third uses a small model that is told where the object is, so its numbers cannot be compared with the others. Everything is simulation, and I added the delays myself.

[Repair or delete](#repair-or-delete) · [Finding bad recordings](#finding-bad-recordings) · [On a real robot](#what-i-would-do-with-this-on-a-real-robot) · [Limits](#limits) · [Run it](#run-it) · [Details of the repair test](vla/README.md)

## Repair or delete?

Throwing broken recordings away also throws away good human work. If only the timing is wrong, it can be measured and undone. I tested this with SmolVLA, a small vision-language-action model that works from camera pictures, on Square with 182 of 300 recordings stored late.

![300 recordings, three treatments, the same training and the test result](docs/test.png)

Repairing gave 58.2% success and deleting gave 37.3% (difference 20.8 points, 95% interval 18.9 to 22.7, three seeds). Healthy recordings gave 56.0%, about the same as repaired ones. I added the delays myself.

When the delay jumps or drifts during a recording, repairing still beat deleting (56.5% against 38.7%). I also wrote a new repair that finds the delay for every step. It gets the timing much closer, but it did not clearly beat the simple repair with one delay (56.5% against 53.8%, interval of the difference -9.8 to 15.2). Details, limits and code are in [vla/](vla/README.md).

## Finding bad recordings

This is the first part of the project. Can simple automatic checks find the bad recordings, and does removing them give a better robot? I used 600 recordings of six people operating a robot arm, on two tasks. I trained 200 small policies on different selections and gave each one 100 test trials in simulation.

![Square task, eight test trials](docs/square.gif)

*The first eight test trials of one policy trained on all 300 Square demonstrations. A green bar means success, a red bar means failure. Over all test trials this kind of policy succeeds 70.5% of the time.*

**Broken recordings: checking helped on the harder task.** I damaged 30% of the recordings on purpose, with late actions or a frozen object position. The checks caught every late-action recording and about 97% of the frozen ones, and rejected no healthy ones. On Square, training on what passed gave 69.0% success. Removing the same number at random gave 58.0% (difference 11.0 points, 95% interval 5.6 to 16.3). Leaving the damaged recordings in gave 64.9%, and that gap is too small to be sure about (4.1 points, -0.2 to 8.5). On Can the damage made little difference in the first place.

**Clumsy but valid recordings: on Square, removing them did not help.** This was the main comparison of this part, and the answer was no. The score separates experienced from inexperienced operators well, but the 200 "cleanest" demonstrations gave 63.4% success, about the same as 200 random ones (62.8%) and worse than all 300 (70.5%). On the easier Can task the same choice beat random (97.8% against 93.5%) and matched using everything with a third less data.

**One number did most of the work.** Duration alone tells better from worse operators as well as my five measures together. The five-part score was not clearly better for training either: it won one of four comparisons, lost one, and two were level.

**Ranking people was better than ranking recordings.** On Square, dropping the two least experienced operators gave 71.4%, eight points above dropping the 100 clumsiest recordings, and level with using everything.

![Success rates for every condition](docs/results.png)

*Small dots are single policies, large dots are averages over 8 seeds, bars are 95% intervals. Blue marks the automatic checks. All numbers are in [results/RESULTS.md](results/RESULTS.md).*

**A reason I tested, and it was wrong.** The score depends slightly on how the nut was turned at the start, so choosing by score removes more recordings at some angles than at others. After seeing the results I trained eight more policies on the cleanest two thirds *at every angle*. They reached 62.6%, no better than before, so lost angles do not explain it. I still do not know why the score fails on Square. One thing I have not ruled out is the amount of data: the cleanest 200 recordings hold about half as many time steps as all 300.

## What I would do with this on a real robot

- Check every recording for timing errors automatically. It is cheap and the errors are clear.
- If the delay can be measured, repair the recording. Delete it only when it cannot be repaired.
- Do not delete slow but successful demonstrations because a score says so. Train with and without them first.
- Do not trust ten test trials. 8 out of 10 against 6 out of 10 looks like progress, but Fisher's test gives p = 0.63. Telling 80% from 60% needs about 82 trials each.
- Train more than one seed. The same data gave between 60% and 76% on Square, depending only on the seed.

## How it works

**Data.** The `Can` and `Square` multi-human sets from [robomimic](https://robomimic.github.io), 300 successful demonstrations each. Operators are graded better, okay or worse. The checks never see these grades.

**Checks for broken recordings.** One compares the commands with the arm's real motion and measures the delay between them. The other looks for an object position that stays frozen while the object is being carried. Normal limits are learned from 40 trusted recordings.

**Clumsiness score.** The average rank of five measures: duration, distance travelled, idle time, regrasps and shake.

![Clumsiness score by operator grade](docs/scores.png)

**Policy.** A small neural network trained by imitation. It reads the positions of the gripper and the object, predicts the next 32 actions, carries out 16, then looks again.

**Testing.** Eight seeds per condition, the same number of training updates for all, and 100 test trials that were not used for any choice. Intervals are over seeds. The [plan](docs/PLAN.md) was written before the main runs, and the test of the starting angles is marked there as added later. The repair test has its own [plan](vla/PLAN.md).

## Limits

- Simulation only. The demonstrations are from real people, but the robot in the tests is simulated.
- The policy in the main study reads exact positions, not camera images. Only the repair test uses images.
- I added the recording faults myself, and I designed the checks knowing which faults they would face. Real faults will be harder to catch.
- Can is close to 100%, so it cannot show much improvement.
- There are many comparisons here. Only one was named as the main one before the runs, so the others are weaker evidence.
- All policies face the same 100 starting positions, so the intervals do not cover a different set of starts.
- Eight seeds is enough to see gaps of roughly ten points, not two or three.

## Run it

Needs [uv](https://docs.astral.sh/uv/). The data (about 230 MB) downloads by itself.

```bash
uv sync
uv run pytest
uv run python -m demoq.run --quick   # small check of the whole pipeline
uv run python -m demoq.run           # everything, a few hours on a laptop
uv run python -m demoq.report        # tables and figures
uv run python -m demoq.watch         # the clip above
```

Finished runs are saved one by one, so the long command can be stopped and started again. To repeat the runs from zero, move `results/runs.jsonl` away first.

## Credits

Project by [Vishal Chauhan](https://vishalchauhan-hi.github.io).

Data and tasks: Mandlekar et al., [What Matters in Learning from Offline Human Demonstrations for Robot Manipulation](https://arxiv.org/abs/2108.03298), CoRL 2021. The simulator is [robosuite](https://robosuite.ai) on [MuJoCo](https://mujoco.org). The code was written with the help of Claude Code. MIT licence.
