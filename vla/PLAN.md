# Plan: training a robot model that sees

Written on 25 December 2026, before any score was known. The text below is as it was then. Part 3 was added later the same day, before any `Square` score was known. Results are in [README.md](README.md). The runs behind the "earlier sign" were a small pilot and are not in this repository.

## Part 1: healthy recordings

**Question.** Does SmolVLA, a small vision-language-action model, learn our two tasks from camera pictures when the recordings are healthy? This comes first. Without a good healthy score, a later comparison of late, deleted and repaired recordings would mean nothing.

**Data.** The same open recordings as in `robot-demo-quality`: robomimic multi-human `Can` and `Square`, 300 demonstrations each. They have no pictures, but they hold the full simulator state at every step, so the pictures are drawn from that (`make_data.py`). `check_render.py` compares the drawn scene with the recording.

**What the model gets.** Two 256 x 256 pictures (fixed camera and wrist camera), the gripper position, rotation and fingers, and one sentence. It does not get the object position. The earlier project did, so the two scores are not a fair comparison of models.

**Training.** Start from `lerobot/smolvla_base`, LeRobot's own settings, 32 samples at a time, 20,000 steps, saved every 5,000. One seed here, two more in part 2.

**Test.** 200 trials, 20 seconds each. The first 100 starts are the same as in the earlier project. The robot carries out 16 actions before looking again. The final model gives the reported number. It is fixed now, so we cannot pick the luckiest checkpoint afterwards.

## Part 2: repair or delete?

**Question.** Some recordings store the robot's commands too late. The usual answer is to delete them. Is it better to measure the delay and move the commands back?

**Earlier sign.** With a small model that was told the object position (Square, 4 seeds): left in 37.3%, deleted 56.8%, repaired 67.0%, healthy 71.8%. This part asks whether the same holds for a model that works from pictures.

**Damage.** 40 recordings are set aside as known-healthy. In 70% of the other 260, commands are stored 3 to 10 steps (0.15 to 0.5 seconds) too late. The same seed damages the same recordings in every condition.

| Condition | Training set |
|---|---|
| healthy | all 300, undamaged (the best case) |
| left in | damaged recordings used as they are |
| deleted | recordings that fail the timing check are removed |
| repaired | the same check, but the delay is measured and undone |

The repair never sees the true delay.

**Task.** Square if its healthy model reaches at least 25% in part 1, otherwise Can, otherwise the test is not run.

**Runs.** Seeds 0, 1 and 2 for each condition, same training steps for all. Seeds are done one after another, so the test is still balanced if it has to stop early.

**Main comparison.** Repaired minus deleted, paired by seed. All results are reported, whichever way they go.

**Limits.** Three seeds give a rough size of the effect, not a final proof. The delay is constant within a recording, which makes it easy to find. Real delays can drift. The repaired set also holds more recordings than the deleted set, and that is the point of repairing, but it means the gain comes from keeping data, not from better data. Everything is simulation.

## Part 3: when the delay changes

Written on 25 December 2026. Known at that time: the healthy Can score (94.5%). No Square score and no score from part 2.

**Question.** In part 2 the delay is the same through a recording. Real delays can jump or drift. Is it then still better to repair than to delete, and does the new repair (`repair.py`, a delay for every step) beat the first one (one delay per recording)?

**Damage.** As in part 2, 40 trusted recordings and 70% of the other 260 damaged. Half get a sudden change between two delays of 0 to 10 steps, at least 3 apart. Half get a slow drift from 0 to 5-10 steps.

| Condition | Recordings with a delay |
|---|---|
| ch_deleted | removed |
| ch_first | moved back by one delay |
| ch_path | moved back step by step |

One detector picks the recordings for all three conditions, so only the treatment differs. It flags a recording when the old check fails or when the found delay is 2 steps or more in at least 20% of it. That limit was chosen on Can, because a first limit of 5% flagged 19 of 78 healthy Square recordings.

**Runs.** The task of part 2, seeds 0, 1 and 2, same training and test as before, final checkpoint only. Settings of the repair were chosen on Can timing and stay fixed.

**Main comparison.** ch_path minus ch_deleted, paired by seed. **Second.** ch_path minus ch_first. Healthy runs from parts 1 and 2 are the reference. All results are reported, whichever way they go.

**Limits.** Those of part 2. There is no "left in" condition here, so this part does not say how much a changing delay hurts. The timing test of the repair used Square recordings before this part was run, with settings already fixed.
