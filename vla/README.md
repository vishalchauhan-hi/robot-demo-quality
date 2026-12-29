# Repair or delete? The same question with a model that sees

The main project showed that a simple check finds recordings whose commands were stored too late. The usual next step is to delete them. This part asks whether it is better to measure the delay and move the commands back. It was tested twice: with a delay that stays the same through a recording, and with one that changes on the way.

The model is [SmolVLA](https://arxiv.org/abs/2506.01844), a small vision-language-action model. It works from two camera pictures, the gripper position and one sentence. It is not told where the object is.

![300 recordings, three treatments, the same training and the test result](../docs/test.png)

![Success for each training set](../docs/vla.png)

*Dots are single models, bars are averages over three seeds.*

| Training data | Recordings | Seed 0 | Seed 1 | Seed 2 | Mean |
|---|---|---|---|---|---|
| damaged, left in | 300 | 25.5% | 23.0% | 22.5% | 23.7% |
| damaged, deleted | 118 | 36.5% | 36.5% | 39.0% | 37.3% |
| **damaged, repaired** | 300 | 56.5% | 57.5% | 60.5% | **58.2%** |
| healthy | 300 | 57.5% | 57.0% | 53.5% | 56.0% |

**Repairing beat deleting by 20.8 points** (95% interval 18.9 to 22.7, three seeds). This was named as the main comparison before any score was known. The repaired models did about as well as the healthy ones: the difference is 2.2 points with an interval from -8.4 to 12.7, so it could go either way.

All numbers are in [results/RESULTS.md](results/RESULTS.md), the plan is in [PLAN.md](PLAN.md), and every single trial is in [results/scores.jsonl](results/scores.jsonl).

## When the delay changes

A real delay can jump, for example when a buffer fills up, or drift when two clocks run apart. So I ran the test again with 182 recordings damaged in a new way. In half of them the delay jumps once by at least 3 steps, in the other half it grows slowly from 0 to between 5 and 10 steps.

I compared two repairs. The simple one uses one delay for the whole recording, as above. The new one, in [repair.py](repair.py), finds a delay for every step. It learns from the 40 trusted recordings how the gripper answers to commands, checks how well each possible delay explains the motion at each step, and takes the cheapest path through them. Changing the delay has a cost, so quiet moments follow their neighbours. The path search is the well-known Viterbi algorithm.

![How the repair finds a delay that jumps](../docs/path.png)

*One recording in which I made the delay jump from 2 to 8 steps. Dark areas are delays that do not explain the motion. The repair never sees the true delay. It changes a little early here, because both delays fit equally well just before the jump.*

![Success when the delay changes](../docs/vla_changing.png)

| Training data | Seed 0 | Seed 1 | Seed 2 | Mean |
|---|---|---|---|---|
| damaged, deleted | 39.0% | 40.0% | 37.0% | 38.7% |
| repaired, one delay | 58.5% | 51.0% | 52.0% | 53.8% |
| **repaired, step by step** | 56.5% | 53.0% | 60.0% | **56.5%** |
| healthy (same models as above) | 57.5% | 57.0% | 53.5% | 56.0% |

**Repairing step by step beat deleting by 17.8 points** (95% interval 5.4 to 30.3). This was the main comparison, named in advance.

**It did not clearly beat the simple repair.** The difference is 2.7 points with an interval from -9.8 to 15.2, and the simple repair was ahead in one of the three seeds. The new repair does find the timing much better. After the simple repair the commands were still about 2.1 steps (0.1 seconds) off on average. After the new one it was 0.2 steps for jumps and 0.6 for drifts. In this test that accuracy did not turn into a clear gain in success. Three seeds cannot rule out a small one.

So for delays of this size I would start with the simple repair.

### Timing test of the repair

Before training these models I measured how far off the commands are after each repair. The settings were chosen on `Can`. These are the numbers for `Square`, as the average error in steps of 0.05 seconds over three seeds with 260 recordings each:

| Delay | Not repaired | One delay | Sliding window | Step by step |
|---|---|---|---|---|
| none | 0.00 | 0.16 | 0.18 | 0.09 |
| constant | 6.51 | 0.49 | 0.50 | 0.11 |
| jump | 5.04 | 2.12 | 0.75 | 0.22 |
| drift | 3.79 | 2.14 | 0.74 | 0.58 |

On slow drifts the gain over a simple sliding window is small, and one seed shows none.

## What was done

**Data.** The 300 multi-human `Square` demonstrations from robomimic. They come without pictures, but they hold the full simulator state, so I drew the pictures from that.

**Damage.** 40 recordings were set aside as trusted. In 182 of the other 260, the commands were stored 3 to 10 steps (0.15 to 0.5 seconds) too late.

**Finding and repairing.** The check from the main project compares the commands with the arm's real motion. It found all 182 damaged recordings and flagged no healthy one, for each seed. The repair takes the measured delay, subtracts the usual one, and shifts the commands back. It never sees the true delay. It was exactly right in 40% to 59% of the recordings and never more than one step off.

With changing delays, one detector chose the recordings for all three training sets, so only the treatment differs. It found 182, 182 and 180 of the 182 damaged recordings and flagged 2, 0 and 1 healthy ones.

**Training and testing.** 20,000 steps for every model, about four hours each on one RTX 4000 Ada. Then 200 trials of 20 seconds, with the same starting positions for all models. The last checkpoint always gives the reported number.

On `Can`, one model trained on healthy recordings reached 94.5%. That leaves little room to see an effect, so the comparison was run on `Square`, by a rule fixed in advance.

## Limits

- One task, one model type, three seeds, simulation only.
- I added the delays myself, also the changing ones, and the simulator gives noise-free positions. Real delays will be harder to measure.
- With changing delays I did not train on the damaged recordings as they are, so I cannot say how much a changing delay hurts.
- 61% of the recordings were damaged. With fewer bad recordings, deleting would cost less and the gap would probably be smaller.
- Deleting left 116 to 119 recordings and repairing kept all 300. Most of the gain probably comes from keeping that data. All models train for the same number of steps.
- All models face the same 200 starts, so the interval does not cover other starts.
- Replaying the recorded commands without looking solved the task in only 3 of 6 recordings I tried, so the simulator does not repeat the recordings exactly.
- These scores cannot be compared with the main project. That model was told the object position.

## Run it

Needs Linux and an NVIDIA graphics card. I used Ubuntu under Windows and 20 GB of card memory. Keep about 200 GB of disk free: every training set and every saved model takes several GB.

```bash
uv run python -c "from demoq.data import download; [download(t) for t in ('can', 'square')]"
cd vla
uv sync
./night.sh | tee night.log          # pictures, healthy models, first scores
./two_days.sh | tee two_days.log    # the repair test, about two days
./changing.sh | tee changing.log    # delays that change, about a day and a half
```

The scripts can be stopped and started again. Finished work is skipped. New scores go to `vla/scores.jsonl`. The table and figure are made from the saved ones in `results/` with `uv run python vla/report.py`, from the main folder. The explaining pictures come from `vla/figures.py`. The timing test needs no graphics card: `uv run python vla/test_repair.py square --seeds 1`.

## Credits

Project by [Vishal Chauhan](https://vishalchauhan-hi.github.io).

[SmolVLA](https://arxiv.org/abs/2506.01844) and [LeRobot](https://github.com/huggingface/lerobot) by Hugging Face. Data and simulator as in the main project.
