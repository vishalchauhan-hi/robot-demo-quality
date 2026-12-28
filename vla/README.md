# Repair or delete? The same question with a model that sees

The main project showed that a simple check finds recordings whose commands were stored too late. The usual next step is to delete them. This part asks whether it is better to measure the delay and move the commands back.

The model is [SmolVLA](https://arxiv.org/abs/2506.01844), a small vision-language-action model. It works from two camera pictures, the gripper position and one sentence. It is not told where the object is.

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

## What was done

**Data.** The 300 multi-human `Square` demonstrations from robomimic. They come without pictures, but they hold the full simulator state, so I drew the pictures from that.

**Damage.** 40 recordings were set aside as trusted. In 182 of the other 260, the commands were stored 3 to 10 steps (0.15 to 0.5 seconds) too late.

**Finding and repairing.** The check from the main project compares the commands with the arm's real motion. It found all 182 damaged recordings and flagged no healthy one, for each seed. The repair takes the measured delay, subtracts the usual one, and shifts the commands back. It never sees the true delay. It was exactly right in 40% to 59% of the recordings and never more than one step off.

**Training and testing.** 20,000 steps for every model, about four hours each on one RTX 4000 Ada. Then 200 trials of 20 seconds, with the same starting positions for all models. The last checkpoint always gives the reported number.

On `Can`, one model trained on healthy recordings reached 94.5%. That leaves little room to see an effect, so the comparison was run on `Square`, by a rule fixed in advance.

## Limits

- One task, one model type, three seeds, simulation only.
- I added the delays myself, and the delay is the same all through a recording. That makes it easy to measure. Real delays can jump or drift.
- 61% of the recordings were damaged. With fewer bad recordings, deleting would cost less and the gap would probably be smaller.
- Deleting left 118 recordings and repairing kept all 300. Most of the gain probably comes from keeping that data. All models train for the same number of steps.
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
```

Both scripts can be stopped and started again. Finished work is skipped. New scores go to `vla/scores.jsonl`. The table and figure are made from the saved ones in `results/` with `uv run python vla/report.py`, from the main folder.

## Credits

[SmolVLA](https://arxiv.org/abs/2506.01844) and [LeRobot](https://github.com/huggingface/lerobot) by Hugging Face. Data and simulator as in the main project.
