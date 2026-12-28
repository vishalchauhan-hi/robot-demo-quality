"""Train SmolVLA on one dataset made by make_data.py. Saves progress, and continues if restarted.

uv run python train.py can_clean
"""

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("set")
    p.add_argument("--steps", type=int, default=20_000)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--save", type=int, default=5_000)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    out = HERE / "runs" / f"{a.set}_s{a.seed}"
    last = out / "checkpoints" / "last" / "pretrained_model" / "train_config.json"
    if (out / "checkpoints" / f"{a.steps:06d}").exists():
        print("already trained:", out)
        return
    if last.exists():
        args = [f"--config_path={last}", "--resume=true"]
    elif out.exists():
        sys.exit(f"STOP: {out} exists but has no checkpoint. Look at it before starting again.")
    else:
        args = [
            "--policy.path=lerobot/smolvla_base",
            "--policy.device=cuda",
            "--policy.push_to_hub=false",
            # Drop the third camera slot of the base model: we have two cameras.
            f"--dataset.repo_id=local/{a.set}",
            f"--dataset.root={HERE / 'sets' / a.set}",
            f"--output_dir={out}",
            f"--batch_size={a.batch}",
            f"--steps={a.steps}",
            f"--save_freq={a.save}",
            f"--seed={a.seed}",
            "--num_workers=8",
            "--log_freq=100",
        ]
    sys.argv = ["lerobot-train", *args]
    from lerobot.scripts.lerobot_train import main as train

    train()


if __name__ == "__main__":
    main()
