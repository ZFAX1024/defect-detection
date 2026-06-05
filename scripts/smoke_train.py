from __future__ import annotations

import argparse
import sys
from argparse import Namespace
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from train.train_baseline import train_autoencoder
from train.train_efficientad import train_efficientad


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="只跑少量 batch 的训练 smoke test。")
    parser.add_argument("--model", choices=["autoencoder", "efficientad"], required=True)
    parser.add_argument("--category", required=True)
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--max-steps", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--teacher-checkpoint", default=None)
    return parser


def main() -> None:
    args = build_argparser().parse_args()
    output = f"checkpoints/smoke/{args.model}_{args.category}_smoke.pth"
    if args.model == "autoencoder":
        train_autoencoder(
            Namespace(
                config="configs/baseline_autoencoder.yaml",
                data_root=args.data_root,
                category=args.category,
                epochs=1,
                batch_size=args.batch_size,
                max_steps=args.max_steps,
                output=output,
            )
        )
    else:
        train_efficientad(
            Namespace(
                config="configs/efficientad.yaml",
                data_root=args.data_root,
                category=args.category,
                epochs=1,
                batch_size=args.batch_size,
                max_steps=args.max_steps,
                output=output,
                teacher_checkpoint=args.teacher_checkpoint,
            )
        )
    print(f"Smoke checkpoint: {PROJECT_ROOT / output}")


if __name__ == "__main__":
    main()
