from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="按类别运行正式实验。")
    parser.add_argument("--config", required=True)
    parser.add_argument("--skip-train", action="store_true")
    parser.add_argument("--skip-test", action="store_true")
    parser.add_argument("--pixel-auroc", action="store_true")
    return parser


def run_command(command: list[str]) -> None:
    print(" ".join(command))
    subprocess.run(command, cwd=PROJECT_ROOT, check=True)


def main() -> None:
    args = build_argparser().parse_args()
    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = PROJECT_ROOT / config_path
    with config_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}

    category = cfg["category"]
    data_root = cfg.get("data_root", "data/mvtec")
    epochs = str(cfg.get("epochs", 20))
    batch_size = str(cfg.get("batch_size", 8))
    models = cfg.get("models", ["efficientad"])

    for model in models:
        if model not in {"efficientad", "autoencoder"}:
            raise ValueError(f"未知模型：{model}")

        train_script = "train/train_efficientad.py" if model == "efficientad" else "train/train_baseline.py"
        test_script = "test/test_efficientad.py" if model == "efficientad" else "test/test_baseline.py"

        if not args.skip_train:
            run_command(
                [
                    sys.executable,
                    train_script,
                    "--category",
                    category,
                    "--data-root",
                    data_root,
                    "--epochs",
                    epochs,
                    "--batch-size",
                    batch_size,
                ]
            )

        if not args.skip_test:
            command = [
                sys.executable,
                test_script,
                "--category",
                category,
                "--data-root",
                data_root,
                "--batch-size",
                "1",
            ]
            if args.pixel_auroc:
                command.append("--pixel-auroc")
            run_command(command)


if __name__ == "__main__":
    main()
