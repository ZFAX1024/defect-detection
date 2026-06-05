from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from test.evaluate import evaluate_model
from utils.config import load_yaml, resolve_project_path


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="测试使用预训练 PDN teacher 的 EfficientAD。")
    parser.add_argument("--config", default="configs/efficientad.yaml")
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--category", default=None)
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--result-dir", default=None)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--save-images", type=int, default=20)
    parser.add_argument("--pixel-auroc", action="store_true")
    return parser


def main() -> None:
    args = build_argparser().parse_args()
    cfg = load_yaml(resolve_project_path(args.config))
    category = args.category or cfg["data"]["category"]
    checkpoint = args.checkpoint or (Path(cfg["output"]["checkpoint_dir"]) / category / "best.pth")
    result_dir = args.result_dir or cfg["output"]["result_dir"]
    metrics = evaluate_model(
        model_name="efficientad",
        data_root=args.data_root or cfg["data"]["root"],
        category=category,
        checkpoint_path=checkpoint,
        result_dir=result_dir,
        image_size=int(cfg["data"]["image_size"]),
        batch_size=args.batch_size,
        num_workers=int(cfg["data"].get("num_workers", 0)),
        save_images=args.save_images,
        compute_pixel_auroc=args.pixel_auroc,
    )
    print(json.dumps(metrics, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
