from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dataset.mvtec_dataset import MVTecDataset, summarize_dataset
from utils.config import resolve_project_path
from utils.device import require_cuda


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="检查 MVTec AD 数据集结构。")
    parser.add_argument("--data-root", default="data/mvtec")
    parser.add_argument("--category", required=True)
    parser.add_argument("--image-size", type=int, default=256)
    return parser


def main() -> None:
    args = build_argparser().parse_args()
    require_cuda()
    data_root = resolve_project_path(args.data_root)
    train_set = MVTecDataset(data_root=data_root, category=args.category, mode="train", image_size=args.image_size)
    test_set = MVTecDataset(data_root=data_root, category=args.category, mode="test", image_size=args.image_size)
    train_summary = summarize_dataset(train_set)
    test_summary = summarize_dataset(test_set)
    first = test_set[0]
    output = {
        "data_root": str(data_root),
        "train": train_summary,
        "test": test_summary,
        "first_test_sample": {
            "image_path": first["image_path"],
            "label": int(first["label"]),
            "mask_path": first["mask_path"],
            "image_shape": list(first["image"].shape),
            "mask_shape": list(first["mask"].shape),
        },
    }
    print(json.dumps(output, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

