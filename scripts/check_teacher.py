from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.efficientad import PDNSmall, load_pdn_teacher_weights
from utils.config import resolve_project_path
from utils.device import require_cuda


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="检查 EfficientAD 预训练 PDN-S teacher 权重。")
    parser.add_argument("--checkpoint", default="weights/efficientad/pdn_small_teacher.pth")
    parser.add_argument("--feature-channels", type=int, default=384)
    parser.add_argument("--expected-height", type=int, default=56)
    parser.add_argument("--expected-width", type=int, default=56)
    return parser


@torch.no_grad()
def main() -> None:
    args = build_argparser().parse_args()
    device = require_cuda()
    checkpoint_path = resolve_project_path(args.checkpoint)

    teacher = PDNSmall(out_channels=args.feature_channels, padding=False, normalize_in_pdn=True).to(device)
    load_pdn_teacher_weights(teacher, checkpoint_path, device=device)
    teacher.eval()

    sample = torch.zeros(1, 3, 256, 256, device=device)
    output = teacher(sample)
    expected_shape = [1, args.feature_channels, args.expected_height, args.expected_width]
    output_shape = list(output.shape)
    if output_shape != expected_shape:
        raise RuntimeError(f"PDN-S 输出形状不匹配：expected={expected_shape}, actual={output_shape}")

    info = {
        "checkpoint": str(checkpoint_path),
        "device": str(device),
        "feature_channels": args.feature_channels,
        "output_shape": output_shape,
        "expected_shape": expected_shape,
        "ok": True,
    }
    print(json.dumps(info, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
