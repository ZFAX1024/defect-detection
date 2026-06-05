from __future__ import annotations

import argparse
import sys
from pathlib import Path

from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils.config import resolve_project_path
from utils.device import require_cuda
from utils.inference import load_model_from_checkpoint, predict_image
from utils.visualization import image_to_rgb_array, save_detection_images


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="单图推理 smoke test。")
    parser.add_argument("--model", choices=["autoencoder", "efficientad"], required=True)
    parser.add_argument("--image", required=True)
    parser.add_argument("--category", default="bottle")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--output-dir", default="results/smoke_infer")
    parser.add_argument("--image-size", type=int, default=256)
    return parser


def main() -> None:
    args = build_argparser().parse_args()
    device = require_cuda()
    image_path = resolve_project_path(args.image)
    checkpoint = args.checkpoint or f"checkpoints/smoke/{args.model}_{args.category}_smoke.pth"
    checkpoint_path = resolve_project_path(checkpoint)

    model, metadata = load_model_from_checkpoint(args.model, checkpoint_path, device=device)
    anomaly_map, score = predict_image(
        args.model,
        model,
        image_path=image_path,
        device=device,
        image_size=args.image_size,
    )
    threshold = float(metadata.get("threshold", 0.5))
    image_rgb = image_to_rgb_array(Image.open(image_path))
    paths = save_detection_images(
        output_dir=resolve_project_path(args.output_dir),
        image_name=image_path.name,
        image_rgb=image_rgb,
        anomaly_map=anomaly_map,
    )
    result = "异常" if score > threshold else "正常"
    print(f"model={args.model}")
    print(f"image={image_path}")
    print(f"checkpoint={checkpoint_path}")
    print(f"score={score:.6f}, threshold={threshold:.6f}, result={result}")
    print(f"heatmap={paths['heatmap']}")
    print(f"overlay={paths['overlay']}")


if __name__ == "__main__":
    main()
