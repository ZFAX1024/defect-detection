from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dataset.mvtec_dataset import MVTecDataset
from utils.config import ensure_dir, resolve_project_path
from utils.device import move_batch_to_device, require_cuda
from utils.inference import load_model_from_checkpoint, predict_batch
from utils.metrics import CudaTimer, image_level_auroc, pixel_level_auroc
from utils.visualization import image_to_rgb_array, save_detection_images


def evaluate_model(
    model_name: str,
    data_root: str | Path,
    category: str,
    checkpoint_path: str | Path,
    result_dir: str | Path,
    image_size: int = 256,
    batch_size: int = 1,
    num_workers: int = 0,
    threshold: float | None = None,
    save_images: int = 20,
    compute_pixel_auroc: bool = False,
) -> dict[str, float | int | str]:
    """统一测试函数。"""
    device = require_cuda()
    checkpoint_path = resolve_project_path(checkpoint_path)
    result_dir = ensure_dir(resolve_project_path(result_dir) / category / model_name)

    model, metadata = load_model_from_checkpoint(model_name, checkpoint_path, device=device)
    threshold = float(threshold if threshold is not None else metadata.get("threshold", 0.5))

    dataset = MVTecDataset(
        data_root=resolve_project_path(data_root),
        category=category,
        mode="test",
        image_size=image_size,
        normalize=model_name != "efficientad",
    )
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )

    timer = CudaTimer()
    labels: list[int] = []
    scores: list[float] = []
    pixel_masks: list[np.ndarray] = []
    pixel_maps: list[np.ndarray] = []
    rows: list[dict[str, str | int | float]] = []
    saved_count = 0

    model.eval()
    with torch.no_grad():
        for batch in tqdm(loader, desc=f"Test {model_name}/{category}"):
            batch = move_batch_to_device(batch, device)

            anomaly_maps, batch_scores = timer.measure(lambda: predict_batch(model_name, model, batch["image"]))
            anomaly_maps_np = anomaly_maps[:, 0].detach().cpu().numpy()
            batch_scores_np = batch_scores.detach().cpu().numpy()
            batch_labels_np = batch["label"].detach().cpu().numpy()
            batch_masks_np = batch["mask"][:, 0].detach().cpu().numpy()

            for i, score in enumerate(batch_scores_np):
                label = int(batch_labels_np[i])
                image_path = batch["image_path"][i]
                prediction = int(float(score) > threshold)
                labels.append(label)
                scores.append(float(score))
                rows.append(
                    {
                        "image_path": image_path,
                        "label": label,
                        "score": float(score),
                        "threshold": threshold,
                        "prediction": prediction,
                    }
                )

                if compute_pixel_auroc:
                    pixel_masks.append(batch_masks_np[i].astype(np.uint8))
                    pixel_maps.append(anomaly_maps_np[i].astype(np.float32))

                if saved_count < save_images:
                    image_rgb = image_to_rgb_array(Image.open(image_path))
                    defect_type = str(batch["defect_type"][i])
                    image_name = f"{saved_count:03d}_{defect_type}_{Path(image_path).name}"
                    save_detection_images(
                        output_dir=result_dir / "overlays",
                        image_name=image_name,
                        image_rgb=image_rgb,
                        anomaly_map=anomaly_maps_np[i],
                    )
                    saved_count += 1

    metrics = {
        "model": model_name,
        "category": category,
        "num_samples": len(labels),
        "threshold": threshold,
        "image_auroc": image_level_auroc(labels, scores),
        "pixel_auroc": pixel_level_auroc(pixel_masks, pixel_maps) if compute_pixel_auroc else float("nan"),
        "avg_inference_ms": timer.avg_ms,
    }

    with (result_dir / "metrics.json").open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)

    with (result_dir / "predictions.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["image_path", "label", "score", "threshold", "prediction"])
        writer.writeheader()
        writer.writerows(rows)

    return metrics
