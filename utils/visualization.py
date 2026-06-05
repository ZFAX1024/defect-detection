from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from utils.heatmap import make_heatmap, overlay_heatmap, save_rgb


def image_to_rgb_array(image: Image.Image) -> np.ndarray:
    """PIL 图像转 RGB 数组。"""
    return np.asarray(image.convert("RGB"), dtype=np.uint8)


def resize_map_to_image(anomaly_map: np.ndarray, image_rgb: np.ndarray) -> np.ndarray:
    """将异常图缩放到原图大小。"""
    height, width = image_rgb.shape[:2]
    return cv2.resize(anomaly_map.astype(np.float32), (width, height), interpolation=cv2.INTER_LINEAR)


def save_detection_images(
    output_dir: str | Path,
    image_name: str,
    image_rgb: np.ndarray,
    anomaly_map: np.ndarray,
) -> dict[str, Path]:
    """保存热力图和叠加图。"""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(image_name).stem
    resized_map = resize_map_to_image(anomaly_map, image_rgb)
    heatmap = make_heatmap(resized_map)
    overlay = overlay_heatmap(image_rgb, heatmap)
    paths = {
        "heatmap": save_rgb(output_dir / f"{stem}_heatmap.png", heatmap),
        "overlay": save_rgb(output_dir / f"{stem}_overlay.png", overlay),
    }
    return paths

