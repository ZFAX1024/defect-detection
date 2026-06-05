from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def normalize_map(anomaly_map: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """将异常图归一化到 0 到 1。"""
    anomaly_map = anomaly_map.astype(np.float32)
    min_value = float(anomaly_map.min())
    max_value = float(anomaly_map.max())
    return (anomaly_map - min_value) / (max_value - min_value + eps)


def make_heatmap(anomaly_map: np.ndarray) -> np.ndarray:
    """生成 RGB 热力图。"""
    normalized = normalize_map(anomaly_map)
    color = cv2.applyColorMap((normalized * 255).astype(np.uint8), cv2.COLORMAP_JET)
    return cv2.cvtColor(color, cv2.COLOR_BGR2RGB)


def overlay_heatmap(image_rgb: np.ndarray, heatmap_rgb: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    """将热力图叠加到原图上。"""
    if image_rgb.shape[:2] != heatmap_rgb.shape[:2]:
        heatmap_rgb = cv2.resize(heatmap_rgb, (image_rgb.shape[1], image_rgb.shape[0]))
    image_rgb = image_rgb.astype(np.float32)
    heatmap_rgb = heatmap_rgb.astype(np.float32)
    overlay = image_rgb * (1.0 - alpha) + heatmap_rgb * alpha
    return np.clip(overlay, 0, 255).astype(np.uint8)


def save_rgb(path: str | Path, image_rgb: np.ndarray) -> Path:
    """保存 RGB 图像。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
    success, encoded = cv2.imencode(path.suffix or ".png", bgr)
    if not success:
        raise RuntimeError(f"图像编码失败：{path}")
    encoded.tofile(str(path))
    return path
