from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import torch
from sklearn.metrics import roc_auc_score


def safe_roc_auc(labels: list[int] | np.ndarray, scores: list[float] | np.ndarray) -> float:
    """计算 AUROC；只有单一类别时返回 NaN。"""
    labels_array = np.asarray(labels)
    scores_array = np.asarray(scores)
    if len(np.unique(labels_array)) < 2:
        return float("nan")
    return float(roc_auc_score(labels_array, scores_array))


def image_level_auroc(labels: list[int], scores: list[float]) -> float:
    """图像级 AUROC。"""
    return safe_roc_auc(labels, scores)


def pixel_level_auroc(masks: list[np.ndarray], maps: list[np.ndarray]) -> float:
    """像素级 AUROC，可选指标。"""
    if not masks or not maps:
        return float("nan")
    y_true = np.concatenate([mask.reshape(-1) for mask in masks])
    y_score = np.concatenate([anomaly_map.reshape(-1) for anomaly_map in maps])
    return safe_roc_auc(y_true, y_score)


@dataclass
class AverageMeter:
    """记录平均值。"""

    total: float = 0.0
    count: int = 0

    def update(self, value: float, n: int = 1) -> None:
        self.total += float(value) * n
        self.count += n

    @property
    def avg(self) -> float:
        return self.total / max(self.count, 1)


class CudaTimer:
    """CUDA 推理计时器。"""

    def __init__(self) -> None:
        self.times_ms: list[float] = []

    def measure(self, fn):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        output = fn()
        end.record()
        torch.cuda.synchronize()
        self.times_ms.append(float(start.elapsed_time(end)))
        return output

    @property
    def avg_ms(self) -> float:
        if not self.times_ms:
            return float("nan")
        return float(np.mean(self.times_ms))


class WallTimer:
    """普通耗时计时器，用于非 CUDA 数据整理。"""

    def __enter__(self):
        self.start = time.perf_counter()
        return self

    def __exit__(self, exc_type, exc, tb):
        self.elapsed = time.perf_counter() - self.start

