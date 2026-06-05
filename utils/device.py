from __future__ import annotations

import random
from typing import Any

import numpy as np
import torch


def require_cuda(gpu_index: int = 0) -> torch.device:
    """强制使用 CUDA；没有 GPU 时直接报错，不回退到 CPU。"""
    if not torch.cuda.is_available():
        raise RuntimeError(
            "未检测到可用 CUDA。项目要求使用 NVIDIA GPU，不支持 CPU fallback。"
            "请安装 CUDA 12.8+ 对应的 PyTorch，并检查 NVIDIA 驱动。"
        )

    device_count = torch.cuda.device_count()
    if gpu_index < 0 or gpu_index >= device_count:
        raise RuntimeError(f"GPU index {gpu_index} 不存在，当前可用 GPU 数量为 {device_count}。")

    torch.cuda.set_device(gpu_index)
    torch.backends.cudnn.benchmark = True
    return torch.device(f"cuda:{gpu_index}")


def cuda_summary(gpu_index: int = 0) -> dict[str, Any]:
    """返回 CUDA 环境摘要，供检查脚本和日志使用。"""
    device = require_cuda(gpu_index)
    props = torch.cuda.get_device_properties(device)
    return {
        "device": str(device),
        "gpu_name": props.name,
        "device_count": torch.cuda.device_count(),
        "capability": f"sm_{props.major}{props.minor}",
        "total_memory_gb": round(props.total_memory / 1024**3, 2),
        "torch_version": torch.__version__,
        "torch_cuda_version": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version(),
    }


def move_batch_to_device(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    """将 batch 中的 Tensor 移到 GPU，非 Tensor 信息原样保留。"""
    moved: dict[str, Any] = {}
    for key, value in batch.items():
        if torch.is_tensor(value):
            moved[key] = value.to(device, non_blocking=True)
        else:
            moved[key] = value
    return moved


def seed_everything(seed: int = 42) -> None:
    """固定随机种子，方便不同电脑复现实验。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

