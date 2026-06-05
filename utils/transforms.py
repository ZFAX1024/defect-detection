from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image


DEFAULT_MEAN = (0.485, 0.456, 0.406)
DEFAULT_STD = (0.229, 0.224, 0.225)


def load_rgb_image(path: str | Path) -> Image.Image:
    """读取 RGB 图像。"""
    return Image.open(path).convert("RGB")


def preprocess_image(
    image: Image.Image,
    image_size: int = 256,
    mean: tuple[float, float, float] = DEFAULT_MEAN,
    std: tuple[float, float, float] = DEFAULT_STD,
    normalize: bool = True,
) -> torch.Tensor:
    """resize、转 Tensor，并按需要做 ImageNet normalize。"""
    image = image.convert("RGB").resize((image_size, image_size), Image.BILINEAR)
    array = np.asarray(image, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(array).permute(2, 0, 1)
    if not normalize:
        return tensor
    mean_tensor = torch.tensor(mean, dtype=torch.float32).view(3, 1, 1)
    std_tensor = torch.tensor(std, dtype=torch.float32).view(3, 1, 1)
    return (tensor - mean_tensor) / std_tensor


def preprocess_mask(mask: Image.Image, image_size: int = 256) -> torch.Tensor:
    """将 mask resize 为单通道 0/1 Tensor。"""
    mask = mask.convert("L").resize((image_size, image_size), Image.NEAREST)
    array = np.asarray(mask, dtype=np.float32)
    array = (array > 0).astype(np.float32)
    return torch.from_numpy(array).unsqueeze(0)


def black_mask(image_size: int = 256) -> torch.Tensor:
    """正常样本没有标注时，生成全黑 mask。"""
    return torch.zeros(1, image_size, image_size, dtype=torch.float32)


def denormalize_image(
    tensor: torch.Tensor,
    mean: tuple[float, float, float] = DEFAULT_MEAN,
    std: tuple[float, float, float] = DEFAULT_STD,
) -> torch.Tensor:
    """将 normalize 后的图像还原到 0 到 1 范围。"""
    mean_tensor = torch.tensor(mean, dtype=tensor.dtype, device=tensor.device).view(3, 1, 1)
    std_tensor = torch.tensor(std, dtype=tensor.dtype, device=tensor.device).view(3, 1, 1)
    return (tensor * std_tensor + mean_tensor).clamp(0.0, 1.0)


def tensor_to_uint8_image(tensor: torch.Tensor) -> np.ndarray:
    """将 CHW 图像 Tensor 转成 RGB uint8 数组。"""
    if tensor.ndim != 3:
        raise ValueError("tensor_to_uint8_image 需要 CHW Tensor。")
    tensor = tensor.detach().cpu().clamp(0.0, 1.0)
    array = tensor.permute(1, 2, 0).numpy()
    return (array * 255).astype(np.uint8)
