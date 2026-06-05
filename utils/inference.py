from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from models.autoencoder import ConvAutoEncoder, autoencoder_anomaly
from models.efficientad import EfficientADLite, efficientad_anomaly
from utils.checkpoint import load_checkpoint, peek_checkpoint_metadata
from utils.transforms import load_rgb_image, preprocess_image


def build_model(model_name: str, metadata: dict | None = None) -> torch.nn.Module:
    """根据 checkpoint 元信息构建模型。"""
    metadata = metadata or {}
    if model_name == "autoencoder":
        return ConvAutoEncoder(latent_channels=int(metadata.get("latent_channels", 128)))
    if model_name == "efficientad":
        return EfficientADLite(
            feature_channels=int(metadata.get("feature_channels", 384)),
            padding=bool(metadata.get("padding", False)),
            pad_maps=bool(metadata.get("pad_maps", True)),
            normalize_in_pdn=bool(metadata.get("normalize_in_pdn", True)),
        )
    raise ValueError(f"未知模型：{model_name}")


def load_model_from_checkpoint(
    model_name: str,
    checkpoint_path: str | Path,
    device: torch.device,
) -> tuple[torch.nn.Module, dict]:
    """加载模型权重并返回 checkpoint 元信息。"""
    metadata = peek_checkpoint_metadata(checkpoint_path, device=device)
    model = build_model(model_name, metadata=metadata).to(device)
    metadata = load_checkpoint(checkpoint_path, model, device=device)
    model.eval()
    return model, metadata


@torch.no_grad()
def predict_batch(
    model_name: str,
    model: torch.nn.Module,
    images: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """统一批量推理接口。"""
    if model_name == "autoencoder":
        return autoencoder_anomaly(model, images)
    if model_name == "efficientad":
        return efficientad_anomaly(model, images, output_size=images.shape[-2:])
    raise ValueError(f"未知模型：{model_name}")


def predict_image(
    model_name: str,
    model: torch.nn.Module,
    image_path: str | Path,
    device: torch.device,
    image_size: int = 256,
) -> tuple[np.ndarray, float]:
    """单图推理，返回异常图和图像级异常分数。"""
    image = load_rgb_image(image_path)
    tensor = preprocess_image(image, image_size=image_size, normalize=model_name != "efficientad").unsqueeze(0).to(device)
    anomaly_map, scores = predict_batch(model_name, model, tensor)
    return anomaly_map[0, 0].detach().cpu().numpy(), float(scores[0].detach().cpu())
