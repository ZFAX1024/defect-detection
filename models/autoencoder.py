from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvAutoEncoder(nn.Module):
    """用于 baseline 的轻量卷积自编码器。"""

    def __init__(self, latent_channels: int = 128) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, latent_channels, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(latent_channels),
            nn.ReLU(inplace=True),
        )
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(latent_channels, 64, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(32, 3, kernel_size=4, stride=2, padding=1),
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        features = self.encoder(images)
        return self.decoder(features)


def autoencoder_loss(model: ConvAutoEncoder, images: torch.Tensor) -> torch.Tensor:
    """正常样本重建损失。"""
    recon = model(images)
    return F.mse_loss(recon, images)


def _topk_score(anomaly_map: torch.Tensor, ratio: float = 0.01) -> torch.Tensor:
    flat = anomaly_map.flatten(start_dim=1)
    k = max(1, int(flat.shape[1] * ratio))
    return torch.topk(flat, k=k, dim=1).values.mean(dim=1)


@torch.no_grad()
def autoencoder_anomaly(
    model: ConvAutoEncoder,
    images: torch.Tensor,
    topk_ratio: float = 0.01,
) -> tuple[torch.Tensor, torch.Tensor]:
    """返回异常图和图像级异常分数。"""
    recon = model(images)
    anomaly_map = (recon - images).pow(2).mean(dim=1, keepdim=True)
    scores = _topk_score(anomaly_map, ratio=topk_ratio)
    return anomaly_map, scores

