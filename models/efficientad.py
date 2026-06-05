from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def imagenet_norm_batch(images: torch.Tensor) -> torch.Tensor:
    """按 Anomalib EfficientAD 的方式在 PDN 内部做 ImageNet normalize。"""
    mean = torch.tensor(IMAGENET_MEAN, dtype=images.dtype, device=images.device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, dtype=images.dtype, device=images.device).view(1, 3, 1, 1)
    return (images - mean) / std


class PDNSmall(nn.Module):
    """与 Anomalib SmallPatchDescriptionNetwork 对齐的 PDN-S。"""

    def __init__(
        self,
        out_channels: int = 384,
        with_bn: bool = False,
        padding: bool = False,
        normalize_in_pdn: bool = True,
    ) -> None:
        super().__init__()
        self.with_bn = with_bn
        self.padding = padding
        self.normalize_in_pdn = normalize_in_pdn
        pad_mult = 1 if padding else 0
        self.conv1 = nn.Conv2d(3, 128, kernel_size=4, stride=1, padding=3 * pad_mult)
        self.conv2 = nn.Conv2d(128, 256, kernel_size=4, stride=1, padding=3 * pad_mult)
        self.conv3 = nn.Conv2d(256, 256, kernel_size=3, stride=1, padding=1 * pad_mult)
        self.conv4 = nn.Conv2d(256, out_channels, kernel_size=4, stride=1, padding=0)
        self.avgpool1 = nn.AvgPool2d(kernel_size=2, stride=2, padding=1 * pad_mult)
        self.avgpool2 = nn.AvgPool2d(kernel_size=2, stride=2, padding=1 * pad_mult)

        if with_bn:
            self.bn1 = nn.BatchNorm2d(128)
            self.bn2 = nn.BatchNorm2d(256)
            self.bn3 = nn.BatchNorm2d(256)
            self.bn4 = nn.BatchNorm2d(out_channels)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        images = imagenet_norm_batch(images) if self.normalize_in_pdn else images
        
        x = self.conv1(images)
        x = self.bn1(x) if self.with_bn else x
        x = F.relu(x, inplace=True)
        x = self.avgpool1(x)

        x = self.conv2(x)
        x = self.bn2(x) if self.with_bn else x
        x = F.relu(x, inplace=True)
        x = self.avgpool2(x)

        x = self.conv3(x)
        x = self.bn3(x) if self.with_bn else x
        x = F.relu(x, inplace=True)

        x = self.conv4(x)
        x = self.bn4(x) if self.with_bn else x
        return x


def _extract_state_dict(checkpoint: Any) -> dict[str, torch.Tensor]:
    """兼容常见 teacher checkpoint 保存格式。"""
    if isinstance(checkpoint, nn.Module):
        return checkpoint.state_dict()
    if isinstance(checkpoint, dict):
        for key in ("state_dict", "model_state", "teacher_state", "teacher"):
            value = checkpoint.get(key)
            if isinstance(value, dict):
                return value
            if isinstance(value, nn.Module):
                return value.state_dict()
        if checkpoint and all(torch.is_tensor(value) for value in checkpoint.values()):
            return checkpoint
    raise RuntimeError("无法从 teacher checkpoint 中解析 state_dict。")


def _normalize_teacher_keys(state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """去掉常见前缀，便于加载外部 PDN-S teacher 权重。"""
    normalized: dict[str, torch.Tensor] = {}
    prefixes = ("module.", "teacher.pdn.", "teacher.", "pdn.", "model.", "net.")
    for key, value in state_dict.items():
        new_key = key
        changed = True
        while changed:
            changed = False
            for prefix in prefixes:
                if new_key.startswith(prefix):
                    new_key = new_key[len(prefix) :]
                    changed = True
        normalized[new_key] = value
    return normalized


def load_pdn_teacher_weights(
    teacher: PDNSmall,
    checkpoint_path: str | Path,
    device: torch.device,
) -> None:
    """加载预训练 PDN teacher；失败时明确报错，不允许随机 teacher 继续训练。"""
    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.exists():
        raise FileNotFoundError(
            "缺少预训练 PDN teacher 权重："
            f"{checkpoint_path}\n"
            "请将论文原版或蒸馏得到的 PDN-S teacher 权重放到该路径；"
            "本项目不再回退到随机 teacher。"
        )

    try:
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    except TypeError:
        checkpoint = torch.load(checkpoint_path, map_location=device)

    state_dict = _normalize_teacher_keys(_extract_state_dict(checkpoint))
    missing, unexpected = teacher.load_state_dict(state_dict, strict=False)
    allowed_unexpected = [
        key
        for key in unexpected
        if key.startswith(("student", "autoencoder")) or key in {"teacher_mean", "teacher_std", "mean", "std"}
    ]
    real_unexpected = [key for key in unexpected if key not in allowed_unexpected]
    if missing or real_unexpected:
        raise RuntimeError(
            "PDN teacher 权重结构不匹配。\n"
            f"missing={missing}\n"
            f"unexpected={real_unexpected}\n"
            f"checkpoint={checkpoint_path}"
        )


class EfficientADLite(nn.Module):
    """使用预训练 PDN teacher 的 EfficientAD 课程设计版。"""

    def __init__(
        self,
        feature_channels: int = 384,
        teacher_checkpoint: str | Path | None = None,
        with_bn: bool = False,
        padding: bool = False,
        pad_maps: bool = True,
        normalize_in_pdn: bool = True,
        device: torch.device | None = None,
    ) -> None:
        super().__init__()
        self.feature_channels = feature_channels
        self.pad_maps = pad_maps
        self.teacher = PDNSmall(
            out_channels=feature_channels,
            with_bn=with_bn,
            padding=padding,
            normalize_in_pdn=normalize_in_pdn,
        )
        self.student = PDNSmall(
            out_channels=feature_channels,
            with_bn=with_bn,
            padding=padding,
            normalize_in_pdn=normalize_in_pdn,
        )
        self.register_buffer("teacher_mean", torch.zeros(1, feature_channels, 1, 1))
        self.register_buffer("teacher_std", torch.ones(1, feature_channels, 1, 1))

        if teacher_checkpoint is not None:
            load_pdn_teacher_weights(self.teacher, teacher_checkpoint, device or torch.device("cpu"))
        self._freeze_teacher()

    def _freeze_teacher(self) -> None:
        for parameter in self.teacher.parameters():
            parameter.requires_grad = False
        self.teacher.eval()

    def train(self, mode: bool = True):
        super().train(mode)
        self.teacher.eval()
        return self

    def set_teacher_stats(self, mean: torch.Tensor, std: torch.Tensor) -> None:
        """写入 teacher 特征归一化统计量。"""
        self.teacher_mean.copy_(mean.view(1, self.feature_channels, 1, 1))
        self.teacher_std.copy_(std.clamp_min(1e-6).view(1, self.feature_channels, 1, 1))

    def normalized_teacher(self, images: torch.Tensor) -> torch.Tensor:
        """提取并归一化 teacher 特征。"""
        with torch.no_grad():
            teacher_features = self.teacher(images)
            return (teacher_features - self.teacher_mean) / self.teacher_std

    def forward(self, images: torch.Tensor) -> dict[str, torch.Tensor]:
        teacher_features = self.normalized_teacher(images)
        student_features = self.student(images)
        return {
            "teacher": teacher_features,
            "student": student_features,
        }


def efficientad_loss(model: EfficientADLite, images: torch.Tensor, hard_ratio: float = 0.1) -> torch.Tensor:
    """hard feature loss：优先优化 student-teacher 差异最大的特征位置。"""
    outputs = model(images)
    squared_error = (outputs["student"] - outputs["teacher"]).pow(2)
    if hard_ratio <= 0 or hard_ratio >= 1:
        return squared_error.mean()

    flat = squared_error.flatten()
    k = max(1, int(flat.numel() * hard_ratio))
    return torch.topk(flat, k=k, largest=True).values.mean()


def _topk_score(anomaly_map: torch.Tensor, ratio: float = 0.01) -> torch.Tensor:
    flat = anomaly_map.flatten(start_dim=1)
    k = max(1, int(flat.shape[1] * ratio))
    return torch.topk(flat, k=k, dim=1).values.mean(dim=1)


@torch.no_grad()
def efficientad_anomaly(
    model: EfficientADLite,
    images: torch.Tensor,
    output_size: tuple[int, int] | None = None,
    topk_ratio: float = 0.01,
) -> tuple[torch.Tensor, torch.Tensor]:
    """返回异常图和图像级异常分数。"""
    outputs = model(images)
    anomaly_map = (outputs["student"] - outputs["teacher"]).pow(2).mean(dim=1, keepdim=True)
    if model.pad_maps:
        anomaly_map = F.pad(anomaly_map, (4, 4, 4, 4))
    if output_size is None:
        output_size = images.shape[-2:]
    anomaly_map = F.interpolate(anomaly_map, size=output_size, mode="bilinear", align_corners=False)
    scores = _topk_score(anomaly_map, ratio=topk_ratio)
    return anomaly_map, scores
