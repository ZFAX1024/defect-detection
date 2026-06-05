from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dataset.mvtec_dataset import MVTecDataset
from models.efficientad import EfficientADLite, efficientad_anomaly, efficientad_loss
from utils.checkpoint import save_checkpoint
from utils.config import load_yaml, resolve_project_path
from utils.device import move_batch_to_device, require_cuda, seed_everything
from utils.logger import setup_logger


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="训练使用预训练 PDN teacher 的 EfficientAD。")
    parser.add_argument("--config", default="configs/efficientad.yaml")
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--category", default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--output", default=None)
    parser.add_argument("--teacher-checkpoint", default=None)
    parser.add_argument("--hard-ratio", type=float, default=None)
    parser.add_argument(
        "--allow-random-teacher-ablation",
        action="store_true",
        help="Only for ablation: train with a randomly initialized frozen teacher.",
    )
    return parser


@torch.no_grad()
def estimate_teacher_stats(
    model: EfficientADLite,
    loader: DataLoader,
    device: torch.device,
    max_batches: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """统计正常训练样本上的 teacher 特征均值和标准差。"""
    model.eval()
    channel_sum: torch.Tensor | None = None
    channel_sq_sum: torch.Tensor | None = None
    count = 0

    for step, batch in enumerate(tqdm(loader, desc="Estimate teacher stats"), start=1):
        batch = move_batch_to_device(batch, device)
        features = model.teacher(batch["image"])
        reduce_dims = (0, 2, 3)
        batch_sum = features.sum(dim=reduce_dims)
        batch_sq_sum = features.pow(2).sum(dim=reduce_dims)
        batch_count = features.shape[0] * features.shape[2] * features.shape[3]

        channel_sum = batch_sum if channel_sum is None else channel_sum + batch_sum
        channel_sq_sum = batch_sq_sum if channel_sq_sum is None else channel_sq_sum + batch_sq_sum
        count += batch_count

        if max_batches is not None and step >= max_batches:
            break

    if channel_sum is None or channel_sq_sum is None or count == 0:
        raise RuntimeError("无法估计 teacher 特征统计量：训练集为空。")

    mean = channel_sum / count
    var = (channel_sq_sum / count) - mean.pow(2)
    std = var.clamp_min(1e-12).sqrt()
    return mean, std


@torch.no_grad()
def estimate_threshold(
    model: EfficientADLite,
    loader: DataLoader,
    device: torch.device,
    std_factor: float,
    max_batches: int | None = None,
) -> float:
    """用正常训练样本估计图像级异常阈值。"""
    model.eval()
    scores: list[float] = []
    for step, batch in enumerate(loader, start=1):
        batch = move_batch_to_device(batch, device)
        _, batch_scores = efficientad_anomaly(model, batch["image"], output_size=batch["image"].shape[-2:])
        scores.extend(batch_scores.detach().cpu().numpy().tolist())
        if max_batches is not None and step >= max_batches:
            break
    score_array = np.asarray(scores, dtype=np.float32)
    return float(score_array.mean() + std_factor * score_array.std())


def train_efficientad(args: argparse.Namespace) -> Path:
    logger = setup_logger("train_efficientad")
    cfg = load_yaml(resolve_project_path(args.config))
    data_cfg = cfg["data"]
    train_cfg = cfg["train"]
    model_cfg = cfg["model"]
    output_cfg = cfg["output"]

    category = args.category or data_cfg["category"]
    data_root = resolve_project_path(args.data_root or data_cfg["root"])
    epochs = args.epochs or int(train_cfg["epochs"])
    batch_size = args.batch_size or int(data_cfg["batch_size"])
    max_steps = args.max_steps if args.max_steps is not None else train_cfg.get("max_steps")
    image_size = int(data_cfg["image_size"])
    teacher_arg = getattr(args, "teacher_checkpoint", None)
    allow_random_teacher_ablation = bool(getattr(args, "allow_random_teacher_ablation", False))
    hard_ratio_arg = getattr(args, "hard_ratio", None)
    if allow_random_teacher_ablation:
        teacher_checkpoint = None
    else:
        teacher_checkpoint = resolve_project_path(
            teacher_arg or model_cfg.get("teacher_checkpoint", "weights/efficientad/pdn_small_teacher.pth")
        )
    hard_ratio = float(hard_ratio_arg if hard_ratio_arg is not None else model_cfg.get("hard_ratio", 0.1))
    feature_channels = int(model_cfg.get("feature_channels", 384))
    padding = bool(model_cfg.get("padding", False))
    pad_maps = bool(model_cfg.get("pad_maps", True))
    normalize_in_pdn = bool(model_cfg.get("normalize_in_pdn", True))

    seed_everything(42)
    device = require_cuda()
    logger.info("使用设备：%s", device)
    if teacher_checkpoint is None:
        logger.warning("使用随机冻结 PDN teacher，仅用于消融实验。")
    else:
        logger.info("PDN teacher：%s", teacher_checkpoint)

    dataset = MVTecDataset(
        data_root=data_root,
        category=category,
        mode="train",
        image_size=image_size,
        normalize=False,
    )
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=int(data_cfg.get("num_workers", 0)),
        pin_memory=True,
    )

    model = EfficientADLite(
        feature_channels=feature_channels,
        teacher_checkpoint=teacher_checkpoint,
        padding=padding,
        pad_maps=pad_maps,
        normalize_in_pdn=normalize_in_pdn,
        device=device,
    ).to(device)
    teacher_mean, teacher_std = estimate_teacher_stats(
        model,
        loader,
        device,
        max_batches=4 if max_steps is not None else None,
    )
    model.set_teacher_stats(teacher_mean, teacher_std)
    logger.info("teacher 特征统计量已估计。")

    optimizer = torch.optim.Adam(
        model.student.parameters(),
        lr=float(train_cfg["learning_rate"]),
        weight_decay=float(train_cfg.get("weight_decay", 0.0)),
    )

    global_step = 0
    for epoch in range(1, epochs + 1):
        model.train()
        epoch_loss = 0.0
        progress = tqdm(loader, desc=f"EfficientAD epoch {epoch}/{epochs}")
        for batch in progress:
            batch = move_batch_to_device(batch, device)
            loss = efficientad_loss(model, batch["image"], hard_ratio=hard_ratio)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

            global_step += 1
            epoch_loss += float(loss.detach().cpu())
            progress.set_postfix(loss=f"{epoch_loss / max(1, progress.n):.4f}")
            if max_steps is not None and global_step >= int(max_steps):
                break
        if max_steps is not None and global_step >= int(max_steps):
            break

    threshold = estimate_threshold(
        model,
        loader,
        device,
        std_factor=float(model_cfg.get("threshold_std_factor", 3.0)),
        max_batches=4 if max_steps is not None else None,
    )

    output_path = args.output
    if output_path is None:
        output_dir = resolve_project_path(output_cfg["checkpoint_dir"]) / category
        output_path = output_dir / "best.pth"
    else:
        output_path = resolve_project_path(output_path)

    metadata = {
        "model": "efficientad",
        "architecture": "pdn_small_teacher_student",
        "category": category,
        "image_size": image_size,
        "feature_channels": feature_channels,
        "padding": padding,
        "pad_maps": pad_maps,
        "normalize_in_pdn": normalize_in_pdn,
        "teacher_checkpoint": str(teacher_checkpoint),
        "random_teacher_ablation": teacher_checkpoint is None,
        "hard_ratio": hard_ratio,
        "teacher_mean": model.teacher_mean.detach().cpu().view(-1).tolist(),
        "teacher_std": model.teacher_std.detach().cpu().view(-1).tolist(),
        "threshold": threshold,
    }
    saved_path = save_checkpoint(output_path, model, optimizer=optimizer, metadata=metadata)
    logger.info("checkpoint 已保存：%s", saved_path)
    logger.info("估计阈值：%.6f", threshold)
    return saved_path


def main() -> None:
    args = build_argparser().parse_args()
    train_efficientad(args)


if __name__ == "__main__":
    main()
