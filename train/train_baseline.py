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
from models.autoencoder import ConvAutoEncoder, autoencoder_anomaly, autoencoder_loss
from utils.checkpoint import save_checkpoint
from utils.config import load_yaml, resolve_project_path
from utils.device import move_batch_to_device, require_cuda, seed_everything
from utils.logger import setup_logger


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="训练 AutoEncoder baseline。")
    parser.add_argument("--config", default="configs/baseline_autoencoder.yaml")
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--category", default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--output", default=None)
    return parser


@torch.no_grad()
def estimate_threshold(
    model: ConvAutoEncoder,
    loader: DataLoader,
    device: torch.device,
    std_factor: float,
    max_batches: int | None = None,
) -> float:
    """用正常训练样本估计异常阈值。"""
    model.eval()
    scores: list[float] = []
    for step, batch in enumerate(loader, start=1):
        batch = move_batch_to_device(batch, device)
        _, batch_scores = autoencoder_anomaly(model, batch["image"])
        scores.extend(batch_scores.detach().cpu().numpy().tolist())
        if max_batches is not None and step >= max_batches:
            break
    score_array = np.asarray(scores, dtype=np.float32)
    return float(score_array.mean() + std_factor * score_array.std())


def train_autoencoder(args: argparse.Namespace) -> Path:
    logger = setup_logger("train_autoencoder")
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

    seed_everything(42)
    device = require_cuda()
    logger.info("使用设备：%s", device)

    dataset = MVTecDataset(data_root=data_root, category=category, mode="train", image_size=image_size)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=int(data_cfg.get("num_workers", 0)),
        pin_memory=True,
    )

    model = ConvAutoEncoder(latent_channels=int(model_cfg.get("latent_channels", 128))).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=float(train_cfg["learning_rate"]),
        weight_decay=float(train_cfg.get("weight_decay", 0.0)),
    )

    global_step = 0
    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        progress = tqdm(loader, desc=f"AutoEncoder epoch {epoch}/{epochs}")
        for batch in progress:
            batch = move_batch_to_device(batch, device)
            loss = autoencoder_loss(model, batch["image"])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

            global_step += 1
            running_loss += float(loss.detach().cpu())
            progress.set_postfix(loss=f"{running_loss / global_step:.4f}")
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
        "model": "autoencoder",
        "category": category,
        "image_size": image_size,
        "latent_channels": int(model_cfg.get("latent_channels", 128)),
        "threshold": threshold,
    }
    saved_path = save_checkpoint(output_path, model, optimizer=optimizer, metadata=metadata)
    logger.info("checkpoint 已保存：%s", saved_path)
    logger.info("估计阈值：%.6f", threshold)
    return saved_path


def main() -> None:
    args = build_argparser().parse_args()
    train_autoencoder(args)


if __name__ == "__main__":
    main()

