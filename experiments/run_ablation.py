from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run lightweight EfficientAD ablation on one MVTec category.")
    parser.add_argument("--category", default="metal_nut")
    parser.add_argument("--data-root", default="data/mvtec")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--pixel-auroc", action="store_true")
    parser.add_argument("--force", action="store_true", help="Retrain ablation variants even if checkpoints exist.")
    return parser


def run_command(command: list[str]) -> None:
    print(" ".join(command))
    subprocess.run(command, cwd=PROJECT_ROOT, check=True)


def load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def prediction_counts(path: Path) -> dict[str, int]:
    counts = {"tn": 0, "fp": 0, "fn": 0, "tp": 0}
    with path.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            label = int(row["label"])
            pred = int(row["prediction"])
            if label == 0 and pred == 0:
                counts["tn"] += 1
            elif label == 0 and pred == 1:
                counts["fp"] += 1
            elif label == 1 and pred == 0:
                counts["fn"] += 1
            elif label == 1 and pred == 1:
                counts["tp"] += 1
    return counts


def variant_paths(variant: str, category: str) -> tuple[Path, Path, Path]:
    if variant == "full_pretrained_pdn":
        metrics = PROJECT_ROOT / "results" / "efficientad" / category / "efficientad" / "metrics.json"
        predictions = PROJECT_ROOT / "results" / "efficientad" / category / "efficientad" / "predictions.csv"
        checkpoint = PROJECT_ROOT / "checkpoints" / "efficientad" / category / "best.pth"
        return checkpoint, metrics, predictions
    result_root = PROJECT_ROOT / "results" / "analysis" / "ablation" / variant
    metrics = result_root / category / "efficientad" / "metrics.json"
    predictions = result_root / category / "efficientad" / "predictions.csv"
    checkpoint = PROJECT_ROOT / "checkpoints" / "ablation" / variant / category / "best.pth"
    return checkpoint, metrics, predictions


def train_variant(args: argparse.Namespace, variant: str, checkpoint: Path) -> None:
    if checkpoint.exists() and not args.force:
        print(f"Skip training existing checkpoint: {checkpoint}")
        return

    command = [
        sys.executable,
        "train/train_efficientad.py",
        "--category",
        args.category,
        "--data-root",
        args.data_root,
        "--epochs",
        str(args.epochs),
        "--batch-size",
        str(args.batch_size),
        "--output",
        str(checkpoint),
    ]
    if variant == "no_hard_loss":
        command.extend(["--hard-ratio", "1.0"])
    elif variant == "random_teacher":
        command.append("--allow-random-teacher-ablation")
    else:
        raise ValueError(f"Unknown trainable ablation variant: {variant}")
    run_command(command)


def test_variant(args: argparse.Namespace, variant: str, checkpoint: Path, metrics: Path) -> None:
    if metrics.exists() and not args.force:
        print(f"Skip testing existing metrics: {metrics}")
        return
    result_root = PROJECT_ROOT / "results" / "analysis" / "ablation" / variant
    command = [
        sys.executable,
        "test/test_efficientad.py",
        "--category",
        args.category,
        "--data-root",
        args.data_root,
        "--checkpoint",
        str(checkpoint),
        "--result-dir",
        str(result_root),
        "--batch-size",
        "1",
    ]
    if args.pixel_auroc:
        command.append("--pixel-auroc")
    run_command(command)


def collect_row(variant: str, category: str, metrics_path: Path, predictions_path: Path) -> dict[str, str | int | float]:
    metrics = load_json(metrics_path)
    counts = prediction_counts(predictions_path)
    return {
        "variant": variant,
        "category": category,
        "image_auroc": float(metrics.get("image_auroc", float("nan"))),
        "pixel_auroc": float(metrics.get("pixel_auroc", float("nan"))),
        "avg_inference_ms": float(metrics.get("avg_inference_ms", float("nan"))),
        "num_samples": int(metrics.get("num_samples", 0)),
        "tn": counts["tn"],
        "fp": counts["fp"],
        "fn": counts["fn"],
        "tp": counts["tp"],
        "metrics_path": str(metrics_path),
    }


def write_analysis(rows: list[dict[str, str | int | float]], output_dir: Path) -> None:
    md_path = output_dir / "ablation_analysis.md"
    by_variant = {str(row["variant"]): row for row in rows}
    full = by_variant.get("full_pretrained_pdn")
    no_hard = by_variant.get("no_hard_loss")
    random_teacher = by_variant.get("random_teacher")

    with md_path.open("w", encoding="utf-8") as f:
        f.write("# EfficientAD 轻量消融实验\n\n")
        f.write("| 变体 | Image AUROC | Pixel AUROC | FN | FP | Avg ms |\n")
        f.write("|---|---:|---:|---:|---:|---:|\n")
        for row in rows:
            f.write(
                f"| {row['variant']} | {float(row['image_auroc']):.4f} | "
                f"{float(row['pixel_auroc']):.4f} | {row['fn']} | {row['fp']} | "
                f"{float(row['avg_inference_ms']):.2f} |\n"
            )
        if full and no_hard:
            f.write(
                "\n与普通均值 MSE 相比，hard feature loss 更强调误差最大的局部特征，"
                "可用于分析小缺陷区域是否更容易被突出。\n"
            )
        if full and random_teacher:
            f.write(
                "随机 teacher 变体用于说明预训练 PDN teacher 的作用：如果 AUROC 和漏检数量明显变差，"
                "说明 teacher 的通用 patch 表征是 EfficientAD 性能提升的关键来源。\n"
            )
        f.write("\n该消融只在 metal_nut 上运行，用于课程设计中的轻量模块分析，不替代三类正式实验。\n")


def main() -> None:
    args = build_argparser().parse_args()
    output_dir = PROJECT_ROOT / "results" / "analysis" / "ablation"
    output_dir.mkdir(parents=True, exist_ok=True)

    variants = ["full_pretrained_pdn", "no_hard_loss", "random_teacher"]
    rows: list[dict[str, str | int | float]] = []

    for variant in variants:
        checkpoint, metrics, predictions = variant_paths(variant, args.category)
        if variant != "full_pretrained_pdn":
            train_variant(args, variant, checkpoint)
            test_variant(args, variant, checkpoint, metrics)
        if not metrics.exists() or not predictions.exists():
            raise FileNotFoundError(f"Missing ablation output for {variant}: {metrics} / {predictions}")
        rows.append(collect_row(variant, args.category, metrics, predictions))

    summary_path = output_dir / "ablation_summary.csv"
    with summary_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    write_analysis(rows, output_dir)
    print(f"Ablation summary: {summary_path}")
    print(f"Ablation analysis: {output_dir / 'ablation_analysis.md'}")


if __name__ == "__main__":
    main()
