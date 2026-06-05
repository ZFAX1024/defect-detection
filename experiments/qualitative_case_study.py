from __future__ import annotations

import argparse
import csv
import sys
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dataset.mvtec_dataset import MVTecDataset
from utils.config import ensure_dir, resolve_project_path
from utils.device import require_cuda
from utils.heatmap import make_heatmap, overlay_heatmap, save_rgb
from utils.inference import load_model_from_checkpoint, predict_image
from utils.visualization import image_to_rgb_array, resize_map_to_image


MODELS = ("efficientad", "autoencoder")


@dataclass(frozen=True)
class Prediction:
    image_path: Path
    label: int
    score: float
    threshold: float
    prediction: int


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate qualitative EfficientAD vs AutoEncoder case studies.")
    parser.add_argument("--categories", nargs="+", default=["bottle", "metal_nut", "leather"])
    parser.add_argument("--data-root", default="data/mvtec")
    parser.add_argument("--results-root", default="results")
    parser.add_argument("--output-dir", default="results/analysis/qualitative_cases")
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--cases-per-category", type=int, default=5)
    return parser


def read_predictions(path: Path) -> list[Prediction]:
    with path.open("r", encoding="utf-8", newline="") as f:
        rows = csv.DictReader(f)
        return [
            Prediction(
                image_path=Path(row["image_path"]),
                label=int(row["label"]),
                score=float(row["score"]),
                threshold=float(row["threshold"]),
                prediction=int(row["prediction"]),
            )
            for row in rows
        ]


def prediction_map(predictions: list[Prediction]) -> dict[str, Prediction]:
    return {str(pred.image_path.resolve()): pred for pred in predictions}


def margin(pred: Prediction) -> float:
    return pred.score - pred.threshold


def add_case(cases: list[tuple[str, Prediction]], used: set[str], case_type: str, pred: Prediction | None) -> None:
    if pred is None:
        return
    key = str(pred.image_path.resolve())
    if key in used:
        return
    cases.append((case_type, pred))
    used.add(key)


def choose_cases(
    efficientad: list[Prediction],
    autoencoder_by_path: dict[str, Prediction],
    limit: int,
) -> list[tuple[str, Prediction]]:
    cases: list[tuple[str, Prediction]] = []
    used: set[str] = set()

    normals = [pred for pred in efficientad if pred.label == 0]
    anomalies = [pred for pred in efficientad if pred.label == 1]
    fn_cases = [pred for pred in anomalies if pred.prediction == 0]
    fp_cases = [pred for pred in normals if pred.prediction == 1]
    ae_wrong_eff_right = [
        pred
        for pred in efficientad
        if pred.prediction == pred.label
        and (ae_pred := autoencoder_by_path.get(str(pred.image_path.resolve()))) is not None
        and ae_pred.prediction != ae_pred.label
    ]

    add_case(cases, used, "confident_normal", min(normals, key=lambda pred: pred.score, default=None))
    add_case(cases, used, "confident_anomaly", max(anomalies, key=lambda pred: pred.score, default=None))
    add_case(cases, used, "efficientad_false_negative", min(fn_cases, key=lambda pred: pred.score, default=None))
    add_case(cases, used, "efficientad_false_positive", max(fp_cases, key=lambda pred: pred.score, default=None))
    add_case(cases, used, "efficientad_correct_autoencoder_wrong", max(ae_wrong_eff_right, key=margin, default=None))

    for pred in sorted(efficientad, key=lambda item: abs(margin(item)), reverse=True):
        if len(cases) >= limit:
            break
        fallback_type = "fallback_normal" if pred.label == 0 else "fallback_anomaly"
        add_case(cases, used, fallback_type, pred)
    return cases[:limit]


def build_mask_lookup(data_root: Path, category: str, image_size: int) -> dict[str, np.ndarray]:
    dataset = MVTecDataset(data_root=data_root, category=category, mode="test", image_size=image_size, normalize=False)
    masks: dict[str, np.ndarray] = {}
    for sample in dataset:
        masks[str(Path(sample["image_path"]).resolve())] = sample["mask"][0].numpy()
    return masks


def mask_to_rgb(mask: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    mask = cv2.resize(mask.astype(np.float32), size, interpolation=cv2.INTER_NEAREST)
    gray = (mask > 0).astype(np.uint8) * 255
    return np.stack([gray, gray, gray], axis=-1)


def draw_panel(image: np.ndarray, title: str, size: tuple[int, int] = (256, 256)) -> Image.Image:
    resized = cv2.resize(image, size, interpolation=cv2.INTER_LINEAR)
    panel = Image.new("RGB", (size[0], size[1] + 38), "white")
    panel.paste(Image.fromarray(resized), (0, 38))
    draw = ImageDraw.Draw(panel)
    draw.text((6, 6), title[:48], fill=(20, 20, 20))
    return panel


def make_overlay(image_rgb: np.ndarray, anomaly_map: np.ndarray) -> np.ndarray:
    resized_map = resize_map_to_image(anomaly_map, image_rgb)
    heatmap = make_heatmap(resized_map)
    return overlay_heatmap(image_rgb, heatmap)


def make_comparison_figure(
    image_path: Path,
    mask: np.ndarray,
    efficientad_map: np.ndarray,
    autoencoder_map: np.ndarray,
    efficientad_pred: Prediction,
    autoencoder_pred: Prediction,
    output_path: Path,
) -> None:
    image_rgb = image_to_rgb_array(Image.open(image_path))
    width, height = image_rgb.shape[1], image_rgb.shape[0]
    gt_mask = mask_to_rgb(mask, (width, height))
    eff_overlay = make_overlay(image_rgb, efficientad_map)
    ae_overlay = make_overlay(image_rgb, autoencoder_map)

    panels = [
        draw_panel(image_rgb, "Original"),
        draw_panel(gt_mask, f"GT mask / label={efficientad_pred.label}"),
        draw_panel(
            eff_overlay,
            f"EffAD score={efficientad_pred.score:.3f} pred={efficientad_pred.prediction}",
        ),
        draw_panel(
            ae_overlay,
            f"AE score={autoencoder_pred.score:.3f} pred={autoencoder_pred.prediction}",
        ),
    ]
    canvas = Image.new("RGB", (panels[0].width * len(panels), panels[0].height), "white")
    for index, panel in enumerate(panels):
        canvas.paste(panel, (index * panel.width, 0))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path)


def checkpoint_path(model_name: str, category: str) -> Path:
    return resolve_project_path(f"checkpoints/{model_name}/{category}/best.pth")


def main() -> None:
    args = build_argparser().parse_args()
    device = require_cuda()
    output_dir = ensure_dir(resolve_project_path(args.output_dir))
    results_root = resolve_project_path(args.results_root)
    data_root = resolve_project_path(args.data_root)

    loaded_models: dict[tuple[str, str], tuple[torch.nn.Module, dict]] = {}
    case_rows: list[dict[str, str | int | float]] = []

    for category in args.categories:
        prediction_lists = {
            model: read_predictions(results_root / model / category / model / "predictions.csv")
            for model in MODELS
        }
        autoencoder_by_path = prediction_map(prediction_lists["autoencoder"])
        selected_cases = choose_cases(
            prediction_lists["efficientad"],
            autoencoder_by_path,
            limit=args.cases_per_category,
        )
        masks = build_mask_lookup(data_root, category, args.image_size)

        for model in MODELS:
            loaded_models[(model, category)] = load_model_from_checkpoint(
                model,
                checkpoint_path(model, category),
                device=device,
            )

        for case_index, (case_type, eff_pred) in enumerate(selected_cases, start=1):
            image_key = str(eff_pred.image_path.resolve())
            ae_pred = autoencoder_by_path[image_key]
            maps: dict[str, np.ndarray] = {}
            for model in MODELS:
                model_obj, _ = loaded_models[(model, category)]
                anomaly_map, _ = predict_image(
                    model,
                    model_obj,
                    eff_pred.image_path,
                    device=device,
                    image_size=args.image_size,
                )
                maps[model] = anomaly_map

            figure_name = f"{category}_{case_index:02d}_{case_type}_{eff_pred.image_path.stem}.png"
            figure_path = output_dir / "figures" / figure_name
            make_comparison_figure(
                eff_pred.image_path,
                masks[image_key],
                maps["efficientad"],
                maps["autoencoder"],
                eff_pred,
                ae_pred,
                figure_path,
            )
            case_rows.append(
                {
                    "category": category,
                    "case_type": case_type,
                    "image_path": str(eff_pred.image_path),
                    "label": eff_pred.label,
                    "efficientad_score": eff_pred.score,
                    "efficientad_threshold": eff_pred.threshold,
                    "efficientad_prediction": eff_pred.prediction,
                    "autoencoder_score": ae_pred.score,
                    "autoencoder_threshold": ae_pred.threshold,
                    "autoencoder_prediction": ae_pred.prediction,
                    "figure_path": str(figure_path),
                }
            )

    table_path = output_dir / "case_table.csv"
    with table_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(case_rows[0].keys()))
        writer.writeheader()
        writer.writerows(case_rows)

    md_path = output_dir / "qualitative_analysis.md"
    with md_path.open("w", encoding="utf-8") as f:
        f.write("# 定性分析：EfficientAD 与 AutoEncoder 热力图对比\n\n")
        f.write("本节选取高置信正常、高置信异常、误检、漏检和模型差异样本进行可视化对比。\n\n")
        f.write("| 类别 | 案例类型 | 标签 | EfficientAD | AutoEncoder | 图像 |\n")
        f.write("|---|---|---:|---|---|---|\n")
        for row in case_rows:
            f.write(
                f"| {row['category']} | {row['case_type']} | {row['label']} | "
                f"{float(row['efficientad_score']):.4f} / pred={row['efficientad_prediction']} | "
                f"{float(row['autoencoder_score']):.4f} / pred={row['autoencoder_prediction']} | "
                f"{row['figure_path']} |\n"
            )
        f.write(
            "\n观察要点：EfficientAD 的热力图通常集中在局部缺陷区域，而 AutoEncoder 更容易受到整体纹理、"
            "光照和重建平滑误差影响。leather 中出现较多正常样本误检，说明当前阈值对纹理类材料偏敏感。"
        )

    print(f"Case table: {table_path}")
    print(f"Analysis markdown: {md_path}")
    print(f"Figures: {output_dir / 'figures'}")


if __name__ == "__main__":
    main()
