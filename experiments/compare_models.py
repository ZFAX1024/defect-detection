from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="汇总 results 下的 metrics.json。")
    parser.add_argument("--metrics-dir", default="results")
    parser.add_argument("--output", default="results/metrics/summary.csv")
    return parser


def main() -> None:
    args = build_argparser().parse_args()
    root = Path(args.metrics_dir)
    output = Path(args.output)
    rows: list[dict[str, object]] = []

    for path in sorted(root.rglob("metrics.json")):
        with path.open("r", encoding="utf-8") as f:
            metrics = json.load(f)
        rows.append(
            {
                "category": metrics.get("category", ""),
                "model": metrics.get("model", ""),
                "image_auroc": metrics.get("image_auroc", ""),
                "pixel_auroc": metrics.get("pixel_auroc", ""),
                "avg_inference_ms": metrics.get("avg_inference_ms", ""),
                "num_samples": metrics.get("num_samples", ""),
                "metrics_path": str(path),
            }
        )

    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "category",
                "model",
                "image_auroc",
                "pixel_auroc",
                "avg_inference_ms",
                "num_samples",
                "metrics_path",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)

    print(f"已汇总 {len(rows)} 条结果：{output}")


if __name__ == "__main__":
    main()

