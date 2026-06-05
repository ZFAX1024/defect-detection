from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import torch
from PIL import Image
from torch.utils.data import Dataset

from utils.transforms import black_mask, load_rgb_image, preprocess_image, preprocess_mask


IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


@dataclass(frozen=True)
class MVTecSample:
    image_path: Path
    label: int
    defect_type: str
    mask_path: Path | None


class MVTecDataset(Dataset):
    """独立构建的 MVTec AD 数据集读取器。"""

    def __init__(
        self,
        data_root: str | Path,
        category: str,
        mode: Literal["train", "test"] = "train",
        image_size: int = 256,
        strict_mask: bool = True,
        normalize: bool = True,
    ) -> None:
        self.data_root = Path(data_root)
        self.category = category
        self.mode = mode
        self.image_size = image_size
        self.strict_mask = strict_mask
        self.normalize = normalize

        self.category_dir = self.data_root / category
        if not self.category_dir.exists():
            raise FileNotFoundError(f"MVTec 类别目录不存在：{self.category_dir}")

        if mode not in {"train", "test"}:
            raise ValueError("mode 只能是 'train' 或 'test'。")

        self.samples = self._collect_samples()
        if not self.samples:
            raise RuntimeError(f"未找到任何样本：category={category}, mode={mode}, root={self.data_root}")

    def _collect_samples(self) -> list[MVTecSample]:
        if self.mode == "train":
            train_good_dir = self.category_dir / "train" / "good"
            image_paths = self._list_images(train_good_dir)
            return [
                MVTecSample(image_path=path, label=0, defect_type="good", mask_path=None)
                for path in image_paths
            ]

        test_dir = self.category_dir / "test"
        if not test_dir.exists():
            raise FileNotFoundError(f"测试目录不存在：{test_dir}")

        samples: list[MVTecSample] = []
        for defect_dir in sorted([p for p in test_dir.iterdir() if p.is_dir()]):
            defect_type = defect_dir.name
            label = 0 if defect_type == "good" else 1
            for image_path in self._list_images(defect_dir):
                mask_path = None
                if label == 1:
                    mask_path = self._find_mask(image_path, defect_type)
                    if mask_path is None and self.strict_mask:
                        raise FileNotFoundError(
                            f"异常样本找不到 mask：image={image_path}, "
                            f"expected_dir={self.category_dir / 'ground_truth' / defect_type}"
                        )
                samples.append(
                    MVTecSample(
                        image_path=image_path,
                        label=label,
                        defect_type=defect_type,
                        mask_path=mask_path,
                    )
                )
        return samples

    def _list_images(self, directory: Path) -> list[Path]:
        if not directory.exists():
            raise FileNotFoundError(f"图像目录不存在：{directory}")
        return sorted([p for p in directory.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS])

    def _find_mask(self, image_path: Path, defect_type: str) -> Path | None:
        gt_dir = self.category_dir / "ground_truth" / defect_type
        if not gt_dir.exists():
            return None

        candidates = [
            gt_dir / f"{image_path.stem}_mask.png",
            gt_dir / f"{image_path.stem}.png",
            gt_dir / f"{image_path.stem}_mask{image_path.suffix}",
            gt_dir / image_path.name,
        ]
        for candidate in candidates:
            if candidate.exists():
                return candidate
        return None

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict[str, object]:
        sample = self.samples[index]
        image = load_rgb_image(sample.image_path)
        image_tensor = preprocess_image(image, self.image_size, normalize=self.normalize)

        if sample.mask_path is None:
            mask_tensor = black_mask(self.image_size)
            mask_path = ""
        else:
            mask_image = Image.open(sample.mask_path)
            mask_tensor = preprocess_mask(mask_image, self.image_size)
            mask_path = str(sample.mask_path)

        return {
            "image": image_tensor,
            "label": torch.tensor(sample.label, dtype=torch.long),
            "mask": mask_tensor,
            "image_path": str(sample.image_path),
            "mask_path": mask_path,
            "category": self.category,
            "defect_type": sample.defect_type,
        }


def summarize_dataset(dataset: MVTecDataset) -> dict[str, object]:
    """统计样本数量和标签分布。"""
    labels = [sample.label for sample in dataset.samples]
    defect_types: dict[str, int] = {}
    for sample in dataset.samples:
        defect_types[sample.defect_type] = defect_types.get(sample.defect_type, 0) + 1
    return {
        "category": dataset.category,
        "mode": dataset.mode,
        "count": len(dataset),
        "normal": labels.count(0),
        "anomaly": labels.count(1),
        "defect_types": defect_types,
    }
