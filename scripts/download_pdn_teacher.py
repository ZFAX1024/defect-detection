from __future__ import annotations

import argparse
import hashlib
import sys
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils.config import resolve_project_path


WEIGHTS_URL = (
    "https://github.com/open-edge-platform/anomalib/releases/download/"
    "efficientad_pretrained_weights/efficientad_pretrained_weights.zip"
)
WEIGHTS_SHA256 = "c09aeaa2b33f244b3261a5efdaeae8f8284a949470a4c5a526c61275fe62684a"
TEACHER_NAME = "pretrained_teacher_small.pth"
DEFAULT_OUTPUT = "weights/efficientad/pdn_small_teacher.pth"


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="下载并提取 Anomalib 官方 EfficientAD-S PDN teacher 权重。")
    parser.add_argument("--url", default=WEIGHTS_URL)
    parser.add_argument("--output", default=DEFAULT_OUTPUT)
    parser.add_argument("--force", action="store_true", help="目标文件已存在时仍重新下载覆盖。")
    parser.add_argument("--keep-zip", action="store_true", help="保留下载的 zip 文件，便于离线复用。")
    return parser


def sha256_file(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def download_file(url: str, output_path: Path) -> None:
    try:
        with urllib.request.urlopen(url, timeout=60) as response, output_path.open("wb") as f:
            while True:
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                f.write(chunk)
    except (urllib.error.URLError, TimeoutError) as exc:
        raise RuntimeError(
            "无法联网下载 Anomalib EfficientAD teacher 权重。\n"
            f"请手动下载：{url}\n"
            f"然后从 zip 中提取 {TEACHER_NAME}，放到 {DEFAULT_OUTPUT}\n"
            f"网络错误：{exc}"
        ) from exc


def extract_teacher(zip_path: Path, output_path: Path) -> None:
    with zipfile.ZipFile(zip_path) as zf:
        candidates = [name for name in zf.namelist() if Path(name).name == TEACHER_NAME]
        if not candidates:
            raise RuntimeError(f"zip 中找不到 {TEACHER_NAME}：{zip_path}")
        with zf.open(candidates[0]) as src, output_path.open("wb") as dst:
            while True:
                chunk = src.read(1024 * 1024)
                if not chunk:
                    break
                dst.write(chunk)


def main() -> None:
    args = build_argparser().parse_args()
    output_path = resolve_project_path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if output_path.exists() and not args.force:
        print(f"Teacher already exists: {output_path}")
        print("Use --force to download and overwrite it.")
        return

    zip_path = output_path.parent / "efficientad_pretrained_weights.zip"
    if zip_path.exists() and args.force:
        zip_path.unlink()

    print(f"Downloading: {args.url}")
    download_file(args.url, zip_path)

    actual_hash = sha256_file(zip_path)
    if actual_hash != WEIGHTS_SHA256:
        raise RuntimeError(
            "下载文件 SHA256 校验失败。\n"
            f"expected={WEIGHTS_SHA256}\n"
            f"actual={actual_hash}\n"
            f"file={zip_path}"
        )

    extract_teacher(zip_path, output_path)
    print(f"Teacher extracted: {output_path}")

    if not args.keep_zip:
        zip_path.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
