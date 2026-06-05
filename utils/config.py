from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def load_yaml(path: str | Path) -> dict[str, Any]:
    """读取 YAML 配置文件。"""
    path = Path(path)
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    return data


def deep_update(base: dict[str, Any], updates: dict[str, Any]) -> dict[str, Any]:
    """递归合并配置，命令行参数可覆盖 YAML 默认值。"""
    merged = deepcopy(base)
    for key, value in updates.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_update(merged[key], value)
        else:
            merged[key] = value
    return merged


def resolve_project_path(path: str | Path, root: str | Path | None = None) -> Path:
    """将相对路径解析到项目根目录，避免写死本机绝对路径。"""
    path = Path(path)
    if path.is_absolute():
        return path
    base = PROJECT_ROOT if root is None else Path(root)
    return (base / path).resolve()


def ensure_dir(path: str | Path) -> Path:
    """确保目录存在并返回 Path 对象。"""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path

