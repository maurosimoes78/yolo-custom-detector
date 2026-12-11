"""The on-disk YOLO dataset layout (``data.yaml`` + ``images/`` + ``labels/``).

Both the dataset builders and the validator go through this module, so the
rules for locating splits and label files live in one place and match the
way Ultralytics resolves them (including Roboflow's ``../train/images`` paths).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import yaml

IMAGE_EXTENSIONS = frozenset({".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"})
SPLITS = ("train", "val", "test")


class DatasetLayoutError(ValueError):
    """Raised when a ``data.yaml`` file is missing or malformed."""


def label_path_for(image_path: Path) -> Path:
    """Map ``.../images/<name>.jpg`` to ``.../labels/<name>.txt`` (last ``images`` component)."""
    parts = list(image_path.parts)
    for index in range(len(parts) - 2, -1, -1):
        if parts[index] == "images":
            parts[index] = "labels"
            return Path(*parts).with_suffix(".txt")
    raise DatasetLayoutError(f"image path has no 'images' directory: {image_path}")


def list_images(directory: Path) -> list[Path]:
    return sorted(p for p in directory.rglob("*") if p.suffix.lower() in IMAGE_EXTENSIONS)


@dataclass(frozen=True)
class DatasetSpec:
    """The parsed content of a ``data.yaml`` file."""

    yaml_path: Path
    root: Path
    names: tuple[str, ...]
    splits: Mapping[str, Path]

    @classmethod
    def load(cls, yaml_path: Path) -> DatasetSpec:
        yaml_path = Path(yaml_path)
        if not yaml_path.is_file():
            raise DatasetLayoutError(f"dataset file not found: {yaml_path}")
        data = yaml.safe_load(yaml_path.read_text(encoding="utf-8")) or {}
        if not isinstance(data, dict):
            raise DatasetLayoutError(f"{yaml_path} must contain a mapping")
        names = _parse_names(data.get("names"))
        root = Path(data["path"]) if data.get("path") else yaml_path.parent
        if not root.is_absolute():
            root = (yaml_path.parent / root).resolve()
        splits = {k: _resolve_split(root, str(data[k])) for k in SPLITS if data.get(k)}
        for required in ("train", "val"):
            if required not in splits:
                raise DatasetLayoutError(f"{yaml_path} has no '{required}' entry")
        return cls(yaml_path=yaml_path, root=root, names=names, splits=splits)


def _parse_names(raw: object) -> tuple[str, ...]:
    if isinstance(raw, Mapping):
        ids = sorted(int(k) for k in raw)
        if ids != list(range(len(ids))):
            raise DatasetLayoutError(f"class ids must be contiguous from 0, got {ids}")
        return tuple(str(raw[k]) for k in sorted(raw, key=int))
    if isinstance(raw, Sequence) and not isinstance(raw, str) and raw:
        return tuple(str(n) for n in raw)
    raise DatasetLayoutError("'names' must be a non-empty list or an {id: name} mapping")


def _resolve_split(root: Path, entry: str) -> Path:
    path = Path(entry)
    if path.is_absolute():
        return path
    resolved = (root / path).resolve()
    # Roboflow exports write '../train/images' relative to the dataset root;
    # Ultralytics retries without the leading '../', and so do we.
    if not resolved.exists() and entry.startswith("../"):
        resolved = (root / entry[3:]).resolve()
    return resolved


def write_data_yaml(root: Path, names: Sequence[str], splits: Sequence[str] = ("train", "val")) -> Path:
    """Write a ``data.yaml`` using the standard ``images/<split>`` layout under ``root``."""
    content = {"path": str(Path(root).resolve())}
    content.update({split: f"images/{split}" for split in splits})
    content["names"] = {index: name for index, name in enumerate(names)}
    yaml_path = Path(root) / "data.yaml"
    yaml_path.write_text(yaml.safe_dump(content, sort_keys=False), encoding="utf-8")
    return yaml_path
