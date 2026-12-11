"""Training configuration loaded from YAML, validated before any GPU work starts."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import asdict, dataclass, field, fields, replace
from pathlib import Path
from typing import Any

import yaml


class ConfigError(ValueError):
    """Raised for an invalid training configuration."""


@dataclass(frozen=True)
class TrainConfig:
    model: str = "yolo11n.pt"
    data: str = "data/coco-cup/data.yaml"
    epochs: int = 50
    imgsz: int = 640
    batch: int = 16
    device: str | int | None = None
    workers: int = 4
    patience: int = 20
    seed: int = 0
    project: str = "runs"
    name: str = "train"
    # Extra Ultralytics training arguments (lr0, mosaic, freeze, cache, ...), passed through as-is.
    hyperparameters: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.epochs < 1:
            raise ConfigError(f"epochs must be >= 1, got {self.epochs}")
        if self.imgsz < 32 or self.imgsz % 32:
            raise ConfigError(f"imgsz must be a positive multiple of 32, got {self.imgsz}")
        if self.batch == 0 or self.batch < -1:
            raise ConfigError(f"batch must be >= 1 (or -1 for auto-batch), got {self.batch}")
        if self.workers < 0 or self.patience < 0:
            raise ConfigError("workers and patience must be >= 0")
        if not str(self.model).strip() or not str(self.data).strip():
            raise ConfigError("model and data are required")
        if not isinstance(self.hyperparameters, dict):
            raise ConfigError("hyperparameters must be a mapping")
        clashes = set(self.hyperparameters) & {f.name for f in fields(self)}
        if clashes:
            raise ConfigError(f"set {sorted(clashes)} at the top level, not under hyperparameters")

    def to_train_kwargs(self) -> dict[str, Any]:
        """Keyword arguments for ``ultralytics.YOLO.train`` (``model`` is used to build the model)."""
        kwargs = {k: v for k, v in asdict(self).items() if k not in ("model", "hyperparameters") and v is not None}
        kwargs.update(self.hyperparameters)
        return kwargs


def parse_overrides(pairs: Iterable[str]) -> dict[str, Any]:
    """Parse ``key=value`` strings; values use YAML typing (``epochs=10`` -> int)."""
    overrides: dict[str, Any] = {}
    for pair in pairs:
        key, sep, value = pair.partition("=")
        if not sep or not key.strip():
            raise ConfigError(f"override must look like key=value, got {pair!r}")
        overrides[key.strip()] = yaml.safe_load(value)
    return overrides


def load_train_config(path: Path, overrides: Iterable[str] = ()) -> TrainConfig:
    path = Path(path)
    if not path.is_file():
        raise ConfigError(f"config file not found: {path}")
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ConfigError(f"{path} must contain a mapping")
    known = {f.name for f in fields(TrainConfig)}
    unknown = set(raw) - known
    if unknown:
        raise ConfigError(f"unknown keys in {path}: {sorted(unknown)} (put Ultralytics extras under 'hyperparameters')")
    config = TrainConfig(**raw)
    extra = parse_overrides(overrides)
    scalar_keys = known - {"hyperparameters"}
    top_level = {k: v for k, v in extra.items() if k in scalar_keys}
    hyper = {k: v for k, v in extra.items() if k not in scalar_keys}
    return replace(config, **top_level, hyperparameters={**config.hyperparameters, **hyper})
