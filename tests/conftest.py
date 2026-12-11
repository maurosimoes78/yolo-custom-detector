from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml


def write_image(path: Path, width: int = 64, height: int = 48) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), np.full((height, width, 3), 127, dtype=np.uint8))
    return path


@pytest.fixture
def make_dataset(tmp_path: Path):
    """Create a minimal YOLO dataset; ``labels`` maps 'split/name' to label text (None = no label file)."""

    def factory(labels: dict, names=("cup",), extra_yaml: dict | None = None) -> Path:
        for key, text in labels.items():
            split, name = key.split("/")
            write_image(tmp_path / "images" / split / f"{name}.jpg")
            if text is not None:
                label = tmp_path / "labels" / split / f"{name}.txt"
                label.parent.mkdir(parents=True, exist_ok=True)
                label.write_text(text, encoding="utf-8")
        content = {"path": str(tmp_path), "train": "images/train", "val": "images/val", "names": list(names)}
        content.update(extra_yaml or {})
        data_yaml = tmp_path / "data.yaml"
        data_yaml.write_text(yaml.safe_dump(content), encoding="utf-8")
        return data_yaml

    return factory
