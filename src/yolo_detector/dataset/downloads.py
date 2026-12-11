"""HTTP download helpers used by the dataset preparation command."""

from __future__ import annotations

import shutil
import urllib.request
import zipfile
from pathlib import Path

COCO_ANNOTATIONS_URL = "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"


def download_file(url: str, destination: Path, timeout: float = 60.0) -> None:
    """Download ``url`` to ``destination`` atomically (via a ``.part`` file)."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_name(destination.name + ".part")
    with urllib.request.urlopen(url, timeout=timeout) as response, partial.open("wb") as out:
        shutil.copyfileobj(response, out)
    partial.replace(destination)


def ensure_coco_annotations(cache_dir: Path, split: str = "val2017") -> Path:
    """Return ``instances_<split>.json``, downloading and extracting it on first use."""
    cache_dir = Path(cache_dir)
    target = cache_dir / f"instances_{split}.json"
    if target.is_file():
        return target
    archive = cache_dir / "annotations_trainval2017.zip"
    if not archive.is_file():
        download_file(COCO_ANNOTATIONS_URL, archive, timeout=600.0)
    with (
        zipfile.ZipFile(archive) as zf,
        zf.open(f"annotations/instances_{split}.json") as src,
        target.open("wb") as dst,
    ):
        shutil.copyfileobj(src, dst)
    return target
