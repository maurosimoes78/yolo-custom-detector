"""Build a YOLO dataset from a public source.

``DatasetBuilder.build`` is a Template Method: it fixes the order
(collect -> split -> fetch images -> write labels -> write ``data.yaml``) and
the subclasses only say where the samples come from and how to fetch an image.
"""

from __future__ import annotations

import json
import random
from abc import ABC, abstractmethod
from collections import defaultdict
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from yolo_detector.dataset.layout import write_data_yaml
from yolo_detector.labels import LabelFormatError, YoloBox, coco_to_yolo, write_label_file

Downloader = Callable[[str, Path], None]


@dataclass(frozen=True)
class Sample:
    """One image and its boxes, already converted to YOLO format."""

    file_name: str
    source: str
    boxes: tuple[YoloBox, ...]


def split_samples(samples: Sequence[Sample], val_fraction: float, seed: int) -> dict[str, list[Sample]]:
    """Deterministic shuffled train/val split; both splits get at least one sample."""
    if not 0.0 < val_fraction < 1.0:
        raise ValueError(f"val_fraction must be in (0, 1), got {val_fraction}")
    if len(samples) < 2:
        raise ValueError("need at least two samples to make a train/val split")
    shuffled = sorted(samples, key=lambda s: s.file_name)
    random.Random(seed).shuffle(shuffled)
    n_val = min(len(shuffled) - 1, max(1, round(len(shuffled) * val_fraction)))
    return {"train": shuffled[n_val:], "val": shuffled[:n_val]}


class DatasetBuilder(ABC):
    """Template Method for turning an annotated source into a YOLO dataset on disk."""

    def __init__(self, class_names: Sequence[str], val_fraction: float = 0.2, seed: int = 0, workers: int = 8) -> None:
        self.class_names = tuple(class_names)
        self.val_fraction = val_fraction
        self.seed = seed
        self.workers = workers

    def build(self, out_dir: Path) -> Path:
        samples = list(self.collect_samples())
        if not samples:
            raise ValueError("the source produced no samples")
        for split, items in split_samples(samples, self.val_fraction, self.seed).items():
            self._write_split(Path(out_dir), split, items)
        return write_data_yaml(Path(out_dir), self.class_names)

    def _write_split(self, out_dir: Path, split: str, samples: list[Sample]) -> None:
        images_dir, labels_dir = out_dir / "images" / split, out_dir / "labels" / split
        images_dir.mkdir(parents=True, exist_ok=True)
        labels_dir.mkdir(parents=True, exist_ok=True)

        def materialize(sample: Sample) -> None:
            image_path = images_dir / sample.file_name
            if not image_path.is_file():
                self.fetch_image(sample, image_path)
            (labels_dir / Path(sample.file_name).with_suffix(".txt").name).write_text(
                write_label_file(sample.boxes), encoding="utf-8"
            )

        with ThreadPoolExecutor(max_workers=self.workers) as pool:
            list(pool.map(materialize, samples))

    @abstractmethod
    def collect_samples(self) -> Iterable[Sample]:
        """Yield the samples of the dataset with boxes in YOLO format."""

    @abstractmethod
    def fetch_image(self, sample: Sample, destination: Path) -> None:
        """Store the image of ``sample`` at ``destination``."""


class CocoSubsetBuilder(DatasetBuilder):
    """Single-class subset of a COCO ``instances_*.json`` file, re-labelled as class 0.

    Crowd annotations are skipped. Images are downloaded by URL through an
    injected ``downloader`` (Strategy), so tests run without network access.
    """

    def __init__(
        self,
        annotations_file: Path,
        category: str,
        downloader: Downloader,
        image_url_base: str = "http://images.cocodataset.org/val2017",
        max_images: int | None = None,
        min_box_area: float = 0.0,
        **kwargs,
    ) -> None:
        super().__init__(class_names=[category], **kwargs)
        self._annotations_file = Path(annotations_file)
        self._category = category
        self._downloader = downloader
        self._image_url_base = image_url_base.rstrip("/")
        self._max_images = max_images
        self._min_box_area = min_box_area

    def collect_samples(self) -> list[Sample]:
        coco = json.loads(self._annotations_file.read_text(encoding="utf-8"))
        category_id = self._category_id(coco)
        images = {image["id"]: image for image in coco["images"]}
        boxes_by_image: dict[int, list[YoloBox]] = defaultdict(list)
        for ann in coco["annotations"]:
            if ann["category_id"] != category_id or ann.get("iscrowd", 0):
                continue
            if ann["bbox"][2] * ann["bbox"][3] < self._min_box_area:
                continue
            image = images[ann["image_id"]]
            try:
                boxes_by_image[ann["image_id"]].append(coco_to_yolo(ann["bbox"], image["width"], image["height"], 0))
            except LabelFormatError:
                continue
        samples = [
            Sample(images[i]["file_name"], f"{self._image_url_base}/{images[i]['file_name']}", tuple(boxes))
            for i, boxes in sorted(boxes_by_image.items())
        ]
        if self._max_images is not None and len(samples) > self._max_images:
            samples = random.Random(self.seed).sample(samples, self._max_images)
        return samples

    def fetch_image(self, sample: Sample, destination: Path) -> None:
        self._downloader(sample.source, destination)

    def _category_id(self, coco: dict) -> int:
        for category in coco["categories"]:
            if category["name"] == self._category:
                return category["id"]
        available = sorted(c["name"] for c in coco["categories"])
        raise ValueError(f"category {self._category!r} not in annotations; available: {available}")
