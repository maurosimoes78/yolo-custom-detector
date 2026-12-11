"""Static checks on a YOLO dataset before spending GPU time on it."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path

from yolo_detector.dataset.layout import DatasetLayoutError, DatasetSpec, label_path_for, list_images
from yolo_detector.labels import LabelFormatError, YoloBox


class Severity(str, Enum):
    ERROR = "error"
    WARNING = "warning"


@dataclass(frozen=True)
class Issue:
    severity: Severity
    path: str
    message: str

    def __str__(self) -> str:
        return f"[{self.severity.value}] {self.path}: {self.message}"


@dataclass
class SplitStats:
    images: int = 0
    background_images: int = 0
    boxes: int = 0
    boxes_per_class: Counter = field(default_factory=Counter)


@dataclass
class ValidationReport:
    names: tuple[str, ...] = ()
    splits: dict[str, SplitStats] = field(default_factory=dict)
    issues: list[Issue] = field(default_factory=list)

    @property
    def errors(self) -> list[Issue]:
        return [i for i in self.issues if i.severity is Severity.ERROR]

    @property
    def ok(self) -> bool:
        return not self.errors

    def summary(self) -> str:
        lines = [f"classes: {list(self.names)}"]
        for split, stats in self.splits.items():
            per_class = {
                self.names[c] if c < len(self.names) else c: n for c, n in sorted(stats.boxes_per_class.items())
            }
            lines.append(
                f"{split}: {stats.images} images ({stats.background_images} background), "
                f"{stats.boxes} boxes {per_class}"
            )
        warnings = len(self.issues) - len(self.errors)
        lines.append(f"{len(self.errors)} error(s), {warnings} warning(s) -> {'OK' if self.ok else 'FAILED'}")
        return "\n".join(lines)


class DatasetValidator:
    """Checks the layout, the image/label pairing and every label line of a dataset."""

    def __init__(self, data_yaml: Path) -> None:
        self._data_yaml = Path(data_yaml)

    def validate(self) -> ValidationReport:
        report = ValidationReport()
        try:
            spec = DatasetSpec.load(self._data_yaml)
        except (DatasetLayoutError, ValueError) as exc:
            report.issues.append(Issue(Severity.ERROR, str(self._data_yaml), str(exc)))
            return report
        report.names = spec.names
        for split, directory in spec.splits.items():
            report.splits[split] = self._validate_split(split, directory, len(spec.names), report.issues)
        return report

    def _validate_split(self, split: str, directory: Path, num_classes: int, issues: list[Issue]) -> SplitStats:
        stats = SplitStats()
        if not directory.is_dir():
            issues.append(Issue(Severity.ERROR, str(directory), f"{split} image directory does not exist"))
            return stats
        images = list_images(directory)
        if not images:
            issues.append(Issue(Severity.ERROR, str(directory), f"{split} split has no images"))
        for image in images:
            stats.images += 1
            boxes = self._validate_label(label_path_for(image), num_classes, issues)
            if not boxes:
                stats.background_images += 1
            stats.boxes += len(boxes)
            stats.boxes_per_class.update(box.class_id for box in boxes)
        self._report_orphan_labels(directory, images, issues)
        return stats

    @staticmethod
    def _validate_label(label: Path, num_classes: int, issues: list[Issue]) -> list[YoloBox]:
        if not label.is_file():
            issues.append(Issue(Severity.WARNING, str(label), "missing label file (treated as background)"))
            return []
        boxes: list[YoloBox] = []
        seen: set[str] = set()
        for number, line in enumerate(label.read_text(encoding="utf-8").splitlines(), start=1):
            if not line.strip():
                continue
            where = f"{label}:{number}"
            try:
                box = YoloBox.from_line(line)
            except LabelFormatError as exc:
                issues.append(Issue(Severity.ERROR, where, str(exc)))
                continue
            if box.class_id >= num_classes:
                issues.append(
                    Issue(Severity.ERROR, where, f"class id {box.class_id} >= number of classes {num_classes}")
                )
                continue
            if not box.is_normalized():
                issues.append(Issue(Severity.ERROR, where, "coordinates must be normalised to (0, 1]"))
                continue
            if line.strip() in seen:
                issues.append(Issue(Severity.WARNING, where, "duplicate box"))
            seen.add(line.strip())
            boxes.append(box)
        return boxes

    @staticmethod
    def _report_orphan_labels(directory: Path, images: list[Path], issues: list[Issue]) -> None:
        try:
            labels_dir = label_path_for(directory / "x.jpg").parent
        except DatasetLayoutError:
            return
        if not labels_dir.is_dir():
            return
        expected = {label_path_for(image) for image in images}
        for label in sorted(labels_dir.rglob("*.txt")):
            if label not in expected:
                issues.append(Issue(Severity.WARNING, str(label), "label file without a matching image"))
