"""Bounding-box conversions between common annotation formats and YOLO txt labels.

A YOLO label line is ``<class_id> <cx> <cy> <w> <h>`` with every coordinate
normalised to ``[0, 1]`` by the image width/height.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass


class LabelFormatError(ValueError):
    """Raised when a label line or a box cannot be represented in YOLO format."""


@dataclass(frozen=True)
class YoloBox:
    class_id: int
    cx: float
    cy: float
    w: float
    h: float

    def to_line(self) -> str:
        return f"{self.class_id} {self.cx:.6f} {self.cy:.6f} {self.w:.6f} {self.h:.6f}"

    @classmethod
    def from_line(cls, line: str) -> YoloBox:
        parts = line.split()
        if len(parts) != 5:
            raise LabelFormatError(f"expected 5 fields, got {len(parts)}: {line!r}")
        try:
            class_id = int(parts[0])
            cx, cy, w, h = (float(p) for p in parts[1:])
        except ValueError as exc:
            raise LabelFormatError(f"non-numeric field in {line!r}") from exc
        if class_id < 0:
            raise LabelFormatError(f"negative class id in {line!r}")
        return cls(class_id, cx, cy, w, h)

    def is_normalized(self) -> bool:
        inside = all(0.0 <= v <= 1.0 for v in (self.cx, self.cy, self.w, self.h))
        return inside and self.w > 0.0 and self.h > 0.0

    def to_xyxy(self, img_w: int, img_h: int) -> tuple[float, float, float, float]:
        """Return absolute ``(x_min, y_min, x_max, y_max)`` pixel coordinates."""
        half_w, half_h = self.w * img_w / 2.0, self.h * img_h / 2.0
        x_c, y_c = self.cx * img_w, self.cy * img_h
        return (x_c - half_w, y_c - half_h, x_c + half_w, y_c + half_h)


def xyxy_to_yolo(
    x_min: float, y_min: float, x_max: float, y_max: float, img_w: int, img_h: int, class_id: int
) -> YoloBox:
    """Convert absolute corner coordinates (Pascal VOC style) to a normalised YOLO box.

    Boxes are clipped to the image first, so annotations that spill a pixel past
    the border (common in COCO) still produce valid labels.
    """
    if img_w <= 0 or img_h <= 0:
        raise LabelFormatError(f"invalid image size {img_w}x{img_h}")
    x_min, x_max = max(0.0, x_min), min(float(img_w), x_max)
    y_min, y_max = max(0.0, y_min), min(float(img_h), y_max)
    width, height = x_max - x_min, y_max - y_min
    if width <= 0 or height <= 0:
        raise LabelFormatError(f"degenerate box ({x_min}, {y_min}, {x_max}, {y_max})")
    return YoloBox(
        class_id=class_id,
        cx=(x_min + width / 2.0) / img_w,
        cy=(y_min + height / 2.0) / img_h,
        w=width / img_w,
        h=height / img_h,
    )


def coco_to_yolo(bbox: Sequence[float], img_w: int, img_h: int, class_id: int) -> YoloBox:
    """Convert a COCO ``[x_min, y_min, width, height]`` box to a YOLO box."""
    if len(bbox) != 4:
        raise LabelFormatError(f"COCO bbox needs 4 values, got {len(bbox)}")
    x, y, w, h = bbox
    return xyxy_to_yolo(x, y, x + w, y + h, img_w, img_h, class_id)


def read_label_file(text: str) -> list[YoloBox]:
    """Parse the content of a YOLO ``.txt`` label file (blank lines are ignored)."""
    return [YoloBox.from_line(line) for line in text.splitlines() if line.strip()]


def write_label_file(boxes: Sequence[YoloBox]) -> str:
    return "".join(f"{box.to_line()}\n" for box in boxes)
