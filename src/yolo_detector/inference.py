"""Real-time detection loop.

``Detector`` is the port the loop depends on; ``UltralyticsDetector`` is the
Adapter that implements it with an Ultralytics model, so the loop (and its
tests) never import Ultralytics directly.
"""

from __future__ import annotations

import statistics
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

import cv2
import numpy as np

from yolo_detector.video.sinks import FrameSink
from yolo_detector.video.sources import FrameSource


@dataclass(frozen=True)
class Detection:
    x_min: float
    y_min: float
    x_max: float
    y_max: float
    confidence: float
    class_id: int
    label: str


class Detector(Protocol):
    def detect(self, frame: np.ndarray) -> list[Detection]: ...


class UltralyticsDetector:
    """Adapter: exposes an Ultralytics YOLO model (``.pt`` or ``.onnx``) as a ``Detector``."""

    def __init__(self, weights: str, conf: float = 0.25, iou: float = 0.7, imgsz: int = 640, device: str | None = None):
        from ultralytics import YOLO  # deferred: heavy import, optional dependency

        self._model = YOLO(weights, task="detect")
        self._options = {"conf": conf, "iou": iou, "imgsz": imgsz, "verbose": False}
        if device is not None:
            self._options["device"] = device

    def detect(self, frame: np.ndarray) -> list[Detection]:
        result = self._model.predict(frame, **self._options)[0]
        names = result.names
        boxes = result.boxes
        return [
            Detection(*map(float, xyxy), float(conf), int(cls), names[int(cls)])
            for xyxy, conf, cls in zip(boxes.xyxy.tolist(), boxes.conf.tolist(), boxes.cls.tolist(), strict=True)
        ]


def draw_detections(frame: np.ndarray, detections: Sequence[Detection], fps: float | None = None) -> np.ndarray:
    """Return a copy of ``frame`` with boxes, labels and an optional FPS counter."""
    canvas = frame.copy()
    for det in detections:
        top_left, bottom_right = (int(det.x_min), int(det.y_min)), (int(det.x_max), int(det.y_max))
        cv2.rectangle(canvas, top_left, bottom_right, (0, 200, 255), 2)
        caption = f"{det.label} {det.confidence:.2f}"
        cv2.putText(
            canvas, caption, (top_left[0], max(12, top_left[1] - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 255), 1
        )
    if fps is not None:
        cv2.putText(canvas, f"{fps:.1f} FPS", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    return canvas


@dataclass(frozen=True)
class StreamStats:
    frames: int
    detections: int
    median_latency_ms: float
    throughput_fps: float

    def __str__(self) -> str:
        return (
            f"{self.frames} frames, {self.detections} detections, "
            f"{self.median_latency_ms:.1f} ms/frame median detector latency, {self.throughput_fps:.1f} FPS end-to-end"
        )


class StreamRunner:
    """Pulls frames from a source, runs the detector and pushes annotated frames to a sink."""

    def __init__(self, source: FrameSource, detector: Detector, sink: FrameSink, max_frames: int | None = None):
        self._source, self._detector, self._sink, self._max_frames = source, detector, sink, max_frames

    def run(self) -> StreamStats:
        detections = 0
        latencies: list[float] = []
        started = time.perf_counter()
        with self._source:
            try:
                for frame in self._source:
                    t0 = time.perf_counter()
                    found = self._detector.detect(frame)
                    latencies.append(time.perf_counter() - t0)
                    detections += len(found)
                    elapsed = time.perf_counter() - started
                    if not self._sink.write(draw_detections(frame, found, len(latencies) / elapsed)):
                        break
                    if self._max_frames is not None and len(latencies) >= self._max_frames:
                        break
            finally:
                self._sink.close()
        elapsed = time.perf_counter() - started
        # The median ignores the one-off warm-up of the first inference (CUDA context, cuDNN autotuning).
        return StreamStats(
            frames=len(latencies),
            detections=detections,
            median_latency_ms=1000.0 * statistics.median(latencies) if latencies else 0.0,
            throughput_fps=len(latencies) / elapsed if latencies else 0.0,
        )
