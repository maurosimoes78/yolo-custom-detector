"""Facade over the Ultralytics training, evaluation and export APIs.

Everything that touches Ultralytics/PyTorch lives here, behind three calls,
so the rest of the package (and the test suite) stays free of GPU dependencies.
"""

from __future__ import annotations

import gc
from dataclasses import dataclass
from pathlib import Path

from yolo_detector.config import TrainConfig


@dataclass(frozen=True)
class EvalMetrics:
    map50: float
    map50_95: float
    precision: float
    recall: float
    inference_ms_per_image: float

    def as_table(self) -> str:
        rows = [
            ("mAP@0.5", f"{self.map50:.3f}"),
            ("mAP@0.5:0.95", f"{self.map50_95:.3f}"),
            ("precision", f"{self.precision:.3f}"),
            ("recall", f"{self.recall:.3f}"),
            ("inference (ms/img)", f"{self.inference_ms_per_image:.2f}"),
        ]
        return "\n".join(f"| {name} | {value} |" for name, value in [("metric", "value"), ("---", "---"), *rows])


def _load(weights: str):
    from ultralytics import YOLO  # deferred: heavy import, optional dependency

    return YOLO(weights, task="detect")


def release_gpu_memory() -> None:
    """Return cached CUDA memory to the driver; call once the models are out of scope (the GPU is often shared)."""
    gc.collect()
    try:
        import torch
    except ImportError:
        return
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


class YoloWorkflow:
    """Facade: train, evaluate and export a YOLO detector."""

    def train(self, config: TrainConfig) -> Path:
        """Fine-tune ``config.model`` on ``config.data``; return the path of the best checkpoint."""
        model = _load(config.model)
        model.train(**config.to_train_kwargs())
        return Path(model.trainer.save_dir) / "weights" / "best.pt"

    def evaluate(
        self, weights: str, data: str, split: str = "val", imgsz: int = 640, batch: int = 16, device: str | None = None
    ) -> EvalMetrics:
        kwargs = {"data": data, "split": split, "imgsz": imgsz, "batch": batch, "plots": False, "verbose": False}
        if device is not None:
            kwargs["device"] = device
        metrics = _load(weights).val(**kwargs)
        return EvalMetrics(
            map50=float(metrics.box.map50),
            map50_95=float(metrics.box.map),
            precision=float(metrics.box.mp),
            recall=float(metrics.box.mr),
            inference_ms_per_image=float(metrics.speed["inference"]),
        )

    def export_onnx(self, weights: str, imgsz: int = 640, dynamic: bool = False, simplify: bool = True) -> Path:
        return Path(_load(weights).export(format="onnx", imgsz=imgsz, dynamic=dynamic, simplify=simplify))
