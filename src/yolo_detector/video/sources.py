"""Frame sources for inference.

``FrameSource`` is the Strategy interface consumed by the stream runner, so
the same loop runs on a webcam or on a video file. ``create_source`` is the
Factory that picks the concrete strategy from a command-line ``--source`` value.
"""

from __future__ import annotations

import sys
from abc import ABC, abstractmethod
from collections.abc import Iterator
from pathlib import Path

import cv2
import numpy as np


class FrameSourceError(RuntimeError):
    """Raised when a source cannot be opened."""


class FrameSource(ABC):
    """Strategy: anything that yields BGR frames."""

    @abstractmethod
    def open(self) -> None: ...

    @abstractmethod
    def read(self) -> np.ndarray | None:
        """Return the next frame, or ``None`` at the end of the stream."""

    @abstractmethod
    def close(self) -> None: ...

    @property
    @abstractmethod
    def fps(self) -> float: ...

    def __enter__(self) -> FrameSource:
        self.open()
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def __iter__(self) -> Iterator[np.ndarray]:
        while (frame := self.read()) is not None:
            yield frame


class OpenCvSource(FrameSource):
    """Template Method over ``cv2.VideoCapture``; subclasses only say how to open the capture."""

    DEFAULT_FPS = 30.0

    def __init__(self) -> None:
        self._capture: cv2.VideoCapture | None = None

    def open(self) -> None:
        capture = self._create_capture()
        if not capture.isOpened():
            capture.release()
            raise FrameSourceError(f"cannot open {self.describe()}")
        self._capture = capture

    def read(self) -> np.ndarray | None:
        if self._capture is None:
            raise FrameSourceError("source is not open")
        ok, frame = self._capture.read()
        return frame if ok else None

    def close(self) -> None:
        if self._capture is not None:
            self._capture.release()
            self._capture = None

    @property
    def fps(self) -> float:
        value = self._capture.get(cv2.CAP_PROP_FPS) if self._capture is not None else 0.0
        return value if value and value > 0 else self.DEFAULT_FPS

    @abstractmethod
    def _create_capture(self) -> cv2.VideoCapture: ...

    @abstractmethod
    def describe(self) -> str: ...


class WebcamSource(OpenCvSource):
    def __init__(self, index: int = 0, width: int | None = None, height: int | None = None) -> None:
        super().__init__()
        self._index, self._width, self._height = index, width, height

    def _create_capture(self) -> cv2.VideoCapture:
        # DirectShow opens USB webcams much faster than MSMF on Windows.
        backend = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY
        capture = cv2.VideoCapture(self._index, backend)
        if self._width:
            capture.set(cv2.CAP_PROP_FRAME_WIDTH, self._width)
        if self._height:
            capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self._height)
        return capture

    def describe(self) -> str:
        return f"webcam {self._index}"


class FileSource(OpenCvSource):
    def __init__(self, path: Path) -> None:
        super().__init__()
        self._path = Path(path)

    def _create_capture(self) -> cv2.VideoCapture:
        if not self._path.is_file():
            raise FrameSourceError(f"video file not found: {self._path}")
        return cv2.VideoCapture(str(self._path))

    def describe(self) -> str:
        return f"video file {self._path}"


def create_source(spec: str, width: int | None = None, height: int | None = None) -> FrameSource:
    """Factory: an integer (``"0"``) selects a webcam, anything else is a video file path."""
    if spec.strip().isdigit():
        return WebcamSource(int(spec), width=width, height=height)
    return FileSource(Path(spec))
