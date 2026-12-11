"""Frame sinks: where annotated frames go (Strategy, combined with ``CompositeSink``)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from pathlib import Path

import cv2
import numpy as np


class FrameSink(ABC):
    """Strategy: consumes annotated frames. ``write`` returns False to stop the stream."""

    @abstractmethod
    def write(self, frame: np.ndarray) -> bool: ...

    def close(self) -> None:  # noqa: B027 - optional hook, most sinks hold no resources
        """Release resources; the default sink holds none."""


class WindowSink(FrameSink):
    """Shows frames in an OpenCV window; ``q`` or ``Esc`` stops the stream."""

    def __init__(self, title: str = "yolo-detector") -> None:
        self._title = title

    def write(self, frame: np.ndarray) -> bool:
        cv2.imshow(self._title, frame)
        return (cv2.waitKey(1) & 0xFF) not in (ord("q"), 27)

    def close(self) -> None:
        cv2.destroyWindow(self._title)


class VideoFileSink(FrameSink):
    """Writes frames to an ``.mp4`` file; the writer is created on the first frame (its size)."""

    def __init__(self, path: Path, fps: float) -> None:
        self._path, self._fps = Path(path), fps
        self._writer: cv2.VideoWriter | None = None

    def write(self, frame: np.ndarray) -> bool:
        if self._writer is None:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            height, width = frame.shape[:2]
            self._writer = cv2.VideoWriter(str(self._path), cv2.VideoWriter_fourcc(*"mp4v"), self._fps, (width, height))
        self._writer.write(frame)
        return True

    def close(self) -> None:
        if self._writer is not None:
            self._writer.release()
            self._writer = None


class CompositeSink(FrameSink):
    """Composite: fans a frame out to several sinks; stops when any of them asks to."""

    def __init__(self, sinks: Sequence[FrameSink]) -> None:
        self._sinks = list(sinks)

    def write(self, frame: np.ndarray) -> bool:
        results = [sink.write(frame) for sink in self._sinks]
        return all(results)

    def close(self) -> None:
        for sink in self._sinks:
            sink.close()


def create_sink(show: bool, save_path: Path | None, fps: float) -> FrameSink:
    """Factory for the sink combination requested on the command line."""
    sinks: list[FrameSink] = []
    if show:
        sinks.append(WindowSink())
    if save_path is not None:
        sinks.append(VideoFileSink(save_path, fps))
    return CompositeSink(sinks)
