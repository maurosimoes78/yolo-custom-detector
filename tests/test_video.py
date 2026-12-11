from pathlib import Path

import cv2
import numpy as np
import pytest

from yolo_detector.inference import Detection, StreamRunner, draw_detections
from yolo_detector.video.sinks import CompositeSink, FrameSink, VideoFileSink, create_sink
from yolo_detector.video.sources import FileSource, FrameSourceError, WebcamSource, create_source


def make_video(path: Path, frames: int = 12, size=(96, 64)) -> Path:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, size)
    for i in range(frames):
        writer.write(np.full((size[1], size[0], 3), i * 10, dtype=np.uint8))
    writer.release()
    return path


class FakeDetector:
    def __init__(self):
        self.calls = 0

    def detect(self, frame):
        self.calls += 1
        return [Detection(5, 5, 30, 30, 0.9, 0, "cup")]


class CollectingSink(FrameSink):
    def __init__(self, stop_after=None):
        self.frames, self.closed, self._stop_after = [], False, stop_after

    def write(self, frame):
        self.frames.append(frame)
        return self._stop_after is None or len(self.frames) < self._stop_after

    def close(self):
        self.closed = True


def test_factory_picks_the_strategy():
    assert isinstance(create_source("0"), WebcamSource)
    assert isinstance(create_source(" 2 "), WebcamSource)
    assert isinstance(create_source("clip.mp4"), FileSource)


def test_file_source_reads_every_frame(tmp_path):
    with create_source(str(make_video(tmp_path / "in.mp4"))) as source:
        frames = list(source)
        assert source.fps == pytest.approx(10.0)
    assert len(frames) == 12
    assert frames[0].shape == (64, 96, 3)


def test_missing_file_raises(tmp_path):
    with pytest.raises(FrameSourceError):
        FileSource(tmp_path / "missing.mp4").open()


def test_reading_a_closed_source_raises(tmp_path):
    with pytest.raises(FrameSourceError):
        FileSource(tmp_path / "x.mp4").read()


def test_runner_processes_the_whole_file_and_closes_the_sink(tmp_path):
    detector, sink = FakeDetector(), CollectingSink()
    stats = StreamRunner(FileSource(make_video(tmp_path / "in.mp4")), detector, sink).run()
    assert stats.frames == detector.calls == len(sink.frames) == 12
    assert stats.detections == 12
    assert stats.throughput_fps > 0
    assert sink.closed


def test_runner_stops_when_the_sink_asks(tmp_path):
    sink = CollectingSink(stop_after=3)
    stats = StreamRunner(FileSource(make_video(tmp_path / "in.mp4")), FakeDetector(), sink).run()
    assert stats.frames == 3


def test_runner_honours_max_frames(tmp_path):
    stats = StreamRunner(
        FileSource(make_video(tmp_path / "in.mp4")), FakeDetector(), CollectingSink(), max_frames=5
    ).run()
    assert stats.frames == 5


def test_video_file_sink_round_trip(tmp_path):
    out = tmp_path / "out" / "annotated.mp4"
    sink = create_sink(show=False, save_path=out, fps=10.0)
    StreamRunner(FileSource(make_video(tmp_path / "in.mp4")), FakeDetector(), sink).run()
    with FileSource(out) as source:
        assert len(list(source)) == 12


def test_composite_sink_stops_if_any_child_stops():
    frame = np.zeros((4, 4, 3), np.uint8)
    keep, stop = CollectingSink(), CollectingSink(stop_after=1)
    composite = CompositeSink([keep, stop])
    assert composite.write(frame) is False
    assert len(keep.frames) == 1
    composite.close()
    assert keep.closed and stop.closed


def test_unused_video_sink_closes_cleanly(tmp_path):
    VideoFileSink(tmp_path / "never.mp4", 10).close()
    assert not (tmp_path / "never.mp4").exists()


def test_draw_detections_does_not_modify_the_input():
    frame = np.zeros((40, 40, 3), np.uint8)
    canvas = draw_detections(frame, [Detection(2, 2, 20, 20, 0.5, 0, "cup")], fps=12.3)
    assert not frame.any()
    assert canvas.any()
