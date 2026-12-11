import json
from pathlib import Path

import pytest

from yolo_detector.dataset.builders import CocoSubsetBuilder, Sample, split_samples
from yolo_detector.dataset.layout import DatasetSpec
from yolo_detector.dataset.validation import DatasetValidator
from yolo_detector.labels import read_label_file

from conftest import write_image


def coco_fixture(tmp_path: Path) -> Path:
    coco = {
        "categories": [{"id": 47, "name": "cup"}, {"id": 1, "name": "person"}],
        "images": [{"id": i, "file_name": f"{i:012d}.jpg", "width": 100, "height": 50} for i in range(1, 6)],
        "annotations": [
            {"image_id": 1, "category_id": 47, "bbox": [10, 10, 20, 10], "iscrowd": 0},
            {"image_id": 1, "category_id": 47, "bbox": [50, 20, 10, 10], "iscrowd": 0},
            {"image_id": 2, "category_id": 47, "bbox": [0, 0, 100, 50], "iscrowd": 0},
            {"image_id": 3, "category_id": 1, "bbox": [0, 0, 10, 10], "iscrowd": 0},
            {"image_id": 4, "category_id": 47, "bbox": [0, 0, 10, 10], "iscrowd": 1},
            {"image_id": 5, "category_id": 47, "bbox": [5, 5, 2, 2], "iscrowd": 0},
            {"image_id": 5, "category_id": 47, "bbox": [5, 5, 30, 30], "iscrowd": 0},
        ],
    }
    path = tmp_path / "instances.json"
    path.write_text(json.dumps(coco), encoding="utf-8")
    return path


class RecordingDownloader:
    def __init__(self):
        self.urls: list[str] = []

    def __call__(self, url: str, destination: Path) -> None:
        self.urls.append(url)
        write_image(destination, 100, 50)


def test_collect_keeps_only_the_category_and_skips_crowds(tmp_path):
    builder = CocoSubsetBuilder(coco_fixture(tmp_path), "cup", RecordingDownloader(), min_box_area=10)
    samples = {s.file_name: s for s in builder.collect_samples()}
    assert set(samples) == {"000000000001.jpg", "000000000002.jpg", "000000000005.jpg"}
    assert len(samples["000000000001.jpg"].boxes) == 2
    assert len(samples["000000000005.jpg"].boxes) == 1  # the 2x2 box is below min_box_area
    assert all(box.class_id == 0 for s in samples.values() for box in s.boxes)
    assert samples["000000000002.jpg"].source.endswith("/val2017/000000000002.jpg")


def test_unknown_category_lists_the_available_ones(tmp_path):
    builder = CocoSubsetBuilder(coco_fixture(tmp_path), "giraffe", RecordingDownloader())
    with pytest.raises(ValueError, match="person"):
        builder.collect_samples()


def test_max_images_is_deterministic(tmp_path):
    def pick(seed):
        builder = CocoSubsetBuilder(coco_fixture(tmp_path), "cup", RecordingDownloader(), max_images=2, seed=seed)
        return [s.file_name for s in builder.collect_samples()]

    assert len(pick(0)) == 2
    assert pick(0) == pick(0)


def test_build_writes_a_valid_dataset(tmp_path):
    downloader = RecordingDownloader()
    out = tmp_path / "dataset"
    data_yaml = CocoSubsetBuilder(coco_fixture(tmp_path), "cup", downloader, val_fraction=0.34, workers=2).build(out)

    spec = DatasetSpec.load(data_yaml)
    assert spec.names == ("cup",)
    report = DatasetValidator(data_yaml).validate()
    assert report.ok, report.issues
    assert report.splits["train"].images + report.splits["val"].images == 3
    assert report.splits["val"].images == 1
    assert len(downloader.urls) == 3
    (label_file,) = out.glob("labels/*/000000000001.txt")
    label = read_label_file(label_file.read_text())
    assert [round(b.cx, 3) for b in label] == [0.2, 0.55]

    # A second build reuses the downloaded images.
    CocoSubsetBuilder(coco_fixture(tmp_path), "cup", downloader, val_fraction=0.34).build(out)
    assert len(downloader.urls) == 3


def make_samples(n):
    return [Sample(f"{i}.jpg", "", ()) for i in range(n)]


def test_split_is_deterministic_and_disjoint():
    first = split_samples(make_samples(10), 0.2, seed=1)
    second = split_samples(list(reversed(make_samples(10))), 0.2, seed=1)
    assert first == second
    assert len(first["val"]) == 2
    assert not {s.file_name for s in first["train"]} & {s.file_name for s in first["val"]}


def test_split_keeps_both_sides_non_empty():
    split = split_samples(make_samples(2), 0.9, seed=0)
    assert len(split["train"]) == 1
    assert len(split["val"]) == 1


@pytest.mark.parametrize(("n", "fraction"), [(1, 0.2), (10, 0.0), (10, 1.0)])
def test_split_rejects_bad_input(n, fraction):
    with pytest.raises(ValueError):
        split_samples(make_samples(n), fraction, seed=0)
