from pathlib import Path

import pytest

from yolo_detector.dataset.layout import DatasetLayoutError, DatasetSpec, label_path_for
from yolo_detector.dataset.validation import DatasetValidator, Severity

from conftest import write_image

GOOD = "0 0.5 0.5 0.2 0.2\n"


def messages(report, severity):
    return [issue.message for issue in report.issues if issue.severity is severity]


def test_valid_dataset_passes(make_dataset):
    data_yaml = make_dataset({"train/a": GOOD, "train/b": GOOD + "0 0.1 0.1 0.1 0.1\n", "val/c": GOOD})
    report = DatasetValidator(data_yaml).validate()
    assert report.ok, report.issues
    assert report.splits["train"].images == 2
    assert report.splits["train"].boxes == 3
    assert report.splits["val"].boxes_per_class[0] == 1
    assert "OK" in report.summary()


def test_missing_label_is_a_background_warning(make_dataset):
    report = DatasetValidator(make_dataset({"train/a": None, "val/b": GOOD})).validate()
    assert report.ok
    assert report.splits["train"].background_images == 1
    assert any("missing label" in m for m in messages(report, Severity.WARNING))


@pytest.mark.parametrize(
    ("line", "fragment"),
    [("1 0.5 0.5 0.2 0.2", "class id 1"), ("0 1.5 0.5 0.2 0.2", "normalised"), ("0 0.5 0.5", "expected 5 fields")],
)
def test_bad_label_lines_are_errors(make_dataset, line, fragment):
    report = DatasetValidator(make_dataset({"train/a": line + "\n", "val/b": GOOD})).validate()
    assert not report.ok
    assert any(fragment in m for m in messages(report, Severity.ERROR))
    assert "FAILED" in report.summary()


def test_duplicate_boxes_and_orphan_labels_are_warnings(make_dataset, tmp_path):
    data_yaml = make_dataset({"train/a": GOOD + GOOD, "val/b": GOOD})
    (tmp_path / "labels" / "train" / "ghost.txt").write_text(GOOD)
    report = DatasetValidator(data_yaml).validate()
    warnings = messages(report, Severity.WARNING)
    assert report.ok
    assert "duplicate box" in warnings
    assert "label file without a matching image" in warnings


def test_empty_split_is_an_error(make_dataset, tmp_path):
    data_yaml = make_dataset({"train/a": GOOD})
    (tmp_path / "images" / "val").mkdir(parents=True)
    report = DatasetValidator(data_yaml).validate()
    assert any("no images" in m for m in messages(report, Severity.ERROR))


def test_missing_split_directory_is_an_error(make_dataset):
    report = DatasetValidator(make_dataset({"train/a": GOOD})).validate()
    assert any("does not exist" in m for m in messages(report, Severity.ERROR))


def test_missing_yaml_is_reported(tmp_path):
    assert not DatasetValidator(tmp_path / "nope.yaml").validate().ok


def test_missing_val_entry_is_reported(make_dataset):
    data_yaml = make_dataset({"train/a": GOOD, "val/b": GOOD}, extra_yaml={"val": None})
    assert not DatasetValidator(data_yaml).validate().ok


def test_names_mapping_must_be_contiguous(make_dataset):
    data_yaml = make_dataset({"train/a": GOOD, "val/b": GOOD}, extra_yaml={"names": {0: "cup", 2: "mug"}})
    with pytest.raises(DatasetLayoutError):
        DatasetSpec.load(data_yaml)


def test_names_mapping_is_ordered_by_id(make_dataset):
    data_yaml = make_dataset({"train/a": GOOD, "val/b": GOOD}, extra_yaml={"names": {1: "mug", 0: "cup"}})
    assert DatasetSpec.load(data_yaml).names == ("cup", "mug")


def test_roboflow_relative_paths_are_resolved(tmp_path):
    # Roboflow's YOLO export: data.yaml next to train/ and valid/, with '../train/images' entries.
    for split, name in (("train", "a"), ("valid", "b")):
        write_image(tmp_path / split / "images" / f"{name}.jpg")
        (tmp_path / split / "labels").mkdir(parents=True)
        (tmp_path / split / "labels" / f"{name}.txt").write_text(GOOD)
    data_yaml = tmp_path / "data.yaml"
    data_yaml.write_text("train: ../train/images\nval: ../valid/images\nnc: 1\nnames: ['cup']\n")
    report = DatasetValidator(data_yaml).validate()
    assert report.ok, report.issues
    assert report.splits["val"].images == 1


def test_label_path_uses_the_last_images_component():
    path = Path("images") / "x" / "images" / "train" / "a.png"
    assert label_path_for(path) == Path("images") / "x" / "labels" / "train" / "a.txt"
    with pytest.raises(DatasetLayoutError):
        label_path_for(Path("pics") / "a.jpg")
