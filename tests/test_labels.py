import pytest

from yolo_detector.labels import (
    LabelFormatError,
    YoloBox,
    coco_to_yolo,
    read_label_file,
    write_label_file,
    xyxy_to_yolo,
)


def approx_box(box: YoloBox):
    return pytest.approx((box.class_id, box.cx, box.cy, box.w, box.h))


def as_tuple(box: YoloBox):
    return (box.class_id, box.cx, box.cy, box.w, box.h)


def test_coco_box_is_normalised_around_its_centre():
    box = coco_to_yolo([10, 20, 30, 40], img_w=100, img_h=200, class_id=0)
    assert as_tuple(box) == approx_box(YoloBox(0, 0.25, 0.2, 0.3, 0.2))


def test_xyxy_and_coco_agree():
    assert xyxy_to_yolo(10, 20, 40, 60, 100, 200, 3) == coco_to_yolo([10, 20, 30, 40], 100, 200, 3)


def test_box_spilling_outside_the_image_is_clipped():
    box = coco_to_yolo([-5, 90, 20, 30], img_w=100, img_h=100, class_id=0)
    assert box.is_normalized()
    assert box.to_xyxy(100, 100) == pytest.approx((0, 90, 15, 100))


@pytest.mark.parametrize("bbox", [[10, 10, 0, 5], [10, 10, 5, -1], [120, 10, 5, 5]])
def test_degenerate_boxes_are_rejected(bbox):
    with pytest.raises(LabelFormatError):
        coco_to_yolo(bbox, 100, 100, 0)


def test_invalid_image_size_is_rejected():
    with pytest.raises(LabelFormatError):
        xyxy_to_yolo(0, 0, 1, 1, 0, 10, 0)


def test_coco_bbox_needs_four_values():
    with pytest.raises(LabelFormatError):
        coco_to_yolo([1, 2, 3], 10, 10, 0)


def test_round_trip_yolo_to_xyxy():
    box = YoloBox(0, 0.5, 0.5, 0.2, 0.4)
    assert box.to_xyxy(200, 100) == pytest.approx((80, 30, 120, 70))
    assert as_tuple(xyxy_to_yolo(*box.to_xyxy(200, 100), 200, 100, 0)) == approx_box(box)


def test_line_round_trip():
    box = YoloBox(2, 0.123456, 0.5, 0.25, 0.75)
    assert YoloBox.from_line(box.to_line()) == box
    assert read_label_file(write_label_file([box, box]) + "\n\n") == [box, box]


@pytest.mark.parametrize("line", ["0 0.5 0.5 0.1", "a 0.5 0.5 0.1 0.1", "-1 0.5 0.5 0.1 0.1", "0 x 0.5 0.1 0.1"])
def test_malformed_lines_raise(line):
    with pytest.raises(LabelFormatError):
        YoloBox.from_line(line)


@pytest.mark.parametrize(
    ("box", "expected"),
    [
        (YoloBox(0, 0.5, 0.5, 0.1, 0.1), True),
        (YoloBox(0, 1.2, 0.5, 0.1, 0.1), False),
        (YoloBox(0, 0.5, 0.5, 0.0, 0.1), False),
    ],
)
def test_is_normalized(box, expected):
    assert box.is_normalized() is expected
