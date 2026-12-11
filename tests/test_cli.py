import pytest

from yolo_detector.cli import build_parser, main

GOOD = "0 0.5 0.5 0.2 0.2\n"


def test_validate_command_exit_codes(make_dataset, capsys):
    assert main(["validate", str(make_dataset({"train/a": GOOD, "val/b": GOOD}))]) == 0
    assert "OK" in capsys.readouterr().out


def test_validate_command_fails_on_errors(make_dataset):
    assert main(["validate", str(make_dataset({"train/a": "3 0.5 0.5 0.2 0.2\n", "val/b": GOOD}))]) == 1


def test_train_rejects_a_bad_config_before_touching_the_gpu(tmp_path, capsys):
    config = tmp_path / "bad.yaml"
    config.write_text("epochs: 0\n")
    assert main(["train", "--config", str(config)]) == 2
    assert "epochs" in capsys.readouterr().err


def test_detect_defaults_to_webcam_zero():
    args = build_parser().parse_args(["detect", "--weights", "best.pt"])
    assert args.source == "0"
    assert args.show is True
    assert build_parser().parse_args(["detect", "--weights", "w.onnx", "--no-show"]).show is False


def test_command_is_required():
    with pytest.raises(SystemExit):
        build_parser().parse_args([])
