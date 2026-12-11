from pathlib import Path

import pytest

from yolo_detector.config import ConfigError, TrainConfig, load_train_config, parse_overrides


def write(tmp_path, text):
    path = tmp_path / "train.yaml"
    path.write_text(text, encoding="utf-8")
    return path


def test_repository_config_is_valid():
    config = load_train_config(Path(__file__).parents[1] / "configs" / "train.yaml")
    assert config.model.startswith("yolo11")
    assert config.to_train_kwargs()["lr0"] == pytest.approx(0.002)


def test_overrides_are_typed_and_routed(tmp_path):
    config = load_train_config(
        write(tmp_path, "epochs: 5\nhyperparameters: {lr0: 0.01}\n"), ["epochs=7", "lr0=0.02", "mosaic=0.5"]
    )
    assert config.epochs == 7
    assert config.hyperparameters == {"lr0": 0.02, "mosaic": 0.5}
    kwargs = config.to_train_kwargs()
    assert kwargs["epochs"] == 7
    assert kwargs["mosaic"] == 0.5
    assert "model" not in kwargs
    assert "hyperparameters" not in kwargs


def test_none_device_is_not_passed(tmp_path):
    assert "device" not in load_train_config(write(tmp_path, "epochs: 1\n")).to_train_kwargs()


@pytest.mark.parametrize(
    "text",
    [
        "epochs: 0\n",
        "imgsz: 100\n",
        "batch: 0\n",
        "batch: -2\n",
        "workers: -1\n",
        "model: ''\n",
        "hyperparameters: {epochs: 3}\n",
        "hyperparameters: [1, 2]\n",
    ],
)
def test_invalid_values_are_rejected(tmp_path, text):
    with pytest.raises(ConfigError):
        load_train_config(write(tmp_path, text))


def test_unknown_keys_are_rejected(tmp_path):
    with pytest.raises(ConfigError, match="unknown keys"):
        load_train_config(write(tmp_path, "lr0: 0.1\n"))


def test_hyperparameters_cannot_be_replaced_by_an_override(tmp_path):
    with pytest.raises(ConfigError):
        load_train_config(write(tmp_path, "epochs: 1\n"), ["hyperparameters={}"])


def test_missing_file_and_bad_content(tmp_path):
    with pytest.raises(ConfigError):
        load_train_config(tmp_path / "missing.yaml")
    with pytest.raises(ConfigError):
        load_train_config(write(tmp_path, "- a\n- b\n"))


def test_auto_batch_is_allowed():
    assert TrainConfig(batch=-1).batch == -1


@pytest.mark.parametrize("pair", ["epochs", "=3"])
def test_malformed_override(pair):
    with pytest.raises(ConfigError):
        parse_overrides([pair])
