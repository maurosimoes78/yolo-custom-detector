"""Command-line interface and composition root: the only place where concrete classes are wired together."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

from yolo_detector.config import ConfigError, load_train_config
from yolo_detector.dataset.builders import CocoSubsetBuilder
from yolo_detector.dataset.downloads import download_file, ensure_coco_annotations
from yolo_detector.dataset.validation import DatasetValidator


def _cmd_prepare_coco(args: argparse.Namespace) -> int:
    annotations = ensure_coco_annotations(Path(args.cache), split=args.coco_split)
    builder = CocoSubsetBuilder(
        annotations_file=annotations,
        category=args.category,
        downloader=download_file,
        image_url_base=f"http://images.cocodataset.org/{args.coco_split}",
        max_images=args.max_images,
        min_box_area=args.min_box_area,
        val_fraction=args.val_fraction,
        seed=args.seed,
    )
    data_yaml = builder.build(Path(args.out))
    print(f"dataset written to {data_yaml}")
    return _report(Path(data_yaml))


def _cmd_validate(args: argparse.Namespace) -> int:
    return _report(Path(args.data))


def _report(data_yaml: Path) -> int:
    report = DatasetValidator(data_yaml).validate()
    for issue in report.issues[:50]:
        print(issue)
    if len(report.issues) > 50:
        print(f"... and {len(report.issues) - 50} more issue(s)")
    print(report.summary())
    return 0 if report.ok else 1


def _cmd_train(args: argparse.Namespace) -> int:
    from yolo_detector.workflow import YoloWorkflow, release_gpu_memory

    config = load_train_config(Path(args.config), args.set)
    if _report(Path(config.data)) != 0:
        print("dataset validation failed; fix the errors above before training", file=sys.stderr)
        return 1
    best = YoloWorkflow().train(config)
    release_gpu_memory()
    print(f"best checkpoint: {best}")
    return 0


def _cmd_evaluate(args: argparse.Namespace) -> int:
    from yolo_detector.workflow import YoloWorkflow, release_gpu_memory

    metrics = YoloWorkflow().evaluate(args.weights, args.data, args.split, args.imgsz, args.batch, args.device)
    release_gpu_memory()
    print(metrics.as_table())
    return 0


def _cmd_detect(args: argparse.Namespace) -> int:
    from yolo_detector.inference import StreamRunner, UltralyticsDetector
    from yolo_detector.video.sinks import create_sink
    from yolo_detector.video.sources import create_source

    source = create_source(args.source, width=args.width, height=args.height)
    detector = UltralyticsDetector(args.weights, conf=args.conf, imgsz=args.imgsz, device=args.device)
    sink = create_sink(show=args.show, save_path=Path(args.save) if args.save else None, fps=args.fps)
    stats = StreamRunner(source, detector, sink, max_frames=args.max_frames).run()
    print(stats)
    return 0


def _cmd_export(args: argparse.Namespace) -> int:
    from yolo_detector.workflow import YoloWorkflow

    print(f"exported: {YoloWorkflow().export_onnx(args.weights, imgsz=args.imgsz, dynamic=args.dynamic)}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="yolo-detector", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    def command(name: str, handler: Callable[[argparse.Namespace], int], help_text: str) -> argparse.ArgumentParser:
        cmd = sub.add_parser(name, help=help_text, description=help_text)
        cmd.set_defaults(handler=handler)
        return cmd

    prep = command("prepare-coco", _cmd_prepare_coco, "Build a single-class dataset from COCO 2017.")
    prep.add_argument("--category", default="cup", help="COCO category name (default: cup)")
    prep.add_argument("--out", required=True, help="output dataset directory")
    prep.add_argument("--cache", required=True, help="directory for the COCO annotation archive")
    prep.add_argument("--coco-split", default="val2017", choices=["train2017", "val2017"])
    prep.add_argument("--max-images", type=int, default=None)
    prep.add_argument("--min-box-area", type=float, default=0.0, help="drop boxes smaller than this (pixels^2)")
    prep.add_argument("--val-fraction", type=float, default=0.2)
    prep.add_argument("--seed", type=int, default=0)

    val = command("validate", _cmd_validate, "Check a YOLO dataset (data.yaml, images and labels).")
    val.add_argument("data", help="path to data.yaml")

    train = command("train", _cmd_train, "Fine-tune a YOLO model from a YAML config.")
    train.add_argument("--config", default="configs/train.yaml")
    train.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="override a config value")

    evaluate = command("evaluate", _cmd_evaluate, "Compute mAP/precision/recall on a dataset split.")
    evaluate.add_argument("--weights", required=True)
    evaluate.add_argument("--data", required=True)
    evaluate.add_argument("--split", default="val", choices=["train", "val", "test"])
    evaluate.add_argument("--imgsz", type=int, default=640)
    evaluate.add_argument("--batch", type=int, default=16)
    evaluate.add_argument("--device", default=None)

    detect = command("detect", _cmd_detect, "Run detection on a webcam (--source 0) or a video file.")
    detect.add_argument("--weights", required=True, help=".pt or .onnx model")
    detect.add_argument("--source", default="0", help="webcam index or video path")
    detect.add_argument("--conf", type=float, default=0.35)
    detect.add_argument("--imgsz", type=int, default=640)
    detect.add_argument("--device", default=None)
    detect.add_argument("--width", type=int, default=None, help="requested webcam width")
    detect.add_argument("--height", type=int, default=None, help="requested webcam height")
    detect.add_argument("--show", action=argparse.BooleanOptionalAction, default=True, help="display a window")
    detect.add_argument("--save", default=None, help="write the annotated video to this .mp4")
    detect.add_argument("--fps", type=float, default=30.0, help="frame rate of the saved video")
    detect.add_argument("--max-frames", type=int, default=None)

    export = command("export", _cmd_export, "Export a checkpoint to ONNX.")
    export.add_argument("--weights", required=True)
    export.add_argument("--imgsz", type=int, default=640)
    export.add_argument("--dynamic", action="store_true", help="dynamic input shape")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.handler(args)
    except (ConfigError, FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
