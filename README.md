# yolo-custom-detector

[![CI](https://github.com/maurosimoes78/yolo-custom-detector/actions/workflows/ci.yml/badge.svg)](https://github.com/maurosimoes78/yolo-custom-detector/actions/workflows/ci.yml)

Train your own single-class object detector with **YOLO11** by transfer learning, check it
with a real mAP evaluation, and run it in real time on a webcam or a video file.

I built this as a small, end-to-end pipeline I can point at any object: it ships with a
reproducible example on a public dataset (the *cup* class of COCO 2017), and swapping in
your own photos labelled in Roboflow takes one command.

```
prepare-coco / Roboflow export ──► validate ──► train (YAML) ──► evaluate (mAP) ──► detect (webcam | file)
                                                                      └──► export (ONNX)
```

## Results (measured)

Fine-tuning `yolo11n.pt` (COCO-pretrained, 2.6 M parameters) on the *cup* subset of COCO
val2017, with the recipe in [`configs/train.yaml`](configs/train.yaml):

| | |
|---|---|
| Dataset | 386 images / 883 boxes (309 train, 77 val; boxes < 64 px² dropped) |
| Training | 60 epochs, 640 px, batch 16, AdamW, 9.5 min on an RTX 5060 Ti (~3 GB VRAM) |

Evaluation on the 77 held-out validation images (`yolo-detector evaluate`):

| metric | PyTorch `.pt` (GPU) | ONNX (CPU) |
|---|---|---|
| mAP@0.5 | **0.482** | 0.485 |
| mAP@0.5:0.95 | **0.305** | 0.304 |
| precision | 0.704 | 0.610 |
| recall | 0.414 | 0.466 |

Real-time loop on a 640×480, 300-frame video (`yolo-detector detect`, RTX 5060 Ti):
**13.1 ms median detector latency per frame** (pre-processing + inference + NMS) and
**34.7 FPS end-to-end**, including video decoding, drawing and writing the annotated `.mp4`.

The exported ONNX model keeps the accuracy (mAP@0.5 0.485 vs 0.482; precision and recall are
reported at a different operating point, mAP is the comparable figure). I do not quote CPU
speeds: the CPU was busy with other jobs during these runs, so they would not be representative.

How to read these numbers:

* Cups in COCO are hard: many are small, partially occluded or in cluttered kitchen scenes,
  and 77 validation images is a small sample, so expect a few points of variance between runs.
  The precision/recall split shows the model is conservative: what it detects is usually a
  cup, but it misses small ones. More data (e.g. `--coco-split train2017`) or `yolo11s.pt`
  are the obvious next steps.
* The base model was pretrained on COCO *train2017*, which includes cups; the images used here
  come from *val2017*, which it never saw. The point of the example is the pipeline, not the
  class: on your own object the pretrained backbone still gives the head a strong start.

## Install

Python 3.10+.

```bash
git clone https://github.com/maurosimoes78/yolo-custom-detector.git
cd yolo-custom-detector
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[yolo,dev]"
```

For GPU training install the PyTorch build that matches your CUDA driver first
(<https://pytorch.org/get-started/locally/>). The core package (dataset tools, config,
video I/O) and the test suite do not need PyTorch at all.

## Usage

### 1. Prepare a dataset

**Example dataset (no account needed).** Builds a single-class subset of COCO 2017 in YOLO
format: downloads the official annotations once, converts the boxes, splits train/val with a
fixed seed and downloads only the images it needs.

```bash
yolo-detector prepare-coco --category cup --out data/coco-cup --cache data/coco --min-box-area 64
```

Any COCO category works (`--category dog`, `--category "cell phone"`). Use
`--coco-split train2017 --max-images 2000` for a larger set.

**Your own photos (Roboflow).**

1. Create an *Object Detection* project in [Roboflow](https://roboflow.com), upload your photos
   and draw the boxes (one class or several).
2. *Generate* a dataset version (keep a validation split; 70/20/10 is a good default) and
   *Export* it in the **YOLOv11** (or YOLOv8, same layout) format, "download zip to computer".
3. Unzip it anywhere, e.g. `data/my-object/`. You get `data.yaml` plus `train/`, `valid/` and
   `test/`, each with `images/` and `labels/`.
4. Validate it and point the config at it:

```bash
yolo-detector validate data/my-object/data.yaml
yolo-detector train --set data=data/my-object/data.yaml --set name=my-object
```

The relative `../train/images` paths written by Roboflow are resolved the same way Ultralytics
resolves them. Tips: 100–300 varied photos per class (angles, lighting, backgrounds, distances)
already give a usable detector; include some photos *without* the object (background images,
no label file) to cut false positives.

### 2. Validate

```bash
yolo-detector validate data/coco-cup/data.yaml
```

Checks `data.yaml` (names, splits), that every image has a parseable label, class ids within
range, normalised coordinates and non-empty splits; it warns about duplicate boxes, background
images and labels without an image. `train` runs the same check first and refuses to start on
errors.

### 3. Train

All settings live in [`configs/train.yaml`](configs/train.yaml); top-level keys are validated,
`hyperparameters:` are passed through to Ultralytics. Override anything from the command line:

```bash
yolo-detector train --config configs/train.yaml --set epochs=30 --set batch=8 --set lr0=0.001
```

The best checkpoint is written to `runs/<name>/weights/best.pt`. On a GPU shared with other
jobs, keep the nano model and a moderate batch (16 at 640 px used ~3 GB); the cached CUDA
memory is released when training ends. On Windows, if training stops with
"DataLoader worker exited unexpectedly", the machine is short of virtual memory: lower
`--set workers=2` (the results above were trained that way).

### 4. Evaluate

```bash
yolo-detector evaluate --weights runs/cup-yolo11n/weights/best.pt --data data/coco-cup/data.yaml
```

Prints mAP@0.5, mAP@0.5:0.95, precision, recall and inference time per image as a Markdown table.

### 5. Detect in real time

```bash
# webcam 0, press q or Esc to quit
yolo-detector detect --weights runs/cup-yolo11n/weights/best.pt --source 0

# video file, no window, save the annotated result (works on headless machines and in tests)
yolo-detector detect --weights best.pt --source clip.mp4 --no-show --save out.mp4
```

Options: `--conf`, `--imgsz`, `--device cpu|0`, `--width/--height` (webcam resolution),
`--max-frames`. At the end it prints frames, detections, median detector latency and FPS.

### 6. Export to ONNX (optional)

```bash
yolo-detector export --weights runs/cup-yolo11n/weights/best.pt   # add --dynamic for variable input size
yolo-detector detect --weights runs/cup-yolo11n/weights/best.onnx --source 0 --device cpu
```

The `.onnx` file runs with ONNX Runtime and is accepted by every command that takes `--weights`.

## Design

The code is small but layered so each piece can change without touching the others:

| Pattern | Where | Why |
|---|---|---|
| **Strategy** | `video/sources.py` (`FrameSource`: `WebcamSource`, `FileSource`), `video/sinks.py` (`FrameSink`) | the detection loop does not know whether frames come from a camera or a file, or where they go |
| **Factory** | `create_source("0" \| path)`, `create_sink(show, save)` | one place maps CLI values to concrete classes |
| **Template Method** | `DatasetBuilder.build` (collect → split → fetch → label → `data.yaml`), `OpenCvSource.open` | new dataset sources or capture backends override one step only |
| **Adapter** | `UltralyticsDetector` implements the `Detector` protocol | the loop and its tests never import Ultralytics |
| **Facade** | `YoloWorkflow` (train / evaluate / export) | everything that touches PyTorch sits behind three calls |
| **Composite** | `CompositeSink` | show and record at the same time |

`cli.py` is the composition root: the only module that wires concrete classes together.

```
src/yolo_detector/
├── labels.py            COCO/VOC <-> YOLO box conversions
├── config.py            TrainConfig (YAML + --set overrides, validated)
├── dataset/
│   ├── layout.py        data.yaml parsing, images/ -> labels/ mapping
│   ├── validation.py    DatasetValidator
│   ├── builders.py      DatasetBuilder, CocoSubsetBuilder
│   └── downloads.py     annotation/image download
├── video/               frame sources and sinks
├── inference.py         Detector, UltralyticsDetector, StreamRunner
├── workflow.py          YoloWorkflow facade
└── cli.py               commands
```

## Tests

```bash
pytest          # 73 tests, ~1 s, no GPU, no network, no Ultralytics
ruff check src tests
```

They cover label conversions and clipping, dataset validation (including the Roboflow layout),
the COCO subset builder with a fake downloader, config validation and overrides, the
webcam/file factory, the detection loop on a generated video, and the CLI exit codes. CI runs
lint and tests on Python 3.10 and 3.12.

## License

The code in this repository is released under the [MIT License](LICENSE).

**Ultralytics is AGPL-3.0.** This project calls the
[Ultralytics](https://github.com/ultralytics/ultralytics) package (an optional dependency, not
bundled here), which is licensed under the GNU AGPL-3.0 or an Ultralytics Enterprise License.
If you distribute, or offer as a network service, software that includes Ultralytics or relies
on it to run models, the AGPL-3.0 obligations (or an enterprise license) apply to that software.
Check this before using the pipeline commercially.

COCO annotations are © COCO Consortium, licensed under CC BY 4.0; the images keep their
original Flickr licenses. Neither datasets nor trained weights are stored in this repository.
