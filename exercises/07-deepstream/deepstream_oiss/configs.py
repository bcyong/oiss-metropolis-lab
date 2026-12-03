"""Write what the DeepStream container needs: the nvinfer, labels and nvmsgconv configs, and
plan.json, the list of testcases and camera videos gpu.py runs.

Paths inside the configs are relative to the config's own folder, and paths in plan.json are
relative to the repo, so they hold wherever the repo is mounted in the container.

PeopleNet's NGC download comes with its own nvinfer config. Where it has one, the values
that describe the model (tensor names, scaling, the INT8 calibration file) are taken from it,
and the rest is set here to match exercise 1's ONNX Runtime decoder: a person score of 0.4,
boxes merged by non-maximum suppression at an overlap of 0.5, and the frame stretched to
960x544 rather than letterboxed.
"""

from __future__ import annotations

import configparser
import json
import os
from dataclasses import dataclass
from pathlib import Path

from lab.detectors.models import ModelSpec, find_onnx
from lab.detectors.portable import SUFFIX
from lab.perceive.dataset import SENSOR_SIZE, Scenario
from lab.perceive.store import camera_id

PRECISIONS = {"fp32": 0, "int8": 1, "fp16": 2}  # nvinfer's network-mode values

# Taken from the model's own config when it has them: they describe the network.
FROM_MODEL = (
    "net-scale-factor",
    "offsets",
    "model-color-format",
    "infer-dims",
    "output-blob-names",
    "num-detected-classes",
)
DEFAULTS = {
    "gpu-id": "0",
    "net-scale-factor": "0.0039215697906911373",
    "model-color-format": "0",  # RGB
    "infer-dims": "3;544;960",
    "num-detected-classes": "3",
    "network-type": "0",  # detector
    "process-mode": "1",  # primary: whole frames
    "gie-unique-id": "1",
    "interval": "0",  # every frame
    "cluster-mode": "2",  # non-maximum suppression, as exercise 1 does
    "maintain-aspect-ratio": "0",  # stretch, as exercise 1 does without --letterbox
    "batch-size": "1",
}
CLASS_ATTRS = {
    "class-attrs-all": {"pre-cluster-threshold": "0.4", "nms-iou-threshold": "0.5", "topk": "50"},
    "class-attrs-2": {"pre-cluster-threshold": "0.2", "nms-iou-threshold": "0.5", "topk": "50"},  # face, as exercise 1
}


@dataclass(frozen=True)
class ModelFiles:
    onnx: Path
    labels: Path | None
    calibration: Path | None
    own_config: Path | None


def model_files(spec: ModelSpec) -> ModelFiles:
    """The original ONNX file (not a portable rewrite), and the labels, INT8 calibration and
    nvinfer config files NGC ships beside it, where present."""
    onnx = find_onnx(spec)
    originals = [p for p in sorted(onnx.parent.glob("*.onnx")) if not p.name.endswith(SUFFIX)]
    onnx = originals[0] if originals else onnx
    folder = onnx.parent
    texts = sorted(folder.rglob("*.txt"))
    labels = next((p for p in texts if p.name.lower() == "labels.txt"), None)
    config = next((p for p in texts if "nvinfer" in p.name.lower() or "config" in p.name.lower()), None)
    calib = next(
        (p for p in sorted(folder.rglob("*")) if p.is_file() and p.suffix in (".txt", ".cache", ".bin")
         and ("int8" in p.name.lower() or "calib" in p.name.lower()) and p not in (labels, config)),
        None,
    )
    return ModelFiles(onnx, labels, calib, config)


def read_ini(path: Path) -> dict[str, dict[str, str]]:
    parser = configparser.ConfigParser(interpolation=None, strict=False)
    parser.optionxform = str
    parser.read_string(path.read_text())
    return {s: dict(parser[s]) for s in parser.sections()}


def write_ini(groups: dict[str, dict[str, str]]) -> str:
    out = []
    for name, values in groups.items():
        out.append(f"[{name}]")
        out.extend(f"{k}={v}" for k, v in values.items())
        out.append("")
    return "\n".join(out)


def output_names(onnx: Path) -> list[str]:
    """The model's output tensor names, bounding boxes first, as DeepStream's samples list them."""
    import onnxruntime as ort

    session = ort.InferenceSession(str(onnx), providers=["CPUExecutionProvider"])
    names = [o.name for o in session.get_outputs()]
    return sorted(names, key=lambda n: "bbox" not in n)


def engine_name(onnx: Path, precision: str, batch: int = 1) -> str:
    """The file name nvinfer gives an engine it builds from this ONNX file, so the next run finds it."""
    return f"{onnx.name}_b{batch}_gpu0_{precision}.engine"


def nvinfer_config(files: ModelFiles, folder: Path, precision: str, threshold: float = 0.4) -> str:
    if precision == "int8" and files.calibration is None:
        raise ValueError("INT8 needs the calibration file from the model's NGC download; use --precision fp16")
    prop = dict(DEFAULTS)
    if files.own_config is not None:
        own = read_ini(files.own_config).get("property", {})
        prop.update({k: v for k, v in own.items() if k in FROM_MODEL})
    if "output-blob-names" not in prop:
        prop["output-blob-names"] = ";".join(output_names(files.onnx))
    rel = lambda p: os.path.relpath(p, folder)
    prop["onnx-file"] = rel(files.onnx)
    prop["model-engine-file"] = rel(files.onnx.parent / engine_name(files.onnx, precision))
    prop["network-mode"] = str(PRECISIONS[precision])
    if precision == "int8":
        prop["int8-calib-file"] = rel(files.calibration)
    prop["labelfile-path"] = "labels.txt"
    attrs = {k: dict(v) for k, v in CLASS_ATTRS.items()}
    attrs["class-attrs-all"]["pre-cluster-threshold"] = str(threshold)
    return "# nvinfer config for PeopleNet, written by `python -m deepstream_oiss prepare`.\n" + write_ini({"property": prop, **attrs})


def msgconv_config(cameras: list[str]) -> str:
    """nvmsgconv's sensor table: sensor N is the Nth stream in the batch. gpu.py runs one
    camera per pipeline, so only sensor 0 is used, but its id names the camera in each message."""
    groups: dict[str, dict[str, str]] = {}
    for i, name in enumerate(cameras[:1] or ["camera"]):
        groups[f"sensor{i}"] = {
            "enable": "1",
            "type": "Camera",
            "id": camera_id(name),
            "location": "0;0;0",
            "description": "Ceiling camera, left sensor",
            "coordinate": "0;0;0",
        }
    groups["place0"] = {"enable": "1", "id": "0", "type": "store", "name": "lab-tracking", "location": "0;0;0", "coordinate": "0;0;0"}
    groups["analytics0"] = {"enable": "1", "id": "oiss-lab", "description": "People detection", "source": "PeopleNet", "version": "1.0"}
    return write_ini(groups)


def prepare(scenarios: list[Scenario], spec: ModelSpec, folder: Path, root: Path, precision: str = "auto",
            threshold: float = 0.4) -> Path:
    """Write configs/ and plan.json under folder, and return plan.json's path."""
    files = model_files(spec)
    if precision == "auto":
        precision = "int8" if files.calibration is not None else "fp16"
    configs = folder / "configs"
    configs.mkdir(parents=True, exist_ok=True)
    (configs / "nvinfer.txt").write_text(nvinfer_config(files, configs, precision, threshold))
    labels = files.labels.read_text() if files.labels else "\n".join(spec.default_labels or ("person",)) + "\n"
    (configs / "labels.txt").write_text(labels)
    (configs / "msgconv.txt").write_text(msgconv_config([c.name for c in scenarios[0].cameras]))
    plan = {
        "model": {"name": spec.name, "version": spec.version, "key": spec.key, "precision": precision,
                  "onnx": os.path.relpath(files.onnx, root), "threshold": threshold},
        "sensor": list(SENSOR_SIZE),
        "nvinfer": "configs/nvinfer.txt",
        "msgconv": "configs/msgconv.txt",
        "scenarios": [
            {
                "name": s.name,
                "fps": s.fps,
                "cameras": [
                    {"name": c.name, "video": os.path.relpath(s.video(c.name), root), "frames": frame_count(s.video(c.name))}
                    for c in s.cameras
                ],
            }
            for s in scenarios
        ],
    }
    path = folder / "plan.json"
    path.write_text(json.dumps(plan, indent=2) + "\n")
    return path


def frame_count(video: Path) -> int | None:
    import cv2

    cap = cv2.VideoCapture(str(video))
    try:
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        return n if n > 0 else None
    finally:
        cap.release()
