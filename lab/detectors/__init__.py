"""NVIDIA TAO detectors run with ONNX Runtime, shared by the exercises that detect people.

- `models`: `SPECS` (PeopleNet, PeopleNet Transformer v2) and `Detector`, which loads one and
  returns `Detection` boxes in frame pixels.
- `peoplenet`, `transformer`: decoders for each model's raw output tensors.
- `preprocess`, `boxes`: input tensors, `Detection`, IoU and NMS.
- `views`: `ViewDetector` runs a Detector over a letterboxed frame and its 90, 180 and 270
  degree turns, for ceiling cameras, and `Replay` re-scores one pass at stricter thresholds.
  `with_views(detector, letterbox=..., rotations=...)` is the one call an exercise needs.
- `fetch`: `uv run python -m lab.detectors.fetch [model ...]` downloads models to models/.
- `uv run python -m lab.detectors inspect <model>` prints a model's tensors and labels.
"""

from .boxes import Detection, iou, nms, nms_per_class
from .models import PROVIDERS, SPECS, Detector, ModelSpec, describe
from .views import Replay, ViewDetector, letterbox, turn, unturn, with_views

__all__ = [
    "Detection",
    "Detector",
    "ModelSpec",
    "PROVIDERS",
    "Replay",
    "SPECS",
    "ViewDetector",
    "describe",
    "iou",
    "letterbox",
    "nms",
    "nms_per_class",
    "turn",
    "unturn",
    "with_views",
]
