"""NVIDIA TAO detectors run with ONNX Runtime, shared by the exercises that detect people.

- `models`: `SPECS` (PeopleNet, PeopleNet Transformer v2) and `Detector`, which loads one and
  returns `Detection` boxes in frame pixels.
- `peoplenet`, `transformer`: decoders for each model's raw output tensors.
- `preprocess`, `boxes`: input tensors, `Detection`, IoU and NMS.
- `views`: `ViewDetector` runs a Detector over a letterboxed frame and its 90, 180 and 270
  degree turns, for ceiling cameras, and `Replay` re-scores one pass at stricter thresholds.
  `with_views(detector, letterbox=..., rotations=...)` is the one call an exercise needs.
- `ignore`: `IgnoreZones`, spots in a camera's view where the detector keeps finding a person
  who isn't there (a lamp, a privacy blur), learned from boxes that stay put through a whole
  clip. `zones.split(camera, boxes)` drops the person boxes that match one.
- `portable`: rewrites a TAO export's TensorRT-only deformable attention layers into standard
  ONNX ops, so PeopleNet Transformer v2 runs in ONNX Runtime on Core ML, CUDA or the CPU:
  `uv run --with onnx python -m lab.detectors portable peoplenet-transformer`.
- `fetch`: `uv run python -m lab.detectors.fetch [model ...]` downloads models to models/.
- `uv run python -m lab.detectors inspect <model>` prints a model's tensors and labels.
"""

from .boxes import Detection, iou, nms, nms_per_class
from .ignore import IgnoreZone, IgnoreZones
from .models import PROVIDERS, SPECS, Detector, ModelSpec, PROVIDER_HELP, ProviderUnavailable, check_session, provider_arg, describe, parse_provider, providers_for
from .views import Replay, ViewDetector, letterbox, turn, unturn, with_views

__all__ = [
    "Detection",
    "Detector",
    "IgnoreZone",
    "IgnoreZones",
    "ModelSpec",
    "PROVIDERS",
    "PROVIDER_HELP",
    "ProviderUnavailable",
    "provider_arg",
    "check_session",
    "parse_provider",
    "providers_for",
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
