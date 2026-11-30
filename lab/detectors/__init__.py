"""NVIDIA TAO detectors run with ONNX Runtime, shared by the exercises that detect people.

- `models`: `SPECS` (PeopleNet, PeopleNet Transformer v2) and `Detector`, which loads one and
  returns `Detection` boxes in frame pixels.
- `peoplenet`, `transformer`: decoders for each model's raw output tensors.
- `preprocess`, `boxes`: input tensors, `Detection`, IoU and NMS.
- `fetch`: `uv run python -m lab.detectors.fetch [model ...]` downloads models to models/.
- `uv run python -m lab.detectors inspect <model>` prints a model's tensors and labels.
"""

from .boxes import Detection, iou, nms, nms_per_class
from .models import PROVIDERS, SPECS, Detector, ModelSpec, describe

__all__ = ["Detection", "Detector", "ModelSpec", "PROVIDERS", "SPECS", "describe", "iou", "nms", "nms_per_class"]
