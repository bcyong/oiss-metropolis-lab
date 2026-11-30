"""Turn a camera frame into the tensor a PeopleNet model takes.

Perceive frames are stereo pairs side by side, so the lab uses the left half only.
Both PeopleNet models take 960x544 RGB in NCHW order. DetectNet_v2 PeopleNet scales pixels
by 1/255 with no mean subtraction (its NGC model card). The transformer is a TAO DINO
model; TAO's DINO normalizes with the ImageNet mean and standard deviation after the
1/255 scale. Check both against the model files with `python -m people_detection inspect`.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


@dataclass(frozen=True)
class Preprocess:
    width: int = 960
    height: int = 544
    mean: tuple[float, float, float] | None = None
    std: tuple[float, float, float] | None = None


def left_half(frame: np.ndarray) -> np.ndarray:
    """The left image of a side-by-side stereo frame."""
    return frame[:, : frame.shape[1] // 2]


def to_tensor(image_bgr: np.ndarray, spec: Preprocess) -> np.ndarray:
    """BGR uint8 image (as OpenCV reads it) -> float32 1x3xHxW RGB tensor."""
    resized = cv2.resize(image_bgr, (spec.width, spec.height), interpolation=cv2.INTER_LINEAR)
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    if spec.mean is not None:
        rgb = (rgb - np.asarray(spec.mean, np.float32)) / np.asarray(spec.std, np.float32)
    return np.ascontiguousarray(rgb.transpose(2, 0, 1)[None])
