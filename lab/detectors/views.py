"""Run a detector over more than one view of a frame, for cameras PeopleNet wasn't trained on.

PeopleNet learned people from cameras at eye level to a few meters up, upright in the
frame. A ceiling camera looking nearly straight down sees them from above, lying along
lines out from the image center, so most stand sideways or upside down in the frame.
Two cheap fixes, both on the input rather than the model:

  - letterbox: keep the frame's shape. A 896x672 (4:3) sensor stretched to 960x544 (16:9)
    squashes everyone by about a fifth; padding the bottom and right keeps people their
    own shape, at the cost of a smaller scale.
  - rotations: also run the frame turned 90, 180 and 270 degrees, map each view's boxes
    back to the frame, and merge them with NMS, so anyone upright in some view is found.
    A turned 4:3 frame is portrait, so turned views are always letterboxed.

Each view is one more network pass, so four rotations cost four times the time.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .boxes import Detection, nms_per_class

TURNS = {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}


def letterbox(image: np.ndarray, width: int, height: int) -> np.ndarray:
    """Pad the bottom or right with black so the image has width:height's shape. The
    top-left stays put, so boxes on the padded image are already in image pixels."""
    h, w = image.shape[:2]
    if w * height >= h * width:  # too wide: pad the bottom
        canvas = np.zeros((round(w * height / width), w, 3), image.dtype)
    else:  # too tall: pad the right
        canvas = np.zeros((h, round(h * width / height), 3), image.dtype)
    canvas[:h, :w] = image
    return canvas


def turn(image: np.ndarray, degrees: int) -> np.ndarray:
    """The image turned clockwise by 0, 90, 180 or 270 degrees."""
    return image if degrees == 0 else cv2.rotate(image, TURNS[degrees])


def unturn(d: Detection, degrees: int, size: tuple[int, int]) -> Detection:
    """A box found on the image turned by degrees, in the unturned image's pixels.
    size is the unturned image's (width, height)."""
    w, h = size
    xs, ys = np.array([d.x1, d.x2]), np.array([d.y1, d.y2])
    if degrees == 0:
        x, y = xs, ys
    elif degrees == 90:  # turned (u, v) came from (v, h - u)
        x, y = ys, h - xs
    elif degrees == 180:
        x, y = w - xs, h - ys
    elif degrees == 270:  # turned (u, v) came from (w - v, u)
        x, y = w - ys, xs
    else:
        raise ValueError(f"turns are 0, 90, 180 or 270 degrees, not {degrees}")
    return Detection(
        d.label,
        d.score,
        float(np.clip(x.min(), 0, w)),
        float(np.clip(y.min(), 0, h)),
        float(np.clip(x.max(), 0, w)),
        float(np.clip(y.max(), 0, h)),
    )


@dataclass
class ViewDetector:
    """A Detector run over letterboxed and turned views, with the boxes merged."""

    detector: object  # a models.Detector, or anything with spec, providers and infer
    rotations: tuple[int, ...] = (0,)
    letterbox: bool = False
    iou_threshold: float = 0.5

    @property
    def spec(self):
        return self.detector.spec

    @property
    def providers(self) -> list[str]:
        return self.detector.providers

    @property
    def name(self) -> str:
        parts = ["letterbox" if self.letterbox else "stretch"]
        if self.rotations != (0,):
            parts.append("turns " + "/".join(str(r) for r in self.rotations))
        return ", ".join(parts)

    def infer(self, image_bgr: np.ndarray) -> tuple[list[Detection], float]:
        h, w = image_bgr.shape[:2]
        pre = self.spec.preprocess
        found: list[Detection] = []
        total_ms = 0.0
        for degrees in self.rotations:
            view = turn(image_bgr, degrees)
            if self.letterbox or degrees in (90, 270):
                view = letterbox(view, pre.width, pre.height)
            dets, ms = self.detector.infer(view)
            total_ms += ms
            # Boxes come back in the view's pixels; drop any in the padding.
            th, tw = (w, h) if degrees in (90, 270) else (h, w)  # turned image before padding
            for d in dets:
                clipped = Detection(d.label, d.score, d.x1, d.y1, min(d.x2, tw), min(d.y2, th))
                if clipped.x2 - clipped.x1 < 2 or clipped.y2 - clipped.y1 < 2:
                    continue
                found.append(unturn(clipped, degrees, (w, h)))
        if len(self.rotations) > 1:
            found = nms_per_class(found, self.iou_threshold)
        return found, total_ms


def with_views(detector, *, letterbox: bool = False, rotations: tuple[int, ...] = (0,)):
    """detector as is when there's nothing to add, else wrapped in a ViewDetector."""
    rotations = tuple(rotations)
    if not letterbox and rotations == (0,):
        return detector
    bad = [r for r in rotations if r not in (0, 90, 180, 270)]
    if bad:
        raise ValueError(f"rotations are 0, 90, 180 or 270 degrees, not {bad}")
    return ViewDetector(detector, rotations=rotations, letterbox=letterbox)


def parse_rotations(text: str) -> tuple[int, ...]:
    """'0,90,180,270' -> (0, 90, 180, 270), for command lines."""
    return tuple(int(t) for t in text.split(",") if t.strip())


class Replay:
    """Records a detector's answers on a first pass, then replays them at a stricter
    person threshold with no network, so a threshold sweep costs one pass per view setup.

    Filtering after NMS gives the same boxes as raising the threshold before it: a box
    is only ever suppressed by a higher-scoring one, which a stricter cut-off keeps."""

    def __init__(self, inner) -> None:
        self.inner = inner
        self.calls: list[tuple[list[Detection], float]] = []
        self.threshold: float | None = None
        self._next = 0

    @property
    def spec(self):
        return self.inner.spec

    @property
    def providers(self) -> list[str]:
        return self.inner.providers

    def at(self, threshold: float) -> "Replay":
        """Replay from the first image, keeping person boxes at or above threshold."""
        if not self.calls:
            raise ValueError("record a pass before replaying it")
        self.threshold, self._next = threshold, 0
        return self

    def infer(self, image_bgr: np.ndarray) -> tuple[list[Detection], float]:
        if self.threshold is None:
            dets, ms = self.inner.infer(image_bgr)
            self.calls.append((dets, ms))
            return dets, ms
        dets, ms = self.calls[self._next]
        self._next += 1
        return [d for d in dets if d.label != "person" or d.score >= self.threshold], ms
