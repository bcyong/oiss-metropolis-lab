"""Decode PeopleNet (DetectNet_v2 on ResNet34) grid output into boxes.

DetectNet_v2 splits the 960x544 input into 16-pixel cells, a 60x34 grid. For each class
and cell it outputs a coverage value (how likely an object of that class covers the cell)
and four box offsets. The offsets are distances from the cell's center to the box's
edges, divided by a normalizer of 35. DeepStream's nvinfer plugin does this decoding and
the clustering after it; here it is written out.

    x1 = (cx - o0) * 35      y1 = (cy - o1) * 35
    x2 = (cx + o2) * 35      y2 = (cy + o3) * 35

where (cx, cy) = ((col * 16 + 0.5) / 35, (row * 16 + 0.5) / 35) is the cell center in
normalized units. Boxes come out in input pixels and are scaled back to the source image.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .boxes import Detection, nms_per_class

LABELS = ("person", "bag", "face")


@dataclass(frozen=True)
class GridDecoder:
    labels: tuple[str, ...] = LABELS
    stride: int = 16
    box_norm: float = 35.0
    offset: float = 0.5
    input_size: tuple[int, int] = (960, 544)  # width, height
    thresholds: dict[str, float] = field(default_factory=lambda: {"person": 0.4, "bag": 0.4, "face": 0.2})
    iou_threshold: float = 0.5
    min_size: float = 4.0  # input pixels

    def decode(self, cov: np.ndarray, bbox: np.ndarray, image_size: tuple[int, int]) -> list[Detection]:
        """cov is 1xCxHxW coverage, bbox is 1x4CxHxW offsets (or the same in NHWC).
        image_size is the (width, height) of the image the tensor was made from."""
        n = len(self.labels)
        cov = _channels_first(cov, n)
        bbox = _channels_first(bbox, 4 * n)
        _, _, gh, gw = cov.shape
        cx = (np.arange(gw) * self.stride + self.offset) / self.box_norm
        cy = (np.arange(gh) * self.stride + self.offset) / self.box_norm
        cx, cy = np.meshgrid(cx, cy)  # each gh x gw

        in_w, in_h = self.input_size
        sx, sy = image_size[0] / in_w, image_size[1] / in_h
        found: list[Detection] = []
        for c, label in enumerate(self.labels):
            score = cov[0, c]
            rows, cols = np.nonzero(score >= self.thresholds.get(label, 0.4))
            if rows.size == 0:
                continue
            o = bbox[0, 4 * c : 4 * c + 4][:, rows, cols]  # 4 x k
            x1 = np.clip((cx[rows, cols] - o[0]) * self.box_norm, 0, in_w)
            y1 = np.clip((cy[rows, cols] - o[1]) * self.box_norm, 0, in_h)
            x2 = np.clip((cx[rows, cols] + o[2]) * self.box_norm, 0, in_w)
            y2 = np.clip((cy[rows, cols] + o[3]) * self.box_norm, 0, in_h)
            for k in range(rows.size):
                if x2[k] - x1[k] < self.min_size or y2[k] - y1[k] < self.min_size:
                    continue
                found.append(
                    Detection(
                        label,
                        float(score[rows[k], cols[k]]),
                        float(x1[k] * sx),
                        float(y1[k] * sy),
                        float(x2[k] * sx),
                        float(y2[k] * sy),
                    )
                )
        return nms_per_class(found, self.iou_threshold)


def _channels_first(t: np.ndarray, channels: int) -> np.ndarray:
    """Accept NCHW or NHWC and return NCHW."""
    t = np.asarray(t, dtype=np.float32)
    if t.ndim == 3:
        t = t[None]
    if t.shape[1] == channels:
        return t
    if t.shape[-1] == channels:
        return t.transpose(0, 3, 1, 2)
    raise ValueError(f"expected {channels} channels in a tensor of shape {t.shape}")
