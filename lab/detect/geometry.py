"""Camera geometry for the Perceive multiview rigs: pixels to floor points and back.

Perceive calibrates each sensor with a rational polynomial distortion model of degree 8
(the multiview code's PolynomialModel<8>, Apache 2.0). It maps a distorted pixel straight
to an ideal (undistorted) normalized point, so a pixel becomes a viewing ray in one
matrix product, with no iterative undistortion:

    X = lift((u * ws_x - cx) * s, (v * ws_y - cy) * s)   # 45 monomials up to degree 8
    (x, y) = A @ X                                        # ray (x, y, 1) in camera axes

ws is the calibration format over the working image size (2592x1944 over 896x672 here).
Each scene gives sensor 0 of every stereo rig a pose in the world frame as a translation
(the camera center, meters, z up) and a unit quaternion stored x, y, z, w that rotates
camera axes into world axes. This module is a port of those few functions to numpy; the
formulas follow the multiview sources, so a mismatch with its results is a bug here.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np

K = 8
KK = (K + 1) * (K + 2) // 2


def lift(x: float, y: float, k: int = K) -> np.ndarray:
    """The monomial vector multiview's calibration::lift<K> builds, in the same order."""
    kk = (k + 1) * (k + 2) // 2
    out = np.zeros(kk)
    counter = kk
    counter -= 1
    out[counter] = 1.0
    if k >= 1:
        counter -= 1
        out[counter] = y
        counter -= 1
        out[counter] = x
        if k >= 2:
            counter -= 1
    for n in range(2, k + 1):
        for _ in range(n):
            out[counter] = y * out[counter + n]
            counter -= 1
        out[counter] = x * out[counter + n + 1]
        if n < k:
            counter -= 1
    assert counter == 0
    return out


def quat_rotate(q: Sequence[float], v: np.ndarray) -> np.ndarray:
    """Rotate vectors v (..., 3) by the unit quaternion q stored x, y, z, w."""
    x, y, z, w = (float(c) for c in q)
    n = np.sqrt(x * x + y * y + z * z + w * w)
    x, y, z, w = x / n, y / n, z / n, w / n
    r = np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )
    return np.asarray(v, float) @ r.T


def quat_mul(a: Sequence[float], b: Sequence[float]) -> tuple[float, float, float, float]:
    """Hamilton product a * b, both stored x, y, z, w."""
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return (
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    )


@dataclass(frozen=True)
class Pose:
    """multiview's EuclideanTransform: x_world = rotate(q, x * scale) + translation."""

    translation: tuple[float, float, float] = (0.0, 0.0, 0.0)
    rotation: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0)
    scale: float = 1.0

    @classmethod
    def from_json(cls, node: dict[str, Any]) -> "Pose":
        return cls(tuple(node["translation"]), tuple(node["rotation"]), float(node.get("scale", 1.0)))

    def apply(self, x: np.ndarray) -> np.ndarray:
        return quat_rotate(self.rotation, np.asarray(x, float) * self.scale) + np.asarray(self.translation)

    def then(self, o: "Pose") -> "Pose":
        """This transform followed by o (multiview's `this * o`)."""
        t = o.apply(np.asarray(self.translation))
        return Pose(tuple(float(c) for c in t), quat_mul(o.rotation, self.rotation), self.scale * o.scale)


@dataclass(frozen=True)
class PolynomialModel:
    sensor_id: str
    format: tuple[int, int]  # calibration image size, width x height
    center: tuple[float, float]
    scale: float
    A: np.ndarray = field(repr=False)  # 2 x 45

    @classmethod
    def from_json(cls, node: dict[str, Any]) -> "PolynomialModel":
        if node.get("model") != f"polynomial<{K}>":
            raise ValueError(f"expected a polynomial<{K}> sensor model, got {node.get('model')!r}")
        a = np.asarray(node["A"], float)
        if a.shape != (2, KK):
            raise ValueError(f"expected A to be 2x{KK}, got {a.shape}")
        return cls(node.get("sensor-id", ""), tuple(node["format"]), tuple(node["center"]), float(node["scale"]), a)

    def undistort(self, pixels: np.ndarray, working_size: tuple[int, int]) -> np.ndarray:
        """Pixels (N, 2) in an image of working_size -> ideal normalized points (N, 2)."""
        pixels = np.atleast_2d(np.asarray(pixels, float))
        wsx = self.format[0] / working_size[0]
        wsy = self.format[1] / working_size[1]
        xs = (pixels[:, 0] * wsx - self.center[0]) * self.scale
        ys = (pixels[:, 1] * wsy - self.center[1]) * self.scale
        lifted = np.stack([lift(x, y) for x, y in zip(xs, ys)])
        return lifted @ self.A.T


@dataclass(frozen=True)
class Camera:
    """One sensor of a stereo rig, placed in the world frame."""

    name: str
    model: PolynomialModel
    pose: Pose  # camera axes -> world
    size: tuple[int, int]  # working image width, height

    @property
    def center(self) -> np.ndarray:
        return np.asarray(self.pose.translation, float)

    def rays(self, pixels: np.ndarray) -> np.ndarray:
        """Unit world-frame viewing rays (N, 3) for pixels (N, 2)."""
        ideal = self.model.undistort(pixels, self.size)
        cam = np.column_stack([ideal, np.ones(len(ideal))])
        world = quat_rotate(self.pose.rotation, cam)
        return world / np.linalg.norm(world, axis=1, keepdims=True)

    def to_floor(self, pixels: np.ndarray, height: float = 0.0) -> np.ndarray:
        """Where each pixel's ray meets the plane z = height, as world (N, 2). NaN if it never does."""
        rays = self.rays(pixels)
        c = self.center
        with np.errstate(divide="ignore", invalid="ignore"):
            t = (height - c[2]) / rays[:, 2]
        pts = c[:2] + rays[:, :2] * t[:, None]
        pts[~(t > 0)] = np.nan
        return pts

    def project(self, points: np.ndarray, iterations: int = 30) -> np.ndarray:
        """World points (N, 3) -> pixels (N, 2), NaN behind the camera or off the model.

        The polynomial only runs pixel -> ray, so this inverts it with Gauss-Newton from
        the image center. It is for overlays and checks, not the detection path.
        """
        points = np.atleast_2d(np.asarray(points, float))
        inv = (-self.pose.rotation[0], -self.pose.rotation[1], -self.pose.rotation[2], self.pose.rotation[3])
        cam = quat_rotate(inv, points - self.center)
        out = np.full((len(points), 2), np.nan)
        for i, (x, y, z) in enumerate(cam):
            if z <= 0:
                continue
            target = np.array([x / z, y / z])
            p = np.array([self.size[0] / 2, self.size[1] / 2], float)
            for _ in range(iterations):
                f = self.model.undistort(p[None], self.size)[0] - target
                if np.hypot(*f) < 1e-9:
                    break
                eps = 0.5
                jac = np.column_stack(
                    [
                        (self.model.undistort((p + [eps, 0])[None], self.size)[0] - target - f) / eps,
                        (self.model.undistort((p + [0, eps])[None], self.size)[0] - target - f) / eps,
                    ]
                )
                try:
                    step = np.linalg.solve(jac, f)
                except np.linalg.LinAlgError:
                    break
                p = p - np.clip(step, -200, 200)
            if np.hypot(*(self.model.undistort(p[None], self.size)[0] - target)) < 1e-6:
                out[i] = p
        return out

    def in_image(self, pixels: np.ndarray) -> np.ndarray:
        pixels = np.atleast_2d(pixels)
        return (
            np.isfinite(pixels).all(axis=1)
            & (pixels[:, 0] >= 0)
            & (pixels[:, 0] < self.size[0])
            & (pixels[:, 1] >= 0)
            & (pixels[:, 1] < self.size[1])
        )


def point_in_polygon(x: float, y: float, polygon: Sequence[tuple[float, float]]) -> bool:
    """Even-odd rule."""
    inside = False
    n = len(polygon)
    for i in range(n):
        x1, y1 = polygon[i]
        x2, y2 = polygon[(i + 1) % n]
        if (y1 > y) != (y2 > y):
            if x < (x2 - x1) * (y - y1) / (y2 - y1) + x1:
                inside = not inside
    return inside
