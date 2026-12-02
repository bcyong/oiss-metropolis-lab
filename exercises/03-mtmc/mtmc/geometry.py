"""Camera geometry for multi-camera tracking: pixels to the floor, and where each camera is.

SmartSpaces calibrates each camera with a homography between the ground plane (z = 0, in
meters) and the image, and in some releases a full 3x4 projection matrix. A person's foot
point, the bottom middle of their box, lies on the ground plane, so the inverse
homography puts them on the floor. This is the georeferencing step of NVIDIA's
Multi-Camera Tracking microservice.

The StoreLayout needs each camera's position, yaw, pitch and field of view. With a
projection matrix those come from decomposing it. With only a homography they come from
H = K [r1 r2 t]: assuming square pixels and a centered principal point, the two rotation
columns must be orthogonal, which fixes the focal length, and the rest follows.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np


def apply_homography(H: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Map Nx2 points through a 3x3 homography. Points that map to infinity come back as NaN."""
    pts = np.asarray(points, dtype=float).reshape(-1, 2)
    homog = np.hstack([pts, np.ones((len(pts), 1))]) @ np.asarray(H, dtype=float).T
    w = homog[:, 2:3]
    with np.errstate(divide="ignore", invalid="ignore"):
        out = homog[:, :2] / w
    out[np.abs(w[:, 0]) < 1e-12] = np.nan
    return out


def foot_points(boxes: np.ndarray) -> np.ndarray:
    """Bottom middle of Nx4 boxes given as x, y, width, height in pixels."""
    b = np.asarray(boxes, dtype=float).reshape(-1, 4)
    return np.stack([b[:, 0] + b[:, 2] / 2, b[:, 1] + b[:, 3]], axis=1)


def floor_homography(P: np.ndarray) -> np.ndarray:
    """The world-to-image homography of the z = 0 plane, from a 3x4 projection matrix."""
    P = np.asarray(P, dtype=float)
    return P[:, [0, 1, 3]]


@dataclass(frozen=True)
class Pose:
    """Where a camera is and where it looks, in the dataset's world frame (meters, z up)."""

    position: tuple[float, float, float]
    yaw: float  # degrees, counterclockwise from +x
    pitch: float  # degrees, negative looks down
    hfov: float
    vfov: float


def _pose(K: np.ndarray, R: np.ndarray, center: np.ndarray, size: tuple[int, int]) -> Pose:
    width, height = size
    axis = R.T @ np.array([0.0, 0.0, 1.0])  # the optical axis in world coordinates
    if center[2] < 0:  # world z points down in this calibration: flip so z is up
        center = center * np.array([1, 1, -1])
        axis = axis * np.array([1, 1, -1])
    yaw = math.degrees(math.atan2(axis[1], axis[0]))
    pitch = math.degrees(math.atan2(axis[2], math.hypot(axis[0], axis[1])))
    fx, fy = abs(K[0, 0]), abs(K[1, 1])
    hfov = math.degrees(2 * math.atan(width / (2 * fx)))
    vfov = math.degrees(2 * math.atan(height / (2 * fy)))
    return Pose((float(center[0]), float(center[1]), float(center[2])), yaw, pitch, hfov, vfov)


def pose_from_projection(P: np.ndarray, size: tuple[int, int]) -> Pose:
    """Decompose P = K [R | t] into the camera's pose and field of view."""
    P = np.asarray(P, dtype=float)
    if np.linalg.det(P[:, :3]) < 0:  # P is known only up to scale, sign included
        P = -P
    K, R, c = cv2.decomposeProjectionMatrix(P)[:3]
    signs = np.diag(np.sign(np.diag(K)))  # make the focal lengths positive
    K, R = K @ signs, signs @ R
    center = (c[:3] / c[3]).ravel()
    return _pose(K / K[2, 2], R, center, size)


def pose_from_homography(H: np.ndarray, size: tuple[int, int]) -> Pose:
    """Recover the pose from a world-to-image ground homography, assuming square pixels and a
    principal point at the image center."""
    width, height = size
    H = np.asarray(H, dtype=float)
    shift = np.array([[1, 0, -width / 2], [0, 1, -height / 2], [0, 0, 1.0]])
    G = shift @ H
    h1, h2 = G[:, 0], G[:, 1]
    # With K = diag(f, f, 1), orthogonality of r1 and r2 gives
    # (h1x h2x + h1y h2y) / f^2 + h1z h2z = 0, and equal length gives a second estimate.
    estimates = []
    if abs(h1[2] * h2[2]) > 1e-12:
        f2 = -(h1[0] * h2[0] + h1[1] * h2[1]) / (h1[2] * h2[2])
        if f2 > 0:
            estimates.append(f2)
    denom = h1[2] ** 2 - h2[2] ** 2
    if abs(denom) > 1e-12:
        f2 = -((h1[0] ** 2 + h1[1] ** 2) - (h2[0] ** 2 + h2[1] ** 2)) / denom
        if f2 > 0:
            estimates.append(f2)
    if not estimates:
        raise ValueError("cannot recover a focal length from this homography (is the camera looking straight down?)")
    f = math.sqrt(estimates[0])
    K = np.diag([f, f, 1.0])
    B = np.linalg.solve(K, G)
    scale = 1 / np.linalg.norm(B[:, 0])
    r1, r2, t = B[:, 0] * scale, B[:, 1] * scale, B[:, 2] * scale
    if t[2] < 0:  # the floor must be in front of the camera
        r1, r2, t = -r1, -r2, -t
    r3 = np.cross(r1, r2)
    U, _, Vt = np.linalg.svd(np.stack([r1, r2, r3], axis=1))
    R = U @ Vt
    center = -R.T @ t
    return _pose(K, R, center, size)


def ground_footprint(H_world_to_image: np.ndarray, size: tuple[int, int], horizon_margin: float = 0.05) -> np.ndarray:
    """The floor area a camera sees, as world points: the image's lower edge and the row just
    below the horizon, mapped back to the floor."""
    width, height = size
    Hinv = np.linalg.inv(H_world_to_image)
    rows = np.linspace(0, height - 1, 41)
    # find the highest image row whose floor point is in front of the camera
    usable = []
    for v in rows:
        pts = apply_homography(Hinv, np.array([[0, v], [width - 1, v]]))
        homog = np.array([[0, v, 1], [width - 1, v, 1]]) @ Hinv.T
        if np.all(np.isfinite(pts)) and np.all(np.sign(homog[:, 2]) == np.sign(homog[0, 2])):
            usable.append(v)
    if not usable:
        return np.empty((0, 2))
    top = min(usable) + horizon_margin * height
    corners = np.array([[0, top], [width - 1, top], [width - 1, height - 1], [0, height - 1]])
    return apply_homography(Hinv, corners)
