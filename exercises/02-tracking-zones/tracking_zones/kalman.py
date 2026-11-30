"""Constant-velocity Kalman filters for tracking on the floor and in the image.

The state is a position and its velocity. Each frame the filter predicts where a track
has moved, then corrects that guess with the matched detection, weighing the two by how
much each is trusted. Two measurement spaces:

  - FloorKalman: (x, y) in floor-plan meters, with noise in meters. This is what lets
    a track coast through a frame or two where no camera saw the shopper.
  - BoxKalman: (center x, center y, aspect ratio, height) in pixels, the parameterization
    DeepSORT and ByteTrack use, with noise that scales with the box height so a near
    shopper and a far one are trusted alike.
"""

from __future__ import annotations

import numpy as np


class ConstantVelocity:
    """x' = x + v dt for each of `dim` measured coordinates."""

    def __init__(self, dim: int, dt: float) -> None:
        self.dim = dim
        self.dt = dt
        self.F = np.eye(2 * dim)
        self.F[:dim, dim:] = dt * np.eye(dim)
        self.H = np.eye(dim, 2 * dim)

    # Subclasses say how noisy positions, velocities and measurements are.
    def process_std(self, mean: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        raise NotImplementedError

    def measurement_std(self, mean: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def initial_std(self, z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        raise NotImplementedError

    def initiate(self, z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        z = np.asarray(z, float)
        mean = np.concatenate([z, np.zeros(self.dim)])
        pos, vel = self.initial_std(z)
        return mean, np.diag(np.concatenate([pos, vel]) ** 2)

    def predict(self, mean: np.ndarray, cov: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        pos, vel = self.process_std(mean)
        q = np.diag(np.concatenate([pos, vel]) ** 2)
        return self.F @ mean, self.F @ cov @ self.F.T + q

    def project(self, mean: np.ndarray, cov: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        r = np.diag(self.measurement_std(mean) ** 2)
        return self.H @ mean, self.H @ cov @ self.H.T + r

    def update(self, mean: np.ndarray, cov: np.ndarray, z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        zp, s = self.project(mean, cov)
        gain = np.linalg.solve(s, (cov @ self.H.T).T).T
        mean = mean + gain @ (np.asarray(z, float) - zp)
        cov = cov - gain @ s @ gain.T
        return mean, cov

    def mahalanobis(self, mean: np.ndarray, cov: np.ndarray, zs: np.ndarray) -> np.ndarray:
        """Squared Mahalanobis distance of measurements zs (N, dim) from the prediction."""
        zp, s = self.project(mean, cov)
        d = np.atleast_2d(zs) - zp
        return np.einsum("ni,ij,nj->n", d, np.linalg.inv(s), d)


class FloorKalman(ConstantVelocity):
    """Floor-plan (x, y) in meters. Shoppers walk at about 1 m/s and change pace slowly."""

    def __init__(self, dt: float, position_std: float = 0.05, velocity_std: float = 0.15, measurement_std: float = 0.25) -> None:
        super().__init__(2, dt)
        self.q_pos, self.q_vel, self.r = position_std, velocity_std, measurement_std

    def process_std(self, mean):
        return np.full(2, self.q_pos), np.full(2, self.q_vel)

    def measurement_std(self, mean):
        return np.full(2, self.r)

    def initial_std(self, z):
        return np.full(2, self.r), np.full(2, 1.0)


class BoxKalman(ConstantVelocity):
    """(cx, cy, aspect, height) in pixels, with ByteTrack's height-relative noise weights."""

    POSITION = 1 / 20
    VELOCITY = 1 / 160

    def __init__(self, dt: float = 1.0) -> None:
        super().__init__(4, dt)

    def process_std(self, mean):
        h = mean[3]
        pos = np.array([self.POSITION * h, self.POSITION * h, 1e-2, self.POSITION * h])
        vel = np.array([self.VELOCITY * h, self.VELOCITY * h, 1e-5, self.VELOCITY * h])
        return pos, vel

    def measurement_std(self, mean):
        h = mean[3]
        return np.array([self.POSITION * h, self.POSITION * h, 1e-1, self.POSITION * h])

    def initial_std(self, z):
        h = z[3]
        pos = np.array([2 * self.POSITION * h, 2 * self.POSITION * h, 1e-2, 2 * self.POSITION * h])
        vel = np.array([10 * self.VELOCITY * h, 10 * self.VELOCITY * h, 1e-5, 10 * self.VELOCITY * h])
        return pos, vel


def xyxy_to_xyah(b: np.ndarray) -> np.ndarray:
    b = np.atleast_2d(np.asarray(b, float))
    w = b[:, 2] - b[:, 0]
    h = np.maximum(b[:, 3] - b[:, 1], 1e-6)
    return np.column_stack([(b[:, 0] + b[:, 2]) / 2, (b[:, 1] + b[:, 3]) / 2, w / h, h])


def xyah_to_xyxy(s: np.ndarray) -> np.ndarray:
    s = np.atleast_2d(np.asarray(s, float))
    w = s[:, 2] * s[:, 3]
    return np.column_stack([s[:, 0] - w / 2, s[:, 1] - s[:, 3] / 2, s[:, 0] + w / 2, s[:, 1] + s[:, 3] / 2])
