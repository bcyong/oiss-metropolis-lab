"""ByteTrack-style multi-object tracking, on floor points or on image boxes.

This is the stage DeepStream's nvtracker plugin runs between detection and analytics.
ByteTrack's idea is to keep low-confidence detections instead of throwing them away:
a shopper half hidden behind a gondola scores low, but is usually the track you already
have. Each frame:

  1. Predict every track forward with its Kalman filter.
  2. Match confirmed and recently lost tracks to the high-score detections.
  3. Match the confirmed tracks still unmatched to the low-score detections, with a
     tighter gate, so a weak detection can only extend a track, never start one.
  4. Match tentative (new, unconfirmed) tracks to the high-score detections left over.
  5. Tracks without a match: a tentative one is dropped, a confirmed one is marked lost
     and coasts on its prediction until it has been lost for max_lost frames.
  6. Leftover high-score detections start tentative tracks, confirmed after min_hits
     matches in a row.

Matching is a minimum-cost assignment (tracking_zones.assignment). Two motion models
plug in: FloorMotion matches by distance in meters on the floor plan, which is how the
exercise follows shoppers across overlapping ceiling cameras once their views are merged;
BoxMotion matches by box IoU in one camera's image, as ByteTrack does.

A track's id is anonymous and local to one run. It never leaves the lab: OISS ZoneMetric
only carries counts and averages built from the tracks.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .assignment import match
from .kalman import BoxKalman, ConstantVelocity, FloorKalman, xyah_to_xyxy, xyxy_to_xyah

TENTATIVE, CONFIRMED, LOST, REMOVED = "tentative", "confirmed", "lost", "removed"


@dataclass
class TrackerParams:
    high_score: float = 0.5  # detections at or above this are "high"
    low_score: float = 0.1  # below this a detection is ignored
    new_track_score: float = 0.6  # a leftover detection must score this to start a track
    first_gate: float = 1.0  # max cost for step 2 (meters for floor, 1 - IoU for boxes)
    second_gate: float = 0.6  # max cost for step 3
    tentative_gate: float = 0.8  # max cost for step 4
    min_hits: int = 3
    max_lost: int = 30  # frames a confirmed track may coast without a match


@dataclass
class Track:
    id: int
    mean: np.ndarray
    cov: np.ndarray
    state: str
    score: float
    hits: int = 1
    lost_for: int = 0
    frames: list[int] = field(default_factory=list)
    positions: list[np.ndarray] = field(default_factory=list)  # filtered measurement, one per matched frame
    scores: list[float] = field(default_factory=list)
    ever_confirmed: bool = False


@dataclass(frozen=True)
class Output:
    track_id: int
    measurement: np.ndarray  # filtered position in measurement space
    score: float
    detection: int  # index of the detection matched this frame


class Motion:
    """How a motion model measures detections and prices a match."""

    gates: tuple[float, float, float]

    def filter(self, dt: float) -> ConstantVelocity:
        raise NotImplementedError

    def cost(self, predicted: np.ndarray, detections: np.ndarray) -> np.ndarray:
        """(T, D) cost between predicted measurements (T, k) and detections (D, k)."""
        raise NotImplementedError


class FloorMotion(Motion):
    """Floor-plan points in meters; cost is the distance in meters."""

    def __init__(self, measurement_std: float = 0.25) -> None:
        self.measurement_std = measurement_std

    def filter(self, dt):
        return FloorKalman(dt, measurement_std=self.measurement_std)

    def cost(self, predicted, detections):
        if len(predicted) == 0 or len(detections) == 0:
            return np.zeros((len(predicted), len(detections)))
        d = predicted[:, None, :2] - detections[None, :, :2]
        return np.hypot(d[..., 0], d[..., 1])


class BoxMotion(Motion):
    """Image boxes as (cx, cy, aspect, height); cost is 1 - IoU."""

    def filter(self, dt):
        return BoxKalman(1.0)

    def cost(self, predicted, detections):
        if len(predicted) == 0 or len(detections) == 0:
            return np.zeros((len(predicted), len(detections)))
        a = xyah_to_xyxy(predicted)
        b = xyah_to_xyxy(detections)
        ix1 = np.maximum(a[:, None, 0], b[None, :, 0])
        iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
        ix2 = np.minimum(a[:, None, 2], b[None, :, 2])
        iy2 = np.minimum(a[:, None, 3], b[None, :, 3])
        inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
        area = lambda r: (r[:, 2] - r[:, 0]) * (r[:, 3] - r[:, 1])  # noqa: E731
        union = area(a)[:, None] + area(b)[None, :] - inter
        return 1.0 - np.where(union > 0, inter / np.maximum(union, 1e-12), 0.0)


BOX_PARAMS = TrackerParams(first_gate=0.8, second_gate=0.5, tentative_gate=0.7)


class ByteTracker:
    def __init__(self, motion: Motion, params: TrackerParams | None = None, dt: float = 1.0) -> None:
        self.motion = motion
        self.params = params or TrackerParams()
        self.kf = motion.filter(dt)
        self.tracks: list[Track] = []
        self.finished: list[Track] = []
        self._next_id = 1
        self._frames_seen = 0

    def update(self, frame: int, detections: np.ndarray, scores: np.ndarray) -> list[Output]:
        """Advance one frame. detections is (N, k) in the motion model's measurement space."""
        p = self.params
        dets = np.asarray(detections, float).reshape(len(scores), -1) if len(scores) else np.zeros((0, self.kf.dim))
        scores = np.asarray(scores, float)
        self._frames_seen += 1

        for t in self.tracks:
            t.mean, t.cov = self.kf.predict(t.mean, t.cov)

        high = [i for i, s in enumerate(scores) if s >= p.high_score]
        low = [i for i, s in enumerate(scores) if p.low_score <= s < p.high_score]
        out: list[Output] = []

        # Step 2: confirmed and lost tracks against high-score detections.
        pool = [t for t in self.tracks if t.state in (CONFIRMED, LOST)]
        pairs, left_t, left_d = self._associate(pool, dets, high, p.first_gate)
        for ti, di in pairs:
            out.append(self._hit(pool[ti], frame, dets[di], scores[di], di))
        unmatched = [pool[i] for i in left_t]
        remaining_high = [high[i] for i in left_d]

        # Step 3: confirmed tracks still unmatched against low-score detections.
        active = [t for t in unmatched if t.state == CONFIRMED]
        pairs, left_t2, _ = self._associate(active, dets, low, p.second_gate)
        for ti, di in pairs:
            out.append(self._hit(active[ti], frame, dets[low[di]], scores[low[di]], low[di]))
        still = {id(active[i]) for i in left_t2} | {id(t) for t in unmatched if t.state == LOST}
        for t in unmatched:
            if id(t) in still:
                t.state = LOST
                t.lost_for += 1

        # Step 4: tentative tracks against what is left of the high-score detections.
        tentative = [t for t in self.tracks if t.state == TENTATIVE]
        pairs, left_t3, left_d3 = self._associate(tentative, dets, remaining_high, p.tentative_gate)
        for ti, di in pairs:
            o = self._hit(tentative[ti], frame, dets[remaining_high[di]], scores[remaining_high[di]], remaining_high[di])
            if tentative[ti].state == CONFIRMED:
                out.append(o)
        for i in left_t3:
            tentative[i].state = REMOVED

        # Step 6: leftover confident detections start tracks. On the very first frame they
        # are confirmed at once, as in ByteTrack, so shoppers already in view are counted.
        for i in (remaining_high[j] for j in left_d3):
            if scores[i] < p.new_track_score:
                continue
            mean, cov = self.kf.initiate(dets[i])
            first = self._frames_seen == 1
            t = Track(self._next_id, mean, cov, CONFIRMED if first or p.min_hits <= 1 else TENTATIVE, float(scores[i]))
            t.ever_confirmed = t.state == CONFIRMED
            t.frames.append(frame)
            t.positions.append(self.kf.H @ t.mean)
            t.scores.append(float(scores[i]))
            self._next_id += 1
            self.tracks.append(t)
            if t.state == CONFIRMED:
                out.append(Output(t.id, self.kf.H @ t.mean, t.score, i))

        # Step 5: retire tracks lost too long, and the dropped tentative ones.
        keep = []
        for t in self.tracks:
            if t.state == LOST and t.lost_for > p.max_lost:
                t.state = REMOVED
            if t.state == REMOVED:
                if t.ever_confirmed:
                    self.finished.append(t)
            else:
                keep.append(t)
        self.tracks = keep
        return sorted(out, key=lambda o: o.track_id)

    def _associate(self, tracks: list[Track], dets: np.ndarray, idx: list[int], gate: float):
        if not tracks or not idx:
            return [], list(range(len(tracks))), list(range(len(idx)))
        predicted = np.array([self.kf.H @ t.mean for t in tracks])
        cost = self.motion.cost(predicted, dets[idx])
        return match(cost, gate)

    def _hit(self, t: Track, frame: int, z: np.ndarray, score: float, det: int) -> Output:
        t.mean, t.cov = self.kf.update(t.mean, t.cov, z)
        t.hits += 1
        t.lost_for = 0
        t.score = float(score)
        if t.state in (TENTATIVE, LOST) and (t.state == LOST or t.hits >= self.params.min_hits):
            t.state = CONFIRMED
            t.ever_confirmed = True
        t.frames.append(frame)
        t.positions.append(self.kf.H @ t.mean)
        t.scores.append(float(score))
        return Output(t.id, self.kf.H @ t.mean, t.score, det)

    def all_tracks(self) -> list[Track]:
        """Every track that was ever confirmed, finished or still running, in id order.

        A track's history starts at its first detection, including the frames it spent
        tentative, so a shopper is counted from the frame they were first seen."""
        live = [t for t in self.tracks if t.ever_confirmed]
        return sorted(self.finished + live, key=lambda t: t.id)


def floor_tracker(fps: float, params: TrackerParams | None = None) -> ByteTracker:
    return ByteTracker(FloorMotion(), params or TrackerParams(max_lost=int(round(2 * fps))), dt=1.0 / fps)


def box_tracker(params: TrackerParams | None = None) -> ByteTracker:
    return ByteTracker(BoxMotion(), params or BOX_PARAMS)


def boxes_to_measurements(boxes: np.ndarray) -> np.ndarray:
    return xyxy_to_xyah(boxes) if len(boxes) else np.zeros((0, 4))
