"""From shopper tracks to the store KPIs a people-counting vendor reports, as OISS ZoneMetric.

The input is any set of anonymous floor tracks: the lab's own (PeopleNet Transformer v2 or
PeopleNet, merged across cameras, then ByteTrack), or a dataset's ground truth, so the two
can be scored with the same code. For each zone and each clock-aligned window:

  traffic          shoppers who entered the zone in the window. With an entrance line,
                   shoppers who crossed it into the store instead. A shopper already in
                   view at the first frame hasn't entered; one who first appears in the
                   zone later has, since they walked in from outside the cameras' view.
  avgOccupancy     mean shoppers in the zone over the window's frames.
  peakOccupancy    most shoppers in the zone at once.
  avgDwellSeconds  time spent in the zone during the window, per shopper who was in it
                   (person-seconds / distinct shoppers), the way the OISS simulator and
                   most people-counting vendors define it for an interval.
  queueLength      for a queue zone: shoppers in line at the end of the window.
  avgWaitSeconds   for a queue zone: mean time from joining the line to reaching the
                   service area, over shoppers who reached it in the window.

Only zones that have a metric get it, as the OISS mock-traffic-csv adapter does: queue
metrics only on queue zones, dwell only when someone was in the zone. Nothing about one
shopper leaves this module except through those aggregates.

Tracks have gaps where every camera missed someone. A gap of up to max_gap frames is
filled by moving in a straight line between the two sightings; a longer one is left
empty, and the shopper's last known zone carries over it, so stepping back into view in
the same zone isn't a second entry.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta

import numpy as np

from lab.perceive.occupancy import OccupancySeries
from lab.perceive.store import STORE
from lab.oiss import make_record

from .zones import StoreZones, inside

# OISS provenance.sourceKind for these records. The ground-truth run is the same kind of
# source (tracked shoppers), told apart by its device in the record's source.
SOURCE_KIND = "shopper_tracking"


@dataclass(frozen=True)
class Path:
    """One anonymous track on the floor plan."""

    id: int
    frames: np.ndarray  # (N,) frame numbers, increasing
    xy: np.ndarray  # (N, 2) floor-plan meters
    scores: np.ndarray | None = None  # (N,) detection scores, None for ground truth


def resample(path: Path, frames: np.ndarray, max_gap: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The path at each of `frames`: (present (F,), xy (F, 2), score (F,)).

    A frame between two sightings at most max_gap frames apart is filled in by linear
    interpolation; frames outside the path or inside a longer gap are absent."""
    f = np.asarray(frames)
    pf = np.asarray(path.frames)
    xy = np.full((len(f), 2), np.nan)
    score = np.full(len(f), np.nan)
    present = np.zeros(len(f), bool)
    if len(pf) == 0:
        return present, xy, score
    nxt = np.searchsorted(pf, f, side="left")
    exact = (nxt < len(pf)) & (pf[np.minimum(nxt, len(pf) - 1)] == f)
    prev = nxt - 1
    between = (prev >= 0) & (nxt < len(pf)) & ~exact
    gap_ok = np.zeros(len(f), bool)
    gap_ok[between] = (pf[nxt[between]] - pf[prev[between]]) <= max_gap
    present = exact | gap_ok
    xy[:, 0] = np.interp(f, pf, path.xy[:, 0])
    xy[:, 1] = np.interp(f, pf, path.xy[:, 1])
    xy[~present] = np.nan
    if path.scores is not None:
        idx = np.where(exact, np.minimum(nxt, len(pf) - 1), np.maximum(prev, 0))
        score = np.where(present, np.asarray(path.scores, float)[idx], np.nan)
    return present, xy, score


@dataclass
class ZoneAnalytics:
    zones: StoreZones
    frames: np.ndarray  # the frames that were processed, increasing
    start: datetime  # wall-clock time of frame 0
    fps: float
    paths: list[Path]
    max_gap: int = 15
    # Filled in by __post_init__:
    present: np.ndarray = field(init=False)  # (T, F)
    xy: np.ndarray = field(init=False)  # (T, F, 2)
    score: np.ndarray = field(init=False)  # (T, F)
    in_zone: dict[str, np.ndarray] = field(init=False)  # zone -> (T, F)
    entries: dict[str, np.ndarray] = field(init=False)  # zone -> (T, F) entered at this frame
    exits: dict[str, np.ndarray] = field(init=False)  # zone -> (T, F), for lines only
    in_line: dict[str, np.ndarray] = field(init=False)  # queue zone -> (T, F)
    waits: dict[str, list[tuple[int, float]]] = field(init=False)  # queue zone -> (frame index, seconds)

    def __post_init__(self) -> None:
        self.frames = np.asarray(self.frames, int)
        F, T = len(self.frames), len(self.paths)
        self.present = np.zeros((T, F), bool)
        self.xy = np.full((T, F, 2), np.nan)
        self.score = np.full((T, F), np.nan)
        for i, p in enumerate(self.paths):
            self.present[i], self.xy[i], self.score[i] = resample(p, self.frames, self.max_gap)
        flat = self.xy.reshape(-1, 2)
        self.in_zone, self.entries, self.exits, self.in_line, self.waits = {}, {}, {}, {}, {}
        for z in self.zones.zones:
            zid = z["id"]
            poly = self.zones.polygon(zid)
            inz = inside(poly, flat).reshape(T, F) & self.present
            self.in_zone[zid] = inz
            line = self.zones.line_for(zid)
            self.entries[zid] = self._line_crossings(line)[0] if line else self._zone_entries(inz)
            if line:
                self.exits[zid] = self._line_crossings(line)[1]
            q = self.zones.queue_for(zid)
            if q:
                self.in_line[zid], self.waits[zid] = self._queue(inz, q)

    @property
    def frame_seconds(self) -> float:
        """How long each processed frame stands for (stride / fps)."""
        if len(self.frames) < 2:
            return 1.0 / self.fps
        return float(np.median(np.diff(self.frames))) / self.fps

    def time_of(self, frame: int) -> datetime:
        return self.start + timedelta(seconds=float(frame) / self.fps)

    def _zone_entries(self, inz: np.ndarray) -> np.ndarray:
        out = np.zeros_like(inz)
        for t in range(inz.shape[0]):
            idx = np.nonzero(self.present[t])[0]
            if not len(idx):
                continue
            m = inz[t, idx]
            before = np.concatenate([[idx[0] == 0], m[:-1]])  # last known zone state
            if idx[0] == 0:
                before[0] = m[0]  # already here at the first frame: not an entry
            out[t, idx] = m & ~before
        return out

    def _line_crossings(self, line) -> tuple[np.ndarray, np.ndarray]:
        T, F = self.present.shape
        inn, out = np.zeros((T, F), bool), np.zeros((T, F), bool)
        for t in range(T):
            idx = np.nonzero(self.present[t])[0]
            if len(idx) < 2:
                continue
            i_in, i_out = line.crossings(self.xy[t, idx])
            inn[t, idx[i_in + 1]] = True
            out[t, idx[i_out + 1]] = True
        return inn, out

    def _queue(self, inz: np.ndarray, q) -> tuple[np.ndarray, list[tuple[int, float]]]:
        T, F = inz.shape
        served = np.zeros((T, F), bool)
        if q.service:
            served = inside(np.array(q.service), self.xy.reshape(-1, 2)).reshape(T, F) & self.present
        line = np.zeros((T, F), bool)
        waits: list[tuple[int, float]] = []
        for t in range(T):
            idx = np.nonzero(self.present[t])[0]
            stay_start = None  # frame index where the current stay in the zone began
            done = False  # this stay already reached the service area
            for k, i in enumerate(idx):
                if inz[t, i]:
                    if stay_start is None:
                        stay_start, done = i, False
                    stayed = (self.frames[i] - self.frames[stay_start]) / self.fps
                    if served[t, i]:
                        if not done and stay_start > 0:
                            waits.append((int(i), float(stayed)))
                        done = True
                    elif not done and stayed >= q.min_seconds:
                        line[t, i] = True
                else:
                    if stay_start is not None and not q.service and stay_start > 0:
                        last = idx[k - 1]
                        stayed = (self.frames[last] - self.frames[stay_start]) / self.fps
                        if stayed >= q.min_seconds:
                            waits.append((int(i), float(stayed)))
                    stay_start, done = None, False
        return line, waits

    # ---- windows and records ----

    def windows(self, minutes: int = 1) -> list[tuple[datetime, datetime, np.ndarray]]:
        """(start, end, frame indexes) per clock-aligned window, as lab.perceive.occupancy cuts them."""
        series = OccupancySeries(self.zones.zones, self.start, self.fps, frames=[int(f) for f in self.frames])
        return [(s, e, np.array(idx, int)) for s, e, idx in series.windows(minutes)]

    def window_metrics(self, idx: np.ndarray, zone_id: str) -> tuple[dict[str, float | int], float | None]:
        inz = self.in_zone[zone_id][:, idx]
        counts = inz.sum(axis=0)
        metrics: dict[str, float | int] = {"traffic": int(self.entries[zone_id][:, idx].sum())}
        metrics["avgOccupancy"] = round(float(counts.mean()), 2) if len(counts) else 0.0
        metrics["peakOccupancy"] = int(counts.max()) if len(counts) else 0
        shoppers = int(inz.any(axis=1).sum())
        if shoppers:
            metrics["avgDwellSeconds"] = round(float(inz.sum()) * self.frame_seconds / shoppers, 1)
        if zone_id in self.in_line:
            metrics["queueLength"] = int(self.in_line[zone_id][:, idx[-1]].sum())
            ws = [w for i, w in self.waits[zone_id] if idx[0] <= i <= idx[-1]]
            if ws:
                metrics["avgWaitSeconds"] = round(float(np.mean(ws)), 1)
        s = self.score[:, idx][inz]
        s = s[np.isfinite(s)]
        return metrics, (round(float(s.mean()), 3) if len(s) else None)

    def table(self, minutes: int = 1) -> list[dict]:
        """One row per window and zone: start, end, zone, metrics, confidence."""
        rows = []
        for start, end, idx in self.windows(minutes):
            for z in self.zones.zones:
                metrics, conf = self.window_metrics(idx, z["id"])
                rows.append({"start": start, "end": end, "zone": z["id"], "metrics": metrics, "confidence": conf})
        return rows

    def records(self, *, model: dict[str, str], scenario: str, device: str = "store-analytics", minutes: int = 1) -> list[dict]:
        recs = []
        for row in self.table(minutes):
            data = {
                "window": {"start": _iso(row["start"]), "end": _iso(row["end"])},
                "location": {"zone": row["zone"]},
                "metrics": row["metrics"],
            }
            if row["confidence"] is not None:
                data["confidence"] = row["confidence"]
            recs.append(
                make_record(
                    "ZoneMetric",
                    store=STORE,
                    device=device,
                    source_kind=SOURCE_KIND,
                    id=f"zm-{device}-{row['zone']}-{scenario}-{row['end']:%H%M%S}",
                    subject=row["zone"],
                    time=_iso(row["end"]),
                    model=model,
                    data=data,
                )
            )
        return recs

    def frame_state(self, i: int) -> dict:
        """What the floor looks like at processed frame index i, for the MCAP recording."""
        people = []
        for t in np.nonzero(self.present[:, i])[0]:
            zone = next((z for z, m in self.in_zone.items() if m[t, i]), None)
            queued = any(m[t, i] for m in self.in_line.values())
            people.append({"track": int(self.paths[t].id), "x": float(self.xy[t, i, 0]), "y": float(self.xy[t, i, 1]), "zone": zone, "inLine": bool(queued)})
        zones = {}
        for zid, m in self.in_zone.items():
            z = {"occupancy": int(m[:, i].sum()), "trafficSoFar": int(self.entries[zid][:, : i + 1].sum())}
            if zid in self.in_line:
                z["queueLength"] = int(self.in_line[zid][:, i].sum())
            zones[zid] = z
        return {"people": people, "zones": zones}


def _iso(t: datetime) -> str:
    return t.isoformat(timespec="milliseconds")
