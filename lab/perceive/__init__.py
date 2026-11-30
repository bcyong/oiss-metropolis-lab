"""The Perceive multiview retail tracking dataset, shared by the exercises that use its cameras.

- `geometry`: the dataset's camera model (polynomial distortion, poses), pixel to floor and back.
- `dataset`: `Scenario`, one testcase's videos, calibration and ground-truth floor tracks, and
  `scenario_starts`, which lays testcases out one after another on a lab day.
- `occupancy`: person boxes to floor points, merged across cameras, counted per zone and
  rolled into OISS ZoneMetric windows.
- `store`: the lab-tracking store, its floor frame and its OISS StoreLayout from a scene's calibration.
- `synthetic`: a tiny made-up testcase in the dataset's file formats, for tests.
- `fetch`: `uv run python -m lab.perceive.fetch [testcase ...]` downloads testcases to data/perceive.
"""

from .dataset import GroundTruth, Scenario, Track, scenario_starts
from .geometry import Camera, PolynomialModel, Pose, point_in_polygon
from .occupancy import FloorPoint, OccupancySeries, Placement, floor_points, merge_views, zone_counts
from .store import STORE, FloorFrame, camera_id, default_zones, layout_record, load_zones

__all__ = [
    "Camera", "FloorFrame", "FloorPoint", "GroundTruth", "OccupancySeries", "Placement", "PolynomialModel", "Pose",
    "STORE", "Scenario", "Track", "camera_id", "default_zones", "floor_points", "layout_record", "load_zones",
    "merge_views", "point_in_polygon", "scenario_starts", "zone_counts",
]
