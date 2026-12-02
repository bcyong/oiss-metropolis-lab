# Zones for store lab-tracking, exercise 2

Put `<scene>.zones.json` here, such as `site03_scene03.zones.json`. `uv run python -m tracking_zones plan`
draws the scene's tracks and writes a starter file to `out/02-tracking-zones/plan/` to edit and copy here. Without a file,
the store has one zone, `sales-floor`, over the area the dataset tracks.

The file has `zones` in OISS StoreLayout form, the same as exercise 1's zones files, plus an optional
entrance line and checkout queue. The README one folder up explains each part.
