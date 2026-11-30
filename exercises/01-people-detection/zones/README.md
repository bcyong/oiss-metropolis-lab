# Zones for store lab-tracking

Without a file here, the store has one zone, `sales-floor`, over the area the dataset tracks.

To count by area instead, add `<scene>.zones.json`, such as `site03_scene03.zones.json`, with a `zones`
list in OISS StoreLayout form: `id`, `name`, `kind` (aisle, entrance, front_end and the other OISS zone
kinds) and `polygon`, in floor-plan meters with the origin at the tracked area's southwest corner.

```json
{"zones": [{"id": "aisle-1", "name": "Aisle 1", "kind": "aisle",
            "polygon": [{"x": 0, "y": 0}, {"x": 2, "y": 0}, {"x": 2, "y": 6}, {"x": 0, "y": 6}]}]}
```
