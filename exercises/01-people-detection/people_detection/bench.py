"""Time each model on each ONNX Runtime execution provider over the same frames."""

from __future__ import annotations

import time

import numpy as np

from lab.detectors.models import SPECS, Detector
from lab.perceive.dataset import Scenario


def frames_for_bench(scenario: Scenario, count: int) -> list[np.ndarray]:
    images = []
    for _, by_cam in scenario.frames(limit=count):
        images.append(next(iter(by_cam.values())))
    return images


def bench(images: list[np.ndarray], models: list[str], providers: list[str], warmup: int = 3, log=print) -> list[dict]:
    rows = []
    for key in models:
        for provider in providers:
            try:
                det = Detector(SPECS[key], provider)
            except Exception as e:  # a missing model or provider is a row, not a crash
                rows.append({"model": SPECS[key].name, "provider": provider, "error": str(e).splitlines()[0]})
                continue
            for img in images[:warmup]:
                det.infer(img)
            net, total = [], []
            for img in images:
                t0 = time.perf_counter()
                _, ms = det.infer(img)
                total.append((time.perf_counter() - t0) * 1000)
                net.append(ms)
            row = {
                "model": SPECS[key].name,
                "provider": provider,
                "ran_on": ", ".join(p.replace("ExecutionProvider", "") for p in det.providers),
                "frames": len(images),
                "net_ms_mean": round(float(np.mean(net)), 1),
                "net_ms_p95": round(float(np.percentile(net, 95)), 1),
                "total_ms_mean": round(float(np.mean(total)), 1),
                "fps": round(1000 / float(np.mean(total)), 1),
            }
            log(f"  {row['model']} on {row['ran_on']}: {row['net_ms_mean']} ms")
            rows.append(row)
    return rows


def markdown(rows: list[dict]) -> str:
    lines = [
        "| Model | Provider asked | Ran on | Network ms (mean) | Network ms (p95) | Frame ms with pre/post | Frames/s |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        if "error" in r:
            lines.append(f"| {r['model']} | {r['provider']} | not run: {r['error']} | | | | |")
        else:
            lines.append(
                f"| {r['model']} | {r['provider']} | {r['ran_on']} | {r['net_ms_mean']} | {r['net_ms_p95']} | {r['total_ms_mean']} | {r['fps']} |"
            )
    return "\n".join(lines) + "\n"
