"""Run exercise 7's DeepStream pipelines. This file runs inside the DeepStream container.

It uses only the Python standard library, because the container has DeepStream and
GStreamer but not the lab's environment. Start it through gpu.sh, which the README's
`docker run` command calls:

    python3 exercises/07-deepstream/deepstream_oiss/gpu.py check   # GPU, driver, DeepStream, plugins
    python3 exercises/07-deepstream/deepstream_oiss/gpu.py run     # every camera, detect and track passes
    python3 exercises/07-deepstream/deepstream_oiss/gpu.py bench   # how many camera streams the GPU keeps up with
    python3 exercises/07-deepstream/deepstream_oiss/gpu.py all     # the three in order

It reads plan.json, which `python -m deepstream_oiss prepare` writes on the host, and writes
under the same folder (out/07-deepstream/<model>/deepstream/ by default):

  payloads/detect/<testcase>/<camera>/   nvmsgconv's messages, detector only
  payloads/track/<testcase>/<camera>/    nvmsgconv's messages, detector and tracker
  runs.json                              one line per pipeline run: frames, seconds, exit status
  bench.json                             frames per second at each stream count
  gpu.json                               the GPU, driver and DeepStream version

Each run is one gst-launch-1.0 pipeline:

  nvurisrcbin (decode on the GPU)
    -> nvvideoconvert src-crop   the left sensor of the 1792x672 stereo frame
    -> nvstreammux               a batch of frames, one per stream
    -> nvinfer                   PeopleNet on TensorRT
    -> nvtracker                 NvDCF, one ID per person per camera (track pass and bench)
    -> nvmsgconv                 one minimal-schema JSON message per frame (run only)
    -> fakesink
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]  # the repo, as mounted in the container
DEFAULT_PLAN = ROOT / "out" / "07-deepstream" / "peoplenet" / "deepstream" / "plan.json"
DS = Path("/opt/nvidia/deepstream/deepstream")
ELEMENTS = ("nvurisrcbin", "nvvideoconvert", "nvstreammux", "nvinfer", "nvtracker", "nvmsgconv", "fpsdisplaysink", "qtdemux")
TRACKER_LIB = "lib/libnvds_nvmultiobjecttracker.so"
# Tracker configs shipped with DeepStream, tried in this order. NvDCF follows people by look
# and motion; IOU only by box overlap, and needs no visual features.
TRACKER_CONFIGS = (
    "config_tracker_NvDCF_perf.yml",
    "config_tracker_NvDCF_accuracy.yml",
    "config_tracker_IOU.yml",
)
PASSES = ("detect", "track")
MIN_DRIVER = (595, 58)  # DeepStream 9.2


def log(msg: str) -> None:
    print(msg, flush=True)


# ---------------------------------------------------------------- the plan and configs


def load_plan(path: Path) -> dict:
    if not path.exists():
        sys.exit(f"no {path}. On the host, run first: uv run python -m deepstream_oiss prepare <testcases>")
    plan = json.loads(path.read_text())
    plan["_dir"] = str(path.parent)
    return plan


def nvinfer_for_batch(template: Path, batch: int, engine_dir: Path | None = None) -> Path:
    """A copy of the nvinfer config with batch-size set and the engine file named for it, so
    each batch size builds its TensorRT engine once and later runs load it."""
    text = template.read_text()
    text = re.sub(r"(?m)^batch-size=.*$", f"batch-size={batch}", text)
    text = re.sub(r"(?m)^model-engine-file=(.*)_b\d+_", lambda m: f"model-engine-file={m.group(1)}_b{batch}_", text)
    out = template.with_name(f"{template.stem}_b{batch}{template.suffix}")
    out.write_text(text)
    return out


def tracker_config(explicit: str | None = None) -> Path | None:
    if explicit:
        return Path(explicit)
    for folder in (DS / "samples" / "configs" / "deepstream-app", DS / "samples" / "configs"):
        for name in TRACKER_CONFIGS:
            if (folder / name).exists():
                return folder / name
    found = sorted(DS.glob("samples/**/config_tracker_*.yml")) if DS.exists() else []
    return found[0] if found else None


# ---------------------------------------------------------------- pipelines


def source(uri: str, sensor: tuple[int, int], index: int, loop: bool = False) -> str:
    w, h = sensor
    caps = f"video/x-raw(memory:NVMM),format=NV12,width={w},height={h}"
    loop_arg = " file-loop=true" if loop else ""
    return (
        f"nvurisrcbin uri={uri}{loop_arg} ! queue ! nvvideoconvert src-crop=0:0:{w}:{h} ! "
        f"'{caps}' ! m.sink_{index}"
    )


def pipeline(
    uris: list[str],
    sensor: tuple[int, int],
    nvinfer: Path,
    *,
    tracker: Path | None = None,
    msgconv: Path | None = None,
    payload_dir: Path | None = None,
    loop: bool = False,
    fps_sink: bool = False,
) -> list[str]:
    """gst-launch-1.0 arguments for one pipeline over these files, batched together."""
    w, h = sensor
    parts = [source(u, sensor, i, loop) for i, u in enumerate(uris)]
    chain = [
        f"nvstreammux name=m batch-size={len(uris)} width={w} height={h} batched-push-timeout=40000 live-source=0",
        f"nvinfer config-file-path={nvinfer}",
    ]
    if tracker is not None:
        chain.append(
            f"nvtracker ll-lib-file={DS / TRACKER_LIB} ll-config-file={tracker} tracker-width=960 tracker-height=544"
        )
    if msgconv is not None:
        chain.append(
            f"nvmsgconv config={msgconv} payload-type=1 msg2p-newapi=1 frame-interval=1 debug-payload-dir={payload_dir}/"
        )
    if fps_sink:
        chain.append("fpsdisplaysink name=fps video-sink=fakesink text-overlay=false sync=false fps-update-interval=1000")
    else:
        chain.append("fakesink sync=false")
    text = " ".join(parts) + " " + " ! ".join(chain)
    return ["gst-launch-1.0", "-e", "-v" if fps_sink else "-q"] + _split(text)


def _split(text: str) -> list[str]:
    import shlex

    return shlex.split(text)


AVERAGE = re.compile(r"average:\s*([0-9.]+)")
ELAPSED = re.compile(r"Execution ended after (\d+):(\d+):(\d+)\.(\d+)")


def last_average(output: str) -> float | None:
    """The last running average fpsdisplaysink printed: batches per second at the sink."""
    found = AVERAGE.findall(output)
    return float(found[-1]) if found else None


def elapsed(output: str) -> float | None:
    m = ELAPSED.search(output)
    if not m:
        return None
    h, mi, s, frac = m.groups()
    return int(h) * 3600 + int(mi) * 60 + int(s) + float(f"0.{frac}")


def uri(path: Path) -> str:
    return path.resolve().as_uri()


# ---------------------------------------------------------------- commands


def check(plan_path: Path) -> int:
    info = gpu_info()
    for key, value in info.items():
        log(f"{key}: {value}")
    ok = True
    driver = info.get("driver", "")
    if driver and tuple(int(p) for p in re.findall(r"\d+", driver)[:2]) < MIN_DRIVER:
        log(f"driver {driver} is older than DeepStream 9.2 needs ({MIN_DRIVER[0]}.{MIN_DRIVER[1]} or later)")
        ok = False
    for el in ELEMENTS:
        found = subprocess.run(["gst-inspect-1.0", el], capture_output=True, check=False).returncode == 0
        if not found:
            log(f"missing GStreamer element {el}")
            ok = ok and el in ("fpsdisplaysink",)  # only bench needs it
    tr = tracker_config()
    log(f"tracker config: {tr or 'none found (track pass and bench run without a tracker)'}")
    if plan_path.exists():
        plan = load_plan(plan_path)
        missing = [c["video"] for s in plan["scenarios"] for c in s["cameras"] if not (ROOT / c["video"]).exists()]
        if missing:
            log(f"{len(missing)} videos in the plan are missing, such as {missing[0]}")
            ok = False
    else:
        log(f"no plan yet at {plan_path}")
        ok = False
    log("ready" if ok else "not ready")
    return 0 if ok else 1


def gpu_info() -> dict:
    info: dict[str, str] = {}
    if shutil.which("nvidia-smi"):
        q = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
            capture_output=True, text=True, check=False,
        )
        if q.returncode == 0 and q.stdout.strip():
            name, driver, memory = (p.strip() for p in q.stdout.splitlines()[0].split(","))
            info.update(gpu=name, driver=driver, memory=memory, gpus=str(len(q.stdout.strip().splitlines())))
    version = DS / "version"
    if version.exists():
        m = re.search(r"Version:\s*(\S+)", version.read_text())
        info["deepstream"] = m.group(1) if m else version.read_text().strip()
    return info


def run(plan_path: Path, passes: tuple[str, ...] = PASSES, tracker: str | None = None) -> int:
    plan = load_plan(plan_path)
    base = Path(plan["_dir"])
    sensor = tuple(plan["sensor"])
    nvinfer = nvinfer_for_batch(base / plan["nvinfer"], 1)
    msgconv = base / plan["msgconv"]
    tr = tracker_config(tracker)
    runs = base / "runs.json"
    (base / "gpu.json").write_text(json.dumps(gpu_info(), indent=2) + "\n")
    failures = 0
    for name in passes:
        use_tracker = tr if name == "track" else None
        if name == "track" and tr is None:
            log("no tracker config found; skipping the track pass")
            continue
        for scen in plan["scenarios"]:
            for cam in scen["cameras"]:
                out = base / "payloads" / name / scen["name"] / cam["name"]
                if out.exists():
                    shutil.rmtree(out)
                out.mkdir(parents=True)
                args = pipeline([uri(ROOT / cam["video"])], sensor, nvinfer, tracker=use_tracker, msgconv=msgconv, payload_dir=out)
                log(f"{name} {scen['name']} {cam['name']}")
                t0 = time.monotonic()
                p = subprocess.run(args, capture_output=True, text=True, check=False)
                secs = time.monotonic() - t0
                files = sum(1 for _ in out.iterdir())
                row = {
                    "pass": name, "testcase": scen["name"], "camera": cam["name"], "frames": cam.get("frames"),
                    "seconds": round(secs, 2), "payloadFiles": files, "exit": p.returncode,
                    "tracker": str(use_tracker) if use_tracker else None,
                }
                with runs.open("a") as f:
                    f.write(json.dumps(row) + "\n")
                if p.returncode != 0 or files == 0:
                    failures += 1
                    (out / "gst-launch.log").write_text(p.stdout + p.stderr)
                    log(f"  failed (exit {p.returncode}, {files} payload files); see {out / 'gst-launch.log'}")
                    log("  " + " ".join(args))
                    tail = (p.stderr or p.stdout).strip().splitlines()[-5:]
                    for line in tail:
                        log(f"  | {line}")
                else:
                    log(f"  {secs:.1f} s, {files} payload files")
    log(f"payloads: {base / 'payloads'}")
    return 1 if failures else 0


def bench(plan_path: Path, streams: list[int], seconds: float, tracker: str | None = None) -> int:
    """Run 6, 12, 24... streams of the testcase's cameras at once, each file looping, for a
    fixed time, and read fpsdisplaysink's average. A camera sends 15 frames a second, so the
    GPU keeps up with N streams while frames per second per stream stays at 15 or more."""
    plan = load_plan(plan_path)
    base = Path(plan["_dir"])
    sensor = tuple(plan["sensor"])
    files = [ROOT / c["video"] for c in plan["scenarios"][0]["cameras"]]
    fps = float(plan["scenarios"][0].get("fps", 15.0))
    tr = tracker_config(tracker)
    rows = []
    for n in streams:
        nvinfer = nvinfer_for_batch(base / plan["nvinfer"], n)
        uris = [uri(files[i % len(files)]) for i in range(n)]
        args = pipeline(uris, sensor, nvinfer, tracker=tr, loop=True, fps_sink=True)
        log(f"{n} streams: building or loading the batch-{n} engine")
        warm = _timed(args, min(seconds, 10.0))  # builds the TensorRT engine the first time
        if warm[0] is None:
            log("  the pipeline didn't start; see bench.log")
            (base / "bench.log").write_text(warm[1])
            return 1
        avg, output = _timed(args, seconds)
        if avg is None:
            (base / "bench.log").write_text(output)
            log("  no frame rate reported; see bench.log")
            continue
        total = avg * n  # fpsdisplaysink counts batches; each holds one frame per stream
        row = {
            "streams": n,
            "framesPerSecond": round(total, 1),
            "perStream": round(total / n, 1),
            "realTime": total / n >= fps,
            "tracker": tr.name if tr else None,
            "seconds": seconds,
        }
        rows.append(row)
        log(f"  {row['framesPerSecond']} frames/s in all, {row['perStream']} per stream")
        if not row["realTime"]:
            break  # more streams would only fall further behind
    out = {"gpu": gpu_info(), "cameraFps": fps, "sensor": list(sensor), "runs": rows}
    (base / "bench.json").write_text(json.dumps(out, indent=2) + "\n")
    log(f"bench: {base / 'bench.json'}")
    return 0


def _timed(args: list[str], seconds: float) -> tuple[float | None, str]:
    """Run a looping pipeline for this long after its first frame rate appears, then stop it
    with an interrupt (gst-launch -e turns that into end of stream)."""
    p = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    lines: list[str] = []
    started = None
    deadline = time.monotonic() + 600  # engine builds can take minutes
    os.set_blocking(p.stdout.fileno(), False)
    while p.poll() is None and time.monotonic() < deadline:
        chunk = p.stdout.read()
        if chunk:
            lines.append(chunk)
            if started is None and AVERAGE.search(chunk):
                started = time.monotonic()
        if started is not None and time.monotonic() - started >= seconds:
            break
        time.sleep(0.2)
    if p.poll() is None:
        p.send_signal(signal.SIGINT)
        try:
            p.wait(timeout=30)
        except subprocess.TimeoutExpired:
            p.kill()
    rest = p.stdout.read() or ""
    lines.append(rest)
    output = "".join(lines)
    return (last_average(output) if started is not None else None), output


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="gpu.py", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["check", "run", "bench", "all"])
    p.add_argument("--plan", type=Path, default=DEFAULT_PLAN)
    p.add_argument("--passes", default=",".join(PASSES), help="run: detect, track or both")
    p.add_argument("--streams", default="6,12,24,48,96", help="bench: stream counts to try, stopping once one falls behind")
    p.add_argument("--seconds", type=float, default=20.0, help="bench: seconds to measure each stream count")
    p.add_argument("--tracker", help="a tracker config file to use instead of DeepStream's NvDCF one")
    a = p.parse_args(argv)
    passes = tuple(x for x in a.passes.split(",") if x)
    bad = [x for x in passes if x not in PASSES]
    if bad:
        p.error(f"unknown pass {bad[0]}; use detect and track")
    if a.command == "check":
        return check(a.plan)
    if a.command == "run":
        return run(a.plan, passes, a.tracker)
    streams = [int(s) for s in a.streams.split(",")]
    if a.command == "bench":
        return bench(a.plan, streams, a.seconds, a.tracker)
    if check(a.plan):
        return 1
    status = run(a.plan, passes, a.tracker)
    return bench(a.plan, streams, a.seconds, a.tracker) or status

if __name__ == "__main__":
    sys.exit(main())
