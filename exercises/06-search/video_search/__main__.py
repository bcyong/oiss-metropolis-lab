"""Exercise 6 from the command line.

    uv run python -m video_search index smartspaces --scene scene_072 --cameras camera_0650 camera_0651 --model peoplenet-transformer --provider coreml
    uv run python -m video_search index intel --model peoplenet-transformer --provider coreml
    uv run python -m video_search index records out/01-people-detection/peoplenet-transformer/oiss --model peoplenet-transformer
    uv run python -m video_search search "a shopper puts an item back on the shelf" --model peoplenet-transformer
    uv run python -m video_search ask "When was the most crowded minute?" --model peoplenet-transformer
    uv run python -m video_search score --model peoplenet-transformer
    uv run python -m video_search serve --model peoplenet-transformer   # the MCP server, on stdio
    uv run python -m video_search inspect-intel

Everything goes under out/06-search/<model>/, laid out as in exercises 1 to 3:
    oiss/          index.json and one OISS store day per store, each clip under its day's evidence/
    reports/       the search and caption scores
    index.sqlite   captions, people counts, embeddings and the indexed OISS records
<model> is the detector that blurred and counted people: peoplenet, peoplenet-transformer, or
no-detector for --model none. Every command takes the same --model to find its index, or --out.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from lab.detectors.models import PROVIDER_HELP, provider_arg

from . import nvidia

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "out" / "06-search"  # everything this exercise writes
FOLDERS = {"peoplenet": "peoplenet", "peoplenet-transformer": "peoplenet-transformer", "none": "no-detector"}


def _out(a) -> Path:
    """The run's folder: --out, or out/06-search/<model>."""
    return a.out or OUT / FOLDERS[a.model]


def _index_path(a) -> Path:
    """--index if given (the MCP server's subprocess passes it), else <out>/index.sqlite."""
    return a.index or _out(a) / "index.sqlite"


def _detector(model: str, provider: str):
    if model == "none":
        return None
    from lab.detectors import ProviderUnavailable

    from .people import PeopleNet

    try:
        return PeopleNet(model, provider)
    except ProviderUnavailable as e:
        raise SystemExit(f"error: {e}") from None


def _captioner(name: str):
    from .caption import NoCaptioner, NvidiaCaptioner

    return NoCaptioner() if name == "none" else NvidiaCaptioner()


def _embedder(name: str):
    from .embed import HashingEmbedder, NvidiaEmbedder

    return HashingEmbedder() if name == "hashing" else NvidiaEmbedder()


def cmd_index(a) -> int:
    from .build import build
    from .index import Index

    out = _out(a)
    index = Index(_index_path(a))
    if a.source == "records":
        if not a.folders:
            raise SystemExit("name one or more folders of OISS store days, such as out/01-people-detection/peoplenet-transformer/oiss")
        for f in a.folders:
            print(f"{f}: {index.add_days(Path(f))} records indexed")
        return 0

    from .sources import intel_clips, smartspaces_clips

    if a.source == "smartspaces":
        clips = smartspaces_clips(a.scene, a.cameras)
    else:
        clips = intel_clips(limit=a.limit)
        if a.model == "none":
            raise SystemExit("The Intel clips show real, unblurred people, so they need a detector: --model peoplenet-transformer or peoplenet.")
    index.set_embedder(_embedder(a.embedder))
    print(f"{len(clips)} clips from {a.source}; {a.seconds:g} s chunks; captions by {a.captioner}; embeddings by {index.embedder.name}")
    build(
        clips,
        out / "oiss",
        index,
        _detector(a.model, a.provider),
        _captioner(a.captioner),
        seconds=a.seconds,
        keyframes=a.keyframes,
        limit_seconds=a.minutes * 60 if a.minutes else None,
        h264=not a.no_h264,
    )
    print(f"output: {out} (OISS records and the blurred clips in oiss/, the search index in index.sqlite)")
    return 0


def cmd_search(a) -> int:
    from .index import Index

    index = Index(_index_path(a))
    result = index.search(a.question, a.role, start=a.start, end=a.end, store=a.store, camera=a.camera, order=a.order, limit=a.limit)
    for h in result["hits"]:
        score = f"{h['score']:.3f}" if h["score"] is not None else "  -  "
        print(f"{score}  {h['evidenceId']}  {h['camera']}  {h['start'][11:19]}-{h['end'][11:19]}  peak {h['peoplePeak']}")
        if h["caption"]:
            print(f"       {h['caption']}")
        print(f"       {index.path.parent / h['clip'] if not Path(h['clip']).is_absolute() else h['clip']}")
    if not result["hits"]:
        print("no hits", f"({result.get('notVisible')})" if result.get("notVisible") else "")
    return 0


def cmd_ask(a) -> int:
    from .agent import ask

    answer = ask(a.question, _index_path(a), role=a.role, rounds=a.rounds)
    print(answer.text)
    print()
    print("tools: " + ", ".join(f"{c['tool']}({json.dumps(c['arguments'], separators=(',', ':'))})" for c in answer.calls))
    if answer.unknown:
        print(f"WARNING: the answer cites ids no tool returned: {', '.join(answer.unknown)}")
    elif answer.cited:
        print(f"every cited id came from a tool: {', '.join(answer.cited)}")
    return 1 if answer.unknown else 0


def cmd_score(a) -> int:
    from .index import Index
    from .score import write_report

    path = write_report(Index(_index_path(a)), _out(a) / "reports", k=a.k)
    print(path.read_text())
    print(f"written to {path}")
    return 0


def cmd_serve(a) -> int:
    from .server import serve

    serve(_index_path(a), a.role)
    return 0


def cmd_inspect_intel(a) -> int:
    from .sources import INTEL_DIR, read_annotations

    annos = sorted(INTEL_DIR.rglob("clips_anno.json"))
    if not annos:
        raise SystemExit(f"no clips_anno.json under {INTEL_DIR}. Run: uv run python exercises/06-search/fetch/intel_retail.py")
    raw = json.loads(annos[0].read_text())
    shape = f"a list of {len(raw)}" if isinstance(raw, list) else f"an object with {len(raw)} keys"
    first = raw[0] if isinstance(raw, list) and raw else next(iter(raw.items()), None) if isinstance(raw, dict) else None
    print(f"{annos[0]}: {shape}. First entry:\n{json.dumps(first, indent=2)[:1200]}")
    pairs = read_annotations(annos[0])
    print(f"\n{len(pairs)} clips with a description. A few:")
    for name, text in pairs[: a.n]:
        print(f"- {name}: {text[:200]}")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m video_search", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--index", type=Path, help="the SQLite index (default <out>/index.sqlite)")
    sub = p.add_subparsers(dest="cmd", required=True)

    # Every command but inspect-intel finds its run folder the same way.
    run = argparse.ArgumentParser(add_help=False)
    run.add_argument(
        "--model",
        choices=sorted(FOLDERS),
        default="peoplenet",
        help="people detector from lab.detectors, as in exercise 1 (none only for rendered footage); also picks the folder",
    )
    run.add_argument("--out", type=Path, help="default out/06-search/<model>, or out/06-search/no-detector for --model none")

    i = sub.add_parser("index", parents=[run], help="chunk, blur, caption and index a dataset, or add OISS store days")
    i.add_argument("source", choices=["smartspaces", "intel", "records"])
    i.add_argument("folders", nargs="*", help="for records: folders of OISS store days, such as another exercise's oiss/")
    i.add_argument("--scene", default="scene_072", help="SmartSpaces scene (default scene_072, a retail scene)")
    i.add_argument("--cameras", nargs="*", help="SmartSpaces cameras, such as camera_0650 (default: all fetched)")
    i.add_argument("--limit", type=int, help="Intel: index only the first N clips")
    i.add_argument("--minutes", type=float, help="index only the first N minutes of each video")
    i.add_argument("--seconds", type=float, default=60.0, help="chunk length (default 60)")
    i.add_argument("--keyframes", type=int, default=4, help="frames sent to the VLM per chunk (default 4)")
    i.add_argument("--captioner", choices=["nvidia", "none"], default="nvidia")
    i.add_argument("--embedder", choices=["nvidia", "hashing"], default="nvidia")
    i.add_argument("--provider", type=provider_arg, default="cpu", help=f"ONNX Runtime provider for the detector: {PROVIDER_HELP}")
    i.add_argument("--no-h264", action="store_true", help="keep OpenCV's mp4v clips instead of re-encoding with ffmpeg")
    i.set_defaults(fn=cmd_index)

    s = sub.add_parser("search", parents=[run], help="search the index from the terminal")
    s.add_argument("question")
    s.add_argument("--role", default="store_manager")
    s.add_argument("--start"), s.add_argument("--end"), s.add_argument("--store"), s.add_argument("--camera")
    s.add_argument("--order", choices=["relevance", "people", "time"], default="relevance")
    s.add_argument("--limit", type=int, default=5)
    s.set_defaults(fn=cmd_search)

    q = sub.add_parser("ask", parents=[run], help="answer a question with Nemotron through the MCP server")
    q.add_argument("question")
    q.add_argument("--role", default="store_manager")
    q.add_argument("--rounds", type=int, default=6)
    q.set_defaults(fn=cmd_ask)

    sc = sub.add_parser("score", parents=[run], help="score search and captions against the Intel descriptions")
    sc.add_argument("-k", type=int, default=5)
    sc.set_defaults(fn=cmd_score)

    sv = sub.add_parser("serve", parents=[run], help="run the MCP server on stdio")
    sv.add_argument("--role", default="store_manager")
    sv.set_defaults(fn=cmd_serve)

    ii = sub.add_parser("inspect-intel", help="show the Intel annotation file's shape and a few descriptions")
    ii.add_argument("-n", type=int, default=5)
    ii.set_defaults(fn=cmd_inspect_intel)

    a = p.parse_args(argv)
    try:
        return a.fn(a)
    except nvidia.MissingKey as e:
        raise SystemExit(f"error: {e}") from None


if __name__ == "__main__":
    sys.exit(main())
