"""Exercise 6: chunking, blurring, Evidence, search, roles, the MCP server and the agent loop.

Everything runs on videos drawn at test time and stand-ins for PeopleNet and the hosted NVIDIA
models, so CI needs no dataset, model or API key.
"""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from lab.oiss import check
from video_search.build import build
from video_search.caption import scrub_appearance
from video_search.chunks import sha256_of, split
from video_search.embed import HashingEmbedder
from video_search.index import Index
from video_search.people import Box
from video_search.redact import Redactor
from video_search.sources import read_annotations
from video_search.stores import DATE

from search_fixture import (
    BlobDetector,
    FixedCaptioner,
    captions,
    checker_energy,
    draw_frame,
    intel_test_clips,
    make_intel,
    smartspaces_clip,
)

ROOT = Path(__file__).resolve().parents[3]


def frames_of(path: Path) -> list[np.ndarray]:
    cap = cv2.VideoCapture(str(path))
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            return frames
        frames.append(f)


# -- blurring ------------------------------------------------------------------------


def test_redactor_blurs_boxes_and_leaves_the_rest():
    frame = draw_frame([(60, 60)])
    face = (66, 48, 78, 60)
    out = Redactor().apply(frame, BlobDetector().detect(frame))
    assert checker_energy(frame, face) > 20
    assert checker_energy(out, face) < checker_energy(frame, face) / 4
    assert np.array_equal(out[:, 200:], frame[:, 200:])  # far from the shopper, untouched


def test_redactor_holds_boxes_for_missed_frames():
    r = Redactor(hold=2)
    box = Box("person", 0.9, 10, 10, 30, 60)
    assert r.update([box]) == [box]
    assert r.update([]) == [box]  # missed once: still blurred
    assert r.update([]) == [box]  # missed twice: still blurred
    assert r.update([]) == []


def test_split_refuses_real_people_without_a_detector(tmp_path):
    base = make_intel(tmp_path / "intel")
    clip = intel_test_clips(base)[0]
    with pytest.raises(ValueError, match="must be blurred"):
        next(split(clip, tmp_path / "out", lambda c, i, s: f"ev-{i}", None))


def test_split_chunks_counts_people_and_blurs(tmp_path):
    base = make_intel(tmp_path / "intel")
    clip = intel_test_clips(base)[0]  # 3 s at 10 fps, one shopper, needs blurring
    chunks = list(split(clip, tmp_path / "out", lambda c, i, s: f"ev-{i}", BlobDetector(), seconds=2, keyframes=2, h264=False))
    assert [c.frames for c in chunks] == [20, 10]
    assert chunks[0].end == chunks[1].start
    assert all(c.redacted and c.people_peak == 1 for c in chunks)
    assert all(c.sha256 == sha256_of(c.path) for c in chunks)
    assert len(chunks[0].keyframes) == 2 and chunks[0].keyframe_offsets == [0.5, 1.5]

    original = frames_of(clip.path)
    stored = frames_of(chunks[0].path)
    box = BlobDetector().detect(original[5])[1]  # the face box, frame 5
    face = (int(box.x1), int(box.y1), int(box.x2), int(box.y2))
    assert checker_energy(stored[5], face) < checker_energy(original[5], face) / 3


def test_split_on_rendered_video_counts_without_blurring(tmp_path):
    clip = smartspaces_clip(tmp_path / "ss")  # 5 s: one shopper, then three
    chunks = list(split(clip, tmp_path / "out", lambda c, i, s: f"ev-{i}", BlobDetector(), seconds=2, h264=False))
    assert [c.people_peak for c in chunks] == [1, 3, 3]
    assert not any(c.redacted for c in chunks)


# -- captions ------------------------------------------------------------------------


def test_scrub_appearance_drops_sentences_about_how_people_look():
    text, dropped = scrub_appearance("Two shoppers wait in line. A woman in a blue coat pays. The shelf is short on milk.")
    assert text == "Two shoppers wait in line. The shelf is short on milk."
    assert dropped == 1


@pytest.mark.parametrize(
    "anno",
    [
        {"a.mp4": "puts it back"},
        {"a.mp4": {"description": "puts it back"}},
        [{"video": "a.mp4", "caption": "puts it back"}],
        [{"video": "clips/a.mp4", "conversations": [{"from": "human", "value": "Describe."}, {"from": "gpt", "value": "puts it back"}]}],
    ],
)
def test_read_annotations_takes_common_shapes(tmp_path, anno):
    f = tmp_path / "clips_anno.json"
    f.write_text(json.dumps(anno))
    (name, text), = read_annotations(f)
    assert Path(name).name == "a.mp4" and text == "puts it back"


# -- building the index and the OISS days ------------------------------------------------


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("search")
    base = make_intel(tmp / "intel")
    clips = [smartspaces_clip(tmp / "ss")] + intel_test_clips(base)
    out = tmp / "out"
    index = Index(out / "index.sqlite")
    index.set_embedder(HashingEmbedder())
    captioner = FixedCaptioner(captions())
    folders = build(clips, out, index, BlobDetector(), captioner, seconds=2, keyframes=2, h264=False, log=lambda s: None)
    index.add_days(ROOT / "fixtures")  # exercise 1-5 style records: the lab-example ZoneMetrics
    return {"out": out, "index": index, "folders": folders, "captioner": captioner}


def test_an_index_keeps_one_embedder_once_it_holds_vectors(built, tmp_path):
    # A run that failed before storing any vector leaves the index free to take another embedder.
    empty = Index(tmp_path / "index.sqlite")
    empty.set_embedder(HashingEmbedder(512))
    empty.set_embedder(HashingEmbedder(256))
    assert empty.meta("embedder") == "hashing-256"
    with pytest.raises(ValueError, match="delete the file and index every source into it again"):
        built["index"].set_embedder(HashingEmbedder(256))


def test_a_chunk_without_a_caption_is_never_sent_to_the_embedder(tmp_path):
    class RejectsBlank(HashingEmbedder):
        def embed(self, texts, kind="passage"):
            assert all(t.strip() for t in texts), "blank text sent to the embedder"
            return super().embed(texts, kind)

    clips = intel_test_clips(make_intel(tmp_path / "intel"))
    silent = FixedCaptioner({clips[0].ref: ""})
    index = Index(tmp_path / "index.sqlite")
    index.set_embedder(RejectsBlank())
    build(clips, tmp_path / "out", index, BlobDetector(), silent, seconds=2, keyframes=2, h264=False, log=lambda s: None)
    rows = index.db.execute("SELECT caption, embedding FROM chunks").fetchall()
    assert any(r["caption"] == "" and r["embedding"] is None for r in rows)
    assert any(r["caption"] and r["embedding"] for r in rows)


def test_build_writes_valid_evidence_days(built):
    folders = built["folders"]
    assert sorted(folders) == ["lab-lp", "lab-smartspaces"]
    for store, folder in folders.items():
        assert folder.name == DATE
        layout = json.loads((folder / "store-layout.json").read_text())
        check(layout)
        assert layout["data"]["provenance"]["sourceKind"] == "space_planning"
        evidence = [json.loads(line) for line in (folder / "evidence.jsonl").read_text().splitlines()]
        assert evidence
        for rec in evidence:
            check(rec)
            d = rec["data"]
            media = folder / d["uri"]
            assert media.exists() and sha256_of(media) == d["sha256"]
            assert rec["oissprivacy"] == "restricted" and d["accessRoles"] == ["asset_protection", "store_manager"]
            assert d["redaction"] == ("people_blurred" if store == "lab-lp" else "none")
            assert rec["data"]["provenance"]["synthetic"] is True
            assert rec["oissversion"] == "0.3" and rec["data"]["provenance"]["sourceKind"] == "vision_model"
        if store == "lab-lp":
            assert all(r["data"]["provenance"]["model"]["name"] == "blob-test" for r in evidence)
    manifest = json.loads((folders["lab-lp"] / "manifest.json").read_text())
    assert manifest["files"]["evidence.jsonl"]["records"] == 6  # 3 clips x 2 chunks


def test_captioner_only_sees_blurred_frames_of_real_people(built):
    face_band = (0, 48, 320, 60)  # the rows where every test shopper's checkerboard face sits
    sharp = checker_energy(draw_frame([(60, 60)]), face_band)
    intel = [jpg for source, jpg in built["captioner"].seen_frames if source == "intel"]
    assert len(intel) == 9  # 2 keyframes in each 2 s chunk, 1 in each 1 s last chunk
    for jpg in intel:
        frame = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
        assert checker_energy(frame, face_band) < sharp / 3
    rows = built["index"].db.execute("SELECT caption, dropped_sentences FROM chunks WHERE source_ref = 'clip_002.mp4'").fetchall()
    assert rows and all("jacket" not in r["caption"] and r["dropped_sentences"] == 1 for r in rows)


def test_search_finds_the_put_back_clip_first(built):
    hits = built["index"].search("a shopper puts an item back on the shelf", "store_manager", store="lab-lp")["hits"]
    assert hits[0]["evidenceId"].startswith("ev-lab-lp-clip-001")
    assert hits[0]["clip"].startswith("lab-lp/2026-11-17/evidence/")


def test_search_by_people_and_time_range(built):
    index = built["index"]
    busiest = index.search("", "store_manager", store="lab-smartspaces", order="people", limit=1)["hits"][0]
    assert busiest["peoplePeak"] == 3
    early = index.search("", "store_manager", store="lab-smartspaces", order="people",
                         end="2026-11-17T09:00:01-08:00")["hits"]
    assert [h["peoplePeak"] for h in early] == [1]


def test_roles_not_in_access_roles_see_no_video(built):
    result = built["index"].search("puts an item back", "department_manager")
    assert result["hits"] == [] and "restricted" in result["notVisible"]


def test_records_at_reads_oiss_days_by_role(built):
    index = built["index"]
    at = index.records_at("agent", "lab-example", at="2026-11-17T09:20:00-08:00", zone="front-end")
    assert [r["id"] for r in at["records"]] == ["zm-front-end-0930"]
    busiest = index.records_at("agent", "lab-example", start="2026-11-17T09:00:00-08:00", end="2026-11-17T10:00:00-08:00",
                               types=["ZoneMetric"], order_by_metric="traffic", limit=1)
    assert busiest["records"][0]["id"] == "zm-front-end-1000" and busiest["truncated"]
    window = {"start": "2026-11-17T09:00:00-08:00", "end": "2026-11-17T09:00:02.5-08:00"}  # the first Intel clip
    assert index.records_at("store_manager", "lab-lp", types=["Evidence"], **window)["count"] == 2
    hidden = index.records_at("agent", "lab-lp", types=["Evidence"], **window)
    assert hidden["count"] == 0 and hidden["notVisible"]


def test_score_reports_the_intel_queries(built):
    from video_search.score import caption_check, score_search

    scores = {s.query: s for s in score_search(built["index"], k=2)}
    put_back = scores["a shopper puts an item back on the shelf"]
    assert put_back.known == 2 and put_back.hit
    check = caption_check(built["index"])
    assert check and check["matched"] > check["random"]


# -- the MCP server and the agent --------------------------------------------------------


def test_mcp_server_tools(built):
    from mcp import Client

    from video_search.server import build_server

    async def run():
        async with Client(build_server(built["index"].path, "store_manager")) as client:
            names = sorted(t.name for t in (await client.list_tools()).tools)
            found = await client.call_tool("search_video", {"question": "puts an item back on the shelf", "store": "lab-lp", "limit": 1})
            records = await client.call_tool("records_at", {"store": "lab-example", "at": "2026-11-17T09:50:00-08:00"})
            return names, json.loads(found.content[0].text), json.loads(records.content[0].text)

    names, found, records = asyncio.run(run())
    assert names == ["describe_index", "records_at", "search_video"]
    assert found["hits"][0]["evidenceId"].startswith("ev-lab-lp-clip-001")
    assert [r["id"] for r in records["records"]] == ["zm-front-end-1000"]


def test_agent_calls_tools_over_stdio_and_checks_citations(built, monkeypatch):
    """The agent loop against the real MCP server subprocess, with Nemotron replaced by a script."""
    from video_search import agent, nvidia

    monkeypatch.setenv("NVIDIA_API_KEY", "test")
    turns = []

    def fake_post(path, body, **_):
        turns.append(body)
        if len(turns) == 1:
            call = {"id": "c1", "type": "function", "function": {"name": "search_video",
                    "arguments": json.dumps({"question": "puts an item back", "store": "lab-lp", "limit": 1})}}
            return {"choices": [{"message": {"content": "", "tool_calls": [call]}}]}
        hit = json.loads(body["messages"][-1]["content"])["hits"][0]["evidenceId"]
        return {"choices": [{"message": {"content": f"<think>x</think>At 9:00 a shopper put a box back [{hit}] [ev-made-up]."}}]}

    monkeypatch.setattr(nvidia, "post", fake_post)
    answer = agent.ask("Show clips where someone put an item back", built["index"].path, role="store_manager")
    assert [c["tool"] for c in answer.calls] == ["search_video"]
    assert {t["function"]["name"] for t in turns[0]["tools"]} == {"describe_index", "records_at", "search_video"}
    assert answer.cited[0].startswith("ev-lab-lp-clip-001") and answer.unknown == ["ev-made-up"]
    assert "<think>" not in answer.text


def test_a_missing_key_reaches_the_model_as_a_tool_error(built, monkeypatch, tmp_path):
    """Without NVIDIA_API_KEY the search tool fails and says why, rather than leaving the agent waiting."""
    import shutil

    from mcp import Client

    from video_search.server import build_server

    monkeypatch.delenv("NVIDIA_API_KEY", raising=False)
    path = tmp_path / "index.sqlite"
    shutil.copy(built["index"].path, path)
    copy = Index(path)
    copy.db.execute("UPDATE meta SET value = 'nvidia/some-embedder' WHERE key = 'embedder'")
    copy.db.commit()

    async def run():
        async with Client(build_server(path, "store_manager")) as client:
            return await asyncio.wait_for(client.call_tool("search_video", {"question": "an item put back"}), 20)

    result = asyncio.run(run())
    assert result.is_error and "NVIDIA_API_KEY" in result.content[0].text


def test_the_mcp_server_gets_the_nvidia_settings_it_embeds_with(monkeypatch, tmp_path):
    from video_search import agent

    monkeypatch.setenv("NVIDIA_API_KEY", "nvapi-test")
    monkeypatch.setenv("NVIDIA_EMBED_MODEL", "nvidia/some-embedder")
    monkeypatch.setenv("UNRELATED_SECRET", "x")
    env = agent.server_params(tmp_path / "index.sqlite", "store_manager").env
    assert env["NVIDIA_API_KEY"] == "nvapi-test" and env["NVIDIA_EMBED_MODEL"] == "nvidia/some-embedder"
    assert "PATH" in env and "UNRELATED_SECRET" not in env


def test_peoplenet_wraps_the_shared_detector(monkeypatch):
    """The CLI's --model picks a lab.detectors spec; person and face boxes are kept, bags dropped,
    and boxes at the frame edge are kept too, since each one is someone to blur."""
    import lab.detectors.models as models
    from lab.detectors.boxes import Detection

    from video_search.people import PeopleNet

    made = {}

    class FakeDetector:
        def __init__(self, spec, provider):
            made["spec"], made["provider"] = spec, provider

        def infer(self, frame):
            return [
                Detection("person", 0.9, 0, 10, 40, 90),  # touches the left edge
                Detection("face", 0.8, 50, 10, 60, 20),
                Detection("bag", 0.7, 70, 50, 80, 60),
            ], 1.0

    monkeypatch.setattr(models, "Detector", FakeDetector)
    det = PeopleNet("peoplenet-transformer", "coreml")
    assert made["spec"].key == "peoplenet-transformer" and made["provider"] == "coreml"
    assert det.name == "PeopleNet Transformer v2"
    boxes = det.detect(np.zeros((100, 100, 3), np.uint8))
    assert [b.label for b in boxes] == ["person", "face"]


def test_cli_writes_under_out_06_search_model(tmp_path, monkeypatch, capsys):
    from video_search import __main__ as cli

    monkeypatch.setattr(cli, "OUT", tmp_path / "06-search")
    assert cli.main(["index", "records", str(ROOT / "fixtures"), "--model", "peoplenet-transformer"]) == 0
    folder = tmp_path / "06-search" / "peoplenet-transformer"
    assert (folder / "index.sqlite").exists()
    assert cli.main(["search", "", "--store", "lab-example", "--model", "peoplenet-transformer"]) == 0
    assert not (tmp_path / "06-search" / "peoplenet").exists()  # another model reads its own folder

    args = argparse.Namespace(out=None, model="none", index=None)
    assert cli._out(args) == tmp_path / "06-search" / "no-detector"
    args.out = tmp_path / "mine"
    assert cli._index_path(args) == tmp_path / "mine" / "index.sqlite"
