import json

import numpy as np

from lp_verify import vlm


def test_parse_verdicts():
    v = vlm.parse('<think>maybe {"verdict": "no"}</think> {"verdict": "yes", "confidence": 0.8, "reason": "A can goes into a backpack.", "point": {"frame": 3, "x": 0.4, "y": 0.5}}', "m", 8)
    assert v.verdict and v.confidence == 0.8 and v.point == {"frame": 2, "x": 0.4, "y": 0.5}
    assert vlm.parse('{"verdict": "maybe"}', "m", 8) is None
    assert vlm.parse("no json here", "m", 8) is None
    off_frame = vlm.parse('{"verdict": "no", "confidence": 3, "point": {"frame": 20, "x": 0.4, "y": 0.5}}', "m", 8)
    assert off_frame.point is None and off_frame.confidence == 1.0 and not off_frame.verdict


def test_parse_take_counts():
    assert vlm.parse('{"takes": 4, "confidence": 0.7, "reason": "Four cans."}', "m", 8, min_takes=3).verdict
    v = vlm.parse('{"takes": "1", "reason": "One bottle."}', "m", 8, min_takes=3)
    assert not v.verdict and v.takes == 1


def test_reason_is_cleaned_and_summary_never_describes_a_person():
    assert vlm.clean_reason("See https://x.y <b>now</b>") == "See b now b"
    assert vlm.safe_summary("A woman in a red coat takes a bottle.", "fallback") == "fallback"
    assert vlm.safe_summary("A bottle is put into a backpack.", "fallback") == "A bottle is put into a backpack."


def test_request_body_thinks_only_for_cosmos():
    body = vlm.request_body("q", ["data:image/jpeg;base64,AA=="], vlm.DEFAULT_MODEL)
    assert body["chat_template_kwargs"] == {"enable_thinking": False}
    assert body["messages"][0]["content"][1]["type"] == "image_url"
    assert "chat_template_kwargs" not in vlm.request_body("q", [], "nvidia/cosmos3-nano-reasoner")


def test_checker_caches_and_replays(tmp_path):
    calls = []

    def transport(body, key):
        calls.append(body["model"])
        return {"choices": [{"message": {"content": json.dumps({"verdict": "yes", "confidence": 0.9, "reason": "A box goes into a bag."})}}]}

    frames = [np.zeros((10, 10, 3), np.uint8)]
    live = vlm.Checker(tmp_path, mode="live", transport=transport)
    assert live.ask("q", frames).verdict and calls == [vlm.DEFAULT_MODEL]
    again = live.ask("q", frames)
    assert again.cached and len(calls) == 1
    assert vlm.Checker(tmp_path, mode="replay", transport=transport).ask("other question", frames) is None
    assert vlm.Checker(tmp_path, mode="off", transport=transport).ask("q", frames) is None
    assert vlm.Checker(tmp_path, model="x/y", mode="live", transport=transport).name == "x/y"


def test_live_calls_go_through_lab_net(monkeypatch):
    """The VLM call verifies HTTPS with certifi via lab.net, so it works with uv's Python on a Mac."""
    import io
    import json as _json

    seen = {}

    def fake_urlopen(req, timeout=60):
        seen["url"], seen["timeout"] = req.full_url, timeout
        return io.BytesIO(_json.dumps({"choices": [{"message": {"content": "{}"}}]}).encode())

    monkeypatch.setattr(vlm, "urlopen", fake_urlopen)
    out = vlm.http_transport({"model": "m", "messages": []}, "nvapi-test")
    assert seen["url"] == vlm.URL and out["choices"][0]["message"]["content"] == "{}"
