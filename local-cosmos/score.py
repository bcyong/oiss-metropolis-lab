#!/usr/bin/env python3
"""Score a local vision model on the OISS demo's ten second-look shelf frames.

Sends each frame in frames/ with its prompt from cases.json to an OpenAI-compatible chat endpoint
(llama.cpp's llama-server, vLLM or a NIM), reads the model's verdict the same way the demo site does,
and checks it against what the simulated shelf really held.

    python3 score.py                                  # llama-server on 127.0.0.1:8080
    python3 score.py --base-url http://127.0.0.1:8000/v1 --model nvidia/cosmos3-nano-reasoner
    python3 score.py --limit 1                        # one frame, as a smoke test

Needs only the Python standard library. Writes results/<label>.json and results/<label>.md and exits
non-zero when the model answers none of the frames or gets fewer than 7 right.
"""
import argparse
import base64
import json
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
STATUSES = ("out_of_stock", "low_stock", "in_stock")


def parse_verdict(text: str):
    """The demo's parser: the last JSON object naming a status, else one status named in words."""
    answer = re.sub(r"<think>[\s\S]*?</think>", " ", text or "")
    answer = re.sub(r"^[\s\S]*</think>", " ", answer)  # a reply whose opening <think> the template ate
    for obj in reversed(re.findall(r"\{[^{}]*\}", answer)):
        try:
            v = json.loads(obj)
        except ValueError:
            continue
        status = re.sub(r"[\s-]+", "_", str(v.get("status", "")).strip().lower())
        if status in STATUSES:
            return {"status": status, "confidence": v.get("confidence"), "reason": str(v.get("reason", ""))[:160]}
    named = {m.group(1).lower()[0] for m in re.finditer(r"\b(out[ _-]of[ _-]stock|low[ _-]on[ _-]stock|low[ _-]stock|in[ _-]stock)\b", answer, re.I)}
    if re.search(r"\bnot (in|out|low)\b", answer, re.I):
        named.add("x")
    if len(named) != 1:
        return None
    first = named.pop()
    return {"status": {"o": "out_of_stock", "l": "low_stock"}.get(first, "in_stock"), "confidence": None, "reason": "Named a status but gave no JSON."}


def ask(base_url, model, prompt, image_path, max_tokens, timeout, api_key, no_think):
    data_url = "data:image/png;base64," + base64.b64encode(image_path.read_bytes()).decode()
    body = {
        "model": model,
        "messages": [{"role": "user", "content": [{"type": "text", "text": prompt}, {"type": "image_url", "image_url": {"url": data_url}}]}],
        "temperature": 0.2,
        "top_p": 0.9,
        "max_tokens": max_tokens,
        "stream": False,
    }
    if no_think:
        body["chat_template_kwargs"] = {"enable_thinking": False}
    headers = {"content-type": "application/json"}
    if api_key:
        headers["authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(base_url.rstrip("/") + "/chat/completions", data=json.dumps(body).encode(), headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as res:
        return json.loads(res.read())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-url", default="http://127.0.0.1:8080/v1", help="OpenAI-compatible base URL")
    ap.add_argument("--model", default="cosmos3-nano", help="model name the server expects (llama-server accepts any)")
    ap.add_argument("--label", default=None, help="name for the results files, such as q4-1070ti")
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--timeout", type=int, default=600, help="seconds per frame")
    ap.add_argument("--limit", type=int, default=0, help="score only the first N frames")
    ap.add_argument("--api-key", default=None, help="only for a server that wants one")
    ap.add_argument("--no-think", action="store_true", help="ask the chat template to skip reasoning")
    args = ap.parse_args()

    cases = json.loads((HERE / "cases.json").read_text())["cases"]
    if args.limit:
        cases = cases[: args.limit]
    label = args.label or re.sub(r"[^A-Za-z0-9._-]+", "-", args.model)

    rows, right, answered = [], 0, 0
    for c in cases:
        started = time.time()
        row = {k: c[k] for k in ("id", "time", "item", "units", "capacity", "expected")}
        try:
            res = ask(args.base_url, args.model, c["prompt"], HERE / c["frame"], args.max_tokens, args.timeout, args.api_key, args.no_think)
            msg = (res.get("choices") or [{}])[0].get("message") or {}
            content = msg.get("content") or ""
            thinking = msg.get("reasoning_content") or ""
            verdict = parse_verdict(content) or parse_verdict(thinking)
            row.update(seconds=round(time.time() - started, 1), usage=res.get("usage"), timings=res.get("timings"), raw=content[-1500:], thinking_chars=len(thinking))
            if verdict:
                answered += 1
                right += verdict["status"] == c["expected"]
                row.update(verdict)
            else:
                row["status"] = "no verdict"
        except (urllib.error.URLError, TimeoutError, ValueError) as e:
            row.update(seconds=round(time.time() - started, 1), status="error", reason=str(e)[:300])
        mark = "✓" if row.get("status") == c["expected"] else "✗"
        print(f"{c['id']:>2} {c['item'][:38]:<38} {c['units']:>3}/{c['capacity']:<3} really {c['expected']:<12} said {row.get('status'):<12} {mark} {row['seconds']}s", flush=True)
        rows.append(row)

    out = HERE / "results"
    out.mkdir(exist_ok=True)
    summary = {"model": args.model, "base_url": args.base_url, "label": label, "right": right, "answered": answered, "total": len(cases), "rows": rows}
    (out / f"{label}.json").write_text(json.dumps(summary, indent=2) + "\n")
    lines = [f"Second look with {args.model}: {right} of {len(cases)} right, {answered} answered.", "", "| # | Item | Units | Really | Said | Reason | Took |", "|---|---|---|---|---|---|---|"]
    for r in rows:
        ok = "✓" if r.get("status") == r["expected"] else "✗"
        reason = str(r.get("reason", "")).replace("|", "/")
        lines.append(f"| {r['id']} | {r['item']} | {r['units']} of {r['capacity']} | {r['expected']} | {r.get('status')} {ok} | {reason} | {r['seconds']}s |")
    (out / f"{label}.md").write_text("\n".join(lines) + "\n")
    print("\n" + lines[0])
    print(f"Wrote {out / (label + '.md')} and .json")
    if answered == 0 or right < min(7, len(cases)):
        sys.exit(1)


if __name__ == "__main__":
    main()
