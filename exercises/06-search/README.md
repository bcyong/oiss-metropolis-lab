# Exercise 6: Video search and an MCP server

Ask plain-English questions about hours of store video and get answers that cite OISS records
and clips, the way Ask the store in the OISS demo does for records. This is NVIDIA's Video Search
and Summarization (VSS) blueprint at lab scale, on a Mac with NVIDIA's hosted models, and it puts
the search behind an MCP server so any agent can use it.

```text
store video (NVIDIA PhysicalAI-SmartSpaces retail scene; Intel Video Summarization for Retail clips)
  -> 60 s chunks
  -> every person blurred with NVIDIA PeopleNet Transformer v2 where the people are real (the Intel clips)
  -> people counted per chunk with the same detector: peak and mean (the CV metadata)
  -> a caption per chunk from a hosted NVIDIA VLM, about store conditions, never appearance
  -> an embedding per caption (NVIDIA NeMo Retriever, hosted) in SQLite
  -> each chunk written as an OISS Evidence record (restricted, 90-day retention)
  -> MCP tools: describe_index, search_video, records_at
  -> NVIDIA Nemotron 3 Ultra answers through those tools, citing Evidence and record ids
```

| VSS piece | Here |
|---|---|
| Stream chunking | `video_search/chunks.py`, fixed 60 s chunks |
| CV metadata (DeepStream with a detector) | PeopleNet Transformer v2 person counts per chunk, from the lab's shared `lab.detectors` |
| Dense captioning (VLM) | `video_search/caption.py`, Nemotron 3 Nano Omni on build.nvidia.com |
| Embeddings and vector store (NeMo Retriever, Milvus) | `video_search/embed.py` and `video_search/index.py`, NV-EmbedQA and SQLite |
| Search and Q&A agent | `video_search/server.py` (MCP) and `video_search/agent.py` (Nemotron) |

## What you'll learn

- How VSS turns video into something searchable, and why it keeps CV metadata next to captions:
  "when was it busiest?" is a count, not a caption.
- Privacy by construction: real footage is blurred before anything is stored or sent to a hosted
  model, the pipeline refuses to run on real footage without the detector, and a filter drops any
  caption sentence that describes what someone looks like.
- Serving tools over MCP, with the caller's role enforced on every tool: Evidence by its
  `accessRoles`, other records by OISS privacy class.
- Scoring retrieval against known answers rather than eyeballing it.
- Checking an agent's citations against what its tools returned.

## Data

- **PhysicalAI-SmartSpaces** (NVIDIA, CC BY 4.0): one 2024 retail scene, default `scene_072`, two of
  its cameras, about 13 minutes each at 1080p. The people are rendered, so these chunks are stored
  unblurred (`redaction: none`), and they are the long video the "busiest minute" question runs on.
  Credit NVIDIA wherever you show a frame.
- **Video Summarization for Retail** (Intel, CC BY-SA 4.0, about 180 MB): short real clips of
  shoppers, each with one human-written description. The clips are not anonymized, so every frame
  is blurred (`redaction: people_blurred`). The descriptions are never searched; they are the known
  answers the score checks search against. Anything made from the clips carries CC BY-SA and
  credit to Intel. The card asks that the data not be used to detect theft directly; this
  exercise only searches and summarizes.

RetailAction's take and put labels would make a stronger "put back" test, but its license file is
still unread, so it is left out for now.

Neither dataset has wall-clock times, so the lab puts both on its lab day, 2026-11-17, from
9:00 AM Pacific. SmartSpaces goes in store `lab-smartspaces` and the Intel clips in `lab-lp`, under
`out/search/` so they don't overwrite exercise 3's and 5's days for the same stores.

## Setup on your Mac

The detector comes from the lab's shared `lab.detectors`, the same code exercise 1 uses; this
exercise imports nothing from another exercise's folder. Use PeopleNet Transformer v2 on Core ML,
the setting exercise 1 found most accurate. Its download needs a one-time rewrite into standard
ONNX operators before Core ML can run it. From the repo root:

```sh
uv sync
uv run python -m lab.detectors.fetch peoplenet-transformer
uv run --with onnx python -m lab.detectors portable peoplenet-transformer
uv run python exercises/06-search/fetch/smartspaces.py --list
uv run python exercises/06-search/fetch/smartspaces.py --scene scene_072 --cameras 2
uv run python exercises/06-search/fetch/intel_retail.py
uv run python -m video_search inspect-intel
```

`--list` shows the 2024 scenes with their camera counts. The dataset card puts 071 to 080 in the
retail space, so pick another of those if 072 looks wrong. `inspect-intel` prints the annotation
file's shape and a few descriptions; the loader reads the common shapes, and it says so if it
can't match a clip.

The captions, embeddings and answers use NVIDIA's hosted API with the same key as the OISS site.
The free endpoints are rate limited, and nothing here uses a paid service.

```sh
export NVIDIA_API_KEY=nvapi-...
```

## Run it

Index the Intel clips first: they are short, and they have known answers.

```sh
uv run python -m video_search index intel --model peoplenet-transformer --provider coreml
uv run python -m video_search score
```

Then the SmartSpaces cameras, five minutes each to start, then in full:

```sh
uv run python -m video_search index smartspaces --scene scene_072 --model peoplenet-transformer --provider coreml --minutes 5
uv run python -m video_search index smartspaces --scene scene_072 --model peoplenet-transformer --provider coreml
```

Add any other exercise's store days, so the agent can cite their records too (exercise 1's
ZoneMetrics, for example):

```sh
uv run python -m video_search index records out/peoplenet-transformer
```

Search from the terminal, then ask the agent:

```sh
uv run python -m video_search search "a shopper puts an item back on the shelf" --store lab-lp
uv run python -m video_search search "" --store lab-smartspaces --order people
uv run python -m video_search ask "When was the most crowded minute?"
uv run python -m video_search ask "Show clips where someone put an item back"
uv run python -m video_search ask "Show clips where someone put an item back" --role department_manager
```

The last one should find nothing, since a department manager isn't in the clips' `accessRoles`.
Each answer ends with the tool calls it made, and a warning if it cites an id no tool returned.

Output, under `out/search/`:

- `lab-lp/2026-11-17/` and `lab-smartspaces/2026-11-17/`: OISS store days, with `store-layout.json`,
  `evidence.jsonl` and `evidence/<evidence id>.mp4`, the clip each Evidence record points to.
- `index.sqlite`: chunks, captions, people counts, embeddings and the indexed OISS records.
- `reports/intel-search-score.md`: precision and recall at 5 for each query with known answers,
  the hit rate, and how close the captions come to Intel's descriptions against random pairs.

Check that the days are valid OISS:

```sh
uv run oiss-validate out/search/*/2026-11-17/store-layout.json out/search/*/2026-11-17/*.jsonl
```

## Use it from Claude or any MCP client

The server speaks MCP over stdio. For Claude Code, from the repo root:

```sh
claude mcp add oiss-video-search -- uv --directory "$PWD" run python -m video_search serve --role store_manager
```

For Claude Desktop, add this to its MCP config with your checkout's path:

```json
{
  "mcpServers": {
    "oiss-video-search": {
      "command": "uv",
      "args": ["--directory", "/path/to/oiss-metropolis-lab", "run", "python", "-m", "video_search", "serve", "--role", "store_manager"]
    }
  }
}
```

The role is fixed when the server starts, as it would be by whoever runs the agent.

## Options worth trying

- `--model peoplenet`: the original PeopleNet, which is also the default when `--model` is left out.
  It's faster and needs no rewrite, but exercise 1 found it misses more people, and here a missed
  person is one left unblurred.
- `--seconds 30`: shorter chunks find moments more precisely and cost twice the captions.
- `--keyframes 8`: more frames per caption. It's slower, and some hosted models cap images per request.
- `NVIDIA_VISION_MODEL=nvidia/cosmos-reason2-8b`: VSS's own captioner, if NVIDIA serves it to your
  key (it has switched the hosted Cosmos API off for the OISS site's key).
- `--embedder hashing --captioner none`: no network at all. Search then matches only shared words,
  and without captions only people counts and times. Compare the score.

## Notes for the interview

- The search path is the one VSS ships: chunk, caption with a VLM, keep CV metadata beside it,
  embed, retrieve, and let an LLM answer with citations. Here each step is a page of Python.
- The answer cites OISS Evidence ids, so the clip an agent shows is the same evidence record a
  retailer's other systems see, with the same retention and the same access roles.
- OISS v0.2 has no record for a caption, so captions stay in the lab index. That is the spec gap
  this exercise tests; a caption or summary record would let a VSS deployment publish them.
- OISS's own MCP server is still deferred, so this is the first MCP server over OISS data.
