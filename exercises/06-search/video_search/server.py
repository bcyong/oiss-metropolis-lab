"""An MCP server over the search index, so any agent can search store video and read OISS records.

    uv run python -m video_search serve --model peoplenet-transformer --role store_manager

Tools:
  describe_index  what video and records are indexed, and what this role may see
  search_video    a question and an optional time range in; Evidence ids, times, captions and
                  people counts out, best match first (or busiest first with order=people)
  records_at      a store, a zone and a time (or range) in; the OISS records then out

It speaks MCP over stdio, so Claude Desktop, Claude Code or any MCP client can launch it. The
role is set when the server starts, as it would be by the identity of whoever runs the agent,
and every tool filters by it: Evidence by its accessRoles, other records by privacy class.
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Any

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from pydantic import Field

from . import nvidia
from .index import Index

INSTRUCTIONS = """Searches a store's camera video and reads its OISS records.
Times are ISO 8601 with the store's UTC offset, such as 2026-11-17T09:30:00-08:00. Call describe_index first to see the stores, cameras and time span.
Cite every clip by its evidenceId and every record by its id. Shopper video is restricted: never describe what a shopper looks like, and never suggest acting toward a shopper."""


def build_server(index_path: Path | str, role: str) -> MCPServer:
    index = Index(index_path)
    server = MCPServer("oiss-video-search", instructions=INSTRUCTIONS)

    @server.tool()
    def describe_index() -> dict[str, Any]:
        """The stores, cameras and time span of the indexed video, the OISS record types held for each store, and the caller's role."""
        return index.summary(role)

    @server.tool()
    def search_video(
        question: Annotated[str, Field(description="What to look for, in plain words, such as 'a shopper puts an item back on the shelf'")],
        start: Annotated[str | None, Field(description="Only chunks ending after this time (ISO 8601 with offset)")] = None,
        end: Annotated[str | None, Field(description="Only chunks starting before this time (ISO 8601 with offset)")] = None,
        store: Annotated[str | None, Field(description="Store id, such as lab-smartspaces")] = None,
        camera: Annotated[str | None, Field(description="Camera id, such as cam-0650")] = None,
        order: Annotated[str, Field(description="relevance (default), people for the busiest chunks first, or time for the latest first")] = "relevance",
        limit: Annotated[int, Field(description="How many chunks to return, 1 to 50")] = 5,
    ) -> dict[str, Any]:
        """Find video chunks (Evidence) by what happens in them. Each hit has its evidenceId, store, camera, start and end, a caption, and the peak and mean people count."""
        try:
            return index.search(question, role, start=start, end=end, store=store, camera=camera, order=order, limit=limit)
        except nvidia.MissingKey as e:
            raise ToolError(str(e)) from None  # a ToolError's message reaches the model; other errors' don't

    @server.tool()
    def records_at(
        store: Annotated[str, Field(description="Store id")],
        at: Annotated[str | None, Field(description="A moment (ISO 8601 with offset): records whose window covers it")] = None,
        start: Annotated[str | None, Field(description="With end: records whose window overlaps this range")] = None,
        end: Annotated[str | None, Field(description="With start: the end of the range")] = None,
        zone: Annotated[str | None, Field(description="Zone id from the store layout")] = None,
        types: Annotated[list[str] | None, Field(description="OISS record types, such as ZoneMetric, Incident, Evidence")] = None,
        order_by_metric: Annotated[str | None, Field(description="For ZoneMetric: sort by this metric, highest first, such as traffic")] = None,
        limit: Annotated[int, Field(description="How many records to return, 1 to 200")] = 20,
    ) -> dict[str, Any]:
        """The OISS records for a store and zone at a time or over a range: ZoneMetric, ShelfObservation, ShopperPath, Incident, Evidence and Task, as this role may read them."""
        return index.records_at(role, store, at=at, start=start, end=end, zone=zone, types=types, order_by_metric=order_by_metric, limit=limit)

    return server


def serve(index_path: Path | str, role: str) -> None:
    build_server(index_path, role).run("stdio")
