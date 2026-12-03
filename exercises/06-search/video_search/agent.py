"""Answer a question with NVIDIA Nemotron, using the MCP server's tools.

    uv run python -m video_search ask "When was the most crowded minute?"

The agent starts the MCP server as a subprocess and talks to it over stdio, exactly as any other
MCP client would, so this also tests the server end to end. Nemotron 3 Ultra on build.nvidia.com
picks the tools and writes the answer. Every id the answer cites is checked against what the
tools returned, and any id they never returned is flagged rather than trusted.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from mcp import Client, StdioServerParameters
from mcp.client.stdio import get_default_environment

from . import nvidia

SYSTEM = """You answer questions from a store operations team about its camera video and its OISS records.
Use the tools: describe_index first, then search_video for what happens on video and records_at for the store's records.
For "when was it busiest" questions, call search_video with order "people", and records_at with types ["ZoneMetric"] if the store has them.
Give times in the store's local time. Cite every clip as [evidenceId] and every record as [record id], using only ids the tools returned.
Say plainly when the tools found nothing that answers the question.
Shopper video is restricted: never describe what a shopper looks like, and never suggest acting toward a shopper. Keep the answer under 120 words."""

_ID = re.compile(r"\[([A-Za-z0-9][A-Za-z0-9._:-]{2,127})\]")


@dataclass
class Answer:
    text: str
    cited: list[str]
    unknown: list[str]  # cited ids the tools never returned
    calls: list[dict[str, Any]] = field(default_factory=list)


def _tool_schema(tool) -> dict[str, Any]:
    schema = getattr(tool, "input_schema", None) or getattr(tool, "inputSchema", None) or {"type": "object", "properties": {}}
    return {"type": "function", "function": {"name": tool.name, "description": tool.description or "", "parameters": schema}}


def _ids_in(value: Any, found: set[str]) -> None:
    if isinstance(value, dict):
        for k, v in value.items():
            if k in ("evidenceId", "id") and isinstance(v, str):
                found.add(v)
            _ids_in(v, found)
    elif isinstance(value, list):
        for v in value:
            _ids_in(v, found)


def _text_of(result) -> str:
    return "\n".join(getattr(c, "text", "") for c in result.content)


def server_params(index: Path, role: str) -> StdioServerParameters:
    """The MCP server as a subprocess. The SDK passes it only a few safe variables such as HOME and
    PATH, so the NVIDIA_ settings its search tool embeds questions with are passed on as well."""
    env = get_default_environment() | {k: v for k, v in os.environ.items() if k.startswith("NVIDIA_")}
    return StdioServerParameters(command=sys.executable, args=["-m", "video_search", "--index", str(index), "serve", "--role", role], env=env)


async def _ask(question: str, index: Path, role: str, model: str, rounds: int) -> Answer:
    params = server_params(index, role)
    seen: set[str] = set()
    calls: list[dict[str, Any]] = []
    async with Client(params) as client:
        tools = [_tool_schema(t) for t in (await client.list_tools()).tools]
        messages: list[dict[str, Any]] = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": question}]
        for _ in range(rounds):
            reply = nvidia.post(
                "/chat/completions",
                {"model": model, "messages": messages, "tools": tools, "tool_choice": "auto", "temperature": 0.2, "max_tokens": 4096},
            )
            msg = (reply.get("choices") or [{}])[0].get("message") or {}
            tool_calls = msg.get("tool_calls") or []
            if not tool_calls:
                text = nvidia.answer_text(reply)
                cited = list(dict.fromkeys(_ID.findall(text)))
                return Answer(text, cited, [i for i in cited if i not in seen], calls)
            messages.append({"role": "assistant", "content": msg.get("content") or "", "tool_calls": tool_calls})
            for call in tool_calls:
                name = call["function"]["name"]
                try:
                    args = json.loads(call["function"].get("arguments") or "{}")
                except json.JSONDecodeError:
                    args = {}
                result = await client.call_tool(name, args)
                text = _text_of(result)
                try:
                    _ids_in(json.loads(text), seen)
                except json.JSONDecodeError:
                    pass
                calls.append({"tool": name, "arguments": args})
                messages.append({"role": "tool", "tool_call_id": call.get("id", name), "content": text[:20000]})
    return Answer("I couldn't finish within the tool-call limit.", [], [], calls)


def ask(question: str, index: Path, role: str = "store_manager", model: str = nvidia.ANSWER_MODEL, rounds: int = 6) -> Answer:
    nvidia.api_key()  # before the server starts, so a missing key is one plain error
    return asyncio.run(_ask(question, Path(index), role, model, rounds))
