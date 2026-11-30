"""A small client for NVIDIA's hosted vision APIs on build.nvidia.com.

The vision endpoints (NV Grounding DINO, Retail Object Detection) don't take media in the
request body. The media goes up first through NVIDIA Cloud Functions' asset service:

  1. POST https://api.nvcf.nvidia.com/v2/nvcf/assets with a content type and description;
     the answer gives an uploadUrl and an assetId
  2. PUT the bytes to the uploadUrl
  3. POST the request to the model with the asset id in NVCF-INPUT-ASSET-REFERENCES and
     NVCF-FUNCTION-ASSET-IDS
  4. a 202 means pending: poll https://api.nvcf.nvidia.com/v2/nvcf/pexec/status/<NVCF-REQID>
     until it answers 200

A 200 answer is a zip archive of results. Its contents aren't documented, so callers keep
the raw zip (see cache) and parse it separately.

Needs NVIDIA_API_KEY in the environment (an API key from build.nvidia.com). The transport
is urllib with certifi's root certificates (lab.net), and tests swap it for a fake one.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Mapping

from lab.net import urlopen

ASSETS = "https://api.nvcf.nvidia.com/v2/nvcf/assets"
STATUS = "https://api.nvcf.nvidia.com/v2/nvcf/pexec/status/"


@dataclass
class Response:
    status: int
    headers: Mapping[str, str]
    body: bytes

    def header(self, name: str) -> str | None:
        for k, v in self.headers.items():
            if k.lower() == name.lower():
                return v
        return None


Transport = Callable[[str, str, Mapping[str, str], bytes | None], Response]


def urllib_transport(method: str, url: str, headers: Mapping[str, str], body: bytes | None) -> Response:
    req = urllib.request.Request(url, data=body, headers=dict(headers), method=method)
    try:
        with urlopen(req, timeout=120) as r:
            return Response(r.status, dict(r.headers), r.read())
    except urllib.error.HTTPError as e:
        return Response(e.code, dict(e.headers or {}), e.read())


class NvcfError(RuntimeError):
    def __init__(self, what: str, r: Response) -> None:
        text = r.body[:400].decode("utf-8", "replace")
        super().__init__(f"{what}: HTTP {r.status} {text}")
        self.status = r.status


class Client:
    def __init__(
        self,
        api_key: str | None = None,
        transport: Transport = urllib_transport,
        poll_seconds: float = 1.0,
        max_polls: int = 120,
    ) -> None:
        self.api_key = api_key or os.environ.get("NVIDIA_API_KEY", "")
        if not self.api_key:
            raise RuntimeError("Set NVIDIA_API_KEY to an API key from build.nvidia.com to use the hosted models.")
        self.transport = transport
        self.poll_seconds = poll_seconds
        self.max_polls = max_polls

    def _auth(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self.api_key}"}

    def upload(self, data: bytes, content_type: str, description: str) -> str:
        """Upload media to the asset service and return its asset id."""
        r = self.transport(
            "POST",
            ASSETS,
            {**self._auth(), "Content-Type": "application/json", "accept": "application/json"},
            json.dumps({"contentType": content_type, "description": description}).encode(),
        )
        if r.status != 200:
            raise NvcfError("asset create", r)
        asset = json.loads(r.body)
        put = self.transport(
            "PUT",
            asset["uploadUrl"],
            {"x-amz-meta-nvcf-asset-description": description, "content-type": content_type},
            data,
        )
        if put.status not in (200, 201, 204):
            raise NvcfError("asset upload", put)
        return str(asset["assetId"])

    def invoke(self, url: str, body: Mapping, asset_id: str) -> bytes:
        """Call a model with one uploaded asset; wait out a 202 and return the 200 body."""
        r = self.transport(
            "POST",
            url,
            {
                **self._auth(),
                "Content-Type": "application/json",
                "NVCF-INPUT-ASSET-REFERENCES": asset_id,
                "NVCF-FUNCTION-ASSET-IDS": asset_id,
            },
            json.dumps(body).encode(),
        )
        polls = 0
        while r.status == 202:
            req_id = r.header("NVCF-REQID")
            if not req_id or polls >= self.max_polls:
                raise NvcfError(f"{url} still pending after {polls} polls", r)
            time.sleep(self.poll_seconds)
            polls += 1
            r = self.transport("GET", STATUS + req_id, {**self._auth(), "accept": "application/json"}, None)
        if r.status != 200:
            raise NvcfError(url, r)
        return r.body


class Cache:
    """Raw API answers on disk, keyed by the request and the media, so a rerun costs nothing."""

    def __init__(self, folder: Path | str | None) -> None:
        self.folder = Path(folder) if folder else None

    @staticmethod
    def key(*parts: bytes | str) -> str:
        h = hashlib.sha256()
        for p in parts:
            h.update(p if isinstance(p, bytes) else p.encode())
            h.update(b"\0")
        return h.hexdigest()[:32]

    def get(self, key: str) -> bytes | None:
        if self.folder is None:
            return None
        p = self.folder / f"{key}.zip"
        return p.read_bytes() if p.exists() else None

    def put(self, key: str, body: bytes) -> None:
        if self.folder is not None:
            self.folder.mkdir(parents=True, exist_ok=True)
            (self.folder / f"{key}.zip").write_bytes(body)
