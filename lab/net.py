"""HTTPS downloads that work with the Python uv installs on a Mac.

That Python doesn't read the macOS keychain, so a plain urllib request fails with
CERTIFICATE_VERIFY_FAILED. These helpers verify servers against certifi's root
certificates instead.

    from lab.net import download, ssl_context
    download("https://example.com/file.zip", Path("data/file.zip"))
"""

from __future__ import annotations

import shutil
import ssl
import urllib.request
from functools import lru_cache
from pathlib import Path

import certifi


@lru_cache(maxsize=1)
def ssl_context() -> ssl.SSLContext:
    """An SSL context that verifies servers against certifi's root certificates."""
    return ssl.create_default_context(cafile=certifi.where())


def urlopen(url: str | urllib.request.Request, timeout: float = 60):
    """urllib.request.urlopen with certifi's root certificates."""
    return urllib.request.urlopen(url, timeout=timeout, context=ssl_context())


def download(url: str, dest: Path, timeout: float = 60) -> Path:
    """Download url to dest, writing to a temporary file first so a failed download leaves nothing."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    try:
        with urlopen(url, timeout) as r, open(part, "wb") as f:
            shutil.copyfileobj(r, f)
        part.replace(dest)
    finally:
        part.unlink(missing_ok=True)
    return dest
