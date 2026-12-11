"""Resumable first-party capture transfer with HTTP validator and byte-count checks."""

import json
import re
import time
from pathlib import Path
from urllib.parse import urlsplit

import requests


def retrieve(url: str, part: Path, limit: int, deadline: float = 110):
    location = urlsplit(url)
    if (
        location.scheme != "https"
        or location.netloc != "nepalfactcheck.org"
        or not location.path.startswith("/wp-content/uploads/")
    ):
        raise ValueError("Unsupported publisher recording")
    state = part.with_suffix(".validator")
    offset = part.stat().st_size if part.exists() and state.exists() else 0
    headers = {"User-Agent": "ResurfaceResearch/1.0", "Accept-Encoding": "identity"}
    if offset:
        previous = json.loads(state.read_text())
        if previous["url"] != url:
            raise ValueError("Partial download belongs to another URL")
        headers.update({"If-Range": previous["validator"], "Range": f"bytes={offset}-"})
    start = time.monotonic()
    with requests.get(
        url, headers=headers, timeout=(7, 20), allow_redirects=False, stream=True
    ) as response:
        if response.status_code not in (200, 206):
            raise ValueError(f"Publisher HTTP {response.status_code}")
        total = int(response.headers.get("Content-Length", "0"))
        if response.status_code == 206:
            bounds = re.fullmatch(
                r"bytes (\d+)-(\d+)/(\d+)", response.headers.get("Content-Range", "")
            )
            if (
                not offset
                or not bounds
                or int(bounds[1]) != offset
                or int(bounds[2]) + 1 != int(bounds[3])
            ):
                raise ValueError("Inconsistent partial response")
            total = int(bounds[3])
        else:
            offset = 0
        if (
            total > limit
            or response.headers.get("Content-Encoding", "identity") != "identity"
        ):
            raise ValueError("Unsupported transfer size or encoding")
        validator = response.headers.get("ETag", "")
        if not validator or validator.startswith("W/"):
            validator = response.headers.get("Last-Modified")
        state.unlink(missing_ok=True)
        with part.open("ab" if offset else "wb") as output:
            if validator:
                state.write_text(json.dumps({"url": url, "validator": validator}))
            for block in response.iter_content(64 * 1024):
                if output.tell() + len(block) > limit:
                    raise ValueError("Recording exceeds transfer size limit")
                output.write(block)
                if time.monotonic() - start > deadline:
                    raise TimeoutError("Transfer paused at time limit")
        if total and part.stat().st_size != total:
            raise ValueError("Incomplete response")
    state.unlink(missing_ok=True)
