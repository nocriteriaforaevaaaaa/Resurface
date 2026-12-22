"""Public URL submission with bounded local media processing and expiring results."""

import asyncio
import json
import logging
import os
import re
import shutil
import signal
import sys
import tempfile
import time
import uuid
from datetime import date

from fastapi import APIRouter, File, Form, HTTPException, UploadFile

from src.benchmark.catalog import PRIVATE, ensure_catalog
from src.config import PROJECT_ROOT
from src.ingestion.downloader import fetch_social_metadata
from src.ingestion.social import (
    UPLOAD_DETECTION_SECONDS, YOUTUBE_DOWNLOAD_DEADLINE_SECONDS, download_deadline_seconds, identify,
)

router = APIRouter(prefix="/social", tags=["social verification"])
logger = logging.getLogger(__name__)
JOBS = PRIVATE / "jobs"
MAX_BYTES = 100 * 1024 * 1024
MAX_WORKER_STDERR_BYTES = 16 * 1024
active = set()
workers = set()
TTL = 86400
ANALYSIS_DEADLINE_SECONDS = 180
MAX_WORKER_SECONDS = ANALYSIS_DEADLINE_SECONDS + UPLOAD_DETECTION_SECONDS + YOUTUBE_DOWNLOAD_DEADLINE_SECONDS


async def _read_stderr_tail(stream):
    tail = bytearray()
    while chunk := await stream.read(4096):
        tail.extend(chunk)
        if len(tail) > MAX_WORKER_STDERR_BYTES:
            del tail[:-MAX_WORKER_STDERR_BYTES]
    return tail.decode("utf-8", errors="replace")


def _redact_urls(text):
    return re.sub(r"https?://\S+", "[URL redacted]", text)


def save(folder, payload):
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=folder, delete=False
    ) as tmp:
        json.dump(payload, tmp, ensure_ascii=False)
    os.replace(tmp.name, folder / "status.json")


async def run(folder, payload):
    proc = None
    report = None
    stderr_task = None
    failure = None
    try:
        await asyncio.to_thread(ensure_catalog)
        proc = await asyncio.create_subprocess_exec(
            sys.executable,
            "-m",
            "src.benchmark.verify",
            cwd=PROJECT_ROOT,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            start_new_session=True,
            limit=1_000_000,
        )
        stderr_task = asyncio.create_task(_read_stderr_tail(proc.stderr))
        proc.stdin.write(json.dumps(payload).encode())
        await proc.stdin.drain()
        proc.stdin.close()
        deadline = ANALYSIS_DEADLINE_SECONDS + UPLOAD_DETECTION_SECONDS
        if not payload.get("uploaded"):
            platform, _ = identify(payload["url"])
            deadline += download_deadline_seconds(platform)
        async with asyncio.timeout(deadline):
            async for line in proc.stdout:
                msg = json.loads(line)
                if "report" in msg:
                    report = msg["report"]
                else:
                    save(folder, {"status": "processing", **msg})
            exit_code = await proc.wait()
            if exit_code != 0 or report is None:
                raise ValueError("Unable to decode or process the submitted media")
            save(folder, {"status": "complete", "report": report})
    except (OSError, ValueError, TimeoutError, RuntimeError) as exc:
        failure = exc
        save(
            folder,
            {
                "status": "failed",
                "reason": "Processing time limit exceeded"
                if isinstance(exc, TimeoutError)
                else "Media processing unavailable. Check the clip and benchmark installation.",
            },
        )
    finally:
        if proc and proc.returncode is None:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            await proc.wait()
        stderr_tail = _redact_urls(await stderr_task) if stderr_task else "<empty>"
        if failure:
            logger.error(
                "Social verification worker failed: query_id=%s error_type=%s "
                "exit_code=%s stderr_tail=%s",
                folder.name,
                type(failure).__name__ if failure else "unknown",
                proc.returncode if proc else None,
                stderr_tail or "<empty>",
            )
        (folder / "clip").unlink(missing_ok=True)
        (folder / "tab-clip.mkv").unlink(missing_ok=True)
        # The worker removes its own scratch folder. This is the backstop when the
        # worker is killed at the deadline and cannot run its finally block.
        shutil.rmtree(folder / "scratch", ignore_errors=True)


@router.post("/queries", status_code=202)
async def submit(
    url: str = Form(..., max_length=2048),
    caption: str = Form("", max_length=4000),
    caption_autofilled: bool = Form(False),
    video: UploadFile | None = File(None),
    tab_capture: bool = Form(False),
    original_post_date: date | None = Form(None),
):
    try:
        _, url = identify(url.strip())
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    if tab_capture and video is None:
        raise HTTPException(422, "Select a tab clip to compare")
    if len(active) >= 2:
        raise HTTPException(429, "Two checks are running. Try again shortly.")
    JOBS.mkdir(exist_ok=True, parents=True)
    for d in JOBS.iterdir():
        if d.is_dir() and time.time() - d.stat().st_mtime > TTL:
            shutil.rmtree(d, ignore_errors=True)
    key = uuid.uuid4()
    folder = JOBS / str(key)
    folder.mkdir(mode=0o700)
    active.add(key)
    try:
        if video:
            size = 0
            with (folder / "clip").open("xb") as f:
                while chunk := await video.read(1024 * 1024):
                    size += len(chunk)
                    if size > MAX_BYTES:
                        raise HTTPException(413, "File exceeds 100 MiB")
                    f.write(chunk)
        save(folder, {"status": "queued", "stage": "Waiting for verification"})
        task = asyncio.create_task(
            run(
                folder,
                dict(
                    url=url,
                    caption=caption,
                    caption_autofilled=caption_autofilled,
                    uploaded=str(folder / "clip") if video else None,
                    tab_capture=tab_capture,
                    original_post_date=original_post_date.isoformat() if original_post_date else None,
                    scratch=str(folder / "scratch"),
                ),
            )
        )
        workers.add(task)
        task.add_done_callback(workers.discard)
        task.add_done_callback(lambda _: active.discard(key))
    except BaseException:
        active.discard(key)
        shutil.rmtree(folder, ignore_errors=True)
        raise
    return {"query_id": str(key), "status": "queued"}


@router.get("/metadata")
def social_metadata(url: str):
    """Best-effort metadata for claim autofill (no media download)."""
    try:
        return fetch_social_metadata(url.strip())
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


@router.get("/queries/{key}")
def status(key: uuid.UUID):
    path = JOBS / str(key) / "status.json"
    if not path.is_file() or time.time() - path.stat().st_mtime > TTL:
        raise HTTPException(404, "Unknown or expired check")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if (
        payload["status"] in {"queued", "processing"}
        and time.time() - path.stat().st_mtime > MAX_WORKER_SECONDS
    ):
        return {
            "status": "failed",
            "reason": "The verification worker stopped before finishing.",
        }
    return payload
