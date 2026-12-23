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
# The finished report is one JSON line and embeds the evidence frames as images.
# A strong match carries many frames: one Facebook reel produced a 1.1 MB line,
# which overflowed the old 1 MB limit and turned a verified match into a failure.
MAX_REPORT_LINE_BYTES = 64 * 1024 * 1024
active = {}
slots = asyncio.Semaphore(2)
MAX_PENDING = 6
workers = set()
TTL = 86400
ANALYSIS_DEADLINE_SECONDS = 180
MAX_WORKER_SECONDS = ANALYSIS_DEADLINE_SECONDS + UPLOAD_DETECTION_SECONDS + YOUTUBE_DOWNLOAD_DEADLINE_SECONDS


class WorkerFailed(RuntimeError):
    """A worker failure whose message is safe and specific enough to show the user."""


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


async def run_queued(folder, payload):
    async with slots:
        save(folder, {"status": "processing", "stage": "Starting video verification"})
        await run(folder, payload)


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
            limit=MAX_REPORT_LINE_BYTES,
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
            try:
                async for line in proc.stdout:
                    msg = json.loads(line)
                    if "report" in msg:
                        report = msg["report"]
                    else:
                        save(folder, {"status": "processing", **msg})
            except ValueError as exc:  # asyncio reports an over-limit line as ValueError
                if isinstance(exc, json.JSONDecodeError):
                    raise
                raise WorkerFailed("The verification result was too large to return.") from exc
            exit_code = await proc.wait()
            if exit_code != 0 or report is None:
                raise WorkerFailed(
                    "The verification worker stopped before producing a result "
                    f"(exit code {exit_code}). The server log has the details."
                )
            save(folder, {"status": "complete", "report": report})
    except (OSError, ValueError, TimeoutError, RuntimeError) as exc:
        failure = exc
        if isinstance(exc, TimeoutError):
            reason = "Processing time limit exceeded"
        elif isinstance(exc, WorkerFailed):
            reason = str(exc)
        else:
            reason = "Media processing unavailable. Check the clip and benchmark installation."
        save(folder, {"status": "failed", "reason": reason})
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
    previous_query: uuid.UUID | None = Form(None),
):
    try:
        _, url = identify(url.strip())
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    if tab_capture and video is None:
        raise HTTPException(422, "Select a tab clip to compare")
    # Only resume a check when the caller already holds its private result ID.
    signature = (url, caption, caption_autofilled, original_post_date) if video is None else None
    if signature and previous_query and active.get(previous_query) == signature:
        return {"query_id": str(previous_query), "status": "processing"}
    if len(active) >= MAX_PENDING:
        raise HTTPException(429, "The verification queue is full. Please try again shortly.")
    JOBS.mkdir(exist_ok=True, parents=True)
    for d in JOBS.iterdir():
        if d.is_dir() and time.time() - d.stat().st_mtime > TTL:
            shutil.rmtree(d, ignore_errors=True)
    key = uuid.uuid4()
    folder = JOBS / str(key)
    folder.mkdir(mode=0o700)
    active[key] = signature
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
            run_queued(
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
        task.add_done_callback(lambda _: active.pop(key, None))
    except BaseException:
        active.pop(key, None)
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
        and key not in active
        and time.time() - path.stat().st_mtime > MAX_WORKER_SECONDS
    ):
        return {
            "status": "failed",
            "reason": "The verification worker stopped before finishing.",
        }
    return payload
