"""Google Drive archival via rclone (Section 5.9 "local or object storage").

Design: every local path under settings.data_dir has a deterministic remote
counterpart (same relative path, under the configured rclone remote/root). Postgres
rows keep storing the *local* path as before -- nothing else in the codebase needs to
know a file might live on Drive. Two operations bridge the gap:

  archive(path)      Uploads a file or directory to Drive, verifies the upload, then
                      deletes the local copy. Called automatically after a video
                      finishes processing (src/preprocessing/pipeline.py).

  ensure_local(path)  Guarantees `path` exists locally, transparently pulling it back
                      down from Drive first if it was archived. Called at the top of
                      every low-level function that opens a video/audio/image file
                      (ffmpeg_utils, keyframes, phash, openclip_embed, whisper_asr,
                      ocr), so reprocessing or serving an already-archived video "just
                      works" without callers needing to think about where the bytes
                      currently live.

Two more operations exist for the FAISS index specifically -- unlike video media, it
isn't "process once, archive forever": every teammate's pipeline run both reads and
appends to it, so it needs to stay in sync rather than living solely on Drive.

  push(path)          Uploads but does NOT delete the local copy (archive() with
                       delete_local=False). Called after saving the FAISS index.

  pull(path)          Unconditionally overwrites the local copy with Drive's current
                       version (unlike ensure_local(), which only fetches when the
                       local file is missing). Called before loading the FAISS index,
                       so a teammate always searches against everyone's latest vectors.

CAVEAT: this pull-then-push pattern is last-write-wins, not a real distributed lock.
If two teammates run the collection pipeline at the exact same time, the second push
can silently overwrite the first's additions. For a small team, the practical fix is
operational, not technical: don't run scripts/build_repository_index.py concurrently
-- see README "Team setup".

Requires `rclone config` to have been run once, interactively, to authorise a remote
named settings.rclone_remote (default "gdrive") against the user's Google account --
see README "Remote storage" for the walkthrough. That OAuth consent step cannot be
scripted; everything else here is fully automatic.
"""
from __future__ import annotations

import time
from contextlib import contextmanager
from contextvars import ContextVar

import shutil
import subprocess
from functools import lru_cache
from pathlib import Path

from loguru import logger

from src.config import settings


# One cumulative download allowance per interactive check, isolated across requests.
_remaining = ContextVar("drive_seconds_remaining", default=None)


@contextmanager
def interactive_reads(seconds=15):
    token = _remaining.set(seconds)
    try:
        yield
    finally:
        _remaining.reset(token)


class RemoteStorageError(RuntimeError):
    pass


def _remote_target(local_path: Path) -> str:
    rel = local_path.resolve().relative_to(settings.data_dir.resolve())
    # rclone_remote_root is "" for teammates whose remote's root_folder_id already
    # points directly at the shared Drive folder (see README "Team setup") -- avoid
    # emitting a stray leading slash in that case.
    prefix = f"{settings.rclone_remote_root}/" if settings.rclone_remote_root else ""
    return f"{settings.rclone_remote}:{prefix}{rel.as_posix()}"


@lru_cache(maxsize=1)
def is_configured() -> bool:
    """True if rclone is installed and the configured remote has been authorised."""
    try:
        result = subprocess.run(["rclone", "listremotes"], capture_output=True, text=True, timeout=10)
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return False
    return f"{settings.rclone_remote}:" in result.stdout


def archive(local_path: Path, delete_local: bool = True) -> str | None:
    """Uploads local_path (file or directory) to Drive and, once verified, deletes the
    local copy. Returns the remote target path, or None if archiving was skipped
    (remote storage disabled, not configured, or the path doesn't exist).
    """
    if not settings.use_remote_storage:
        return None
    if not local_path.exists():
        return None
    if not is_configured():
        logger.warning(
            f"Remote storage enabled but rclone remote '{settings.rclone_remote}' is not "
            f"configured -- leaving {local_path} on local disk. Run `rclone config` (see README)."
        )
        return None

    remote = _remote_target(local_path)
    try:
        subprocess.run(
            ["rclone", "copyto", str(local_path), remote, "--checksum"],
            check=True, capture_output=True, text=True, timeout=1800,
        )
        verify = subprocess.run(
            ["rclone", "lsf", "-R", remote], capture_output=True, text=True, timeout=60
        )
    except subprocess.CalledProcessError as exc:
        raise RemoteStorageError(f"rclone upload failed for {local_path}: {exc.stderr}") from exc
    if verify.returncode != 0 or not verify.stdout.strip():
        raise RemoteStorageError(f"Upload verification failed for {local_path} -> {remote}")

    if delete_local:
        if local_path.is_dir():
            shutil.rmtree(local_path)
        else:
            local_path.unlink()
        logger.info(f"Archived to Drive and freed local disk: {local_path} -> {remote}")
    return remote


def ensure_local(local_path: Path) -> Path:
    """Guarantees local_path exists on disk, fetching it from Drive first if it was
    archived. No-op (returns immediately) if the path is already present locally or
    remote storage is disabled/unconfigured -- callers should treat a still-missing
    path after this call as a genuine error, not a storage-location problem.
    """
    if local_path.exists() or not settings.use_remote_storage or not is_configured():
        return local_path

    remaining = _remaining.get()
    if remaining is not None and remaining <= 0:
        return local_path
    started = time.monotonic()
    remote = _remote_target(local_path)
    local_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        subprocess.run(
            ["rclone", "copyto", remote, str(local_path)],
            check=True, capture_output=True, text=True, timeout=1800 if remaining is None else remaining,
        )
    except subprocess.TimeoutExpired:
        if remaining is None:
            raise
        logger.warning("Drive download budget exhausted for {}", local_path.name)
        return local_path
    except subprocess.CalledProcessError as exc:
        raise RemoteStorageError(f"Failed to fetch {local_path} from Drive ({remote}): {exc.stderr}") from exc

    finally:
        if remaining is not None:
            _remaining.set(max(0, remaining - (time.monotonic() - started)))

    if not local_path.exists():
        raise RemoteStorageError(f"rclone reported success but {local_path} is still missing")
    logger.info(f"Fetched from Drive: {remote} -> {local_path}")
    return local_path


def push(local_path: Path) -> str | None:
    """Uploads local_path to Drive, keeping the local copy -- for shared artefacts
    (the FAISS index) that stay in active local use, unlike archive()'s media files."""
    return archive(local_path, delete_local=False)


def pull(local_path: Path, *, tolerate_failure: bool = False) -> Path:
    """Unconditionally overwrites local_path with Drive's current copy, so a stale
    local version can't shadow a teammate's more recent push. No-op if remote storage
    is disabled/unconfigured, or if nothing has been pushed to Drive yet (e.g. the very
    first run, before any teammate has a FAISS index to share).

    ``tolerate_failure=True`` is for READ-ONLY callers (answering a query, evaluation): if Drive is
    slow or unreachable, log a warning and keep using the existing local copy instead of failing.
    Never use it before a write (index build): pushing a stale local copy would overwrite teammates'
    vectors on Drive."""
    if tolerate_failure and _remaining.get() is not None:
        return ensure_local(local_path)
    if not settings.use_remote_storage or not is_configured():
        return local_path

    remote = _remote_target(local_path)
    try:
        check = subprocess.run(["rclone", "lsf", remote], capture_output=True, text=True, timeout=30)
    except subprocess.TimeoutExpired:
        if tolerate_failure and local_path.exists():
            logger.warning(f"Drive check timed out for {remote}; using the existing local {local_path.name}")
            return local_path
        raise
    if check.returncode != 0 or not check.stdout.strip():
        return local_path  # nothing on Drive yet

    local_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        subprocess.run(
            ["rclone", "copyto", remote, str(local_path)],
            check=True, capture_output=True, text=True, timeout=1800,
        )
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
        if tolerate_failure and local_path.exists():
            logger.warning(f"Could not pull {remote} ({type(exc).__name__}); using the existing local copy")
            return local_path
        if isinstance(exc, subprocess.TimeoutExpired):
            raise
        raise RemoteStorageError(f"Failed to pull {local_path} from Drive ({remote}): {exc.stderr}") from exc
    logger.info(f"Pulled latest from Drive: {remote} -> {local_path}")
    return local_path
