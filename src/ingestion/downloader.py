"""Semi-automatic data collection (Section 5.4 "Data Collection Procedure").

Reads config/sources.yaml, lists videos published within the collection window
(Section 1.3) from each declared channel, downloads permitted files via yt-dlp,
records public metadata, and inserts 'pending' rows into the videos table for the
preprocessing pipeline (src/preprocessing) to pick up.

This module intentionally stops at "download + record metadata": event-category
and location annotation (Sec 5.4 steps 4-5) and inclusion in the verified subset
(step 6) are manual review steps performed by the project team, not automated here.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path

import yaml
from loguru import logger
from sqlalchemy.orm import Session

from src.config import PROJECT_ROOT, settings
from src.db.models import EventCategory, ProcessingStatus, Source, Video
from src.ingestion.social import SHORT_VIDEO_SECONDS, YOUTUBE_MAX_SECONDS, identify
from src.verification.calendar_dates import NEPAL_TIME

SOURCES_CONFIG_PATH = Path(__file__).resolve().parent.parent.parent / "config" / "sources.yaml"


@dataclass
class SourceConfig:
    name: str
    platform: str
    homepage_url: str
    channel_url: str
    reliability_tier: int
    is_verified: bool
    event_categories: list[str]


def load_sources(config_path: Path = SOURCES_CONFIG_PATH) -> list[SourceConfig]:
    with open(config_path, encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    return [SourceConfig(**entry) for entry in raw.get("sources", [])]


def _sha256_of_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _get_or_create_source(db: Session, cfg: SourceConfig) -> Source:
    source = db.query(Source).filter_by(name=cfg.name).one_or_none()
    if source is None:
        source = Source(
            name=cfg.name,
            platform=cfg.platform,
            homepage_url=cfg.homepage_url,
            reliability_tier=cfg.reliability_tier,
            is_verified=cfg.is_verified,
        )
        db.add(source)
        db.flush()
        logger.info(f"Created source '{cfg.name}'")
    return source


def list_channel_videos(channel_url: str, since: datetime) -> list[dict]:
    """Return flat metadata (no download) for videos published on/after `since`."""
    import yt_dlp

    ydl_opts = {
        "extract_flat": "in_playlist",
        "quiet": True,
        "skip_download": True,
        "dateafter": since.strftime("%Y%m%d"),
    }
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(channel_url, download=False)
    entries = info.get("entries", []) if info else []
    return [e for e in entries if e]


def download_video(url: str, dest_dir: Path, max_height: int = 480) -> dict:
    """Download a single video + metadata via yt-dlp. Returns the yt-dlp info dict."""
    import yt_dlp

    dest_dir.mkdir(parents=True, exist_ok=True)
    ydl_opts = {
        "outtmpl": str(dest_dir / "%(id)s.%(ext)s"),
        # YouTube often serves video and audio as separate streams only; the old
        # "best[height<=...]" selector then picked a video-only file (no transcript possible).
        # Prefer mp4/m4a so the ffmpeg merge into mp4 always works.
        # Avoid AV1 (vcodec av01): it is also served as .mp4, but common ffmpeg builds (e.g. 4.x)
        # cannot decode it, so normalisation fails. Fall back to it only as a last resort.
        "format": (
            f"bv*[height<={max_height}][ext=mp4][vcodec!^=av01]+ba[ext=m4a]"
            f"/bv*[height<={max_height}][vcodec!^=av01]+ba"
            f"/b[height<={max_height}][vcodec!^=av01]"
            f"/bv*[height<={max_height}][ext=mp4]+ba[ext=m4a]"
            f"/bv*[height<={max_height}]+ba/b[height<={max_height}]/b"
        ),
        "merge_output_format": "mp4",
        "quiet": True,
        "noprogress": True,
        "writeinfojson": False,
    }
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=True)
    return info


class AcquisitionError(RuntimeError):
    """A bounded acquisition failed. ``category`` is safe to show to a user."""

    def __init__(self, category: str, *, retryable: bool = False):
        super().__init__(category)
        self.category = category
        self.retryable = retryable


@dataclass
class DownloadedMedia:
    """A local, probed video file plus the metadata yt-dlp returned for it."""

    path: Path
    info: dict
    size_bytes: int
    duration: float
    width: int
    height: int
    codec: str
    extractor: str
    format_id: str | None = None
    format_note: str | None = None
    has_audio: bool = False
    resolved_url: str | None = None
    canonical_id: str | None = None
    fields: dict = field(default_factory=dict)


class _QuietLogger:
    """Keep yt-dlp output (which may contain signed media URLs) out of logs."""

    def debug(self, message):
        pass

    def info(self, message):
        pass

    def warning(self, message):
        pass

    def error(self, message):
        pass


def _probe_video(path: Path) -> tuple[float, int, int, str, bool]:
    """(duration, width, height, codec, has_audio) for the first video stream."""
    try:
        raw = subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-protocol_whitelist",
                "file",
                "-format_whitelist",
                "mov,matroska,webm",
                "-show_entries",
                "stream=codec_type,codec_name,width,height:format=duration",
                "-of",
                "json",
                str(path),
            ],
            timeout=12,
            stderr=subprocess.DEVNULL,
        )
        payload = json.loads(raw)
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        raise AcquisitionError("not_decodable") from exc
    streams = payload.get("streams") or []
    video = next((s for s in streams if s.get("codec_type") == "video"), None)
    if not video:
        raise AcquisitionError("no_video_stream")
    try:
        duration = float((payload.get("format") or {}).get("duration") or 0)
        width = int(video.get("width") or 0)
        height = int(video.get("height") or 0)
    except (TypeError, ValueError) as exc:
        raise AcquisitionError("not_decodable") from exc
    if duration <= 0 or width <= 0 or height <= 0:
        raise AcquisitionError("not_decodable")
    return (
        duration,
        width,
        height,
        str(video.get("codec_name") or "unknown"),
        any(s.get("codec_type") == "audio" for s in streams),
    )


def _error_category(exc: Exception) -> str:
    """Classify without echoing provider messages that may contain signed URLs."""
    text = str(exc).lower()
    if "timeout" in text or "timed out" in text:
        return "timeout"
    if (
        "login" in text
        or "logged-in" in text
        or "logged in" in text
        or "--cookie" in text
        or "registered users" in text
        or "sign in" in text
    ):
        return "login_required"
    if "private" in text:
        return "private_video"
    if "not available" in text or "unavailable" in text or "removed" in text:
        return "video_unavailable"
    if "404" in text or "not found" in text:
        return "not_found"
    if "unsupported url" in text:
        return "unsupported_url"
    if "max-filesize" in text or "file is larger" in text:
        return "too_large"
    return "download_failed"


def _verify_decoded_frame(path: Path) -> None:
    """Decode one frame; a probe-only success must not become a visual verdict."""
    try:
        data = subprocess.check_output(
            [
                "ffmpeg", "-v", "error", "-nostdin",
                "-protocol_whitelist", "file",
                "-format_whitelist", "mov,matroska,webm",
                "-ss", "0.5", "-i", str(path), "-an", "-sn", "-dn",
                "-frames:v", "1", "-f", "rawvideo", "pipe:1",
            ],
            timeout=12, stderr=subprocess.DEVNULL,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise AcquisitionError("not_decodable") from exc
    if not data:
        raise AcquisitionError("not_decodable")


def download_social_video(
    url: str,
    dest_dir: Path,
    *,
    max_bytes: int = 100 * 1024 * 1024,
    max_duration: float | None = None,
    max_height: int = 720,
    deadline_seconds: float = 120,
    allowed_platforms: tuple[str, ...] = ("Facebook", "TikTok", "YouTube", "X"),
    cookies_file: str | Path | None = None,
) -> DownloadedMedia:
    """Download one public Facebook/TikTok/YouTube/X video with bounded yt-dlp options.

    The caller owns ``dest_dir`` and must remove it afterwards. No shell is used and the
    submitted URL is re-validated against the provider allowlist before any network I/O.
    Signed media URLs are never logged or returned. Provider redirects (including TikTok
    ``vm.tiktok.com``/``vt.tiktok.com`` share aliases) are resolved by yt-dlp itself; the
    submitted and canonical IDs are recorded on the result.
    """
    import yt_dlp

    platform, submitted = identify(url)
    if platform not in allowed_platforms:
        raise AcquisitionError("unsupported_url")
    if max_duration is None:
        max_duration = YOUTUBE_MAX_SECONDS if platform == "YouTube" else SHORT_VIDEO_SECONDS

    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()

    def check_limits(info, *, incomplete=False):
        if info.get("_type") in {"playlist", "multi_video"}:
            return "Playlists are not supported"
        duration = info.get("duration")
        if duration and float(duration) > max_duration:
            return f"Video exceeds the {int(max_duration)} second limit"
        return None

    def progress_hook(status):
        if time.monotonic() - started > deadline_seconds:
            raise AcquisitionError("timeout")
        if status.get("status") == "downloading" and (
            status.get("downloaded_bytes") or 0
        ) > max_bytes:
            raise AcquisitionError("too_large")

    # A progressive MP4 with audio is preferred; separate video-only DASH streams are
    # accepted because visual comparison does not require audio. AV1 is avoided when an
    # H.264 alternative exists so older ffmpeg builds can still decode the result.
    selector = (
        f"b[height<={max_height}][ext=mp4][vcodec!^=av01]"
        f"/b[height<={max_height}][vcodec!^=av01]"
        f"/bv*[height<={max_height}][vcodec!^=av01]+ba"
        f"/bv*[height<={max_height}][ext=mp4]+ba"
        f"/b[height<={max_height}]/b"
    )
    opts = {
        "ignoreconfig": True,  # never inherit a personal ~/.config/yt-dlp/config
        "noplaylist": True,
        "playlist_items": "1",
        "quiet": True,
        "no_warnings": True,
        "noprogress": True,
        "logger": _QuietLogger(),
        "socket_timeout": 15,
        "geo_bypass": False,
        "nocheckcertificate": False,
        "retries": 1,
        "fragment_retries": 1,
        "format": selector,
        "outtmpl": str(dest_dir / "%(id)s.%(ext)s"),
        "merge_output_format": "mp4",
        "max_filesize": max_bytes,
        "match_filter": check_limits,
        "progress_hooks": [progress_hook],
        "overwrites": True,
        "writeinfojson": False,
        "writethumbnail": False,
        "writeautomaticsub": False,
        "writesubtitles": False,
    }

    # Operator-supplied Netscape cookies.txt (settings.social_cookies_file, or the
    # explicit argument) for posts the provider only serves to logged-in sessions.
    # Never taken from the submitted URL or API request; a missing file is ignored.
    cookie_path = Path(cookies_file) if cookies_file is not None else None
    if cookie_path is None and settings.social_cookies_file:
        cookie_path = Path(settings.social_cookies_file).expanduser()
    if cookie_path is not None:
        cookie_path = cookie_path.expanduser()
        if not cookie_path.is_absolute():
            cookie_path = PROJECT_ROOT / cookie_path
        if cookie_path.is_file():
            opts["cookiefile"] = str(cookie_path)

    try:
        if platform == "X":
            # Do not follow external player cards into arbitrary extractors.
            opts["allowed_extractors"] = [r"Twitter$"]
        with yt_dlp.YoutubeDL(opts) as ydl:
            info = ydl.extract_info(submitted, download=True)
    except AcquisitionError:
        raise
    except yt_dlp.utils.DownloadError as exc:
        cause = exc.__cause__ or exc.__context__
        if isinstance(cause, AcquisitionError):
            raise cause
        raise AcquisitionError(_error_category(exc)) from exc
    except (OSError, ValueError) as exc:
        raise AcquisitionError(_error_category(exc)) from exc

    if not info:
        raise AcquisitionError("download_failed")
    if info.get("_type") in {"playlist", "multi_video"}:
        raise AcquisitionError("playlist_not_allowed")

    requested = info.get("requested_downloads") or []
    raw_path = requested[0].get("filepath") if requested else None
    path = Path(raw_path) if raw_path else dest_dir / f"{info.get('id')}.{info.get('ext', 'mp4')}"
    if not path.is_file():
        # max_filesize / match_filter can skip writing a file without raising.
        duration = float(info.get("duration") or 0)
        if duration > max_duration:
            raise AcquisitionError("too_long")
        raise AcquisitionError("download_failed")

    size = path.stat().st_size
    if size <= 0:
        path.unlink(missing_ok=True)
        raise AcquisitionError("download_failed")
    if size > max_bytes:
        path.unlink(missing_ok=True)
        raise AcquisitionError("too_large")

    duration, width, height, codec, has_audio = _probe_video(path)
    _verify_decoded_frame(path)
    if duration > max_duration:
        path.unlink(missing_ok=True)
        raise AcquisitionError("too_long")
    if time.monotonic() - started > deadline_seconds:
        path.unlink(missing_ok=True)
        raise AcquisitionError("timeout")

    # The extractor's own id is the stable canonical identity for alternative URL spellings.
    canonical_id = str(info.get("id") or requested[0].get("display_id") or "") or None
    resolved_url = info.get("webpage_url") or info.get("original_url")

    return DownloadedMedia(
        path=path,
        info=info,
        size_bytes=size,
        duration=duration,
        width=width,
        height=height,
        codec=codec,
        extractor=str(info.get("extractor_key") or info.get("extractor") or platform),
        format_id=info.get("format_id"),
        format_note=info.get("format_note"),
        has_audio=has_audio,
        resolved_url=resolved_url,
        canonical_id=canonical_id,
        fields=_metadata_fields(info),
    )


def download_facebook_video(url: str, dest_dir: Path, **kwargs) -> DownloadedMedia:
    """Backward-compatible Facebook-only entry point (existing callers/tests)."""
    return download_social_video(url, dest_dir, allowed_platforms=("Facebook",), **kwargs)


def _metadata_fields(info: dict) -> dict:
    """Field-level provenance. Missing values stay missing; no timestamps are invented."""

    def field(value, source):
        return {"value": value, "source": source} if value else None

    published = None
    source = "yt-dlp timestamp"
    if info.get("timestamp") is not None:
        try:
            published = datetime.fromtimestamp(float(info["timestamp"]), tz=NEPAL_TIME).date().isoformat()
        except (TypeError, ValueError, OSError, OverflowError):
            pass
    if not published and info.get("upload_date"):
        source = "yt-dlp upload_date"
        try:
            published = datetime.strptime(str(info["upload_date"]), "%Y%m%d").date().isoformat()
        except ValueError:
            pass

    return {
        "title": field(info.get("title"), "yt-dlp title"),
        "description": field(info.get("description"), "yt-dlp post description"),
        "publisher": field(
            info.get("uploader") or info.get("channel") or info.get("creator"),
            "yt-dlp uploader",
        ),
        "post_url": field(
            info.get("webpage_url") or info.get("original_url"), "yt-dlp webpage_url"
        ),
        "published": field(published, source),
    }




def fetch_social_metadata(url: str) -> dict:
    """Fetch public post metadata without downloading media (best effort)."""
    platform, canonical = identify(url)
    if platform not in {"Facebook", "TikTok", "YouTube", "X"}:
        raise AcquisitionError("unsupported_url")
    import yt_dlp

    opts = {
        "ignoreconfig": True,
        "quiet": True,
        "no_warnings": True,
        "skip_download": True,
        "noplaylist": True,
        "playlist_items": "1",
        "socket_timeout": 10,
        "logger": _QuietLogger(),
        "extract_flat": False,
    }
    try:
        if platform == "X":
            # Do not follow external player cards into arbitrary extractors.
            opts["allowed_extractors"] = [r"Twitter$"]
        with yt_dlp.YoutubeDL(opts) as ydl:
            info = ydl.extract_info(canonical, download=False)
    except Exception as exc:
        return {"status": "metadata_unavailable", "platform": platform, "canonical_url": canonical, "error_type": type(exc).__name__}

    if not info or info.get("_type") in {"playlist", "multi_video"}:
        return {"status": "metadata_unavailable", "platform": platform, "canonical_url": canonical}

    fields = _metadata_fields(info)
    claim = (fields.get("description") or {}).get("value") or ""
    return {
        "status": "ok",
        "platform": platform,
        "canonical_url": canonical,
        "claim_text": " ".join(str(claim).split())[:4000],
        "post_date": (fields.get("published") or {}).get("value"),
        "publisher": (fields.get("publisher") or {}).get("value"),
        "title": (fields.get("title") or {}).get("value"),
    }
def _download_and_record(
    db: Session,
    source: Source,
    video_url: str,
    event_category: EventCategory = EventCategory.other,
    is_verified_subset: bool = False,
) -> Video | None:
    """Shared download + dedup + insert logic (Sec 5.4 steps 1-3) for one video URL."""
    exists = db.query(Video).filter_by(source_url=video_url).one_or_none()
    if exists:
        logger.info(f"Already recorded, skipping: {video_url}")
        return None  # Sec 5.4 step 2: duplicate URL skip

    try:
        info = download_video(video_url, settings.raw_videos_dir)
    except Exception as exc:
        logger.error(f"Download failed for {video_url}: {exc}")
        return None

    file_path = settings.raw_videos_dir / f"{info['id']}.{info.get('ext', 'mp4')}"
    if not file_path.exists():
        logger.error(f"Expected downloaded file not found: {file_path}")
        return None

    checksum = _sha256_of_file(file_path)
    duplicate = db.query(Video).filter_by(checksum_sha256=checksum).one_or_none()
    if duplicate:
        logger.info(f"Exact duplicate file, removing: {file_path}")
        file_path.unlink(missing_ok=True)
        return None

    upload_date = info.get("upload_date")  # 'YYYYMMDD'
    if upload_date:
        publication_ts = datetime.strptime(upload_date, "%Y%m%d").replace(tzinfo=timezone.utc)
    elif info.get("timestamp"):
        try:
            publication_ts = datetime.fromtimestamp(float(info["timestamp"]), tz=timezone.utc)
        except (TypeError, ValueError, OSError):
            publication_ts = None
    else:
        publication_ts = None
    if publication_ts is None:
        # Never substitute ingestion time for a missing provider publication date:
        # downstream chronology checks would invent an "already public by" date.
        logger.warning(f"No provider publication date for {video_url}; not recording undated video")
        return None

    video = Video(
        source_id=source.source_id,
        source_url=video_url,
        publication_ts=publication_ts,
        title=info.get("title"),
        caption=info.get("description"),
        event_category=event_category,
        duration_seconds=info.get("duration"),
        video_format=f"{info.get('ext', 'mp4')}",
        raw_file_path=str(file_path),
        checksum_sha256=checksum,
        status=ProcessingStatus.pending,
        is_verified_subset=is_verified_subset,
    )
    db.add(video)
    db.commit()
    logger.success(f"Recorded video {video.video_id} ({video.title!r})")
    return video


def collect_from_sources(
    db: Session, config_path: Path = SOURCES_CONFIG_PATH, max_videos: int | None = None
) -> list[Video]:
    """Entry point used by scripts/collect_dataset.py: crawls each configured channel's
    full upload history within the collection window (Sec 1.3)."""
    since = datetime.now(timezone.utc) - timedelta(days=365 * settings.collection_window_years)
    created: list[Video] = []

    for cfg in load_sources(config_path):
        if "REPLACE_ME" in cfg.channel_url or "REPLACE_WITH" in cfg.name:
            logger.warning(f"Skipping placeholder source entry: {cfg.name}")
            continue

        source = _get_or_create_source(db, cfg)
        db.commit()

        logger.info(f"Listing videos for '{cfg.name}' since {since.date()}")
        try:
            entries = list_channel_videos(cfg.channel_url, since)
        except Exception as exc:  # network/yt-dlp errors shouldn't abort the whole run
            logger.error(f"Failed to list videos for {cfg.channel_url}: {exc}")
            continue

        for entry in entries:
            if max_videos is not None and len(created) >= max_videos:
                return created
            video_url = entry.get("url") or entry.get("webpage_url")
            if not video_url:
                continue
            video = _download_and_record(db, source, video_url)
            if video is not None:
                created.append(video)

    return created


@dataclass
class SeedVideo:
    source_name: str
    video_url: str
    event_category: EventCategory


def collect_specific_videos(
    db: Session, seeds: list[SeedVideo], config_path: Path = SOURCES_CONFIG_PATH
) -> list[Video]:
    """Downloads an explicit, pre-vetted list of video URLs rather than crawling whole
    channel histories -- used for small targeted/seed collection runs
    (see scripts/collect_seed_videos.py) where the relevant videos are already known.
    """
    sources_by_name = {cfg.name: cfg for cfg in load_sources(config_path)}
    created: list[Video] = []

    for seed in seeds:
        cfg = sources_by_name.get(seed.source_name)
        if cfg is None:
            logger.error(f"No source config named '{seed.source_name}' in {config_path}")
            continue
        source = _get_or_create_source(db, cfg)
        db.commit()

        video = _download_and_record(
            db, source, seed.video_url, event_category=seed.event_category, is_verified_subset=True
        )
        if video is not None:
            created.append(video)

    return created
