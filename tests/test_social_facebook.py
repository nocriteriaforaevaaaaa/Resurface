"""Facebook acquisition, fallback and full-repository detection tests.

The slow tests call the live Facebook extractor or the installed Postgres/FAISS
repository. They are opt-in so the default unit suite stays deterministic:

    RESURFACE_INTEGRATION=1 pytest tests/test_social_facebook.py -q
    RESURFACE_LIVE_FACEBOOK=1 pytest tests/test_social_facebook.py -q -k live
"""
from __future__ import annotations

import os
from pathlib import Path

import pytest

from src.benchmark import catalog
from src.ingestion.downloader import (
    AcquisitionError,
    _error_category,
    _metadata_fields,
    download_facebook_video,
)
from src.ingestion.social import facebook_video_id
from src.ingestion import downloader as downloader_module

DW_REEL = "https://www.facebook.com/reel/1430465065700931/"
OTHER_URL = "https://www.facebook.com/reel/424242424242424/"
FRANCE24_CLIP = Path("data/raw_videos/4eb3beae-cf58-4926-90b0-2c125aa5b727_norm.mp4")


@pytest.mark.parametrize(
    "url,expected",
    [
        ("https://www.facebook.com/reel/1430465065700931/", "1430465065700931"),
        ("https://www.facebook.com/reels/1430465065700931/", "1430465065700931"),
        ("https://www.facebook.com/watch/?v=1430465065700931", "1430465065700931"),
        ("https://www.facebook.com/dwnews/videos/1430465065700931/", "1430465065700931"),
    ],
)
def test_facebook_video_id_recognises_supported_spellings(url, expected):
    assert facebook_video_id(url) == expected


def test_share_alias_resolves_to_the_stored_canonical_post(tmp_path, monkeypatch):
    db_path = tmp_path / "catalog.sqlite3"
    with catalog.connect(db_path) as db:
        db.executescript((catalog.RELEASE / "schema.sql").read_text())
        db.execute(
            "INSERT INTO assets(id,source_url,media_status) VALUES(?,?,?)",
            ("asset", "https://www.facebook.com/reel/1430465065700931/", "documented"),
        )
        db.execute(
            "INSERT INTO posts(id,canonical_url,original_url,platform) VALUES(?,?,?,?)",
            ("post", "https://www.facebook.com/reel/1430465065700931/", "https://facebook.com/reel/1430465065700931", "Facebook"),
        )
        db.commit()
        monkeypatch.setattr(
            catalog, "resolve_share", lambda _url: "https://www.facebook.com/reel/1430465065700931/"
        )
        located = catalog.locate_post(
            db, "https://www.facebook.com/share/r/1ExampleAlias/"
        )
        assert located == "https://www.facebook.com/reel/1430465065700931/"


def test_metadata_fields_never_invent_a_publication_date():
    fields = _metadata_fields({})
    assert all(value is None for value in fields.values())
    assert fields["published"] is None


def test_precise_post_time_sets_nepal_publication_day_before_relative_claim_extraction():
    from datetime import datetime, timezone

    timestamp = datetime(2026, 10, 11, 20, tzinfo=timezone.utc).timestamp()
    fields = _metadata_fields({"timestamp": timestamp, "upload_date": "20261011"})
    assert fields["published"] == {"value": "2026-10-12", "source": "yt-dlp timestamp"}
    fields = _metadata_fields({"timestamp": "invalid", "upload_date": "20261011"})
    assert fields["published"] == {"value": "2026-10-11", "source": "yt-dlp upload_date"}


@pytest.mark.parametrize(
    "message,category",
    [
        ("ERROR: This video is only available for registered users", "login_required"),
        (
            "ERROR: [facebook] 122096955219587934: No video found. Check if this post is "
            "accessible in your browser without being logged-in. If it is not, then use "
            "--cookies-from-browser or --cookies for the authentication.",
            "login_required",
        ),
        ("ERROR: Video unavailable", "video_unavailable"),
        ("ERROR: HTTP Error 404: Not Found", "not_found"),
        ("ERROR: Unsupported URL", "unsupported_url"),
        ("ERROR: Read timed out", "timeout"),
        ("ERROR: Something else", "download_failed"),
    ],
)
def test_download_errors_are_classified_without_provider_messages(message, category):
    assert _error_category(Exception(message)) == category


def _fake_ydl(monkeypatch, body):
    import yt_dlp

    class FakeYDL:
        def __init__(self, opts):
            self.opts = opts

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def extract_info(self, url, download=True):
            return body(self.opts, url)

    monkeypatch.setattr(yt_dlp, "YoutubeDL", FakeYDL)


def test_oversized_download_is_rejected_and_partial_file_removed(tmp_path, monkeypatch):
    written = tmp_path / "1430465065700931.mp4"

    def body(opts, _url):
        written.write_bytes(b"x" * 32)
        return {
            "id": "1430465065700931",
            "ext": "mp4",
            "duration": 1,
            "requested_downloads": [{"filepath": str(written)}],
        }

    _fake_ydl(monkeypatch, body)
    with pytest.raises(AcquisitionError) as exc:
        download_facebook_video(DW_REEL, tmp_path, max_bytes=16)
    assert exc.value.category == "too_large"
    assert not written.exists()


def test_existing_cookies_file_is_passed_to_yt_dlp(tmp_path, monkeypatch):
    cookies = tmp_path / "facebook-cookies.txt"
    cookies.write_text("# Netscape HTTP Cookie File\n")
    captured = {}

    def body(opts, _url):
        captured.update(opts)
        raise AcquisitionError("download_failed")

    _fake_ydl(monkeypatch, body)
    with pytest.raises(AcquisitionError):
        download_facebook_video(DW_REEL, tmp_path, cookies_file=cookies)
    assert captured["cookiefile"] == str(cookies)


def test_missing_cookies_file_is_ignored(tmp_path, monkeypatch):
    captured = {}

    def body(opts, _url):
        captured.update(opts)
        raise AcquisitionError("download_failed")

    _fake_ydl(monkeypatch, body)
    with pytest.raises(AcquisitionError):
        download_facebook_video(
            DW_REEL, tmp_path, cookies_file=tmp_path / "absent-cookies.txt"
        )
    assert "cookiefile" not in captured


def test_download_deadline_is_enforced(tmp_path, monkeypatch):
    clock = iter([0.0, 999.0])

    def body(opts, _url):
        opts["progress_hooks"][0]({"status": "downloading", "downloaded_bytes": 1})
        return {"id": "1430465065700931", "ext": "mp4"}

    _fake_ydl(monkeypatch, body)
    monkeypatch.setattr(downloader_module.time, "monotonic", lambda: next(clock))
    with pytest.raises(AcquisitionError) as exc:
        download_facebook_video(DW_REEL, tmp_path, deadline_seconds=5)
    assert exc.value.category == "timeout"


def _offline_catalog(tmp_path, monkeypatch):
    db_path = tmp_path / "catalog.sqlite3"
    with catalog.connect(db_path) as db:
        db.executescript((catalog.RELEASE / "schema.sql").read_text())
    monkeypatch.setattr("src.benchmark.verify.connect", lambda: catalog.connect(db_path))
    monkeypatch.setattr("src.benchmark.verify.active_references", lambda db: [])
    monkeypatch.setattr("src.benchmark.verify.observed_references", lambda db, url: [])
    return db_path


@pytest.mark.parametrize("category", ["login_required", "private_video", "timeout"])
def test_unretrievable_facebook_post_compares_no_frames_and_cleans_temp(
    tmp_path, monkeypatch, category
):
    from src.benchmark import verify

    _offline_catalog(tmp_path, monkeypatch)
    job = tmp_path / "job"
    monkeypatch.setattr(verify.tempfile, "mkdtemp", lambda **_: str(job))

    def fail(*_args, **_kwargs):
        job.mkdir(parents=True, exist_ok=True)
        (job / "partial.mp4").write_bytes(b"partial")
        raise AcquisitionError(category)

    monkeypatch.setattr(verify, "download_facebook_video", fail)
    monkeypatch.setattr(
        verify,
        "metadata",
        lambda _url: {"status": "preview_only", "caption": "caption", "title": "title"},
    )
    report = verify.assess(DW_REEL)
    assert report["acquisition"] == "preview_only"
    assert report["visual_status"] == "not_compared"
    assert report["footage_identity"] == "not compared"
    assert report["frames"] == []
    assert report["reason"].startswith(
        "Video could not be retrieved; no frames were compared."
    )
    assert report["acquisition_attempt"]["category"] == category
    assert not job.exists()


def _require_repository():
    try:
        from src.db.session import SessionLocal
        from src.db.models import Video

        with SessionLocal() as db:
            if db.query(Video).count() == 0:
                pytest.skip("repository database is empty")
    except Exception as exc:  # noqa: BLE001 - environment-dependent integration test
        pytest.skip(f"repository database unavailable: {type(exc).__name__}")
    if not (Path("data/faiss_index") / "copy_index_sscd.faiss").is_file():
        pytest.skip("copy index is not installed")


@pytest.mark.skipif(
    not os.environ.get("RESURFACE_INTEGRATION"),
    reason="set RESURFACE_INTEGRATION=1 to search the installed Postgres/FAISS repository",
)
def test_known_archived_clip_under_new_url_retrieves_source_outside_pilot():
    _require_repository()
    if not FRANCE24_CLIP.is_file():
        pytest.skip("France 24 repository clip is not local")
    from src.benchmark.verify import assess

    report = assess(OTHER_URL, uploaded=str(FRANCE24_CLIP))
    assert report["acquisition"] == "authorized_upload"
    assert report["footage_identity"] == "verified footage match"
    assert report["visual_status"] == "time-aligned repository match"
    assert "9CalGDjwwEU" in report["match"]["url"]
    assert report["search_scope"]["repository_status"] == "searched"
    assert report["search_scope"]["repository_keyframes"] > 0
    # The exact submitted URL has no stored verdict, so the source came from the index.
    assert report["post_date"] is None
    assert "publication date is not available" in report["reason"]
    assert len(report["frames"]) == 2


@pytest.mark.skipif(
    not os.environ.get("RESURFACE_LIVE_FACEBOOK"),
    reason="set RESURFACE_LIVE_FACEBOOK=1 to perform a real Facebook download",
)
def test_live_reported_reel_downloads_decodes_searches_and_keeps_note_separate():
    _require_repository()
    from src.benchmark.verify import assess

    stages = []
    report = assess(DW_REEL, progress=stages.append)
    assert any(
        stage.startswith("Downloading a temporary playable copy with yt-dlp") for stage in stages
    )
    assert report["acquisition"] == "facebook_download"
    assert report["acquisition_attempt"]["status"] == "succeeded"
    assert report["acquisition_detail"]["bytes"] > 0
    assert report["post_date"] and report["post_date_source"].startswith("yt-dlp")
    assert report["post_metadata"]["description"]["source"] == "yt-dlp post description"
    assert report["preview_frame"].startswith("data:image/jpeg;base64,")
    assert report["search_scope"]["repository_status"] == "searched"
    assert report["search_scope"]["repository_keyframes"] > 0
    # The automated identity evidence must come from the repository index, not the note.
    assert report["footage_identity"] == "verified footage match"
    assert report["match"]["url"] != "https://www.youtube.com/watch?v=GJUI-8ma3ls"
    assert report["viewing_notes"]
    assert any(
        "GJUI-8ma3ls" in note["reference_url"] for note in report["viewing_notes"]
    )
    assert report["viewing_notes"][0]["method"]
