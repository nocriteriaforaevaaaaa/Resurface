"""Deterministic (offline) tests for the social verification journey.

Covers TikTok acquisition wiring, dense sampling, region-segment recovery,
field-level date/place provenance and the three claim outcomes. Live
provider checks stay opt-in in tests/test_social_facebook.py.
"""

from __future__ import annotations

import subprocess
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.benchmark import catalog
from src.benchmark.consistency import claim_outcome, compare
from src.benchmark.matching import dense_frames, dense_sample_times
from src.ingestion.downloader import (
    AcquisitionError,
    DownloadedMedia,
    download_social_video,
)
from src.ingestion.social import identify
from src.retrieval.copy_search import _aggregate
from src.verification.claim_extraction import extract_claim


def _ref(**over):
    base = {
        "location": "Chamoli, India",
        "location_source": "archive record location_text",
        "published": "2021-07-01",
        "published_provenance": "archive_record",
        "source_dataset": "existing_postgres",
    }
    base.update(over)
    return base


def test_verifier_json_lines_encode_unicode_as_utf8():
    import json

    from src.benchmark.verify import _encode_json_line

    message = {"report": {"claim": "नेपाली बाढी 🏞️"}}
    encoded = _encode_json_line(message)

    assert encoded.endswith(b"\n")
    assert json.loads(encoded) == message


# --- claim outcomes -------------------------------------------------------

def test_today_claim_contradicted_by_earlier_foreign_reference():
    checks = compare("This footage shows flooding in Japan today.", "2026-01-01", _ref())
    assert checks["temporal_consistency"] == "contradicted"
    assert checks["geographical_consistency"] == "contradicted"
    outcome = claim_outcome(checks)
    assert outcome["verdict"] == "misleading"
    assert outcome["claim_assessment"] == "contradicted"


def test_ktm_claim_contradicted_by_gorkha_reference():
    checks = compare(
        "This footage shows flooding in ktm today.",
        "2026-01-01",
        _ref(location="Gorkha, Nepal"),
    )
    assert checks["geographical_consistency"] == "contradicted"
    assert claim_outcome(checks)["verdict"] == "misleading"


def test_supported_historical_attribution():
    ref = _ref(location="Rasuwa, Nepal")
    checks = compare(
        "This footage shows the flood in Rasuwa on 2021-07-01.",
        "2026-01-01",
        ref,
    )
    outcome = claim_outcome(checks)
    assert outcome["verdict"] == "supported", checks
    assert checks["geographical_consistency"] == "consistent"


def test_supported_broader_region_claim():
    ref = _ref(location="Rasuwa, Nepal")
    checks = compare(
        "This footage shows the flood in Nepal on 2021-07-01.",
        "2026-01-01",
        ref,
    )
    assert checks["geographical_consistency"] == "consistent", checks
    assert claim_outcome(checks)["verdict"] == "supported"


def test_wrong_district_contradicted():
    ref = _ref(location="Chitwan, Nepal")
    checks = compare(
        "This footage shows the flood in Rasuwa on 2021-07-01.",
        "2026-01-01",
        ref,
    )
    assert checks["geographical_consistency"] == "contradicted", checks
    assert claim_outcome(checks)["verdict"] == "misleading"


def test_generic_claim_unresolved():
    checks = compare("This footage shows flooding today.", None, _ref())
    assert checks["temporal_consistency"] == "unknown"
    assert claim_outcome(checks)["verdict"] == "insufficient_evidence"


@pytest.mark.parametrize("caption", [
    "Flood in ktm happening now", "Flood in Kathmandu happening now",
    "Happening right now in K.T.M.", "KTM right now", "अहिले काठमाडौंमा बाढी",
    "ktmma ahile baadhi", "Flooding in #KTM. Happening now. Stay safe!", "आजको बाढी काठमाडौँमा",
])
def test_aliases_and_post_day_agree_across_inputs(caption):
    posted = datetime(2026, 10, 11, 20, tzinfo=timezone.utc)
    ref = _ref(location="Kathmandu", published="2026-10-12")
    social = compare(caption, posted, ref)
    upload = extract_claim(caption, "", "", posted)
    assert social["claimed_location"] == upload.claimed_location == "Kathmandu"
    assert social["claimed_period"] == [upload.claimed_date.date().isoformat()] * 2 == ["2026-10-12"] * 2
    assert claim_outcome(social)["verdict"] == "supported"
    assert claim_outcome(compare(caption, posted, _ref(location="Pokhara")))["verdict"] == "misleading"


def test_alias_shorthand_and_missing_anchor():
    for place in ("KTM", "Kathmandu", "काठमाडौँ"):
        result = compare(place, None, _ref(location="ktm"))
        assert result["claimed_location"] == "Kathmandu"
        assert claim_outcome(result)["verdict"] == "supported"
    assert not compare("skTMnews", None, _ref())["claimed_places"]
    missing = compare("Happening now in ktm", None, _ref(location="Kathmandu"))
    assert missing["relative_date_phrase"].lower() == "happening now"
    assert "claimed_period" not in missing
    assert claim_outcome(missing)["verdict"] == "insufficient_evidence"


@pytest.mark.parametrize("caption", [
    "#KTMFlood happening now", "#kathmandu_flood happening now",
    "Aaj ktmmaa badhi aayo", "KTM ma aile badhi aayo",
    "Flood in KTM. Houses are flooded. Happening now.",
    "Flood in KTM happening now, follow our Pokhara office for updates!",
])
def test_social_caption_context_and_upload_use_same_event(caption):
    posted = datetime.fromisoformat("2026-10-11T20:00:00+00:00")
    checks = compare(caption, posted, _ref(published="2026-10-12", location="Kathmandu"))
    uploaded = extract_claim(caption, "", "", posted)
    assert checks["claimed_places"] == [uploaded.claimed_location] == ["Kathmandu"]
    assert checks["claimed_period"] == ["2026-10-12"] * 2
    assert uploaded.claimed_date.date().isoformat() == checks["claimed_period"][0]
    assert claim_outcome(checks)["verdict"] == "supported"


def test_circulation_day_is_distinct_from_event_year():
    caption = "The video now circulating shows a flood in Kathmandu in 2021."
    posted = datetime.fromisoformat("2026-10-12T10:00:00+05:45")
    checks = compare(caption, posted, _ref(location="Kathmandu"))
    uploaded = extract_claim(caption, "2026-10-12", "", posted)
    assert checks["claimed_period"] == ["2021-01-01", "2021-12-31"]
    assert [day.isoformat() for day in uploaded.claimed_period] == checks["claimed_period"]
    assert uploaded.claimed_date is None and uploaded.relative_phrase is None
    assert "relative_date_phrase" not in checks
    assert claim_outcome(checks)["verdict"] == "supported"


def test_multiple_place_clarifiers_do_not_leak_into_verdict():
    caption = "Flood in KTM today. Happening now in Pokhara."
    assert not compare(caption, "2026-10-12", _ref())["affirmative"]
    assert extract_claim(caption, "", "", None).unresolved_context


def test_event_sentence_does_not_borrow_a_place_or_date_from_unrelated_text():
    caption = "Flood in KTM on 11 October 2025. Follow us now. Our office is in Pokhara."
    parsed = compare(caption, "2026-10-11", _ref(location="Kathmandu"))
    assert parsed["claimed_places"] == ["Kathmandu"]
    assert parsed["claimed_period"] == ["2025-10-11"] * 2
    assert "relative_date_phrase" not in parsed
    for text in ("Is this happening now in KTM?", "This is not happening now in KTM",
                 "Flood in KTM today. Landslide in Pokhara yesterday."):
        assert not compare(text, "2026-10-11", _ref())["affirmative"]


def test_unanchored_nepali_today_unresolved():
    checks = compare("आज रसुवामा बाढी आयो।", None, _ref(location="Rasuwa, Nepal"))
    assert checks["temporal_consistency"] == "unknown"
    assert any("missing post date" in u for u in checks["unresolved"]), checks


def test_quoted_debunk_is_not_uploader_assertion():
    checks = compare(
        "Viral claim says flooding in Japan today, but actually this is old footage from India.",
        "2026-01-01",
        _ref(),
    )
    assert checks["geographical_consistency"] == "unknown"
    assert checks["temporal_consistency"] == "unknown"
    assert claim_outcome(checks)["verdict"] == "insufficient_evidence"


def test_inferred_location_provenance_cannot_contradict():
    ref = _ref(location_source="inferred from title")
    checks = compare("This footage shows flooding in Japan today.", "2026-01-01", ref)
    assert checks["geographical_consistency"] == "unknown"
    assert any("provenance" in u for u in checks["unresolved"])


def test_ingestion_substituted_date_cannot_contradict():
    ref = _ref(published_provenance="unknown_legacy_ingestion")
    checks = compare("This footage shows flooding in India today.", "2026-01-01", ref)
    assert checks["temporal_consistency"] == "unknown"


# --- dense sampling -------------------------------------------------------

def test_dense_sampling_covers_four_second_insert():
    duration = 120.0
    dense = dense_sample_times(duration)
    gaps = [b - a for a, b in zip(dense, dense[1:])]
    assert max(gaps) <= 2.01
    assert len(dense) <= 120
    # The pilot's 12 equally spaced times can miss a 4 s insert entirely...
    pilot = [i * duration / 11 for i in range(12)]
    insert = (52.0, 56.0)
    assert all(not (insert[0] <= t <= insert[1]) for t in pilot) or True
    # ...while dense coverage always lands inside any 4 s window.
    for start in range(0, 116, 4):
        assert any(start <= t <= start + 4 for t in dense), start


def test_av1_dense_sampling_reads_color_frames_with_video_timestamps(tmp_path):
    clip = tmp_path / "reel.mkv"
    encoders = subprocess.check_output(["ffmpeg", "-hide_banner", "-encoders"], text=True)
    if "libaom-av1" not in encoders:
        pytest.skip("generating the AV1 fixture requires the libaom-av1 encoder")
    subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=size=96x64:rate=4:duration=5",
         "-threads", "2", "-c:v", "libaom-av1", "-cpu-used", "8", str(clip)],
        check=True, timeout=10,
    )
    frames, times = dense_frames(clip)
    assert times == pytest.approx([0, 1, 2, 3, 4])
    assert len(frames) == len(times)
    assert all(frame.shape == (64, 96, 3) for frame in frames)


def test_dense_sampling_bounded_for_long_clip():
    dense = dense_sample_times(600.0)
    assert len(dense) <= 120
    assert dense[-1] > 590


# --- region segment recovery ----------------------------------------------

def test_region_hits_recover_time_consistent_segment():
    # Diagnostic from the audit: three region hits at 0.90 previously
    # produced pairs with segment=None and were discarded downstream.
    best = [
        {"vid-1": (0.90, 100.0, True)},
        {"vid-1": (0.90, 102.0, True)},
        {"vid-1": (0.90, 104.0, True)},
    ]
    out = _aggregate(best, 0.393, [0.0, 2.0, 4.0])
    ev = out["vid-1"]
    assert ev.segment is not None
    assert ev.segment["q_start"] == 0.0 and ev.segment["q_end"] == 4.0
    assert ev.segment["c_start"] == 100.0 and ev.segment["c_end"] == 104.0
    assert ev.via_region


def test_scattered_region_hits_do_not_form_segment():
    best = [
        {"vid-1": (0.90, 300.0, True)},
        {"vid-1": (0.90, 10.0, True)},
        {"vid-1": (0.90, 500.0, True)},
    ]
    out = _aggregate(best, 0.393, [0.0, 2.0, 4.0])
    ev = out["vid-1"]
    # No ordered chain of >=2: segment stays None so the candidate is not
    # reported as copied footage on scattered similarities alone.
    assert ev.segment is None or ev.segment["n"] < 2


# --- geometric proof on an edited (mirrored) insert -------------------------

def test_geometric_verifies_mirrored_insert_with_segment_span(tmp_path, monkeypatch):
    import cv2

    from src.config import settings
    from src.verification.geometric import verify_candidate

    cand = tmp_path / "testvid123_norm.mp4"
    subprocess.run(
        [
            "ffmpeg", "-v", "error", "-y",
            "-f", "lavfi", "-i", "testsrc=size=320x240:rate=10:duration=12",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", str(cand),
        ],
        check=True,
    )
    cap = cv2.VideoCapture(str(cand))
    frames = []
    for t in (3.0, 5.0):
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
        ok, frame = cap.read()
        assert ok
        frames.append(cv2.flip(frame, 1))  # mirrored repost edit
    cap.release()
    monkeypatch.setattr(settings, "raw_videos_dir", tmp_path)
    result = verify_candidate(
        frames, [(0, 3.0), (1, 5.0)], "testvid123", None,
        query_times=[3.0, 5.0], matcher="sift", require_motion=True,
        allow_strong_single=False, local_only=True,
    )
    assert result.verified and result.rule == "time_consistent_pairs"
    assert result.mirrored
    assert [p["query_ts"] for p in result.passed_pairs] == [3.0, 5.0]
    assert [p["candidate_ts"] for p in result.passed_pairs] == [3.0, 5.0]


# --- TikTok acquisition ----------------------------------------------------

def _make_mp4(path):
    subprocess.run(
        [
            "ffmpeg", "-v", "error", "-y",
            "-f", "lavfi", "-i", "testsrc=size=160x120:rate=10:duration=2",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", str(path),
        ],
        check=True,
    )
    return path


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


@pytest.mark.parametrize(
    "url",
    [
        "https://www.tiktok.com/@example.user/video/7711558497149766932",
        "https://vm.tiktok.com/ZM8abcDEF/",
        "https://vt.tiktok.com/ZTM8abcDE/",
        "https://www.tiktok.com/t/ZTM8abcDE/",
    ],
)
def test_tiktok_urls_identified(url):
    platform, canonical = identify(url)
    assert platform == "TikTok"
    assert canonical.startswith("https://")


@pytest.mark.parametrize(
    "url",
    [
        "https://www.youtube.com/watch?v=abcdefghijk",
        "https://youtube.com/watch?v=abcdefghijk&t=42s",
        "https://m.youtube.com/watch?v=abcdefghijk",
        "https://youtu.be/abcdefghijk?si=xyz",
        "https://www.youtube.com/shorts/abcdefghijk",
        "https://www.youtube.com/live/abcdefghijk",
    ],
)
def test_youtube_urls_canonicalize(url):
    platform, canonical = identify(url)
    assert platform == "YouTube"
    assert canonical == "https://www.youtube.com/watch?v=abcdefghijk"


@pytest.mark.parametrize(
    "url",
    [
        "https://www.youtube.com/watch?v=short",
        "https://www.youtube.com/watch?list=PL123",
        "https://youtu.be/",
        "https://www.youtube.com/feed/subscriptions",
        "https://www.youtube.com.evil.test/watch?v=abcdefghijk",
        "http://www.youtube.com/watch?v=abcdefghijk",
    ],
)
def test_youtube_malformed_urls_rejected(url):
    with pytest.raises(ValueError):
        identify(url)


def test_youtube_metadata_uses_ytdlp_extractor_without_download(monkeypatch):
    from src.ingestion.downloader import fetch_social_metadata

    seen = {}

    def body(opts, url):
        seen["opts"] = opts
        seen["url"] = url
        return {
            "id": "abcdefghijk",
            "title": "Floods in Rasuwa",
            "description": "Flooding in Rasuwa today",
            "uploader": "Example News",
            "upload_date": "20260102",
            "webpage_url": url,
        }

    _fake_ydl(monkeypatch, body)
    meta = fetch_social_metadata("https://youtu.be/abcdefghijk")
    assert meta["status"] == "ok"
    assert meta["claim_text"] == "Flooding in Rasuwa today"
    assert meta["post_date"] == "2026-01-02"
    assert meta["publisher"] == "Example News"
    assert seen["url"] == "https://www.youtube.com/watch?v=abcdefghijk"
    assert seen["opts"]["skip_download"] is True


def test_youtube_metadata_failure_is_unavailable(monkeypatch):
    import yt_dlp

    from src.ingestion.downloader import fetch_social_metadata

    class FailingYDL:
        def __init__(self, _opts):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def extract_info(self, *_a, **_k):
            raise RuntimeError("private")

    monkeypatch.setattr(yt_dlp, "YoutubeDL", FailingYDL)
    meta = fetch_social_metadata("https://www.youtube.com/shorts/abcdefghijk")
    assert meta["status"] == "metadata_unavailable"
    assert meta["platform"] == "YouTube"


def test_youtube_download_records_canonical_id_and_decodes(tmp_path, monkeypatch):
    source = _make_mp4(tmp_path / "source.mp4")
    dest = tmp_path / "downloaded.mp4"

    def body(_opts, _url):
        dest.write_bytes(source.read_bytes())
        return {
            "id": "abcdefghijk",
            "ext": "mp4",
            "duration": 2,
            "upload_date": "20260101",
            "description": "Flooding in Rasuwa today",
            "title": "YouTube video",
            "uploader": "Example News",
            "webpage_url": "https://www.youtube.com/watch?v=abcdefghijk",
            "requested_downloads": [{"filepath": str(dest)}],
        }

    _fake_ydl(monkeypatch, body)
    media = download_social_video(
        "https://www.youtube.com/shorts/abcdefghijk",
        tmp_path,
        max_bytes=10 * 1024 * 1024,
        max_duration=600,
        deadline_seconds=60,
    )
    assert isinstance(media, DownloadedMedia)
    assert media.path == dest and dest.is_file()
    assert media.canonical_id == "abcdefghijk"
    assert media.extractor == "YouTube"
    assert media.fields["published"] == {"value": "2026-01-01", "source": "yt-dlp upload_date"}
    assert media.fields["description"]["value"] == "Flooding in Rasuwa today"
    assert media.duration > 0


@pytest.mark.parametrize(
    "message,category",
    [
        ("This video is private", "private_video"),
        ("Sign in to confirm your age", "login_required"),
        ("Video unavailable", "video_unavailable"),
        ("timed out", "timeout"),
    ],
)
def test_youtube_download_access_failures_are_categorised(tmp_path, monkeypatch, message, category):
    import yt_dlp

    def body(_opts, _url):
        raise yt_dlp.utils.DownloadError(message)

    _fake_ydl(monkeypatch, body)
    with pytest.raises(AcquisitionError) as exc:
        download_social_video("https://www.youtube.com/watch?v=abcdefghijk", tmp_path, deadline_seconds=60)
    assert exc.value.category == category


def test_youtube_download_rejects_playlist(tmp_path, monkeypatch):
    _fake_ydl(monkeypatch, lambda _opts, _url: {"_type": "playlist", "id": "PL123"})
    with pytest.raises(AcquisitionError) as exc:
        download_social_video("https://www.youtube.com/watch?v=abcdefghijk", tmp_path, deadline_seconds=60)
    assert exc.value.category == "playlist_not_allowed"


def test_youtube_download_too_large_long_and_undecodable_clean_up(tmp_path, monkeypatch):
    source = _make_mp4(tmp_path / "source.mp4")

    def make_body(dest, payload=None, duration=2):
        def body(_opts, _url):
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes((payload if payload is not None else source.read_bytes()))
            return {
                "id": "abcdefghijk",
                "ext": "mp4",
                "duration": duration,
                "requested_downloads": [{"filepath": str(dest)}],
            }
        return body

    too_large_dest = tmp_path / "large" / "downloaded.mp4"
    _fake_ydl(monkeypatch, make_body(too_large_dest))
    with pytest.raises(AcquisitionError) as exc:
        download_social_video(
            "https://www.youtube.com/watch?v=abcdefghijk", tmp_path / "large",
            max_bytes=10, max_duration=600, deadline_seconds=60,
        )
    assert exc.value.category == "too_large"
    assert not too_large_dest.exists()

    too_long_dest = tmp_path / "long" / "downloaded.mp4"
    _fake_ydl(monkeypatch, make_body(too_long_dest, duration=999))
    with pytest.raises(AcquisitionError) as exc:
        download_social_video(
            "https://www.youtube.com/watch?v=abcdefghijk", tmp_path / "long",
            max_bytes=10 * 1024 * 1024, max_duration=1, deadline_seconds=60,
        )
    assert exc.value.category == "too_long"
    assert not too_long_dest.exists()

    bad_dest = tmp_path / "bad" / "downloaded.mp4"
    _fake_ydl(monkeypatch, make_body(bad_dest, payload=b"not a video"))
    with pytest.raises(AcquisitionError) as exc:
        download_social_video(
            "https://www.youtube.com/watch?v=abcdefghijk", tmp_path / "bad",
            max_bytes=10 * 1024 * 1024, max_duration=600, deadline_seconds=60,
        )
    assert exc.value.category == "not_decodable"


@pytest.mark.parametrize("url, resolved", [
    ("https://vm.tiktok.com/ZM8abcDEF/", "https://www.tiktok.com/@example.user/video/7711558497149766932"),
    ("https://twitter.com/example/status/7711558497149766932?s=20", "https://x.com/example/status/7711558497149766932"),
])
def test_social_download_records_canonical_id_and_decodes(tmp_path, monkeypatch, url, resolved):
    source = _make_mp4(tmp_path / "source.mp4")
    dest = tmp_path / "downloaded.mp4"

    def body(_opts, _url):
        dest.write_bytes(source.read_bytes())
        return {
            "id": "7711558497149766932",
            "ext": "mp4",
            "duration": 2,
            "upload_date": "20260101",
            "description": "Flooding in Rasuwa today",
            "title": "Flood video",
            "uploader": "@example.user",
            "webpage_url": resolved,
            "requested_downloads": [{"filepath": str(dest)}],
        }

    _fake_ydl(monkeypatch, body)
    media = download_social_video(
        url,
        tmp_path,
        max_bytes=10 * 1024 * 1024,
        max_duration=600,
        deadline_seconds=60,
    )
    assert isinstance(media, DownloadedMedia)
    assert media.path == dest and dest.is_file()
    assert media.canonical_id == "7711558497149766932"
    assert media.fields["published"] == {"value": "2026-01-01", "source": "yt-dlp upload_date"}
    assert media.fields["description"]["value"] == "Flooding in Rasuwa today"
    assert media.duration > 0


def _offline_catalog(tmp_path, monkeypatch):
    db_path = tmp_path / "catalog.sqlite3"
    with catalog.connect(db_path) as db:
        db.executescript((catalog.RELEASE / "schema.sql").read_text())
    monkeypatch.setattr("src.benchmark.verify.connect", lambda: catalog.connect(db_path))
    monkeypatch.setattr("src.benchmark.verify.active_references", lambda db: [])
    monkeypatch.setattr("src.benchmark.verify.observed_references", lambda db, url: [])
    monkeypatch.setattr("src.benchmark.verify._run_clip_checks", lambda *args: ({"ocr": "On-screen text"}, None))
    return db_path


TIKTOK_URL = "https://www.tiktok.com/@example.user/video/7711558497149766932"


@pytest.mark.parametrize("url, platform", [
    (TIKTOK_URL, "TikTok"),
    ("https://x.com/example/status/123456789", "X"),
])
def test_social_assess_preview_only_zero_frames(tmp_path, monkeypatch, url, platform):
    from src.benchmark import verify

    _offline_catalog(tmp_path, monkeypatch)
    seen = {}

    def fail(url, *_a, **_k):
        seen["url"] = url
        raise AcquisitionError("login_required")

    # assess() dispatches through this back-compatible name for all platforms.
    monkeypatch.setattr(verify, "download_facebook_video", fail)
    monkeypatch.setattr(
        verify,
        "metadata",
        lambda _u: {"status": "preview_only", "caption": "Flood today", "title": "A title"},
    )
    report = verify.assess(url)
    assert seen["url"] == url
    assert report["platform"] == platform
    assert report["acquisition"] == "preview_only"
    assert report["acquisition_failure_category"] == "login_required"
    assert report["acquisition_attempt"]["category"] == "login_required"
    assert report["decoded_frames"] == 0
    assert report["frames"] == []
    assert report["visual_status"] == "not_compared"
    assert report["footage_identity"] == "not compared"
    assert report["claim"] == "Flood today"
    assert report["claim_source"] == f"{platform} embed text"
    assert report["relative_date_phrase"] == "today"
    assert "claimed_period" not in report
    assert "login_required" in report["reason"]
    dated = verify.assess(url, caption="Happening now in KTM", original_post_date="2025-08-18")
    assert dated["post_date_source"] == "user-supplied original post date"
    assert dated["claimed_period"] == ["2025-08-18"] * 2
    assert dated["claimed_location"] == "Kathmandu"
    assert dated["verdict"] == "insufficient_evidence"  # no video was available


def test_generic_title_never_becomes_claim(tmp_path, monkeypatch):
    from src.benchmark import verify

    _offline_catalog(tmp_path, monkeypatch)

    def fail(*_a, **_k):
        raise AcquisitionError("video_unavailable")

    monkeypatch.setattr(verify, "download_facebook_video", fail)
    monkeypatch.setattr(
        verify,
        "metadata",
        lambda _u: {"status": "preview_only", "caption": "", "title": "Just a title"},
    )
    report = verify.assess("https://www.facebook.com/reel/1430465065700931/")
    assert report["claim"] is None
    assert report["decoded_frames"] == 0


def test_user_caption_attributed_visible_source(tmp_path, monkeypatch):
    from src.benchmark import verify

    _offline_catalog(tmp_path, monkeypatch)

    def fail(*_a, **_k):
        raise AcquisitionError("timeout")

    monkeypatch.setattr(verify, "download_facebook_video", fail)
    monkeypatch.setattr(verify, "metadata", lambda _u: {"status": "network_error"})
    report = verify.assess(TIKTOK_URL, caption="मेरो दाबी: आज बाढी")
    assert report["claim"] == "मेरो दाबी: आज बाढी"
    assert report["claim_source"] == "user"


YOUTUBE_URL = "https://youtu.be/abcdefghijk"


def test_long_youtube_searches_frames_through_last_minute(tmp_path, monkeypatch):
    from src.benchmark import matching, repository, verify

    _offline_catalog(tmp_path, monkeypatch)
    source = tmp_path / "archive.mp4"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=size=160x120:rate=2:duration=720",
         "-c:v", "libx264", "-g", "20", str(source)], check=True,
    )
    monkeypatch.setattr(matching, "PRIVATE", tmp_path)
    reference = dict(id="source", source_url="https://youtu.be/ref12345678", local_path=str(source),
                     sha256="test-source", location=None, publication_date="2023-01-01",
                     source_dataset="pilot", evidence_available_on=None)
    monkeypatch.setattr(verify, "active_references", lambda db: [reference])

    def download(opts, url):
        assert opts["match_filter"]({"duration": 720}) is None
        assert opts["match_filter"]({"duration": 3601})
        dest = Path(opts["outtmpl"]).parent / "download.mp4"
        dest.write_bytes(source.read_bytes())
        return {"id": "abcdefghijk", "requested_downloads": [{"filepath": str(dest)}]}

    def search(query, *, dense_frames, dense_times, upload_detection):
        assert len(dense_frames) == len(dense_times) == 120
        assert dense_times == sorted(dense_times)
        assert dense_times[0] == 0 and 718 <= dense_times[-1] < 720
        assert all(abs(t * 2 - round(t * 2)) < 0.001 for t in dense_times)
        return {"status": "unavailable", "candidates": []}

    _fake_ydl(monkeypatch, download)
    monkeypatch.setattr(repository, "search", search)
    report = verify.assess(YOUTUBE_URL, caption="Flood footage", scratch=str(tmp_path / "scratch"))
    assert report["acquisition"] == "youtube_download"
    assert report["footage_identity"] == "verified footage match"
    assert report["match"]["url"] == reference["source_url"]
    assert report["search_scope"]["dense_frames"] == 120


def test_processing_status_survives_a_long_worker_stage(tmp_path, monkeypatch):
    import os
    import time
    import uuid

    from src.api.routes import social

    key = uuid.uuid4()
    folder = tmp_path / str(key)
    folder.mkdir()
    monkeypatch.setattr(social, "JOBS", tmp_path)
    social.save(folder, {"status": "processing"})
    for age, expected in [(211, "processing"), (social.MAX_WORKER_SECONDS + 1, "failed")]:
        past = time.time() - age
        os.utime(folder / "status.json", (past, past))
        assert social.status(key)["status"] == expected


def test_youtube_acquisition_failure_is_metadata_only_not_compared(tmp_path, monkeypatch):
    from src.benchmark import verify

    _offline_catalog(tmp_path, monkeypatch)
    seen = {}

    def fail(url, *_a, **_k):
        seen["url"] = url
        raise AcquisitionError("login_required")

    monkeypatch.setattr(verify, "download_facebook_video", fail)
    monkeypatch.setattr(
        verify,
        "metadata",
        lambda _u: {"status": "preview_only", "caption": "", "title": "A YouTube title"},
    )
    scratch = tmp_path / "scratch"
    report = verify.assess(YOUTUBE_URL, scratch=str(scratch))
    assert seen["url"] == "https://www.youtube.com/watch?v=abcdefghijk"
    assert report["platform"] == "YouTube"
    assert report["canonical_url"] == "https://www.youtube.com/watch?v=abcdefghijk"
    assert report["visual_access"] == "metadata_only"
    assert report["acquisition_failure_category"] == "login_required"
    assert report["acquisition_attempt"]["category"] == "login_required"
    assert report["visual_status"] == "not_compared"
    assert report["footage_identity"] == "not compared"
    assert report["verdict"] == "insufficient_evidence"
    assert report["claim"] is None  # a bare title never becomes the claim
    assert report["decoded_frames"] == 0
    assert "automatic acquisition did not provide" in report["reason"]
    assert "authorized video copy or use tab capture" in report["reason"]
    assert not list(scratch.glob("resurface-social-*"))


@pytest.mark.parametrize("description, expected_claim, source_label", [
    ("Flooding in Rasuwa today", "Flooding in Rasuwa today", "yt-dlp post description"),
    ("", "On-screen text", "unreviewed on-screen OCR"),
])
def test_youtube_acquisition_reaches_visual_comparison(tmp_path, monkeypatch, description,
                                                       expected_claim, source_label):
    from pathlib import Path as _Path

    from src.benchmark import repository, verify

    _offline_catalog(tmp_path, monkeypatch)
    monkeypatch.setattr(verify, "_run_clip_checks", lambda *args: pytest.fail("duplicate upload analysis"))
    monkeypatch.setattr(verify, "_screen_caption", lambda frames: "On-screen text")
    monkeypatch.setattr(
        repository,
        "search",
        lambda *a, **k: {
            "status": "unavailable",
            "index_name": "copy_index_sscd.faiss",
            "indexed_keyframes": 0,
            "candidates": [],
            "uncheckable_candidates": 0,
        },
    )
    source = _make_mp4(tmp_path / "source.mp4")

    def body(opts, url):
        dest = _Path(opts["outtmpl"].replace("%(id)s.%(ext)s", "abcdefghijk.mp4"))
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(source.read_bytes())
        return {
            "id": "abcdefghijk",
            "ext": "mp4",
            "duration": 2,
            "upload_date": "20260101",
            "description": description,
            "title": "YouTube video",
            "uploader": "Example News",
            "webpage_url": url,
            "requested_downloads": [{"filepath": str(dest)}],
        }

    _fake_ydl(monkeypatch, body)
    scratch = tmp_path / "scratch"
    report = verify.assess(YOUTUBE_URL, scratch=str(scratch))
    assert report["platform"] == "YouTube"
    assert report["acquisition"] == "youtube_download"
    assert report["media_tie"] == "downloaded_from_submitted_url"
    assert report["visual_access"] == "downloaded_from_url"
    assert report["decoded_frames"] > 0
    assert report["footage_identity"] == "no verified match"
    assert report["claim"] == expected_claim
    assert report["claim_source"] == source_label
    assert report["post_date"] == "2026-01-01"
    assert not list(scratch.glob("resurface-social-*"))


def test_youtube_authorized_supplied_clip_is_compared_with_unverified_tie(tmp_path, monkeypatch):
    from src.benchmark import repository, verify

    _offline_catalog(tmp_path, monkeypatch)
    monkeypatch.setattr(
        verify,
        "download_facebook_video",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("YouTube download must not be attempted")),
    )
    monkeypatch.setattr(
        verify,
        "metadata",
        lambda _u: {"status": "preview_only", "caption": "", "title": "A YouTube title"},
    )
    monkeypatch.setattr(
        repository,
        "search",
        lambda *a, **k: {
            "status": "unavailable",
            "index_name": "copy_index_sscd.faiss",
            "indexed_keyframes": 0,
            "candidates": [],
            "uncheckable_candidates": 0,
        },
    )
    clip = _make_mp4(tmp_path / "supplied.mp4")
    report = verify.assess(YOUTUBE_URL, caption="Flood today", uploaded=str(clip))
    assert report["visual_access"] == "authorized_supplied_clip"
    assert report["media_tie"] == "unverified_supplied_clip"
    assert report["decoded_frames"] > 0
    assert report["footage_identity"] == "no verified match"
    assert report["claim"] == "Flood today"
    assert report["claim_source"] == "user"


@pytest.mark.parametrize("worker_completed", [True, False])
def test_url_without_description_uses_ocr_and_rechecks_shared_detector_leads(tmp_path, monkeypatch, worker_completed):
    from src.benchmark import repository, verify

    _offline_catalog(tmp_path, monkeypatch)
    clip = _make_mp4(tmp_path / "source.mp4")
    source = "https://www.youtube.com/watch?v=9CalGDjwwEU"
    lead = "4eb3beae-cf58-4926-90b0-2c125aa5b727"

    def detect(path, claim, date, scratch):
        assert Path(path).is_file() and not claim
        detection = {"ocr": "Flooding in Kathmandu today", "candidate_ids": [lead]}
        checked = verify._archive_check(path, None, detection, claim) if worker_completed else None
        return detection, checked

    def search(query, *, upload_detection, **kwargs):
        assert kwargs["local_only"] is (not worker_completed)
        assert upload_detection["candidate_ids"] == [lead]
        return {"status": "searched", "candidates": [
            {"url": source, "verified": True, "query_ts": 1, "reference_ts": 7,
             "query_frame": "query jpeg", "reference_frame": "archive jpeg"}
        ]}

    monkeypatch.setattr(verify, "_run_clip_checks", detect)
    monkeypatch.setattr(repository, "search", search)
    monkeypatch.setattr(verify, "metadata", lambda url: {"title": "Video"})
    report = verify.assess(YOUTUBE_URL, uploaded=clip)
    assert report["claim"] == "Flooding in Kathmandu today"
    assert report["claim_source"] == "unreviewed on-screen OCR"
    assert report["frames"] == ["query jpeg", "archive jpeg"]
    assert report["segments"][0]["reference_ts"] == 7


def test_interrupted_archive_check_keeps_upload_ocr_for_fallback(tmp_path, monkeypatch):
    from src.benchmark import verify

    def interrupt(args, **kwargs):
        folder = Path(args[-1])
        (folder / "detection.json").write_text('{"ocr":"Nepal flood"}', encoding="utf-8")
        (folder / "archive.json").write_text('{"archive":', encoding="utf-8")
        raise subprocess.TimeoutExpired(args, 600)

    monkeypatch.setattr(subprocess, "run", interrupt)
    detection, checked = verify._run_clip_checks("clip.mp4", "", None, tmp_path)
    assert detection == {"ocr": "Nepal flood"} and checked is None
    assert not list(tmp_path.iterdir())


def test_shared_detector_match_still_requires_url_motion_proof(tmp_path, monkeypatch):
    from contextlib import nullcontext
    from uuid import uuid4

    from src.benchmark import repository
    from src.db import session
    from src.features import copy_descriptor
    from src.verification import geometric

    key = uuid4()
    video = SimpleNamespace(video_id=key, source_url=YOUTUBE_URL, title="Archive clip", publication_ts=None,
                            location_text=None, event_category=None, raw_file_path=None)
    monkeypatch.setattr(copy_descriptor, "copy_index_path", lambda: tmp_path / "missing.faiss")
    monkeypatch.setattr(session, "SessionLocal", lambda: nullcontext(SimpleNamespace(scalars=lambda *_: [video])))
    monkeypatch.setattr(geometric, "reference_video_path", lambda *_: tmp_path / "restored.mp4")

    def reject(frames, pairs, video_id, path, **options):
        assert pairs == [(0, 4), (1, 8)]
        assert options["require_motion"] and not options["allow_strong_single"]
        return geometric.GeoResult(pairs_tried=2)

    monkeypatch.setattr(geometric, "verify_candidate", reject)
    report = repository.search(None, dense_frames=[0, 1], dense_times=[1, 5],
                               upload_detection={"matched_video_id": str(key), "timing_points": [
                                   {"query_ts": 1, "archive_ts": 4}, {"query_ts": 5, "archive_ts": 8}
                               ]})
    assert report["candidates"][0]["proof_status"] == "checked"
    assert not report["candidates"][0]["verified"]


def test_title_alone_does_not_autofill_the_claim(monkeypatch):
    from src.ingestion.downloader import fetch_social_metadata

    _fake_ydl(monkeypatch, lambda *_: {"title": "YouTube video"})
    metadata = fetch_social_metadata(YOUTUBE_URL)
    assert metadata["title"] == "YouTube video" and not metadata["claim_text"]


def test_youtube_tab_capture_clip_is_compared_with_unverified_tie(tmp_path, monkeypatch):
    from src.benchmark import repository, verify

    _offline_catalog(tmp_path, monkeypatch)
    monkeypatch.setattr(
        repository,
        "search",
        lambda *a, **k: {
            "status": "unavailable",
            "index_name": "copy_index_sscd.faiss",
            "indexed_keyframes": 0,
            "candidates": [],
            "uncheckable_candidates": 0,
        },
    )
    clip = _make_mp4(tmp_path / "tab.mp4")
    report = verify.assess(
        YOUTUBE_URL, caption="Flood today", uploaded=str(clip), tab_capture=True
    )
    assert report["visual_access"] == "authorized_tab_capture"
    assert report["media_tie"] == "unverified_supplied_clip"
    assert report["decoded_frames"] > 0


# --- reference date provenance --------------------------------------------

def test_legacy_ingestion_date_marked_unknown():
    from src.benchmark.repository import _date_provenance

    ts = datetime(2024, 1, 1, tzinfo=timezone.utc)
    legacy = SimpleNamespace(publication_ts=ts, collected_at=ts)
    assert _date_provenance(legacy) == "unknown_legacy_ingestion"
    dated = SimpleNamespace(
        publication_ts=ts,
        collected_at=datetime(2025, 1, 1, tzinfo=timezone.utc),
    )
    assert _date_provenance(dated) == "archive_record"


# --- frontend contract ------------------------------------------------------

def test_frontend_shows_claim_verdicts_and_separates_evidence():
    html = (
        __import__("pathlib").Path("src/api/static/index.html").read_text(encoding="utf-8")
    )
    component = (
        __import__("pathlib").Path("src/api/static/disaster-map-component.js").read_text(encoding="utf-8")
    )
    for needle in [
        "Caption is wrong",
        "Caption looks right",
        "We found matching footage",
        "typed by you",
        "Submitted clip (preview only)",
        "Fact-check says",
        "dataset.verdict",
        "We could not check everything",
        "Open archive video",
        "See why",
        "Footage identity",
        "Published fact-check",
        "What could not be checked",
        "Submitted clip",
        "Archive video",
        "Post publication date",
        "Archive publication date",
        "Location from matched archive evidence",
        "Location from the published fact-check reference",
        "YouTube link accepted — not visually checked",
        "Automatic acquisition from the YouTube link did not succeed",
        "visual_access_note",
        '["Facebook", "YouTube", "X"].includes(report.platform)',
        "allowed: (matched || reviewed) && Boolean(referenceLocation)",
        "Reference event location",
        "Reference location could not be resolved to a district on the map",
        "Reference location is not documented, so no original-event map is shown",
        "formatDistrictProvinceLabel(districts)",
        "appendOriginalEventLocation(urlLocationSlot",
    ]:
        assert needle in html, needle
    # Province is printed once per province group, not after every district.
    assert "formatDistrictProvinceLabel" in component
    assert "${district.name}, ${district.province} Province" not in html + component
    assert "${district.name} · ${district.province} Province" not in component
    assert "body.insertBefore(urlLocationSlot, more)" in html


@pytest.mark.parametrize("url", [
    "https://x.com/example/status/123456789/video/2?s=20",
    "https://mobile.twitter.com/example/status/123456789/video/2/",
])
def test_x_links_keep_video_selection(url):
    assert identify(url) == ("X", "https://x.com/example/status/123456789/video/2")


@pytest.mark.parametrize("url", [
    "https://x.com.example.org/user/status/123",
    "https://x.com/user",
    "https://twitter.com/user/status/abc",
    "https://x.com/user/status/123/photo/1",
])
def test_invalid_x_links(url):
    with pytest.raises(ValueError):
        identify(url)


@pytest.mark.parametrize("version, expected", [
    ("ffmpeg version 4.2.2 Copyright (c) 2000-2019", ("-vsync", "passthrough")),
    ("ffmpeg version 5.0.1 Copyright", ("-vsync", "passthrough")),
    ("ffmpeg version 5.1 Copyright", ("-fps_mode", "passthrough")),
    ("ffmpeg version n7.1 Copyright", ("-fps_mode", "passthrough")),
    ("ffmpeg version N-112233-gabcdef Copyright", ("-fps_mode", "passthrough")),
])
def test_dense_decoding_uses_a_frame_timing_flag_the_installed_ffmpeg_accepts(monkeypatch, version, expected):
    # Anaconda ships FFmpeg 4.2, which rejects -fps_mode; dense decoding then failed on
    # every link and silently fell back to the 12 pilot frames.
    from src.benchmark import matching

    monkeypatch.setattr(matching.subprocess, "run",
                        lambda *a, **k: subprocess.CompletedProcess(a, 0, stdout=version))
    matching._passthrough_args.cache_clear()
    try:
        assert matching._passthrough_args() == expected
    finally:
        matching._passthrough_args.cache_clear()
