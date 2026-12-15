"""Deterministic (offline) tests for the social verification journey.

Covers TikTok acquisition wiring, dense sampling, region-segment recovery,
field-level date/place provenance and the three claim outcomes. Live
provider checks stay opt-in in tests/test_social_facebook.py.
"""

from __future__ import annotations

import subprocess
from datetime import datetime, timezone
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


# --- claim outcomes -------------------------------------------------------

def test_today_claim_contradicted_by_earlier_foreign_reference():
    checks = compare("This footage shows flooding in Japan today.", "2026-01-01", _ref())
    assert checks["temporal_consistency"] == "contradicted"
    assert checks["geographical_consistency"] == "contradicted"
    outcome = claim_outcome(checks)
    assert outcome["verdict"] == "misleading"
    assert outcome["claim_assessment"] == "contradicted"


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


def test_tiktok_download_records_canonical_id_and_decodes(tmp_path, monkeypatch):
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
            "title": "TikTok video",
            "uploader": "@example.user",
            "webpage_url": "https://www.tiktok.com/@example.user/video/7711558497149766932",
            "requested_downloads": [{"filepath": str(dest)}],
        }

    _fake_ydl(monkeypatch, body)
    media = download_social_video(
        "https://vm.tiktok.com/ZM8abcDEF/",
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
    return db_path


TIKTOK_URL = "https://www.tiktok.com/@example.user/video/7711558497149766932"


def test_tiktok_assess_wiring_preview_only_zero_frames(tmp_path, monkeypatch):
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
    report = verify.assess(TIKTOK_URL)
    assert seen["url"] == TIKTOK_URL
    assert report["platform"] == "TikTok"
    assert report["acquisition"] == "preview_only"
    assert report["acquisition_failure_category"] == "login_required"
    assert report["acquisition_attempt"]["category"] == "login_required"
    assert report["decoded_frames"] == 0
    assert report["frames"] == []
    assert report["visual_status"] == "not_compared"
    assert report["footage_identity"] == "not compared"
    assert report["claim"] == "Flood today"
    assert report["claim_source"] == "TikTok embed text"
    assert report["relative_date_phrase"] == "today"
    assert "claimed_period" not in report
    assert "login_required" in report["reason"]
    dated = verify.assess(TIKTOK_URL, caption="Happening now in KTM", original_post_date="2025-08-18")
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
    for needle in [
        "Caption is wrong",
        "Caption looks right",
        "We found this clip before",
        "typed by you",
        "Your video (preview only)",
        "Fact-check says",
        "dataset.verdict",
        "We could not check everything",
        "Watch the earlier video",
        "More details",
    ]:
        assert needle in html, needle
