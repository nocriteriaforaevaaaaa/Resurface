from datetime import date, datetime, timezone

import pytest
from fastapi.testclient import TestClient

from src.api.main import app
from src.benchmark.catalog import groups
from src.benchmark.consistency import compare
from src.ingestion.social import identify, resolve_share
from src.verification.calendar_dates import claimed_period


@pytest.mark.parametrize(
    "bad",
    [
        "http://www.facebook.com/reel/123",
        "https://youtube.com.evil.test/watch?v=abcdefghijk",
        "https://127.0.0.1/a",
        "https://user@www.tiktok.com/@x/video/123",
        "https://www.youtube.com:443/watch?v=abcdefghijk",
        "https://www.facebook.com/profile.php",
    ],
)
def test_video_url_allowlist(bad):
    with pytest.raises(ValueError):
        identify(bad)


def test_redirect_never_follows_outside_provider(monkeypatch):
    from unittest.mock import MagicMock

    response = MagicMock()
    response.__enter__.return_value = response
    response.status_code = 302
    response.headers = {"Location": "https://example.org/a"}
    head = MagicMock(return_value=response)
    monkeypatch.setattr("src.ingestion.social.requests.head", head)
    assert resolve_share("https://vm.tiktok.com/ABC/") == "https://vm.tiktok.com/ABC/"
    head.assert_called_once()


def test_nepal_calendar():
    assert claimed_period("आज", None) is None
    end = datetime(2025, 4, 13, 20, tzinfo=timezone.utc)
    assert claimed_period("आज", end)[0] == date(2025, 4, 14)
    assert claimed_period("हिजो", end)[0] == date(2025, 4, 13)
    assert claimed_period("अहिले", end)[0] == date(2025, 4, 14)
    assert claimed_period("२०८२ वैशाख १", None)[0] == date(2025, 4, 14)
    assert claimed_period("गत वर्ष", end) == (date(2024, 4, 13), date(2025, 4, 13))


def test_compared_location_and_time_need_affirmative_claim():
    ref = {
        "location": "Chamoli, India",
        "published": "2020-01-01",
        "source_dataset": "fact_check",
    }
    claim = compare("This footage shows flooding in Nepal today.", "2026-01-01", ref)
    assert (
        claim["temporal_consistency"]
        == claim["geographical_consistency"]
        == "contradicted"
    )
    for caption in (
        "This footage shows a throwback to flooding in Nepal today.",
        "Was this filmed in Nepal today?",
        "This is not Nepal.",
    ):
        assert (
            compare(caption, "2026-01-01", ref)["geographical_consistency"] == "unknown"
        )
    assert (
        compare("This footage shows flooding today.", None, ref)["temporal_consistency"]
        == "unknown"
    )


def test_shared_event_and_footage_connected_transitively():
    rows = [
        dict(sample_id=str(i), claimed_event=e, family=f)
        for i, (e, f) in enumerate([("A", "x"), ("B", "x"), ("B", "y")])
    ]
    assert len(set(groups(rows).values())) == 1


def test_api_limits():
    with TestClient(app) as client:
        assert (
            client.post(
                "/social/queries", data={"url": "https://example.org"}
            ).status_code
            == 422
        )
        assert (
            client.post(
                "/social/queries", headers={"content-length": str(110 * 1024 * 1024)}
            ).status_code
            == 413
        )
        assert (
            client.get(
                "/social/queries/00000000-0000-0000-0000-000000000000"
            ).status_code
            == 404
        )


def test_social_worker_stderr_diagnostic_is_bounded_and_redacts_urls():
    import asyncio

    from src.api.routes.social import (
        MAX_WORKER_STDERR_BYTES,
        _read_stderr_tail,
        _redact_urls,
    )

    async def capture_tail():
        stream = asyncio.StreamReader()
        stream.feed_data(
            b"x" * (MAX_WORKER_STDERR_BYTES + 32) + b" https://example.org/private"
        )
        stream.feed_eof()
        return await _read_stderr_tail(stream)

    tail = asyncio.run(capture_tail())

    assert len(tail.encode("utf-8")) <= MAX_WORKER_STDERR_BYTES
    assert tail.endswith("https://example.org/private")
    assert _redact_urls(tail).endswith("[URL redacted]")


def test_social_status_round_trips_unicode_as_utf8(tmp_path, monkeypatch):
    import uuid

    from src.api.routes import social

    key = uuid.uuid4()
    folder = tmp_path / str(key)
    folder.mkdir()
    monkeypatch.setattr(social, "JOBS", tmp_path)
    payload = {"status": "complete", "report": {"claim": "नेपाली बाढी 🏞️"}}

    social.save(folder, payload)

    assert social.status(key) == payload


def test_metadata_only_release_builds_offline(tmp_path, monkeypatch):
    from contextlib import closing
    from src.benchmark import catalog
    from scripts.export_disaster_benchmark import validate

    monkeypatch.setattr(catalog, "PILOT", tmp_path / "no_previous_capture")
    monkeypatch.setattr(catalog, "PRIVATE", tmp_path / "empty_archive")
    path = catalog.build(tmp_path / "portable.sqlite3")
    with closing(catalog.connect(path)) as db:
        validate(db)
        assert db.execute("SELECT COUNT(*) FROM claims").fetchone()[0] >= 31
        assert db.execute("SELECT COUNT(*) FROM reference_assets").fetchone()[0] >= 200
        assert (
            db.execute(
                "SELECT COUNT(*) FROM assets WHERE local_path IS NOT NULL"
            ).fetchone()[0]
            == 0
        )


def test_chunked_preview_and_metadata_title(monkeypatch):
    from unittest.mock import MagicMock
    from src.ingestion.social import metadata

    response = MagicMock()
    response.__enter__.return_value = response
    response.status_code = 200
    response.iter_content.return_value = [b'{"title":"Flood",', b'"html":"embed"}']
    monkeypatch.setattr("src.ingestion.social.requests.get", lambda *a, **kw: response)
    assert metadata("https://youtu.be/abcdefghijk")["title"] == "Flood"


def test_private_manual_import(tmp_path, monkeypatch):
    import json
    import subprocess
    from contextlib import closing
    from scripts import import_authorized_capture as importer
    from src.benchmark import catalog

    database = tmp_path / "catalog.sqlite3"
    with closing(catalog.connect(database)) as db:
        db.executescript((catalog.RELEASE / "schema.sql").read_text())
    monkeypatch.setattr(importer, "DATABASE", database)
    monkeypatch.setattr(importer, "PRIVATE", tmp_path)
    monkeypatch.setattr(importer, "connect", lambda: catalog.connect(database))
    media = tmp_path / "generated.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=black:s=80x60:d=1",
            "-threads",
            "1",
            str(media),
        ],
        check=True,
    )
    file = tmp_path / "import.json"
    data = dict(
        platform="YouTube",
        original_post_url="https://youtu.be/abcdefghijk",
        caption="test footage",
        capture_method="creator supplied",
        capture_date="2026-01-01T00:00:00+05:45",
        research_use_permission="creator_authorized",
        permission_record="fixture",
    )
    file.write_text(json.dumps(data))
    key = importer.ingest(file, media)
    assert importer.ingest(file, media) == key
    with closing(catalog.connect(database)) as db:
        assert (
            db.execute(
                "SELECT original_post_date FROM posts WHERE id=?", (key,)
            ).fetchone()[0]
            is None
        )
        assert db.execute("SELECT COUNT(*) FROM annotations").fetchone()[0] == 0
    data.update(research_use_permission="unknown")
    file.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        importer.ingest(file, media)


def test_frozen_splits_reject_bridge(tmp_path, monkeypatch):
    from src.benchmark import catalog

    monkeypatch.setattr(catalog, "RELEASE", tmp_path)
    (tmp_path / "group_assignments.csv").write_text(
        "group_id,split\nevent-one,dev\nevent-two,test\n"
    )
    rows = [
        dict(sample_id="q1", claimed_event="event-one", family="shared"),
        dict(sample_id="q2", claimed_event="event-two", family="shared"),
    ]
    with pytest.raises(ValueError, match="bridges frozen splits"):
        catalog.groups(rows)
