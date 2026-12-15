from datetime import date, datetime, timezone

import pytest

from src.benchmark.consistency import compare
from src.verification.caption_context import extract_caption_context


POSTED = datetime(2026, 7, 1, 20, tzinfo=timezone.utc)  # July 2 in Nepal.


@pytest.mark.parametrize(("caption", "place", "period"), [
    ("flloods in kathmandu lead to rescue operations today",
     "Kathmandu", ("2026-07-02", "2026-07-02")),
    ("After today's floods in Kathmandu, here's footage filmed in Gorkha last June.",
     "Gorkha", ("2026-06-01", "2026-06-30")),
    ("The clip was recorded in Gorkha yesterday and posted today.",
     "Gorkha", ("2026-07-01", "2026-07-01")),
    ("Teams from Kathmandu arrived in Gorkha today. This is what they saw.",
     "Gorkha", ("2026-07-02", "2026-07-02")),
    ("Flooding in Kathmandu and Gorkha today.", None, ("2026-07-02", "2026-07-02")),
    ("Flooding in Kathmandu today or yesterday.", "Kathmandu", None),
    ("Footage from Gorkha. Kathmandu sent teams today.", "Gorkha", None),
    ("Flooding in Kathmandu on 1 January 2015.", "Kathmandu", ("2015-01-01", "2015-01-01")),
    ("आज गोरखामा बाढी", "Gorkha", ("2026-07-02", "2026-07-02")),
    ("यो भिडियो २०८२ वैशाख १", None, ("2025-04-14", "2025-04-14")),
    ("Was this filmed in Nepal today?", None, None),
    ("Shared in Kathmandu today.", None, None),
])
def test_caption_context(caption, place, period):
    context = extract_caption_context(caption, POSTED)
    assert context.location == place
    assert context.period == (tuple(map(date.fromisoformat, period)) if period else None)


def test_missing_post_time_keeps_place_conflict():
    checks = compare("flloods in kathmandu lead to rescue operations today", None,
                     {"location": "Gorkha", "location_source": "archive metadata"})
    assert checks["claimed_location"] == "Kathmandu"
    assert checks["geographical_consistency"] == "contradicted"
    assert checks["claimed_date_text"] == "today"
    assert checks["temporal_consistency"] == "unknown"


def test_query_extraction_preserves_partial_and_ambiguous_dates():
    from src.verification.claim_extraction import extract_claim

    clip = extract_claim(
        "After today's floods in Kathmandu, here's footage filmed in Gorkha last June.",
        "", "", POSTED,
    )
    assert clip.claimed_location == "Gorkha"
    assert clip.period == (date(2026, 6, 1), date(2026, 6, 30))
    assert clip.claimed_date is None

    uncertain = extract_claim("Floods in ktm today or yesterday", "Gorkha", "", POSTED)
    assert uncertain.claimed_location == "Kathmandu"
    assert uncertain.date_ambiguous and uncertain.claimed_date is None
