"""Expansion queue builder: gap priorities, exclusions, reviewer assignment."""

import importlib.util
from collections import Counter
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "build_expansion_queue.py"
_spec = importlib.util.spec_from_file_location("build_expansion_queue", SCRIPT)
mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mod)

INDEXED = Counter({"flood": 129, "landslide": 67, "fire": 63, "earthquake": 23, "other": 4})


@pytest.mark.parametrize(
    "url",
    [
        "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
        "https://www.youtube.com/watch?v=dQw4w9WgXcQ&t=42s",
        "https://youtu.be/dQw4w9WgXcQ",
        "https://www.youtube.com/shorts/dQw4w9WgXcQ",
    ],
)
def test_video_id_extracts_canonical_id(url):
    assert mod.video_id(url) == "dQw4w9WgXcQ"


def test_db_category_maps_avalanche_to_other():
    assert mod.db_category({"disaster_type": "avalanche"}) == "other"
    assert mod.db_category({"disaster_type": "road_accident"}) == "road_accident"
    assert mod.db_category({"disaster_type": "bogus"}) == "other"


def test_zero_coverage_category_is_p1():
    priority, reason = mod.gap_priority({"disaster_type": "aviation_incident"}, INDEXED)
    assert priority == "P1"
    assert "0 indexed" in reason


def test_likely_authentic_original_footage_is_p1():
    row = {"disaster_type": "flood", "agent_verdict": "likely_authentic", "footage_type": "original_footage"}
    priority, _ = mod.gap_priority(row, INDEXED)
    assert priority == "P1"


def test_uncertain_studio_footage_is_p3():
    row = {"disaster_type": "flood", "agent_verdict": "uncertain", "footage_type": "studio_plus_footage"}
    priority, _ = mod.gap_priority(row, INDEXED)
    assert priority == "P3"


def _row(url, **kw):
    return {"video_url": url, **kw}


def test_build_queue_excludes_indexed_rejected_and_agent_rejects():
    pools = {
        "pool_a": [
            _row("https://www.youtube.com/watch?v=AAAAAAAAAAA", disaster_type="flood"),
            _row("https://www.youtube.com/watch?v=BBBBBBBBBBB", disaster_type="flood"),
            _row("https://www.youtube.com/watch?v=CCCCCCCCCCC", disaster_type="flood", agent_verdict="likely_reject"),
            _row("https://www.youtube.com/watch?v=DDDDDDDDDDD", disaster_type="earthquake",
                 agent_verdict="likely_authentic", footage_type="original_footage"),
        ]
    }
    queue, stats = mod.build_queue(
        pools,
        approved_ids={"AAAAAAAAAAA"},
        human_rejected_ids={"BBBBBBBBBBB"},
        indexed_counts=INDEXED,
    )
    assert [r["video_url"] for r in queue] == ["https://www.youtube.com/watch?v=DDDDDDDDDDD"]
    assert queue[0]["expansion_priority"] == "P1"
    assert stats["already_indexed"] == 1
    assert stats["human_rejected_in_merged"] == 1
    assert stats["agent_likely_reject"] == 1


def test_build_queue_dedupes_across_pools_and_keeps_provenance():
    pools = {
        "pool_a": [_row("https://youtu.be/DDDDDDDDDDD", disaster_type="earthquake")],
        "previous_expansion": [
            _row("https://www.youtube.com/watch?v=DDDDDDDDDDD", disaster_type="earthquake",
                 source_pool="fresh_discovery", verified_real=True)
        ],
    }
    queue, _ = mod.build_queue(pools, set(), set(), INDEXED)
    assert len(queue) == 1
    assert set(queue[0]["source_pool"].split(",")) == {"pool_a", "previous_expansion", "fresh_discovery"}
    # Partial verdict recorded in the previous workbook survives a re-run.
    assert queue[0]["verified_real"] is True


def test_assign_reviewers_one_owner_per_event_and_balanced():
    rows = (
        [{"matched_event": "big event"} for _ in range(30)]
        + [{"matched_event": "small a"} for _ in range(3)]
        + [{"matched_event": "small b"} for _ in range(3)]
        + [{"matched_event": "small c"} for _ in range(3)]
    )
    mod.assign_reviewers(rows)
    owners = {}
    for r in rows:
        owners.setdefault(r["matched_event"], set()).add(r["reviewer"])
    assert all(len(v) == 1 for v in owners.values())
    loads = Counter(r["reviewer"] for r in rows)
    assert max(loads.values()) - min(loads.values()) <= 30  # big event is indivisible


def test_partition_previous_honours_recorded_verdicts():
    rows = [
        _row("https://www.youtube.com/watch?v=AAAAAAAAAAA"),
        _row("https://www.youtube.com/watch?v=BBBBBBBBBBB", verified_real=True, approved_for_dataset=True),
        _row("https://www.youtube.com/watch?v=CCCCCCCCCCC", verified_real=False),
    ]
    queued, approved, rejected = mod.partition_previous(rows)
    assert len(queued) == 1
    assert approved == {"BBBBBBBBBBB"}
    assert rejected == {"CCCCCCCCCCC"}
