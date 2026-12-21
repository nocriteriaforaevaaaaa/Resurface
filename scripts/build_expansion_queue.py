#!/usr/bin/env python
"""Build a prioritised expansion queue for broadening the historical repository.

The indexed archive (see data/README.md) covers 285 videos in only five DB
categories (flood / landslide / fire / earthquake / other), is 42% from 2026,
and is 100% YouTube. Misclassification that involves an uncovered category,
event, year or platform therefore cannot be detected at all. This script
closes that gap *without touching the database or the FAISS index*:

1. Existing pools (already discovered, partly agent-screened, never approved):
   candidate_videos_master_checked.xlsx, candidate_videos_new_agent_checked.xlsx,
   candidate_videos_new2_agent_checked.xlsx, candidate_videos_new_rechecked.xlsx
   and the undecided rows of candidate_videos_merged.xlsx.
   Rows already approved+indexed, human-rejected in the merged sheet, or
   agent-verdict ``likely_reject`` are excluded (and counted in the report).
2. Optional fresh discovery (--discover, metadata only via yt-dlp, nothing is
   downloaded): QUERIES3 targets the categories with zero indexed videos
   (road_accident, aviation_incident, severe_weather,
   infrastructure_failure), avalanche (DB ``other``), plus a small
   earthquake pass for pre-2024 balance. Event labels follow the named
   events in outputs/nepal-events-20261214/.

Output: data/candidate_videos_expansion.xlsx (QUEUE + one sheet per reviewer,
split by matched_event per docs/TEAM_REVIEW_WORKFLOW.md section 1, plus a
README sheet), a CSV mirror, and data/expansion_report.md. Columns match the
reviewer sheets so completed rows flow through scripts/merge_reviews.py ->
scripts/import_reviewed_videos.py as usual; the extra expansion_* columns are
dropped by that merge, which is fine.

Usage:
    python scripts/build_expansion_queue.py                 # existing pools only
    python scripts/build_expansion_queue.py --discover --per-query 6
"""
from __future__ import annotations

import argparse
import csv
import re
import sys
from collections import Counter
from pathlib import Path

import openpyxl
from loguru import logger

DATA = Path(__file__).resolve().parent.parent / "data"
OUT_XLSX = DATA / "candidate_videos_expansion.xlsx"
OUT_CSV = DATA / "candidate_videos_expansion.csv"
REPORT = DATA / "expansion_report.md"
MERGED = DATA / "candidate_videos_merged.xlsx"

# Must match src.db.models.EventCategory / scripts/merge_reviews.py.
VALID_CATEGORIES = {
    "flood", "landslide", "earthquake", "fire", "severe_weather", "protest", "rally",
    "strike", "political_incident", "road_accident", "aviation_incident",
    "infrastructure_failure", "public_disorder", "security_incident",
    "emergency_response", "cultural_event", "social_event", "national_event", "other",
}
# Sheet disaster_type values that are not DB categories (see TEAM_REVIEW_WORKFLOW.md §2).
CATEGORY_MAP = {"avalanche": "other"}

# Existing pools in field-richness order: earlier pools win when fields clash,
# later pools only fill blanks. The agent_checked sheets carry segments/footage.
POOL_FILES = [
    ("new2_agent_checked", DATA / "candidate_videos_new2_agent_checked.xlsx"),
    ("master_checked", DATA / "candidate_videos_master_checked.xlsx"),
    ("new_rechecked", DATA / "candidate_videos_new_rechecked.xlsx"),
    ("new_agent_checked", DATA / "candidate_videos_new_agent_checked.xlsx"),
]

# Categories the archive needs least -> most. Computed at runtime from the
# merged sheet; these name the purpose, not a hard-coded count.
UNDERREPRESENTED_MAX = 40  # indexed videos; earthquake (23) and other (4) qualify

OUTPUT_COLUMNS = [
    "video_url", "video_title", "channel_name", "channel_url", "reliability_tier",
    "published_at", "matched_event", "disaster_type", "location", "event_date",
    "casualties_or_scale", "duration_seconds", "view_count", "confidence_note",
    "verified_real", "approved_for_dataset", "reviewer_notes", "event_category_db",
    "reviewer", "agent_verdict", "agent_confidence", "footage_type",
    "disaster_segments_mmss", "flags", "agent_evidence",
    "expansion_priority", "gap_reason", "source_pool", "discovery_query",
]

# (category, matched_event hint, location hint, [queries]) -- hints are for the
# reviewer to confirm, NOT verified labels (same convention as discover_candidates.py).
# Named events: outputs/nepal-events-20261214/Nepal-monthly-event-shortlist.xlsx
QUERIES3: list[tuple[str, str, str, list[str]]] = [
    ("road_accident", "Nepal bus crashes into rivers", "Nepal",
     ["Nepal bus plunged into river accident footage", "त्रिशूली बस दुर्घटना",
      "Nepal passenger bus fell into river 2024", "Nepal bus accident highway 2025"]),
    ("road_accident", "Pokhara-Kathmandu bus fell beside the Trishuli River (Feb 2026)", "Trishuli, Bagmati",
     ["Pokhara Kathmandu bus Trishuli river accident 2026"]),
    ("road_accident", "Passenger bus plunged into the Tamakoshi River near Lilauti (Feb 2026)", "Tamakoshi, Bagmati",
     ["Tamakoshi river bus accident Nepal 2026"]),
    ("road_accident", "Two buses collided on the BP Highway in Roshi (Apr 2025)", "BP Highway, Kavrepalanchok",
     ["BP Highway bus collision Nepal 2025"]),
    ("road_accident", "Indian tourist bus plunged into the Marsyangdi River (Aug 2024)", "Marsyangdi, Gandaki",
     ["Marsyangdi river tourist bus accident 2024"]),
    ("road_accident", "Passenger bus fell from the Rapti bridge into the river (Jan 2024)", "Rapti, Lumbini",
     ["Rapti bridge bus accident Nepal 2024"]),
    ("aviation_incident", "Yeti Airlines Flight 691 crashed near the Seti River gorge (Jan 2023)", "Pokhara, Kaski",
     ["Yeti Airlines flight 691 crash Pokhara footage", "Pokhara plane crash January 2023"]),
    ("aviation_incident", "Tara Air Twin Otter crashed in Mustang (May 2022)", "Mustang, Gandaki",
     ["Tara Air Twin Otter crash Mustang 2022"]),
    ("aviation_incident", "Saurya Airlines aircraft crashed during takeoff in Kathmandu (Jul 2024)", "Kathmandu, Bagmati",
     ["Saurya Airlines crash Kathmandu takeoff 2024"]),
    ("aviation_incident", "Air Dynasty helicopter crashed at Suryachaur (Aug 2024)", "Suryachaur, Nuwakot",
     ["Air Dynasty helicopter crash Suryachaur 2024", "helicopter crash Nepal 2024 footage"]),
    ("aviation_incident", "Helicopter accidents / rescues in Nepal", "Nepal",
     ["helicopter crash Everest region Nepal", "Nepal helicopter accident rescue footage"]),
    ("severe_weather", "Tornadoes in Nepal (Bara-Parsa Mar 2019 and later)", "Bara / Parsa, Madhesh",
     ["Nepal tornado Bara Parsa damage", "नेपाल आँधिहुरी टोर्नेडो"]),
    ("severe_weather", "Lightning strikes in Nepal", "Nepal",
     ["Nepal lightning strike deaths 2024", "चट्याङ नेपाल मृत्यु"]),
    ("severe_weather", "Windstorms and hailstorms in Nepal", "Nepal",
     ["Nepal windstorm destruction hailstorm", "असिना हावाहुरी नेपाल"]),
    ("severe_weather", "Heavy rainfall and urban waterlogging", "Kathmandu Valley / Terai",
     ["Kathmandu heavy rain waterlogging 2024", "Nepal monsoon heavy rainfall flooding streets"]),
    ("infrastructure_failure", "Bridge and building collapses in Nepal", "Nepal",
     ["Nepal bridge collapse footage", "Nepal building collapse Kathmandu"]),
    ("other", "Avalanche / snow disasters (DB category: other)", "Himalaya, Nepal",
     ["Nepal avalanche trekkers footage 2024", "Everest avalanche Nepal", "हिमपहिरो नेपाल"]),
    ("earthquake", "Bajhang earthquakes (Oct 2023)", "Bajhang, Sudurpashchim",
     ["Bajhang earthquake October 2023 damage"]),
    ("earthquake", "Other Nepal earthquakes, pre-2024 balance", "Nepal",
     ["Nepal earthquake 2021 damage footage", "Gorkha earthquake aftershock"]),
]


def video_id(url: str) -> str:
    """Canonical YouTube id from any URL spelling, else the stripped URL itself."""
    text = str(url or "").strip()
    m = re.search(r"(?:v=|youtu\.be/|/shorts/|/embed/|/v/)([\w-]{11})", text)
    return m.group(1) if m else text


def clean_url(url: str) -> str:
    """Repair hand-edited YouTube URLs (same rule as scripts/merge_reviews.py)."""
    text = str(url or "").strip().rstrip("\\").strip()
    m = re.match(r"(https://www\.youtube\.com/watch\?v=[\w-]{11})", text)
    return m.group(1) if m else text


def db_category(row: dict) -> str:
    cat = str(row.get("event_category_db") or row.get("disaster_type") or "").strip().lower()
    cat = CATEGORY_MAP.get(cat, cat)
    return cat if cat in VALID_CATEGORIES else "other"


def load_rows(path: Path) -> list[dict]:
    if not path.exists():
        logger.warning(f"missing pool file, skipping: {path}")
        return []
    rows = list(openpyxl.load_workbook(path, read_only=True, data_only=True).active.iter_rows(values_only=True))
    if not rows:
        return []
    cols = [c for c in rows[0]]
    out = []
    for values in rows[1:]:
        rec = dict(zip(cols, values))
        if rec.get("video_url"):
            rec["video_url"] = clean_url(rec["video_url"])
            out.append(rec)
    return out


def gap_priority(row: dict, indexed_counts: Counter) -> tuple[str, str]:
    """(P1|P2|P3, gap_reason) for one candidate row. Deterministic, no I/O."""
    cat = db_category(row)
    reasons: list[str] = []
    if indexed_counts.get(cat, 0) == 0:
        reasons.append(f"new category '{cat}': 0 indexed videos")
    elif indexed_counts[cat] <= UNDERREPRESENTED_MAX:
        reasons.append(f"underrepresented category '{cat}' ({indexed_counts[cat]} indexed)")

    published = str(row.get("published_at") or "")
    if published[:4].isdigit() and int(published[:4]) <= 2023:
        reasons.append("pre-2024 footage (archive is 42% from 2026)")

    verdict = str(row.get("agent_verdict") or "").strip().lower()
    footage = str(row.get("footage_type") or "").strip().lower()
    if verdict == "likely_authentic":
        reasons.append("agent-screened likely_authentic, never human-reviewed")
    if footage in {"original_footage", "cctv_or_dashcam"}:
        reasons.append(f"{footage} footage")

    if indexed_counts.get(cat, 0) == 0:
        priority = "P1"
    elif verdict == "likely_authentic" and footage in {"original_footage", "cctv_or_dashcam", ""}:
        priority = "P1"
    elif verdict == "likely_authentic" or indexed_counts.get(cat, 0) <= UNDERREPRESENTED_MAX:
        priority = "P2"
    else:
        priority = "P3"
    if not reasons:
        reasons.append("broader event coverage outside the 91 indexed incidents")
    return priority, "; ".join(reasons)


def assign_reviewers(rows: list[dict]) -> None:
    """One owner per matched_event, balanced by row count (workflow §1).

    Largest events are assigned first to whichever reviewer currently has the
    fewest rows, so hotspot events with many videos do not unbalance the split.
    """
    counts = Counter(str(r.get("matched_event") or "(blank event)") for r in rows)
    loads = {"reviewer1": 0, "reviewer2": 0, "reviewer3": 0}
    owner: dict[str, str] = {}
    for event, n in counts.most_common():
        reviewer = min(loads, key=lambda name: (loads[name], name))
        owner[event] = reviewer
        loads[reviewer] += n
    for r in rows:
        r["reviewer"] = owner[str(r.get("matched_event") or "(blank event)")]


def build_queue(
    pools: dict[str, list[dict]],
    approved_ids: set[str],
    human_rejected_ids: set[str],
    indexed_counts: Counter,
) -> tuple[list[dict], Counter]:
    """Merge pools by video id, excluding indexed / human-rejected / agent-rejected."""
    merged: dict[str, dict] = {}
    stats: Counter = Counter()
    for pool_name, rows in pools.items():
        for row in rows:
            vid = video_id(str(row.get("video_url") or ""))
            if not vid:
                continue
            if vid in approved_ids:
                stats["already_indexed"] += 1
                continue
            if vid in human_rejected_ids:
                stats["human_rejected_in_merged"] += 1
                continue
            verdict = str(row.get("agent_verdict") or "").strip().lower()
            if verdict == "likely_reject" and pool_name != "merged_undecided":
                stats["agent_likely_reject"] += 1
                continue
            stats["pool_rows_considered"] += 1
            if vid not in merged:
                # A previous expansion workbook carries its original source_pool;
                # keep it so re-runs do not lose discovery provenance.
                prior = [p for p in str(row.get("source_pool") or "").split(",") if p]
                merged[vid] = {**row, "_pools": prior + [pool_name]}
            else:
                rec = merged[vid]
                rec["_pools"].append(pool_name)
                for key, value in row.items():
                    if key == "source_pool":
                        # provenance is rebuilt from _pools below; fold this in
                        rec["_pools"].extend(p for p in str(value or "").split(",") if p)
                        continue
                    if rec.get(key) in (None, "") and value not in (None, ""):
                        rec[key] = value
    queue = []
    for rec in merged.values():
        rec["source_pool"] = ",".join(sorted(set(rec.pop("_pools"))))
        rec["event_category_db"] = db_category(rec)
        priority, reason = gap_priority(rec, indexed_counts)
        rec["expansion_priority"] = priority
        rec["gap_reason"] = reason
        # Reviewers start from blank verdicts; agent columns carry the prior screen.
        # Rows carried over from a previous expansion workbook keep any partial
        # verdict a reviewer already recorded there.
        if "previous_expansion" not in rec["source_pool"].split(","):
            rec["verified_real"] = None
            rec["approved_for_dataset"] = None
        queue.append(rec)
    assign_reviewers(queue)
    queue.sort(key=lambda r: (r["expansion_priority"], str(r.get("event_category_db")), str(r.get("video_url"))))
    stats["queue_rows"] = len(queue)
    return queue, stats


def discover(seen_ids: set[str], per_query: int, max_duration: int, since: str) -> list[dict]:
    """Metadata-only YouTube discovery for QUERIES3. Nothing is downloaded."""
    import yt_dlp

    search_opts = {"quiet": True, "skip_download": True, "extract_flat": True, "socket_timeout": 15}
    meta_opts = {"quiet": True, "skip_download": True, "noprogress": True, "socket_timeout": 15}
    since_ymd = since.replace("-", "")
    new_rows: dict[str, dict] = {}
    with yt_dlp.YoutubeDL(search_opts) as search, yt_dlp.YoutubeDL(meta_opts) as meta:
        for cat, event, loc, queries in QUERIES3:
            for query in queries:
                try:
                    res = search.extract_info(f"ytsearch{per_query}:{query}", download=False)
                except Exception as exc:  # search hiccup must not abort the pass
                    logger.warning(f"search failed {query!r}: {exc}")
                    continue
                for entry in (res or {}).get("entries", []):
                    vid = entry.get("id")
                    if not vid or vid in seen_ids or vid in new_rows:
                        continue
                    try:
                        info = meta.extract_info(f"https://www.youtube.com/watch?v={vid}", download=False)
                    except Exception:
                        continue  # private / removed / geo-blocked
                    if not info:
                        continue
                    upload = info.get("upload_date") or ""
                    if not upload or upload < since_ymd:
                        continue
                    if (info.get("duration") or 0) > max_duration:
                        continue
                    published = f"{upload[:4]}-{upload[4:6]}-{upload[6:]}"
                    new_rows[vid] = {
                        "video_url": f"https://www.youtube.com/watch?v={vid}",
                        "video_title": info.get("title"),
                        "channel_name": info.get("channel") or info.get("uploader"),
                        "channel_url": info.get("channel_url"),
                        "published_at": published,
                        "matched_event": event,
                        "disaster_type": cat,
                        "location": loc,
                        "duration_seconds": info.get("duration"),
                        "view_count": info.get("view_count"),
                        "confidence_note": f"auto-discovered via query: {query!r} -- event/location are HINTS, confirm manually",
                        "discovery_query": query,
                        "source_pool": "fresh_discovery",
                    }
                    logger.info(f"+ [{cat}] {published} {info.get('channel')} | {str(info.get('title'))[:70]}")
    return list(new_rows.values())


def write_workbook(queue: list[dict], path: Path) -> None:
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "QUEUE"
    ws.append(OUTPUT_COLUMNS)
    for rec in queue:
        ws.append([rec.get(c) for c in OUTPUT_COLUMNS])
    ws.freeze_panes = "A2"
    ws.auto_filter.ref = ws.dimensions

    readme = wb.create_sheet("README")
    for line in [
        "Expansion review queue -- fill verified_real / approved_for_dataset in YOUR sheet only.",
        "One owner per matched_event (workflow section 1). Blank = not yet reviewed.",
        "expansion_priority: P1 = zero-coverage category or agent-likely_authentic original footage;",
        "P2 = likely_authentic or underrepresented category; P3 = uncertain agent verdict.",
        "gap_reason explains what coverage gap each row fills. source_pool shows where it came from.",
        "After review: scripts/merge_reviews.py -> scripts/import_reviewed_videos.py --reviewer <you> --execute",
        "-> ONE person runs scripts/build_repository_index.py (workflow section 5). Do not edit video_url.",
    ]:
        readme.append([line])

    for reviewer in ("reviewer1", "reviewer2", "reviewer3"):
        sheet = wb.create_sheet(reviewer)
        sheet.append(OUTPUT_COLUMNS)
        for rec in queue:
            if rec.get("reviewer") == reviewer:
                sheet.append([rec.get(c) for c in OUTPUT_COLUMNS])
        sheet.freeze_panes = "A2"
        sheet.auto_filter.ref = sheet.dimensions
    wb.save(path)


def write_report(queue: list[dict], indexed_counts: Counter, stats: Counter, discovery_count: int, path: Path) -> None:
    by_priority = Counter(r["expansion_priority"] for r in queue)
    by_cat = Counter(r["event_category_db"] for r in queue)
    by_pool: Counter = Counter()
    for r in queue:
        for pool in str(r.get("source_pool", "")).split(","):
            by_pool[pool] += 1
    lines = [
        "# Repository expansion queue",
        "",
        "Generated by `scripts/build_expansion_queue.py`. **Nothing was downloaded and neither the",
        "database nor the FAISS index was touched** -- this is a human review queue only.",
        "",
        "## Why",
        "",
        "The indexed archive (285 videos, 15,563 keyframes; see `data/README.md`) covers only",
        "flood / landslide / fire / earthquake / other, is 42% from 2026, and is 100% YouTube.",
        "Reposts mislabelled with an uncovered category, event or year cannot be detected,",
        "so expansion targets those gaps first.",
        "",
        "## Indexed coverage (from candidate_videos_merged.xlsx approved rows)",
        "",
        "| DB category | Indexed videos |",
        "| --- | --- |",
    ]
    for cat in sorted(VALID_CATEGORIES):
        lines.append(f"| {cat} | {indexed_counts.get(cat, 0)} |")
    lines += [
        "",
        "## Queue composition",
        "",
        f"- Queue rows: {len(queue)} (P1={by_priority.get('P1', 0)}, P2={by_priority.get('P2', 0)}, P3={by_priority.get('P3', 0)})",
        f"- Freshly discovered this run (metadata only): {discovery_count}",
        f"- Excluded as already indexed: {stats.get('already_indexed', 0)} pool rows",
        f"- Excluded as human-rejected in merged sheet: {stats.get('human_rejected_in_merged', 0)} pool rows",
        f"- Excluded as agent likely_reject: {stats.get('agent_likely_reject', 0)} pool rows",
        "",
        "| DB category | Queue rows |",
        "| --- | --- |",
    ]
    for cat, n in by_cat.most_common():
        lines.append(f"| {cat} | {n} |")
    lines += ["", "| Source pool | Queue rows |", "| --- | --- |"]
    for pool, n in by_pool.most_common():
        lines.append(f"| {pool} | {n} |")
    lines += [
        "",
        "## Next steps (existing workflow, docs/TEAM_REVIEW_WORKFLOW.md)",
        "",
        "1. Each reviewer opens their sheet in `candidate_videos_expansion.xlsx`, watches the",
        "   videos, fills `verified_real` / `approved_for_dataset` / `reviewer_notes` and splits",
        "   `location` where known. Agent columns are a prior screen, not a verdict.",
        "2. Sync, resolve disagreements, then merge and import per reviewer:",
        "   `scripts/merge_reviews.py`, then `scripts/import_reviewed_videos.py --reviewer <name> --execute`.",
        "3. ONE person (announced in chat) runs `scripts/build_repository_index.py` to extract",
        "   keyframes/embeddings and update the FAISS index (workflow section 5).",
        "4. Re-run this script afterwards: approved rows drop out automatically.",
        "",
        "Note: categories road_accident / aviation_incident / severe_weather /",
        "infrastructure_failure are valid DB categories with zero indexed videos today;",
        "avalanche maps to DB `other` (no avalanche enum exists).",
        "Rows from `fresh_discovery` are metadata-only and have NOT been agent-screened;",
        "explainer/compilation uploads among them still need removal at review.",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def _is_true(value) -> bool:
    return value is True or str(value).strip().lower().lstrip("=").removesuffix("()") == "true"


def _is_false(value) -> bool:
    return value is False or str(value).strip().lower().lstrip("=").removesuffix("()") == "false"


def partition_previous(rows: list[dict]) -> tuple[list[dict], set[str], set[str]]:
    """Split a previous expansion workbook into (still-queued, approved, rejected).

    Rows a reviewer already approved/rejected in the expansion workbook must
    not re-enter the queue as blank rows on a re-run.
    """
    queued, approved, rejected = [], set(), set()
    for row in rows:
        vid = video_id(str(row.get("video_url") or ""))
        if not vid:
            continue
        if _is_true(row.get("approved_for_dataset")) and _is_true(row.get("verified_real")):
            approved.add(vid)
        elif _is_false(row.get("approved_for_dataset")) or _is_false(row.get("verified_real")):
            rejected.add(vid)
        else:
            queued.append(row)
    return queued, approved, rejected


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--discover", action="store_true", help="also run metadata-only YouTube discovery (QUERIES3)")
    parser.add_argument("--per-query", type=int, default=6)
    parser.add_argument("--max-duration", type=int, default=900, help="skip discovered videos longer than this (s)")
    parser.add_argument("--since", default="2021-11-25", help="earliest publish date for discovery (YYYY-MM-DD)")
    parser.add_argument("--out-xlsx", type=Path, default=OUT_XLSX)
    parser.add_argument("--out-csv", type=Path, default=OUT_CSV)
    parser.add_argument("--report", type=Path, default=REPORT)
    args = parser.parse_args(argv)

    merged_rows = load_rows(MERGED)
    approved_ids = {video_id(str(r["video_url"])) for r in merged_rows
                    if str(r.get("approved_status")).lower() == "true"}
    human_rejected_ids = {video_id(str(r["video_url"])) for r in merged_rows
                          if str(r.get("approved_status")).lower() == "false"}
    indexed_counts: Counter = Counter(
        db_category(r) for r in merged_rows if str(r.get("approved_status")).lower() == "true"
    )
    logger.info(f"merged sheet: {len(approved_ids)} approved ids, {len(human_rejected_ids)} human-rejected")

    pools: dict[str, list[dict]] = {}
    for name, path in POOL_FILES:
        pools[name] = load_rows(path)
    pools["merged_undecided"] = [r for r in merged_rows
                                 if str(r.get("approved_status")).lower() == "undecided"]

    # Re-runs must preserve previously discovered rows (they exist only in the
    # expansion workbook) and honour verdicts reviewers already recorded there.
    if args.out_xlsx.exists():
        prev_queued, prev_approved, prev_rejected = partition_previous(load_rows(args.out_xlsx))
        approved_ids |= prev_approved
        human_rejected_ids |= prev_rejected
        if prev_queued:
            pools["previous_expansion"] = prev_queued
            logger.info(f"previous expansion workbook: {len(prev_queued)} queued, "
                        f"{len(prev_approved)} approved, {len(prev_rejected)} rejected")

    discovery_rows: list[dict] = []
    if args.discover:
        seen = set(approved_ids) | set(human_rejected_ids)
        for rows in pools.values():
            seen.update(video_id(str(r.get("video_url") or "")) for r in rows)
        # Also skip anything already in any candidate sheet (previous discoveries).
        for sheet_path in DATA.glob("candidate_videos*.xlsx"):
            seen.update(video_id(str(r.get("video_url") or "")) for r in load_rows(sheet_path))
        logger.info(f"discovery: {len(seen)} existing video ids will be skipped")
        discovery_rows = discover(seen, args.per_query, args.max_duration, args.since)
        pools["fresh_discovery"] = discovery_rows
        logger.info(f"discovery: {len(discovery_rows)} new candidate(s)")

    queue, stats = build_queue(pools, approved_ids, human_rejected_ids, indexed_counts)
    write_workbook(queue, args.out_xlsx)
    with open(args.out_csv, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=OUTPUT_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(queue)
    write_report(queue, indexed_counts, stats, len(discovery_rows), args.report)
    logger.success(f"queue: {len(queue)} rows -> {args.out_xlsx}, {args.out_csv}, {args.report}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
