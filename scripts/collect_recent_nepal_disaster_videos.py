#!/usr/bin/env python
"""Collect recent YouTube candidates into a separate review sheet.

Uses the official YouTube Data API v3, searches Nepal disaster coverage from the
last three years, and never modifies the source worksheet. Reviewer decisions
are deliberately left blank. Status fields are Excel formulas.

Usage:
    Add YOUTUBE_DATA_API_KEY=... to .env, then run:
    python scripts/collect_recent_nepal_disaster_videos.py
"""
from __future__ import annotations

import os
import re
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import urlparse, parse_qs

import requests
from dotenv import load_dotenv
import openpyxl
from openpyxl.formula.translate import Translator

ROOT = Path(__file__).resolve().parents[1]
WORKBOOK = ROOT / "data" / "candidate_videos_merged.xlsx"
OUTPUT = ROOT / "data" / "candidate_videos_recent.xlsx"
SHEET = "recent_youtube_candidates"
API = "https://www.googleapis.com/youtube/v3"
MAX_PER_QUERY = 50

# Searches target reports and field footage, not generic compilations. The
# disaster names cover events in the rolling three-year window and ongoing hazards.
SEARCHES = [
    ("2023 Jajarkot earthquake Nepal footage news", "earthquake", "Jajarkot-Rukum West Earthquake"),
    ("Nepal earthquake 2024 2025 news footage", "earthquake", "Nepal earthquake"),
    ("Nepal floods landslides September 2024 Kathmandu footage", "flood", "September 2024 Nepal floods and landslides"),
    ("Nepal flood landslide 2025 news footage", "flood", "Nepal flood/landslide"),
    ("Nepal flood landslide 2026 news footage", "flood", "Nepal flood/landslide"),
    ("Nepal landslide rescue 2024 news", "landslide", "Nepal landslide"),
    ("Nepal landslide rescue 2025 news", "landslide", "Nepal landslide"),
    ("Nepal landslide rescue 2026 news", "landslide", "Nepal landslide"),
    ("Nepal wildfire forest fire 2024 news", "fire", "Nepal wildfire"),
    ("Nepal wildfire forest fire 2025 news", "fire", "Nepal wildfire"),
    ("Nepal wildfire forest fire 2026 news", "fire", "Nepal wildfire"),
    ("Nepal glacial lake outburst flood 2023 2024 footage", "flood", "Nepal glacial flood"),
    ("Nepal avalanche 2024 2025 news footage", "severe_weather", "Nepal avalanche"),
    ("Nepal storm extreme rainfall disaster 2025 2026", "severe_weather", "Nepal severe weather"),
]

HEADERS = [
    "video_url", "video_title", "channel_name", "channel_url", "reliability_tier",
    "published_at", "matched_event", "disaster_type", "location", "event_date",
    "casualties_or_scale", "duration_seconds", "view_count", "confidence_note",
    "verified_real", "approved_for_dataset", "reviewer_notes", "event_category_db",
    "reviewer", "verified_status", "approved_status",
]


def video_id(url: str | None) -> str | None:
    if not url:
        return None
    parsed = urlparse(url)
    if parsed.hostname in {"youtu.be", "www.youtu.be"}:
        return parsed.path.strip("/").split("/")[0]
    if parsed.hostname and parsed.hostname.endswith("youtube.com"):
        if parsed.path == "/watch":
            return parse_qs(parsed.query).get("v", [None])[0]
        m = re.match(r"/(?:shorts|live|embed)/([^/?]+)", parsed.path)
        if m:
            return m.group(1)
    return None


def api_get(resource: str, key: str, **params):
    response = requests.get(f"{API}/{resource}", params={"key": key, **params}, timeout=30)
    response.raise_for_status()
    return response.json()


def existing_ids(ws) -> set[str]:
    cols = {c.value: c.column for c in ws[1] if c.value}
    col = cols.get("video_url")
    if not col:
        raise ValueError("Source sheet has no video_url column")
    return {vid for (url,) in ws.iter_rows(min_row=2, min_col=col, max_col=col, values_only=True)
            if (vid := video_id(url))}


def make_sheet(wb, source):
    if SHEET in wb.sheetnames:
        ws = wb[SHEET]
    else:
        ws = wb.create_sheet(SHEET)
    # Synchronize header order to source, retaining the source's layout and style.
    source_headers = [c.value for c in source[1]]
    if source_headers != HEADERS:
        raise ValueError("Source header layout differs from expected 21-column review schema")
    if ws.max_row == 1:
        for col, value in enumerate(source_headers, 1):
            ws.cell(1, col, value)
            src = source.cell(1, col)
            dst = ws.cell(1, col)
            if src.has_style:
                dst._style = src._style
            if src.number_format:
                dst.number_format = src.number_format
        for letter, dim in source.column_dimensions.items():
            ws.column_dimensions[letter].width = dim.width
            ws.column_dimensions[letter].hidden = dim.hidden
        for col in range(1, len(HEADERS) + 1):
            src = source.cell(2, col)
            dst = ws.cell(2, col)
            if src.has_style:
                dst._style = src._style
        ws.cell(2, 20, '=IF(O2="","undecided",IF(LOWER(O2&"")="true","true",IF(LOWER(O2&"")="false","false","undecided")))')
        ws.cell(2, 21, '=IF(P2="","undecided",IF(LOWER(P2&"")="true","true",IF(LOWER(P2&"")="false","false","undecided")))')
        ws.freeze_panes = "A2"
        ws.auto_filter.ref = "A1:U2"
    return ws


def main() -> int:
    load_dotenv(ROOT / ".env")
    key = os.getenv("YOUTUBE_DATA_API_KEY", "").strip()
    if not WORKBOOK.exists():
        print(f"Workbook not found: {WORKBOOK}", file=sys.stderr)
        return 2

    wb = openpyxl.load_workbook(WORKBOOK)
    source = wb["Sheet"]
    old_ids = existing_ids(source)
    if OUTPUT.exists():
        output_wb = openpyxl.load_workbook(OUTPUT)
    else:
        output_wb = openpyxl.Workbook()
        output_wb.active.title = SHEET
    ws = make_sheet(output_wb, source)
    old_ids.update(existing_ids(ws))
    if not key:
        output_wb.save(OUTPUT)
        print(f"Created {OUTPUT.name} with an empty '{SHEET}' review sheet. Add YOUTUBE_DATA_API_KEY to .env and run again to collect candidates.")
        return 2
    seen = set(old_ids)

    now = datetime.now(timezone.utc)
    cutoff = now - timedelta(days=365 * 3)
    after = cutoff.strftime("%Y-%m-%dT%H:%M:%SZ")
    found: dict[str, tuple[dict, str, str]] = {}
    # Deduplicate by immutable YouTube video ID across all queries and the source sheet.
    for query, category, event in SEARCHES:
        data = api_get("search", key, part="snippet", type="video", q=query,
                       regionCode="NP", relevanceLanguage="en", maxResults=MAX_PER_QUERY,
                       publishedAfter=after, order="relevance")
        for item in data.get("items", []):
            vid = item.get("id", {}).get("videoId")
            if not vid or vid in seen:
                continue
            seen.add(vid)
            found[vid] = (item, category, event)

    details: dict[str, dict] = {}
    ids = list(found)
    for start in range(0, len(ids), 50):
        batch = ids[start:start + 50]
        data = api_get("videos", key, part="snippet,contentDetails,statistics", id=",".join(batch))
        for item in data.get("items", []):
            details[item["id"]] = item

    channels: dict[str, dict] = {}
    for start in range(0, len(ids), 50):
        batch = ids[start:start + 50]
        channel_ids = list({details[v]["snippet"].get("channelId") for v in batch if v in details})
        if channel_ids:
            data = api_get("channels", key, part="snippet", id=",".join(channel_ids))
            channels.update({c["id"]: c for c in data.get("items", [])})

    added = 0
    for vid, (search_item, category, event) in found.items():
        item = details.get(vid)
        if not item:
            continue
        sn = item["snippet"]
        channel_id = sn.get("channelId", "")
        channel = channels.get(channel_id, {}).get("snippet", {})
        published = datetime.fromisoformat(sn["publishedAt"].replace("Z", "+00:00"))
        if published < cutoff:
            continue
        duration = item.get("contentDetails", {}).get("duration", "")
        seconds = parse_duration(duration)
        if seconds < 15:  # skip micro-clips that are rarely useful for event verification
            continue
        title = sn.get("title", "")
        description = sn.get("description", "")
        note = ("API search metadata matched a Nepal disaster query; upload is within the three-year window. "
                "This is a candidate only: confirm the footage, event/location, date and source by viewing it.")
        loc = sn.get("liveBroadcastContent", "")
        values = {
            "video_url": f"https://www.youtube.com/watch?v={vid}",
            "video_title": title,
            "channel_name": sn.get("channelTitle", ""),
            "channel_url": f"https://www.youtube.com/channel/{channel_id}" if channel_id else "",
            "reliability_tier": None,
            "published_at": published.strftime("%Y-%m-%d"),
            "matched_event": event,
            "disaster_type": category,
            "location": "Nepal (confirm specific location from video/source)",
            "event_date": None,
            "casualties_or_scale": None,
            "duration_seconds": seconds,
            "view_count": int(item.get("statistics", {}).get("viewCount", 0)),
            "confidence_note": note,
            "verified_real": None,
            "approved_for_dataset": None,
            "reviewer_notes": None,
            "event_category_db": category,
            "reviewer": None,
            "verified_status": None,
            "approved_status": None,
        }
        row = [values.get(h) for h in HEADERS]
        ws.append(row)
        r = ws.max_row
        for col in range(1, len(HEADERS) + 1):
            src = source.cell(2, col)
            dst = ws.cell(r, col)
            if src.has_style:
                dst._style = src._style
        # Leave reviewer inputs empty; status formulas respond to their values.
        ws.cell(r, 20, f'=IF(O{r}="","undecided",IF(LOWER(O{r}&"")="true","true",IF(LOWER(O{r}&"")="false","false","undecided")))')
        ws.cell(r, 21, f'=IF(P{r}="","undecided",IF(LOWER(P{r}&"")="true","true",IF(LOWER(P{r}&"")="false","false","undecided")))')
        for col in (20, 21):
            ws.cell(r, col)._style = source.cell(2, col)._style
        added += 1
    ws.auto_filter.ref = f"A1:U{ws.max_row}"
    output_wb.save(OUTPUT)
    print(f"Added {added} unique candidates to '{OUTPUT.name}' / '{SHEET}'. Source workbook was not changed.")
    return 0


def parse_duration(value: str) -> int:
    match = re.fullmatch(r"PT(?:(\d+)H)?(?:(\d+)M)?(?:(\d+)S)?", value or "")
    if not match:
        return 0
    h, m, s = (int(x or 0) for x in match.groups())
    return h * 3600 + m * 60 + s


if __name__ == "__main__":
    raise SystemExit(main())
