"""Merge the per-reviewer candidate sheets into one master list and report what's left.

Reads data/candidate_videos_reviewer*.xlsx (never modifies them) and writes
data/candidate_videos_merged.xlsx, plus a printed summary of approved / rejected /
undecided rows so the group knows exactly what still needs a decision before import.

Usage: python scripts/merge_reviews.py
"""
from __future__ import annotations

import glob
import re
import sys
from collections import Counter
from pathlib import Path

import openpyxl

DATA = Path(__file__).resolve().parent.parent / "data"
OUT = DATA / "candidate_videos_merged.xlsx"

# Must match src.db.models.EventCategory; disaster_type values outside it map to "other".
VALID_CATEGORIES = {
    "flood", "landslide", "earthquake", "fire", "severe_weather", "protest", "rally",
    "strike", "political_incident", "road_accident", "aviation_incident",
    "infrastructure_failure", "public_disorder", "security_incident",
    "emergency_response", "cultural_event", "social_event", "national_event", "other",
}


def _flag(value) -> str:
    """Normalise a TRUE/FALSE cell: 'true' | 'false' | 'undecided' (blank, NOT SURE, ...)."""
    # Sheets exports can store the dropdown value as a formula, e.g. "=TRUE()".
    text = str(value).strip().lower().lstrip("=").removesuffix("()")
    if value is True or text == "true":
        return "true"
    if value is False or text == "false":
        return "false"
    return "undecided"


# Channels whose name was empty in discovery (yt-dlp returned none); looked up once on 2026-11-27.
_CHANNEL_NAMES = {
    "UCA1Xs0ZbErLo44A741cCwGA": "Color Of Nepal",
    "UCUqPfuazooXwens-WvS06rw": "Info khabar",
}


def _clean_url(url) -> str:
    """Repair hand-edited YouTube URLs: stray whitespace/backslashes, and an extra typed character
    after the 11-character video id. Non-YouTube URLs are only stripped."""
    text = str(url).strip().rstrip("\\").strip()
    m = re.match(r"(https://www\.youtube\.com/watch\?v=[\w-]{11})", text)
    return m.group(1) if m else text


def _master_metadata() -> dict[str, dict]:
    """channel_name / channel_url from the pre-review master sheet, used only to fill cells a
    reviewer left blank (the import needs a channel name to create the source)."""
    path = DATA / "candidate_videos_master_checked.xlsx"
    if not path.exists():
        return {}
    rows = list(openpyxl.load_workbook(path, read_only=True).active.iter_rows(values_only=True))
    cols = list(rows[0])
    return {r[cols.index("video_url")]: dict(zip(cols, r)) for r in rows[1:] if r[cols.index("video_url")]}


def main() -> int:
    files = sorted(glob.glob(str(DATA / "candidate_videos_reviewer*.xlsx")))
    if not files:
        print("No reviewer files found in data/", file=sys.stderr)
        return 1

    master = _master_metadata()
    repaired: list[str] = []
    header: list[str] | None = None
    merged: dict[str, dict] = {}
    duplicates: list[str] = []

    for f in files:
        reviewer = Path(f).stem.replace("candidate_videos_", "")
        rows = list(openpyxl.load_workbook(f, read_only=True).active.iter_rows(values_only=True))
        cols = [c for c in rows[0] if c]
        if header is None:
            header = cols
        for values in rows[1:]:
            rec = dict(zip(cols, values))
            url = rec.get("video_url")
            if not url:
                continue  # trailing blank rows
            clean = _clean_url(url)
            if clean != url:
                repaired.append(f"{url!r} -> {clean}")
                rec["video_url"] = url = clean
            if not rec.get("channel_name"):
                cid = str(rec.get("channel_url") or "").rsplit("/", 1)[-1]
                if cid in _CHANNEL_NAMES:
                    rec["channel_name"] = _CHANNEL_NAMES[cid]
                    repaired.append(f"blank channel_name set to {_CHANNEL_NAMES[cid]!r}: {url}")
            for col in ("channel_name", "channel_url"):
                if not rec.get(col) and master.get(url, {}).get(col):
                    rec[col] = master[url][col]
                    repaired.append(f"blank {col} filled from master: {url}")
            if url in merged:
                duplicates.append(url)
                continue
            rec["reviewer"] = reviewer
            cat = rec.get("event_category_db") or rec.get("disaster_type")
            rec["event_category_db"] = cat if cat in VALID_CATEGORIES else "other"
            rec["approved_status"] = _flag(rec.get("approved_for_dataset"))
            rec["verified_status"] = _flag(rec.get("verified_real"))
            merged[url] = rec

    for note in repaired:
        print(f"  REPAIRED {note}")
    out_cols = [c for c in (header or []) if c != "event_category_db"] + [
        "event_category_db", "reviewer", "verified_status", "approved_status",
    ]
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.append(out_cols)
    for rec in merged.values():
        ws.append([rec.get(c) for c in out_cols])
    wb.save(OUT)

    status = Counter(r["approved_status"] for r in merged.values())
    print(f"Merged {len(merged)} unique videos from {len(files)} files -> {OUT.name}")
    print(f"  approved: {status['true']}   rejected: {status['false']}   undecided: {status['undecided']}")
    if duplicates:
        print(f"  DUPLICATE video_urls skipped ({len(duplicates)}): {duplicates}")
    for rec in merged.values():
        if rec["approved_status"] == "undecided":
            print(f"  undecided [{rec['reviewer']}] approved={rec.get('approved_for_dataset')!r} "
                  f"verified={rec.get('verified_real')!r} {rec['video_url']}")
        elif rec["approved_status"] == "true" and rec["verified_status"] != "true":
            print(f"  CHECK approved but verified_real={rec.get('verified_real')!r} "
                  f"[{rec['reviewer']}] {rec['video_url']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
