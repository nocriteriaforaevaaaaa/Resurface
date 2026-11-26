#!/usr/bin/env python
"""Discover new Nepal disaster video candidates (metadata only -- nothing is downloaded
and the DB / FAISS index are never touched).

Writes data/candidate_videos_new.xlsx using the same columns as the reviewer sheets
(see docs/TEAM_REVIEW_WORKFLOW.md), with verified_real / approved_for_dataset left blank
for a human to fill in. URLs already present in any existing candidate sheet (approved or
rejected) are skipped, as are videos published outside the window.

Usage:
    python scripts/discover_candidates.py --dry-run          # list queries only
    python scripts/discover_candidates.py --per-query 12
    python scripts/discover_candidates.py --since 2021-11-25 --categories earthquake fire
"""
from __future__ import annotations

import argparse
import glob
from datetime import datetime
from pathlib import Path

import openpyxl
from loguru import logger

DATA = Path(__file__).resolve().parent.parent / "data"
OUT = DATA / "candidate_videos_new.xlsx"

COLUMNS = [
    "video_url", "video_title", "channel_name", "channel_url", "reliability_tier",
    "published_at", "matched_event", "disaster_type", "location", "event_date",
    "casualties_or_scale", "duration_seconds", "view_count", "confidence_note",
    "verified_real", "approved_for_dataset", "reviewer_notes", "event_category_db",
]

# (category, matched_event hint, location hint, [queries]). Hints are for the reviewer
# to confirm -- they are NOT verified labels.
QUERIES: list[tuple[str, str, str, list[str]]] = [
    ("earthquake", "Jajarkot-Rukum West Earthquake (Nov 2023)", "Jajarkot / Rukum West, Karnali",
     ["Jajarkot earthquake 2023 footage", "जाजरकोट भूकम्प", "Rukum West earthquake damage"]),
    ("earthquake", "Doti Earthquake (Nov 2022)", "Doti, Sudurpashchim",
     ["Doti earthquake November 2022", "डोटी भूकम्प"]),
    ("earthquake", "Tibet-Nepal border earthquake felt in Nepal (Jan 2025)", "Kathmandu / Sindhupalchok / Rasuwa",
     ["Nepal earthquake January 2025 Kathmandu tremors", "भूकम्प काठमाडौं 2025 कम्पन"]),
    ("earthquake", "Other Nepal earthquakes", "Nepal",
     ["Nepal earthquake CCTV footage", "Bajhang earthquake Nepal", "Nepal earthquake 2024"]),
    ("fire", "Nepal forest fires", "Nepal",
     ["Nepal forest fire 2024", "Nepal forest fire 2025", "Nepal jungle fire Chitwan", "डढेलो नेपाल"]),
    ("fire", "Kathmandu / urban fires", "Kathmandu / Nepal",
     ["Kathmandu fire building", "Nepal market fire", "आगलागी काठमाडौं", "Nepal factory fire"]),
    ("fire", "Gen Z protest fires (Sept 2025)", "Kathmandu",
     ["Singha Durbar fire Kathmandu", "Nepal parliament set on fire protest"]),
    ("flood", "Nepal floods", "Nepal",
     ["Nepal flood 2022 video", "Nepal flood 2023 video", "Nepal flood 2025 video", "Nepal flash flood footage",
      "बाढी नेपाल", "Koshi river flood Nepal", "Narayani river flood Nepal"]),
    ("flood", "Glacial lake outburst floods", "Nepal / Tibet border",
     ["Nepal glacial lake outburst flood", "Melamchi flood video", "Bhote Koshi flood"]),
    ("landslide", "Nepal landslides", "Nepal",
     ["Nepal landslide 2022", "Nepal landslide 2023", "Nepal landslide 2025", "Nepal landslide highway",
      "पहिरो नेपाल", "Mugling Narayanghat landslide", "Karnali highway landslide"]),
    ("other", "Avalanche / snow disasters", "Himalaya, Nepal",
     ["Nepal avalanche 2024", "Nepal avalanche Manang", "Nepal snowstorm trekkers"]),
]


# Second, wider pass: per-year, per-district hotspots, Nepali terms, and other disaster types.
Y = ["2022", "2023", "2024", "2025", "2026"]
QUERIES2: list[tuple[str, str, str, list[str]]] = [
    ("flood", "Nepal floods by year", "Nepal",
     [f"Nepal flood {y} news" for y in Y] + [f"नेपाल बाढी {y}" for y in ("२०७९", "२०८०", "२०८१", "२०८२")]),
    ("flood", "Flood hotspots", "Terai / hills, Nepal",
     ["Sunsari Saptari Koshi flood Nepal", "Dang Rapti river flood Nepal", "Kailali Bardiya Karnali flood Nepal",
      "Rautahat Bara Parsa flood Nepal", "Pokhara Seti river flood", "Sindhupalchok flood Nepal",
      "Kathmandu Bagmati river flood", "Myagdi Kaligandaki flood", "Darchula Mahakali flood",
      "Nepal bridge washed away flood", "Nepal flood drone footage", "Nepal flood rescue helicopter"]),
    ("landslide", "Nepal landslides by year", "Nepal",
     [f"Nepal landslide {y} news" for y in Y] + [f"नेपाल पहिरो {y}" for y in ("२०७९", "२०८०", "२०८१", "२०८२")]),
    ("landslide", "Landslide hotspots", "Nepal",
     ["Sindhupalchok landslide", "Dhading landslide highway", "Mugling landslide bus", "Rasuwa landslide road",
      "Myagdi landslide Nepal", "Bajura Bajhang landslide", "Kaski Pokhara landslide", "Arniko highway landslide",
      "Siddhartha highway landslide", "BP highway landslide Nepal", "Nepal landslide CCTV", "Nepal landslide drone"]),
    ("fire", "Nepal fires by year", "Nepal",
     [f"Nepal forest fire {y}" for y in Y] + [f"Nepal fire accident {y}" for y in Y]),
    ("fire", "Fire hotspots", "Nepal",
     ["Pashupatinath fire", "Birgunj fire", "Bhaktapur fire", "Pokhara fire", "Lalitpur fire", "Dharan Biratnagar fire",
      "Nepal petrol pump fire", "Nepal gas cylinder blast fire", "Nepal hospital fire", "Nepal factory warehouse fire",
      "Nepal national park fire Chitwan Bardiya", "Nepal Shivapuri forest fire", "Nepal hillside burning night"]),
    ("earthquake", "Nepal earthquakes by year", "Nepal",
     [f"Nepal earthquake {y}" for y in Y] + ["Nepal earthquake Sindhupalchok 2025", "Nepal earthquake Gorkha 2021",
      "Nepal earthquake Bajhang 2023", "Nepal earthquake Kathmandu shaking CCTV", "Nepal earthquake aftershock rescue",
      "भूकम्प नेपाल घर भत्कियो", "Nepal earthquake relief Jajarkot tents"]),
    ("other", "Avalanche / glacier / snow", "Himalaya, Nepal",
     ["Nepal avalanche trekkers", "Nepal avalanche Everest", "Nepal avalanche Annapurna", "Nepal avalanche Dhaulagiri",
      "Nepal glacier collapse", "Nepal snow storm Mustang Manang", "Nepal GLOF Thame", "हिमपहिरो नेपाल"]),
    ("severe_weather", "Storms / hail / lightning", "Nepal",
     ["Nepal hailstorm", "Nepal windstorm destruction", "Nepal lightning deaths", "Nepal cold wave Terai",
      "Nepal heavy rain waterlogging Kathmandu", "Nepal drought", "हावाहुरी नेपाल", "असिना नेपाल"]),
    ("infrastructure_failure", "Infrastructure collapse", "Nepal",
     ["Nepal bridge collapse", "Nepal dam breach", "Nepal building collapse"]),
]


def existing_urls() -> set[str]:
    urls: set[str] = set()
    for f in glob.glob(str(DATA / "candidate_videos*.xlsx")):
        rows = list(openpyxl.load_workbook(f, read_only=True).active.iter_rows(values_only=True))
        if not rows:
            continue
        idx = list(rows[0]).index("video_url")
        urls.update(r[idx] for r in rows[1:] if r[idx])
    return urls


def fetch_meta(url: str, ydl) -> dict | None:
    try:
        return ydl.extract_info(url, download=False)
    except Exception as exc:  # private / removed / geo-blocked
        logger.warning(f"metadata failed {url}: {exc}")
        return None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--since", default="2021-11-25", help="earliest publish date (YYYY-MM-DD)")
    ap.add_argument("--per-query", type=int, default=10)
    ap.add_argument("--categories", nargs="*", help="limit to these categories")
    ap.add_argument("--max-duration", type=int, default=900, help="skip videos longer than this (s)")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--set", type=int, choices=(1, 2), default=1, help="query set (2 = wider second pass)")
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()

    since = datetime.strptime(args.since, "%Y-%m-%d").strftime("%Y%m%d")
    plan = [q for q in (QUERIES if args.set == 1 else QUERIES2) if not args.categories or q[0] in args.categories]
    if args.dry_run:
        for cat, ev, _, qs in plan:
            for q in qs:
                print(f"{cat:<10} {ev[:45]:<45} {q}")
        return

    import yt_dlp

    seen = existing_urls()
    logger.info(f"{len(seen)} URLs already in candidate sheets will be skipped")
    search_opts = {"quiet": True, "skip_download": True, "extract_flat": True}
    meta_opts = {"quiet": True, "skip_download": True, "noprogress": True}
    new_rows: dict[str, list] = {}

    with yt_dlp.YoutubeDL(search_opts) as search, yt_dlp.YoutubeDL(meta_opts) as meta:
        for cat, event, loc, queries in plan:
            for q in queries:
                try:
                    res = search.extract_info(f"ytsearch{args.per_query}:{q}", download=False)
                except Exception as exc:
                    logger.error(f"search failed '{q}': {exc}")
                    continue
                for e in (res or {}).get("entries", []):
                    vid = e.get("id")
                    url = f"https://www.youtube.com/watch?v={vid}"
                    if not vid or url in seen or url in new_rows:
                        continue
                    info = fetch_meta(url, meta)
                    if not info:
                        continue
                    up = info.get("upload_date") or ""
                    if not up or up < since:
                        continue
                    if (info.get("duration") or 0) > args.max_duration:
                        continue
                    published = f"{up[:4]}-{up[4:6]}-{up[6:]}"
                    new_rows[url] = [
                        url, info.get("title"), info.get("channel") or info.get("uploader"),
                        info.get("channel_url"), None, published, event, cat, loc, None, None,
                        info.get("duration"), info.get("view_count"),
                        f"auto-discovered via query: {q!r} -- event/location are HINTS, confirm manually",
                        None, None, None, cat if cat != "other" else "other",
                    ]
                    logger.info(f"+ [{cat}] {published} {info.get('channel')} | {info.get('title')[:70]}")

    wb = openpyxl.Workbook()
    ws = wb.active
    ws.append(COLUMNS)
    for r in sorted(new_rows.values(), key=lambda r: (r[7], r[5])):
        ws.append(r)
    wb.save(args.out)
    logger.success(f"Wrote {len(new_rows)} new candidate(s) -> {args.out}")


if __name__ == "__main__":
    main()
