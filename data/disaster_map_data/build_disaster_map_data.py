#!/usr/bin/env python3
"""
Build map-ready data for the Nepal disaster map page.

Usage:  python3 build_disaster_map_data.py candidate_videos_merged.xlsx out_dir

Reads the reviewer spreadsheet, keeps rows where verified_status == 'true' AND
approved_status == 'true', maps free-text `location` to the 77 districts,
collapses duplicate event labels into canonical events, normalizes dates, and
writes:
  disaster_map_data.json        -> what the web page loads
  location_district_lookup.csv  -> every raw location string and how it was mapped (review this)
  event_merges_review.csv       -> every canonical event and the raw labels merged into it (review this)
  video_location_review.csv     -> one row per video: raw location, auto-mapped districts, blank `correct_districts` column

Manual fixes: put corrections in location_overrides.csv (next to the xlsx, or pass its path as argv[3]) with
columns  video_url, correct_districts, note.  correct_districts = district names separated by ';'
(use the 77 names in the map data, e.g. Chitwan; Rukum West) or NONE to take the video off the map.
Overrides win over every automatic rule. video_location_review.csv has exactly these columns, so you can
fill it in, save it as location_overrides.csv, and re-run.
"""
import csv, json, re, sys, os
from collections import Counter, defaultdict
import pandas as pd

SRC, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)
OVR_PATH = sys.argv[3] if len(sys.argv) > 3 else os.path.join(os.path.dirname(os.path.abspath(SRC)), "location_overrides.csv")

# ---------------------------------------------------------------- districts (77, post-2015)
PROVINCES = {
    "Koshi": "Bhojpur Dhankuta Ilam Jhapa Khotang Morang Okhaldhunga Panchthar Sankhuwasabha Solukhumbu Sunsari Taplejung Terhathum Udayapur",
    "Madhesh": "Saptari Siraha Dhanusha Mahottari Sarlahi Rautahat Bara Parsa",
    "Bagmati": "Sindhuli Ramechhap Dolakha Sindhupalchok Kavrepalanchok Lalitpur Bhaktapur Kathmandu Nuwakot Rasuwa Dhading Makwanpur Chitwan",
    "Gandaki": "Gorkha Lamjung Tanahun Syangja Kaski Manang Mustang Myagdi Parbat Baglung Nawalpur",
    "Lumbini": "Parasi Rupandehi Kapilvastu Palpa Arghakhanchi Gulmi Pyuthan Rolpa|Rukum East Dang Banke Bardiya",
    "Karnali": "Rukum West|Salyan Surkhet Dailekh Jajarkot Dolpa Jumla Kalikot Mugu Humla",
    "Sudurpashchim": "Bajura Bajhang Achham Doti Kailali Kanchanpur Dadeldhura Baitadi Darchula",
}
DISTRICTS = {}  # name -> province
for prov, txt in PROVINCES.items():
    # "Rukum East" / "Rukum West" are two-word names; everything else is one token
    flat = txt.replace("|", " ").split()
    out, i = [], 0
    while i < len(flat):
        if flat[i] == "Rukum" and i + 1 < len(flat):
            out.append("Rukum " + flat[i + 1]); i += 2
        else:
            out.append(flat[i]); i += 1
    for n in out:
        DISTRICTS[n] = prov
assert len(DISTRICTS) == 77, len(DISTRICTS)

ALIASES = {  # alias (lowercase) -> district
    "tanahu": "Tanahun", "kavre": "Kavrepalanchok", "pokhara": "Kaski", "bardia": "Bardiya",
    "melamchi": "Sindhupalchok", "aarughat": "Gorkha", "rajapur": "Bardiya", "ghandruk": "Kaski",
    "biratnagar": "Morang", "thame": "Solukhumbu", "singha durbar": "Kathmandu",
    "syaphrubesi": "Rasuwa", "syabrubesi": "Rasuwa", "tribhuvan airport": "Kathmandu",
    "budhanilkantha": "Kathmandu", "balaju": "Kathmandu", "thapathali": "Kathmandu",
}
NAME_PATTERNS = sorted(
    [(n.lower(), n) for n in DISTRICTS] + list(ALIASES.items()), key=lambda x: -len(x[0])
)

# ---------------------------------------------------------------- manual location overrides
# value: (districts, status, confidence, note)
VALLEY = ["Kathmandu", "Lalitpur", "Bhaktapur"]
NATION = ([], "unplaced_nationwide", "n/a", "Nationwide / multi-district; not placed on map")
OVERRIDES = {
    "Nationwide": NATION,
    "Nationwide (incl. Mustang, Kathmandu outskirts)": NATION,
    "Nationwide (worst in Chitwan, Makwanpur, Bhaktapur/far-western hills)": NATION,
    "Nationwide, severe in hill/mid-hill districts incl. Baglung": NATION,
    "Nationwide (central Nepal hills)": NATION,
    "Nepal": NATION,
    "Nepal (unverified)": NATION,
    "Various Nepal": NATION,
    "Nepal (multiple districts)": NATION,
    "Nepal border region": ([], "unplaced_unclear", "n/a", "Too vague to place"),
    "unclear": ([], "unplaced_unclear", "n/a", "Too vague to place"),
    "Karnali Highway (claimed)": ([], "unplaced_unclear", "n/a", "Highway spans several districts and is only 'claimed'; province-level at best"),
    "Kathmandu valley and elsewhere": (VALLEY, "district", "medium", "'Kathmandu valley' expanded to 3 districts; 'elsewhere' ignored"),
    "Kathmandu valley, Dhading (Sept 27-28 2024)": (VALLEY + ["Dhading"], "district", "medium", "'Kathmandu valley' expanded to 3 districts"),
    "Bagmati/Koshi, Kathmandu and Parsa/Rautahat plains": (["Kathmandu", "Parsa", "Rautahat"], "district", "medium", ""),
    "Nepal (likely Rasuwa/Sindhupalchok)": (["Rasuwa", "Sindhupalchok"], "district", "low", "Source says 'likely'"),
    "Nepal (Baglung/Tanahun/Dhanusha reports)": (["Baglung", "Tanahun", "Dhanusha"], "district", "low", "Placed from 'reports' only"),
    "Rasuwa (footage) vs Gorkha (title)": (["Gorkha"], "district", "low", "Footage may be Rasuwa but the video is labelled as the Gorkha (Budhi Gandaki) event; placed at the labelled event location"),
    "Koshi barrage, Nepal/Bihar border": (["Sunsari", "Saptari"], "district", "low", "Koshi barrage straddles Sunsari/Saptari"),
    "Bagmati/Gandaki, Muglin": (["Chitwan", "Tanahun"], "district", "low", "Mugling sits on the Chitwan/Tanahun boundary"),
    "Sudurpashchim (Darchula/Achham per map overlays)": (["Darchula", "Achham"], "district", "low", "Inferred from map overlays"),
    "Gandaki/Chitwan (Narayani)": (["Chitwan"], "district", "medium", "Narayani river; Chitwan only"),
    "Gandaki/Lumbini, Chitwan-Tanahun": (["Chitwan", "Tanahun"], "district", "medium", ""),
}

LOW_WORDS = re.compile(r"claimed|likely|\?|\bvs\b|per map|reports", re.I)


def map_location(raw: str):
    if raw in OVERRIDES:
        d, status, conf, note = OVERRIDES[raw]
        return d, status, conf, note
    low = raw.lower()
    found = []
    work = low
    for pat, dist in NAME_PATTERNS:
        if re.search(r"\b" + re.escape(pat) + r"\b", work):
            if dist not in found:
                found.append(dist)
            work = re.sub(r"\b" + re.escape(pat) + r"\b", " ", work)  # don't double-match 'rukum' etc.
    if not found:
        return [], "unplaced_unclear", "n/a", "No district found in text"
    conf = "low" if LOW_WORDS.search(raw) else ("high" if len(found) == 1 else "medium")
    note = "Marked 'claimed' in source" if "claimed" in low else ""
    return found, "district", conf, note


# ---------------------------------------------------------------- event canonicalisation
# (regex on matched_event, event_id, title, forced_type or None, subtype or None) - first match wins
RULES = [
    (r"Spring Forest Fires 2021", "forest-fires-2021", "Spring forest fires 2021", None, "forest_fire"),
    (r"Spring Forest Fires 2023", "forest-fires-2023", "Spring forest fires 2023", None, "forest_fire"),
    (r"Spring Forest Fires 2024|^Forest fire, Nepal \(claimed|Widespread forest fires", "forest-fires-2024", "Spring forest fires 2024", None, "forest_fire"),
    (r"Spring Forest Fires 2025", "forest-fires-2025", "Spring forest fires 2025", None, "forest_fire"),
    (r"Doti earthquake", "doti-eq-2022-11", "Doti earthquake (Nov 2022)", "earthquake", None),
    (r"Bajhang earthquake", "bajhang-eq-2023-10", "Bajhang earthquake (Oct 2023)", "earthquake", None),
    (r"Jajarkot|Rukum West earthquake", "jajarkot-rukum-eq-2023-11", "Jajarkot-Rukum West earthquake (Nov 2023)", "earthquake", None),
    (r"gen z|parliament|bhatbhateni|singha durbar", "genz-protest-fires-2025-09", "Gen Z protest arson / fires (Sept 2025)", "fire", "arson_unrest"),
    (r"stranded in Trishuli flood", "trishuli-flood-2025-07", "Trishuli flood rescue (Jul 2025)", "flood", None),
    (r"Rasuwa|Bhote ?koshi|Nepal-Tibet GLOF|Syabrubesi|Gyirong|Trishuli River flood|green house|^Nepal floods$|Drone/helicopter aerials|ITV on-site|"
     r"Nuwakot/Rasuwa|Devighat|Helicopter rescue of mud-covered|Nepal Army helicopter rescue after flood",
     "rasuwa-bhotekoshi-glof-2026-08", "Rasuwa / Bhote Koshi glacial-lake flood (Aug 2026)", "flood", None),
    (r"Budhi ?gandaki|Gorkha landslide dam", "budhi-gandaki-flood-2026-10", "Budhi Gandaki flash flood, Gorkha (Oct 2026)", "flood", None),
    (r"Himlung", "himlung-avalanche-2026-10", "Himlung avalanche (Oct 2026)", "avalanche", None),
    (r"Bus fire, Tripureshwor|Passenger bus fire", "bus-fire-tripureshwor-2026-09", "Bus fire, Tripureshwor (Sept 2026)", "fire", "vehicle_fire"),
    (r"Late[- ]Sept 2026|Monsoon-Tail|Bagmati high water|Bagmati river in spate|Kali ?gandaki flood|Kaligandaki|Myagdi/Mustang flood|Siddhartha Highway|Nepal floods and landslides recovery",
     "late-sept-2026-floods-landslides", "Late-Sept 2026 monsoon-tail floods & landslides", None, None),
    (r"Oct 2025|Kathmandu and Terai floods", "oct-2025-floods-landslides", "Oct 2025 floods & landslides (Kathmandu, Terai, east)", "flood", None),
    (r"Kathmandu Valley Flood|^Kathmandu Bagmati flood$|Sept 2024 Nepal floods|Nepal floods and landslides, Sept 2024", "kathmandu-valley-floods-2024-09", "Kathmandu Valley floods (late Sept 2024)", "flood", None),
    (r"Narayani river flood|statue on islet", "narayani-flood-2024-09", "Narayani river flood, Chitwan (Sept 2024)", "flood", None),
    (r"Simaltal|Jhyaple", "simaltal-landslide-2024-07", "Simaltal / Jhyaple Khola landslide, Chitwan (Jul 2024)", "landslide", None),
    (r"Saurya Airlines", "saurya-crash-2024-07", "Saurya Airlines crash, Kathmandu (Jul 2024)", "other", "plane_crash"),
    (r"Yeti Airlines", "yeti-crash-2023-01", "Yeti Airlines crash, Pokhara (Jan 2023)", "other", "plane_crash"),
    (r"Compilation of 2081|labelled 2081", "compilations-2081-monsoon", "Compilations of 2081 BS (2024) monsoon floods & landslides", None, None),
    (r"Achham landslide|Sept 2022 Nepal landslides", "sept-2022-landslides-sudurpashchim", "Sept 2022 landslides, Sudurpashchim (Achham / Darchula)", "landslide", None),
]


def classify_event(label: str):
    for pat, eid, title, forced, sub in RULES:
        if re.search(pat, label, re.I):
            return eid, title, forced, sub
    return None


def slug(s):
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")[:70]


# ---------------------------------------------------------------- dates
MONTHS = {m: i for i, m in enumerate(["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], 1)}


def parse_date(v):
    """-> (start 'YYYY-MM-DD' | 'YYYY-MM' | 'YYYY' | None, precision, year, raw_clean)"""
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return None, "unknown", None, ""
    if hasattr(v, "strftime"):
        d = v.strftime("%Y-%m-%d"); return d, "day", int(d[:4]), d
    raw = str(v).strip()
    m = re.search(r"(\d{4})-(\d{2})-(\d{2})", raw)
    if m:
        d = m.group(0); approx = raw.lower().startswith("approx")
        return d, "approx" if approx else "day", int(m.group(1)), raw
    m = re.fullmatch(r"(\d{4})-(\d{2})", raw)
    if m:
        return raw, "month", int(m.group(1)), raw
    m = re.search(r"([A-Za-z]{3})[A-Za-z]*(?:-[A-Za-z]{3,}\w*)?\s+(\d{4})", raw) or re.search(r"([A-Za-z]{3})[A-Za-z-]*\s+(\d{4})", raw)
    if m and m.group(1).lower() in MONTHS:
        y = int(m.group(2)); return f"{y}-{MONTHS[m.group(1).lower()]:02d}", "month", y, raw
    m = re.search(r"(\d{4})", raw)
    if m:
        return m.group(1), "year", int(m.group(1)), raw
    return None, "unknown", None, raw


# ---------------------------------------------------------------- load + filter
df = pd.read_excel(SRC)
n_in = len(df)
keep = df[(df.verified_status == "true") & (df.approved_status == "true")].copy()
keep["location"] = keep["location"].astype(str).str.strip()
keep["matched_event"] = keep["matched_event"].astype(str).str.strip()
print(f"rows in: {n_in}; verified+approved: {len(keep)}")

# location lookup
loc_rows = {}
for raw, n in keep.location.value_counts().items():
    d, status, conf, note = map_location(raw)
    loc_rows[raw] = dict(location_raw=raw, districts="; ".join(d), status=status, confidence=conf, note=note, n_videos=int(n))
with open(os.path.join(OUT, "location_district_lookup.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(next(iter(loc_rows.values())).keys()))
    w.writeheader(); w.writerows(loc_rows.values())

# manual overrides (optional)
MANUAL = {}
if os.path.exists(OVR_PATH):
    with open(OVR_PATH, newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            raw = (row.get("correct_districts") or "").strip()
            if not raw:
                continue
            names = [] if raw.upper() == "NONE" else [x.strip() for x in raw.split(";") if x.strip()]
            bad = [n for n in names if n not in DISTRICTS]
            if bad:
                sys.exit(f"location_overrides.csv: unknown district name(s) {bad} for {row['video_url']}. Valid names: {sorted(DISTRICTS)}")
            MANUAL[row["video_url"].strip()] = (names, (row.get("note") or "").strip())
    print(f"manual overrides applied: {len(MANUAL)} ({OVR_PATH})")

# per-row event assignment
videos, ev_rows = [], defaultdict(list)
for r in keep.itertuples():
    label = r.matched_event
    c = classify_event(label)
    d_start, prec, yr, d_raw = parse_date(r.event_date)
    date_src = "event_date"
    if d_start is None:  # fall back to the video's publish date (approximate)
        pm = re.match(r"(\d{4}-\d{2}-\d{2})", str(r.published_at))
        if pm:
            d_start, prec, yr, d_raw, date_src = pm.group(1), "approx", int(pm.group(1)[:4]), "", "published_at"
    if c:
        eid, title, forced, sub = c
    else:
        eid = slug(label) + "-" + (str(yr) if yr else "nodate")
        title, forced, sub = label, None, None
    dists, status, conf, note = map_location(r.location)
    if not dists and r.matched_event.startswith("Oct 2025 Nepal floods/landslides (Kathmandu, Sarlahi, Ilam)"):
        dists, status, conf, note = ["Kathmandu", "Sarlahi", "Ilam"], "district", "medium", "Districts taken from the event label"
    auto_dists = list(dists)
    if r.video_url in MANUAL:
        md, mnote = MANUAL[r.video_url]
        dists = md
        status, conf, note = ("district", "manual", mnote) if md else ("unplaced_manual", "n/a", mnote or "Taken off the map manually")
    cat = r.event_category_db if isinstance(r.event_category_db, str) else r.disaster_type
    v = dict(video_url=r.video_url, video_title=r.video_title, channel=r.channel_name,
             event_id=eid, raw_event_label=label, location_raw=r.location,
             districts=dists, placement=status, location_confidence=conf,
             event_category=cat, event_date_raw=d_raw, event_date=d_start, year=yr, date_source=date_src,
             auto_districts=auto_dists)
    videos.append(v)
    ev_rows[eid].append(dict(v, _title=title, _forced=forced, _sub=sub, _prec=prec))

# video-level review sheet (low confidence / multi-district / unplaced first)
def _rank(v):
    c = {"low": 0, "n/a": 1, "medium": 2, "manual": 3, "high": 4}[v["location_confidence"]]
    return (c, -len(v["districts"]), v["location_raw"])
with open(os.path.join(OUT, "video_location_review.csv"), "w", newline="", encoding="utf-8-sig") as f:
    w = csv.writer(f)
    w.writerow(["video_url", "correct_districts", "note", "video_title", "event_id", "location_raw", "auto_districts", "current_districts", "confidence"])
    for v in sorted(videos, key=_rank):
        w.writerow([v["video_url"], "", "", v["video_title"], v["event_id"], v["location_raw"],
                    "; ".join(v["auto_districts"]), "; ".join(v["districts"]) or "(not on map)", v["location_confidence"]])

# build events
events, merge_rows = [], []
for eid, rows in ev_rows.items():
    forced = rows[0]["_forced"]
    etype = forced or Counter(r["event_category"] for r in rows).most_common(1)[0][0]
    sub = rows[0]["_sub"]
    if etype == "fire" and not sub:
        t = rows[0]["_title"].lower()
        sub = "forest_fire" if "forest" in t else "structure_or_other_fire"
    real = [r for r in rows if r["event_date"] and r["date_source"] == "event_date"]
    dated = sorted(real or [r for r in rows if r["event_date"]], key=lambda r: r["event_date"])
    first = dated[0] if dated else None
    dist_counts = Counter()
    for r in rows:
        for d in r["districts"]:
            dist_counts[d] += 1
    ev_conf = "n/a"
    placed_rows = [r for r in rows if r["districts"]]
    if placed_rows:
        order = {"manual": 4, "high": 3, "medium": 2, "low": 1}
        ev_conf = max((r["location_confidence"] for r in placed_rows), key=lambda c: order.get(c, 0))
    ev = dict(
        event_id=eid, title=rows[0]["_title"], type=etype, subtype=sub,
        date=first["event_date"] if first else None, date_precision=first["_prec"] if first else "unknown",
        date_source=first["date_source"] if first else None,
        year=first["year"] if first else None,
        districts=sorted(dist_counts), video_count=len(rows),
        videos_per_district=dict(dist_counts), location_confidence=ev_conf,
        placed=bool(dist_counts), merged_labels=len({r["raw_event_label"] for r in rows}),
    )
    events.append(ev)
    merge_rows.append(dict(event_id=eid, title=ev["title"], type=etype, date=ev["date"], n_videos=len(rows),
                           districts="; ".join(ev["districts"]),
                           raw_labels=" || ".join(sorted({r["raw_event_label"] for r in rows}))))
events.sort(key=lambda e: (e["date"] or "9999", e["event_id"]))
with open(os.path.join(OUT, "event_merges_review.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(merge_rows[0].keys())); w.writeheader(); w.writerows(merge_rows)

# district stats (events counted once per district)
stats = {d: dict(province=p, events=0, videos=0, by_type=Counter(), events_list=[]) for d, p in DISTRICTS.items()}
for e in events:
    for d in e["districts"]:
        s = stats[d]
        s["events"] += 1; s["by_type"][e["type"]] += 1
        s["videos"] += e["videos_per_district"][d]; s["events_list"].append(e["event_id"])
for s in stats.values():
    s["by_type"] = dict(s["by_type"])

unplaced_videos = [v for v in videos if not v["districts"]]
unplaced_events = [e for e in events if not e["placed"]]
partly = [e for e in events if e["placed"] and any(not r["districts"] for r in ev_rows[e["event_id"]])]
meta = dict(
    source_file=os.path.basename(SRC),
    filter="verified_status == 'true' AND approved_status == 'true'",
    rows_in_sheet=n_in, rows_after_filter=len(keep),
    videos_placed=len(videos) - len(unplaced_videos), videos_unplaced=len(unplaced_videos),
    canonical_events=len(events), events_placed=len(events) - len(unplaced_events), events_unplaced=len(unplaced_events),
    raw_event_labels=int(keep.matched_event.nunique()),
    types=sorted({e["type"] for e in events}),
    note="District counts = number of canonical events touching the district. One multi-district event counts once in each district. Counts reflect verified videos in the dataset, not total disaster frequency.",
)
payload = dict(meta=meta,
               districts=[dict(name=d, province=p) for d, p in DISTRICTS.items()],
               district_stats=stats, events=events,
               unplaced_events=[e["event_id"] for e in unplaced_events],
               videos=videos)
with open(os.path.join(OUT, "disaster_map_data.json"), "w", encoding="utf-8") as f:
    json.dump(payload, f, ensure_ascii=False, indent=1, default=str)

# console report
print(json.dumps(meta, indent=1))
print("events by type:", dict(Counter(e["type"] for e in events)))
print("placed events by type:", dict(Counter(e["type"] for e in events if e["placed"])))
print("unplaced events:", [(e["event_id"], e["video_count"]) for e in unplaced_events])
print("events partly unplaced (some videos unplaced):", len(partly))
print("top districts:", sorted(((s["events"], d) for d, s in stats.items()), reverse=True)[:12])
print("districts with data:", sum(1 for s in stats.values() if s["events"]))
print("low-confidence locations:", [(r["location_raw"], r["districts"]) for r in loc_rows.values() if r["confidence"] == "low"])
print("unplaced_unclear:", [r["location_raw"] for r in loc_rows.values() if r["status"] == "unplaced_unclear"])