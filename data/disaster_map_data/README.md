# Nepal disaster map data

This folder contains the inputs, generated data, and district boundaries for the
interactive Nepal disaster map at `/map`. This guide describes the current
implementation; the generator and application code are the source of truth if
they change.

## How the map works

The browser loads two data files through the FastAPI app:

- `disaster_map_data.json` supplies districts, event and video records, counts,
  dates, event types, and location confidence.
- `nepal_districts.geojson` supplies the 77 district geometries. Province
  boundaries are derived in the browser by grouping and dissolving shared
  district edges using each district's `province` value in the JSON. There is
  no separate province-boundary dataset.

The files are served by endpoints in `src/api/main.py`:

| Endpoint | Purpose |
| --- | --- |
| `/map` | Map page |
| `/disaster-map/data` | `disaster_map_data.json` |
| `/disaster-map/boundaries` | `nepal_districts.geojson` |
| `/disaster-map/component.js` | Shared SVG map renderer |
| `/disaster-map/name-mappings` | Map-data district names to GeoJSON names |
| `/disaster-map/resolve?location=...` | Resolves location text for the video-checker result map |

The map uses the shared renderer in `src/api/static/disaster-map-component.js`.
The page's controls, filtering, details, ranking, URL state, and styles live in
`src/api/static/disaster-map.html`. The video checker's compact original-event
map reuses the same renderer and the same map data and boundaries.

The video-checker locator is an overview-only map; it has no district-detail
inset or connector. Its district/province caption sits below the map, which is
capped at 480px. When a matched video is available, its card sits beside the map
on wider screens and below it on narrow screens. Without a matched video, the
map remains at its capped width. The whole location section is omitted when no
district is resolved.

### Names and boundaries

The boundary file is from
[UN OCHA's Nepal Subnational Administrative Boundaries dataset (COD-AB)](https://data.humdata.org/dataset/cod-ab-npl).
It contains the post-2015 scheme of **77 districts**, not the old 75-district
scheme. The source is Nepal's Survey Department and the UN Resident
Coordinator's Office. The dataset is licensed under
[CC BY 3.0 IGO](https://creativecommons.org/licenses/by/3.0/igo/); retain this
attribution and license when redistributing the boundary data.

Districts in the JSON and boundary file are joined by name. The API exposes
these six data-name-to-boundary-name mappings; keep them in sync with
`src/api/disaster_map.py` and the map renderer if either dataset changes:

| JSON / data name | GeoJSON name |
| --- | --- |
| Chitwan | Chitawan |
| Dhanusha | Dhanusa |
| Kapilvastu | Kapilbastu |
| Nawalpur | Nawalparasi East |
| Parasi | Nawalparasi West |
| Tanahun | Tanahu |

The map expects 77 districts in both files and fails visibly if a district
cannot be matched. District names and their province assignments are defined by
the generator in `build_disaster_map_data.py`.

### Counting, filters, and presentation

- The primary district count is the number of **canonical events** touching
  that district, not the number of videos. A multi-district event counts once
  in every district it touches.
- Province totals count distinct event IDs touching the province. If one event
  touches multiple districts in the same province, it counts once for that
  province.
- Video counts are secondary. The generator assigns videos to events and
  districts; `videos_per_district` records the event's video count per district.
- The six event types are `flood`, `landslide`, `fire`, `earthquake`,
  `avalanche`, and `other`. Fire subtypes are `forest_fire`, `arson_unrest`,
  `vehicle_fire`, and `structure_or_other_fire`. Plane crashes are represented
  as `other` events with the `plane_crash` subtype.
- The map supports Count and Main type views, all/type filters, Districts and
  Provinces, and All years, a single year, a year range, or Undated. Query
  parameters preserve shareable state: `year`, `from`, `to`, `view`, `level`,
  `type`, and `district`. For example:
  `/map?year=2024&view=type&level=province`.
- `date_source: "published_at"` means the event date is approximate. It is
  shown as approximate and filtered by year. Events with a null `year` are
  included in All years and Undated, not in a numbered year or range.
- `unplaced_events` contains events with no resolved district (for example,
  nationwide or vague locations). They appear in the Nationwide / unspecified
  panel, not on the map. An event with at least one placed district remains a
  placed event even if some of its videos have no district.
- Low-confidence locations are marked as uncertain in event details. Do not
  infer a district when the source has none.
- The page's data note is intentional: counts reflect verified videos in this
  dataset, not total disaster frequency.

### How source rows become events

The generator is the authority for transforming workbook rows into the JSON:

1. It keeps only workbook rows whose `verified_status` and `approved_status`
   values are both the string `"true"`.
2. It resolves the row's free-text `location` using the district list,
   `ALIASES`, and the special-case `OVERRIDES` table in the script. It then
   applies any matching per-video override from `location_overrides.csv`.
3. It classifies and canonicalizes `matched_event`. The ordered `RULES` table
   maps known labels to stable event IDs, titles, types, and subtypes; the first
   matching rule wins. Unmatched labels get a generated slug and year (or
   `nodate`). Review `event_merges_review.csv` to see which raw labels were
   grouped into each event.
4. It parses `event_date`; if no event date is available, it can use the
   video's `published_at` as an approximate date. If neither is available,
   the event year remains null. Where an event has multiple video rows, a real
   event date is preferred over a publish-date fallback.
5. It builds per-event and per-district aggregates, then writes the JSON and
   three review CSVs to the requested output directory.

To change an event merge or classification rule, edit the corresponding
`RULES` entry in `build_disaster_map_data.py`, regenerate, and inspect
`event_merges_review.csv` and the resulting event records. Do not edit the
generated review CSV to change how the next build works.

## Files in this folder

| File | Role |
| --- | --- |
| `candidate_videos_merged.xlsx` | Input workbook for the generator. |
| `build_disaster_map_data.py` | Generator and its event classification, date parsing, district aliases, and special location rules. Keep this script; do not rewrite it as part of routine data updates. |
| `location_overrides.csv` | Per-video manual district corrections applied after automatic location matching. |
| `disaster_map_data.json` | Generated file loaded by the app. |
| `nepal_districts.geojson` | Licensed boundary source loaded by the app; do not edit to fix data-name mismatches. |
| `location_district_lookup.csv` | Generated review of distinct raw location strings and their automatic mappings. |
| `video_location_review.csv` | Generated per-video review sheet, sorted to put uncertain and unplaced records first. |
| `event_merges_review.csv` | Generated review of canonical events and the raw event labels merged into each. |

The review CSVs help a person inspect results; the page does not load them.

## Updating the map data

### Recommended: change the source or an override, then regenerate

1. Make the intended correction in the source workbook or, preferably for a
   per-video location correction, in `location_overrides.csv`.
2. From this folder, run the generator into a separate output directory. Keeping
   output separate avoids replacing the source workbook or the current
   generated files before you have reviewed the result:

   **Windows PowerShell**

   ```powershell
   python build_disaster_map_data.py candidate_videos_merged.xlsx ..\disaster_map_build_output
   ```

   **macOS / Linux**

   ```bash
   python3 build_disaster_map_data.py candidate_videos_merged.xlsx ../disaster_map_build_output
   ```

   The third optional argument selects a different override CSV:

   ```text
   python build_disaster_map_data.py candidate_videos_merged.xlsx <output_dir> <overrides.csv>
   ```

   By default, the script looks for `location_overrides.csv` next to the input
   workbook.
3. Review the generator's console report and the output review CSVs, especially
   `video_location_review.csv`, `location_district_lookup.csv`, and
   `event_merges_review.csv`. Check unplaced and low-confidence locations,
   event merges, dates, types, and district assignments.
4. If the generator reports an unknown district in the overrides, correct the
   spelling using one of the 77 names in the `districts` array in the JSON. Do
   not change the boundary file to work around a spelling mismatch.
5. Once the output is correct, copy **only** the generated JSON into this
   folder, replacing `disaster_map_data.json`:

   ```powershell
   Copy-Item ..\disaster_map_build_output\disaster_map_data.json .\disaster_map_data.json
   ```

   ```bash
   cp ../disaster_map_build_output/disaster_map_data.json ./disaster_map_data.json
   ```

6. Reload `/map` and verify the affected districts/events, filters, and
   Nationwide / unspecified panel. Keep the reviewed workbook, overrides,
   generator, boundary file, and generated JSON together when committing a
   data update. Do not commit a temporary output directory unless its review
   files are intentionally being retained.

The generator's inclusion rule is exactly
`verified_status == "true" AND approved_status == "true"` in the workbook.
That is the map-data build rule; the web page does not apply another approval
or verification filter. Avoid manually re-filtering or cleaning the records
again outside the existing workflow.

### Correcting a location

`location_overrides.csv` has these columns:

```csv
video_url,correct_districts,note
```

- Match the video's `video_url` exactly.
- Use one or more exact JSON district names in `correct_districts`, separated
  by semicolons, for example `Chitwan; Tanahun`.
- Use `NONE` to remove a video from the map. Leave `correct_districts` blank
  when no override is intended.
- Put the reason or review evidence in `note`.
- Re-run the generator after changing an override. Manual overrides take
  precedence over automatic location matching.

The generator also contains automatic aliases such as Pokhara → Kaski,
Melamchi → Sindhupalchok, Kavre → Kavrepalanchok, Bardia → Bardiya,
Tanahu → Tanahun, and Syabrubesi / Syaphrubesi → Rasuwa. Its `ALIASES` and
`OVERRIDES` tables are the complete source of automatic and special-case
rules. Update those only when the matching rule itself should change; use the
CSV for an individual video's correction.

### Editing the JSON directly

Treat `disaster_map_data.json` as a generated artifact, not the primary source.
A direct edit is appropriate only for a deliberate, temporary/manual correction
when the source and generator are not being changed. Such an edit will be lost
the next time the generator runs. Prefer the workbook or `location_overrides.csv`
for a lasting correction.

If direct editing is necessary:

- Preserve valid JSON, the existing field names and types, and all 77 district
  records. Use the exact district and province names already present.
- Give each event a unique `event_id`; every video must reference an existing
  event ID. Event IDs are also used by `unplaced_events` and `events_list`.
- Keep event districts, video districts, `videos_per_district`, `video_count`,
  `district_stats`, `events_list`, and `unplaced_events` mutually consistent.
  `district_stats` and `unplaced_events` are derived data, not independent
  sources of truth.
- Preserve `meta.filter` and the note about event counting. If the underlying
  records change, update the corresponding metadata counts and type list.
- Keep date and confidence values honest: use a null `year` when there is no
  date; use `date_source: "published_at"` for approximate publish-date fallback;
  use `location_confidence: "low"` where placement is uncertain.

The top-level JSON contract is:

| Key | Contents |
| --- | --- |
| `meta` | Source filename, inclusion rule, row/video/event totals, available types, and counting note. |
| `districts` | Array of 77 `{ "name", "province" }` records. |
| `district_stats` | Object keyed by district name. Each value has `province`, `events`, `videos`, `by_type`, and `events_list`. |
| `events` | Canonical event records. |
| `unplaced_events` | Event IDs for events with no district placement. |
| `videos` | Video records associated with canonical event IDs. |

Event records contain `event_id`, `title`, `type`, `subtype`, `date`,
`date_precision`, `date_source`, `year`, `districts`, `video_count`,
`videos_per_district`, `location_confidence`, `placed`, and `merged_labels`.
Video records contain `video_url`, `video_title`, `channel`, `event_id`,
`raw_event_label`, `location_raw`, `districts`, `placement`,
`location_confidence`, `event_category`, `event_date_raw`, `event_date`,
`year`, `date_source`, and `auto_districts`. Keep `auto_districts` as the
automatic result when a manual override changes `districts`.

Before using a hand-edited file, check that it parses as JSON and that district
names still match the boundary file after the six documented name mappings.
Then run the application and inspect `/map`; valid JSON alone does not ensure
the redundant counts and event references are correct.

## Continuing map development

- Start the app from the repository root with
  `.venv\Scripts\python.exe -m uvicorn src.api.main:app --reload` on Windows
  or `.venv/bin/python -m uvicorn src.api.main:app --reload` on macOS/Linux.
- Open `http://127.0.0.1:8000/map` (or the port used by your server).
- The location resolver and six district-name mappings are in
  `src/api/disaster_map.py`; its API routes are in
  `src/api/routes/disaster_map.py`.
- The shared SVG map implementation, including projection, type patterns,
  province-boundary derivation, hover, and the clipped selection overlay, is in
  `src/api/static/disaster-map-component.js`. Keep selection in its separate
  overlay layer so it does not alter province outlines or block interaction.
- Page controls and derived summaries are in
  `src/api/static/disaster-map.html`. The page computes event counts from
  canonical `events`; province event lists are deduplicated by event ID.
- The original-event compact map is rendered from the video checker in
  `src/api/static/index.html`. Keep it using the shared component rather than
  creating a second boundary or selection implementation.
- Focused resolver tests are in `tests/test_disaster_map_location.py`; run them
  with `.venv\Scripts\python.exe -m pytest tests/test_disaster_map_location.py`
  on Windows or `.venv/bin/python -m pytest tests/test_disaster_map_location.py`
  on macOS/Linux.

When changing the data schema, update the generator, this document, and every
consumer of the affected fields together. When changing only the map's
presentation or controls, do not regenerate or edit the data files.

## Research atlas at /about

The public atlas reads this archive and the released, publisher-investigated cases
in `research/release`. The claim map uses the post's asserted place. Its review
year comes from the investigation. It includes the international comparison posts
in the collection total and leaves ambiguous or cross-province claims off the map.

The impact snapshot is reproducible with
`.venv/bin/python scripts/build_atlas_impact.py` from the repository root. This
reads the [BIPAD public API](https://bipadportal.gov.np/api/) for 2023–2025,
paginates in ID order, counts verified and approved incidents on their local
occurrence dates, and joins their wards to provinces. A report with unresolved
wards or multiple provinces belongs in the unallocated group. The script sums
reported deaths and counts records with non-null death counts separately. Only
monthly hazard-by-province aggregates and the retrieval date enter the repository.
The source can revise old incidents. Review the CSV diff before replacing a snapshot.

The rain map uses Annex 1 from DHM's
[2023](https://dhm.gov.np/uploads/dhm/climateService/JJAS_2023-Preliminary_precipitation_and_temperature_summary2.pdf)
and [2024](https://www.dhm.gov.np/uploads/dhm/climateService/JJAS_2024-Preliminary_precipitation_and_temperature_summary.pdf)
June–September reports. Run
`.venv/bin/python scripts/build_atlas_rainfall.py /path/to/2023.pdf /path/to/2024.pdf`
with Poppler and Shapely installed. Points are joined to the full-resolution
district polygons. Blanks preserve unavailable totals or station normals.
The separate national climate comparison uses DHM's published percentages,
including the [2025 seasonal report](https://dhm.gov.np/uploads/dhm/climateService/Monsoon_seasonal_2025.pdf).

Run `.venv/bin/python scripts/build_map_boundaries.py` after changing the
full-resolution boundaries. It simplifies the 77 polygons together to preserve
shared borders. The compact geometry powers all website maps. The original is
available at `/disaster-map/boundaries` and retains the attribution above.

### 3D terrain

Choose **3D terrain** in the map header, or open
`/about?layer=climate&view=terrain`. The Three.js viewer loads on demand.
The checked-in mesh and viewer work with the existing FastAPI server and Docker image.

The mesh combines the display boundaries above with
[Mapzen Terrain Tiles on AWS](https://registry.opendata.aws/terrain-tiles/)
accessed on 14 December 2026. Elevation was decoded from zoom-8 Terrarium tiles,
sampled at roughly 2.5 km spacing, and clipped to each province. Height in the
viewer uses 5× vertical exaggeration. The station inspector samples the mesh
at the DHM coordinates to estimate elevation. Rainfall always comes from the
DHM observation. Global SRTM and GMTED2010 data courtesy of the U.S. Geological
Survey, and ETOPO1 courtesy of NOAA. [Source credits](https://github.com/tilezen/joerd/blob/master/docs/attribution.md).

- To refresh the mesh, run `.venv/bin/python scripts/build_atlas_terrain.py --tile-cache /tmp/resurface-terrain-tiles` from the repository root. The builder uses Shapely 2.1 or newer with GEOS 3.10 or newer, NumPy, Pillow, and requests. The first build fetches public PNG tiles. Subsequent builds reuse the cache.
- To rebuild the viewer, run `npm ci` and `npm run build` from `frontend/atlas-terrain`. This type-checks the TypeScript and writes the Vite bundle into `src/api/static/atlas/terrain`.
