# Resurface dataset

The Resurface archive holds **285 verified, fully indexed news videos of Nepal disasters**. Together they make 18.2 hours of footage from 218 YouTube channels, published between March 2021 and November 2026. The system searches this archive to check whether a newly posted video is old footage presented as recent.

Statistics were computed on 2026-12-05 from the Postgres database (Neon), the local video files and `data/eval/frozen_v1/manifest.csv`.

## At a glance

| Item | Value |
| --- | --- |
| Archive videos (all status `indexed`) | 285 |
| Total footage | 65,451 s (18.2 h) |
| Source channels | 218 (all YouTube) |
| Real-world incidents (draft grouping) | 91 |
| Disaster categories | flood 128 · landslide 68 · fire 62 · earthquake 23 · other 4 |
| Publication range | 27 Mar 2021 – 1 Nov 2026 |
| Keyframes extracted | 15,563 |
| Speech transcript words (Whisper) | 64,758 |
| On-screen text words (OCR) | 11,530 |
| YouTube title + description words | 4,054 + 43,404 |
| Frozen evaluation clips | 518 (504 edited copies + 14 negatives) |
| Logged system queries / decisions | 400 / 369 |

## Collection procedure

Out of 533 candidate videos, 285 (53%) were approved and indexed.

1. **Candidate discovery.** We searched YouTube for each known Nepal disaster event and logged every candidate in spreadsheets (`candidate_videos*.xlsx`). Each row records the URL, channel, publication time, matched event, disaster type, location, event date and duration. There were 533 unique candidate URLs.
2. **Automated screening.** A screening agent inspected sampled frames of every candidate and recorded a verdict, a suggested reliability tier, the footage type and the time ranges showing the disaster (`candidate_videos_master_checked.xlsx`).
   - Verdicts: 120 already human-approved, 141 likely authentic, 144 uncertain, 128 likely reject.
   - Footage types: 185 original footage, 113 studio plus footage, 74 compilations, 46 explainers or commentary, 17 CCTV or dashcam, 9 slideshows of stills, 89 other or blank.
3. **Human review.** Three reviewers split the candidates by event, so one person handles every video of an event. There were two rounds and 16 review spreadsheets.
   - For every video, a reviewer marks whether it is real footage of the claimed disaster (`verified_real`) and whether it goes into the archive (`approved_for_dataset`), with a written reason.
   - Round 1 approved 120 videos; round 2 brought the total to 285.
   - Follow-ups (`review_followups.xlsx`): undecided rows, duplicate uploads, a 38-row spot check, a 30-row sample of agent rejections, and incident review.
4. **Ingestion** (`src/ingestion/downloader.py`). Each approved video is downloaded with yt-dlp and normalised with ffmpeg. A SHA-256 checksum blocks exact duplicates. The files go to Google Drive (synced with rclone), and the metadata goes to Postgres: channel, reliability tier 1–5, publication time, category and location.
5. **Feature extraction.** Each video is processed into:
   - keyframes (PySceneDetect, with fixed-interval sampling as a fallback);
   - a 64-bit pHash per keyframe;
   - OpenCLIP ViT-B-32 embeddings;
   - SSCD copy-detection embeddings;
   - Whisper-small transcripts;
   - EasyOCR on-screen text;
   - audio fingerprints.
6. **Incident grouping.** Videos of the same real-world event were merged into a draft of 91 incidents (`incident_groups_draft.csv`). Incidents are the unit used to split the evaluation set.

Ingestion ran from 2026-08-04 to 2026-11-27. The reviewer workflow is described in `docs/TEAM_REVIEW_WORKFLOW.md`.

## Archive composition

### By publication year and category

| Year | Flood | Landslide | Fire | Earthquake | Other | Total |
| --- | --- | --- | --- | --- | --- | --- |
| 2021 | 12 | 0 | 6 | 0 | 0 | 18 |
| 2022 | 5 | 7 | 5 | 8 | 0 | 25 |
| 2023 | 1 | 8 | 7 | 12 | 1 | 29 |
| 2024 | 26 | 18 | 12 | 1 | 0 | 57 |
| 2025 | 3 | 4 | 27 | 2 | 0 | 36 |
| 2026 | 81 | 31 | 5 | 0 | 3 | 120 |

Of the 2026 videos, 67 were published in August, 29 in September and 20 in October, after the August 2026 Trishuli–Bhote Koshi floods.

### By category

| Category | Videos | Hours | Median length (s) | Transcript words | Videos with speech |
| --- | --- | --- | --- | --- | --- |
| Flood | 128 | 9.62 | 194 | 41,586 | 69% |
| Landslide | 68 | 4.18 | 144 | 10,051 | 74% |
| Fire | 62 | 2.97 | 93 | 8,069 | 47% |
| Earthquake | 23 | 1.30 | 111 | 4,140 | 48% |
| Other (incl. avalanche) | 4 | 0.11 | 94 | 912 | 100% |

### By incident

281 of the 285 videos are mapped to one of 91 incidents. 50 incidents have one video, 20 have five or more, and the largest has 41.

| Incident | Type | Videos | Hours |
| --- | --- | --- | --- |
| INC006 Nepal–Tibet GLOF floods, Trishuli–Bhote Koshi (Aug 2026) | flood | 41 | 3.50 |
| INC045 Gen Z protest fires (Sep 2025) | fire | 13 | 0.57 |
| INC010 Budhi Gandaki flash flood, Gorkha (Oct 2026) | flood | 12 | 0.45 |
| INC001 Jajarkot–Rukum West earthquake (Nov 2023) | earthquake | 8 | 0.66 |
| INC003 Spring forest fires (2024) | fire | 8 | 0.24 |
| INC013 Doti earthquake (Nov 2022) | earthquake | 8 | 0.41 |
| INC048 Rasuwa/Bhotekoshi flash flood | flood | 8 | 0.52 |
| INC077 Monsoon-tail floods and landslides (Sep 2026) | landslide | 8 | 0.16 |
| INC071 Simaltal landslide, Trishuli bus disaster (Jul 2024) | landslide | 7 | 1.03 |
| INC074 Kathmandu Valley flood (Sep 2024) | flood | 7 | 0.31 |

### By source

182 of the 218 channels contribute one video each, and the ten largest contribute 47 videos together. The biggest are WION (8), NDTV (6), CNN-News18 (6) and Achut Puri, on-ground citizen footage (6).

| Reliability tier | Channels | Videos |
| --- | --- | --- |
| 1 (most trusted) | 35 | 71 |
| 2 | 38 | 50 |
| 3 | 45 | 54 |
| 4 | 45 | 52 |
| 5 (least trusted) | 55 | 58 |

## Video properties

Videos are 4 s to 23 min 21 s long. The median is 131 s and the mean 230 s; the middle half falls between 53 s and 322 s. 208 videos (73%) are under 5 minutes.

| Length | Videos |
| --- | --- |
| under 30 s | 38 |
| 30–60 s | 43 |
| 1–2 min | 56 |
| 2–5 min | 71 |
| 5–10 min | 47 |
| 10–20 min | 28 |
| over 20 min | 2 |

Format figures were measured with ffprobe on the 198 archive files currently on local disk, a 69% sample. The remaining files are only on Google Drive.

| Property | Distribution (n = 198) |
| --- | --- |
| Resolution (frame height) | under 360p: 5 · 360–719p: 166 (480p: 93, 360p: 61) · 720p or higher: 27 |
| Orientation | horizontal 176 · vertical 21 · square 1 |
| Frame rate | 25 fps: 87 · 30: 65 · 29.97: 23 · 23.98: 11 · other: 12 |
| Video codec | VP9: 171 · H.264: 20 · AV1: 7 |
| Audio track present | 168 (30 files have none) |
| File size | 4.5 GB total; median 11.4 MB |

Keyframes total 15,563: a median of 28 per video (range 2–320), about 15 per minute of footage.

## Transcripts and on-screen text

### Speech transcripts (Whisper small)

Only 182 of 285 videos (64%) contain speech. The other 103 are raw footage with music, ambient sound or no audio.

| Measure | All 285 videos | 182 videos with speech |
| --- | --- | --- |
| Total words | 64,758 | 64,758 |
| Median words per video | 3 | 120 |
| Mean words per video | 227 | 356 |
| Middle half (25th–75th percentile) | 0–197 | 7–426 |
| Largest transcript | 3,168 | 3,168 |
| Timed segments | 4,361 total | median 2 per video |
| Speaking rate | — | median 39 words/min |

Vocabulary: 5,176 distinct words.

| Language detected by Whisper | Videos | Words | Median words |
| --- | --- | --- | --- |
| Nepali (ne) | 68 | 35,686 | 279 |
| English (en) | 95 | 18,311 | 17 |
| Hindi (hi) | 15 | 8,978 | 187 |
| No language (empty) | 54 | 0 | 0 |
| Norwegian Nynorsk (nn), Javanese (jw) | 36 | 182 | 2 |
| 15 other languages, 1–2 videos each | 17 | 1,601 | — |

The `nn`, `jw` and most of the other rare labels are misdetections: Whisper assigns them to music or near-silence. Ten of the 15 "Hindi" videos are in Devanagari script and may be Nepali speech labelled as Hindi.

### On-screen text (EasyOCR)

- Coverage: 198 videos (69%) have OCR results, with 1,205 frame-level results and 11,530 words. One of them holds only a stray quote mark, so 197 videos contain at least one word of on-screen text.
- Per video: median 35 words, middle half 14–87, maximum 291.
- Script: 1,026 results are mainly Latin and 138 mainly Devanagari.
- Mean confidence is 0.48, so OCR is used only as supporting evidence.

### Titles and descriptions

- Titles: median 13 words, 4,054 words in total.
- YouTube descriptions: present for 247 videos, median 109 words, 43,404 words in total.

## Derived data

| Index (`data/faiss_index/`) | Model | Vectors | Dim | Size | Used for |
| --- | --- | --- | --- | --- | --- |
| `visual_index.faiss` | OpenCLIP ViT-B-32 (LAION-2B) | 15,563 | 512 | 32 MB | Search by similar content |
| `copy_index_sscd.faiss` (default) | Meta SSCD disc-mixup | 15,352 | 512 | 32 MB | Finding edited copies |
| `copy_index_sscd_adapt.faiss` | SSCD + trained adapter | 15,352 | 512 | 32 MB | Restyled-copy hint |
| `copy_index_sscd_edges.faiss` | SSCD on Canny edges | 15,352 | 512 | 32 MB | Restyled-copy hint |
| `copy_index_dinov2_b.faiss` | DINOv2-B | 15,352 | 1,536 | 94 MB | Permissively licensed baseline |
| `audio_index.npz` | Landmark hashes, 8 kHz | 221 videos | — | 15 MB | Audio confirmation |
| pHash (Postgres `keyframes.phash`) | 64-bit pHash | 15,563 | — | — | Near-exact duplicates |

The copy indexes have 211 fewer frames than the visual index, because those keyframes could not be re-cut from the source videos. The only trained component is `data/models/sscd_adapter.pt` (4 MB). It was trained on frames from non-test incidents only.

## Evaluation set (`data/eval/frozen_v1/`)

The 518 clips are split by incident, so no incident appears in both halves. Thresholds are tuned on dev only, and test is used once, for the reported numbers.

| Split | Incidents | Source videos | Edited copies | Negatives | Total |
| --- | --- | --- | --- | --- | --- |
| Dev | 16 | 16 | 224 (16 per edit) | 7 | 231 |
| Test | 20 | 20 | 280 (20 per edit) | 7 | 287 |

| Edit family | Edit types |
| --- | --- |
| Re-encoding | recompress, screen_record |
| Geometry | crop_70, mirror, mirror_crop, vertical_9x16 |
| Overlays | text_overlay, pip_40, pip_studio |
| Timing and splicing | speed_125, combine |
| Colour and style | grade, cartoon, paint_filter |

Each row of `manifest.csv` gives the expected verdict, the source video, the segment start and a SHA-256 checksum. The clips themselves are not in git. Fetch them with:

```bash
rclone copy gdrive:EvidenceProject/eval/frozen_v1/videos data/eval/frozen_v1/videos
```

`data/eval/shared_footage_pairs.csv` lists 57 cross-incident pairs that share footage, so they are not counted as false matches.

## Known limitations

| Issue | Scale | Plan |
| --- | --- | --- |
| Imbalance by time and category | 42% of videos from 2026; floods 45%; only 23 earthquakes | Report results per category and per edit |
| One dominant incident | INC006 = 41 videos (14%) | The incident-level split prevents leakage |
| Structured location sparse | Province/district filled for 4 videos | Split `location_text` in the next review pass |
| Speech missing or misdetected | 103 without speech; 36 with spurious language labels | Force ne/en decoding or use a larger Whisper model |
| Low OCR confidence | Mean 0.48; 87 videos without OCR | Supporting evidence only |
| Draft incident grouping | 4 videos unmapped; duplicate incident IDs | Team review of the incident and shared-footage lists |
| No inter-annotator agreement | No video double-coded | Double-code 10–15% and report kappa |
| Synthetic queries | Eval copies are generated edits | Add a set of real-world reposts |
| Licensing | Third-party YouTube content; SSCD weights CC BY-NC | Research use only |

## Expansion queue (pending review, not yet indexed)

`candidate_videos_expansion.xlsx` (built 2026-12-17 by `scripts/build_expansion_queue.py`) holds
170 candidates for broadening the archive beyond its current five categories: 69 previously
agent-screened but never human-approved videos from the candidate pools, plus 101 metadata-only
discoveries for categories with zero indexed videos (aviation, road accidents, severe weather,
infrastructure failure) and pre-2024 earthquakes. Rows are prioritised P1–P3 by coverage gap and
split by event across the three reviewers. Nothing in the queue is in the database or the FAISS
index until it is human-approved and imported (see `expansion_report.md` for the steps).

## Where the data lives

| Data | Location |
| --- | --- |
| Video and incident metadata, transcripts, OCR, keyframe records | Postgres (Neon); connection string in `.env` |
| Raw videos | `gdrive:EvidenceProject/...` (rclone); local copies in `data/raw_videos/` |
| Keyframes | `data/keyframes/<video_id>/` |
| Search indexes | `data/faiss_index/` |
| Review spreadsheets | `data/*.xlsx` |
| Evaluation clips | `gdrive:EvidenceProject/eval/frozen_v1/videos` |
