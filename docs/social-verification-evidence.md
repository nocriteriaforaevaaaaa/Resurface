# Social video verification — evidence trace and evaluation notes

This note records what the current website (`POST /social/queries`, worker in
`src/benchmark/verify.py:assess`) actually does today, stage by stage, for two
real public posts, plus the measured archive coverage and the historical
pilot baselines (with denominators). It is a measurement record, not a claim
of live accuracy on unseen posts.

## Journey traces (run 2026-12-14, audited checkout + these changes)

Pipeline per submission: URL identify → catalogue lookup (known URL /
viewing note, kept separate) → media acquisition (yt-dlp download, stored
copy, or authorized upload) → decoded-frame check → pilot fallback search
(12 frames) **and** dense full-index search (copy descriptors + SIFT/motion
geometric proof) → claim comparison (temporal / geographical / event,
field-level provenance) → browser rendering (claim verdict first, quoted
claim with origin, paired frames with query/archive roles and times).

### Facebook Reel https://www.facebook.com/reel/1430465065700931/

- Acquisition: yt-dlp Facebook extractor succeeded; canonical video ID
  `1430465065700931`; media tie = downloaded from submitted URL.
- Claim source: yt-dlp post description ("A landslide has triggered flash
  flooding in central Nepal…", multi-sentence). Post date `2026-10-11`
  (source: yt-dlp `upload_date`).
- Search: 13 pilot references (156 frames, fallback) + repository index
  `copy_index_sscd.faiss` (15,352 keyframes), 19 dense query frames;
  6 index candidates were uncheckable (no local proof media).
- Footage identity: **verified match** to France 24 reference
  `https://www.youtube.com/watch?v=9CalGDjwwEU`, assessed segment
  submitted 14.0–18.0 s = archive 16.0–20.0 s (SIFT, time-consistent pairs,
  motion required). Other segments remain unassessed.
- Claim outcome: **insufficient evidence**. The reference publication date
  recorded in the archive is `2026-10-12` — *after* the post date — so this
  comparison establishes shared footage only; it cannot establish that the
  footage was public before the post, and no chronology contradiction is
  claimed. The multi-sentence caption also makes no single affirmative
  assertion the checker will score. Unresolved question shown in the UI.
- The NDTV viewing note in `research/release/post_observations.csv` is a
  separate human observation (DW News, observed 2026-12-11) and is rendered
  as such — never as an automated frame comparison.
- End-to-end worker time ≈110 s on this machine (dominated by first-load of
  the repository keyframe map; the route deadline is 180 s).

### TikTok https://www.tiktok.com/@gopal_timalsina1/video/7711558497149766932 (RS0003)

- Catalogue path: stored archive copy tied to the located URL
  (`local_archive`), so no network download was needed for this known post.
  Independent pilot match verified (query 0.0–3.47 s = archive 13.7–17.61 s
  of `https://www.youtube.com/watch?v=alPEHMjISb0`, Ramkot 2015-05-08);
  the published investigation's verdict is shown separately and attributed.
- Direct TikTok download smoke (same URL, yt-dlp TikTok extractor):
  succeeded — canonical ID `7711558497149766932`, 869,035 bytes, 17.2 s,
  publisher `gopal_timalsina1`, published `2026-11-24` (yt-dlp),
  description in Nepali (“आजको भुकम्पले लडायो घर बिहानै…”). A short
  `vm.tiktok.com`/`vt.tiktok.com` alias was **not** exercised live (no
  known short URL at hand); alias identification and download are covered
  by deterministic fake-extractor tests.
- Worker time ≈47 s (stored copy; repository still searched).

### What still cannot be concluded from these traces

- No live TikTok *unseen-post* end-to-end run through the web form was
  captured in this session (the catalogued TikTok above used its stored
  copy; the direct download proves the extractor stage only).
- No real-browser (Playwright/Chromium) run was performed here — Chromium
  is not installed in this environment. The result renderer was exercised
  with a Node DOM harness feeding all six states (misleading, supported,
  matched-but-unresolved, reviewed-only, no-frames, no-match); mobile-width
  layout was previously handled by responsive CSS in the page and was not
  re-verified visually.

## Appendix: reference-proof coverage (measured 2026-12-14)

`python scripts/audit_reference_proof.py` — file presence on this
installation only (not remote availability or decodability):

| Stage | Count |
|---|---|
| Database videos | 285 |
| Usable copy-index vectors (after boilerplate filtering) | 15,290 |
| Distinct indexed videos | 285 |
| With local proof media the geometric verifier can open | 53 |
| Missing local proof media | 232 |
| Of the 53: documented place + non-ingestion-scoped date | 53 |

The 232 missing files are reported per-candidate as
`uncheckable_index_only` in search results (distinct from “index
unavailable” and from “searched, no verified match”).
`scripts/backfill_proof_media.py` prioritises event-linked videos
(`research/release/archive_event_links.csv`: 8 links, 3 currently missing)
then the verified subset; `--dry-run` was exercised, the bulk pull was not
run in this session, so the residual gap remains 232.

Dates: legacy rows whose `publication_ts` merely copies ingestion time are
marked `unknown_legacy_ingestion` and cannot create a dated contradiction.
New imports via `src/ingestion/downloader.py` no longer substitute the
current clock for a missing provider date (undated videos are not recorded).

## Historical pilot baselines (do not read as current website accuracy)

From `research/RESULTS.md` (December 2026 retrospective pilot):

- 16 of 40 post–claim records had playable preserved media; 6 distinct
  playable query–reference pairs.
- SIFT ranked the labelled target first for 4 of 6 closed queries
  (Recall@1/5/10 = 0.67/0.83/1.00); SSCD ranked it first on 4/6.
- Single-source edit test: 8/10 variants passed; mirror and the combined
  edit missed.
- With investigation and paraphrase withheld, the frozen verifier issued
  0 decisions on 22 held-out claims.

These are small-sample retrospective numbers. Current-path performance on
unseen posts (misleading/supported precision and recall, abstentions by
reason, false accusations on controls, Recall@K, segment overlap, p50/p95
timings) has **not** been measured on an independently labelled held-out set;
that evaluation (two reviewers, family-level splits, natural vs synthetic
edits, Facebook/TikTok breakouts) remains future work and is not claimed here.

## Reproduction

```bash
# deterministic unit/integration suite (offline)
.venv/bin/python -m pytest -q tests/test_social_facebook.py tests/test_disaster_benchmark.py tests/test_social_verification.py

# renderer states (Node, no browser needed)
node scripts/check_social_render.cjs

# archive proof coverage
.venv/bin/python scripts/audit_reference_proof.py

# live Facebook regression (network; downloads the reported Reel)
RESURFACE_INTEGRATION=1 RESURFACE_LIVE_FACEBOOK=1 .venv/bin/python -m pytest -q -rs tests/test_social_facebook.py tests/test_disaster_benchmark.py
```

Live outcomes actually observed in this session: Facebook Reel download +
repository match (above); TikTok direct yt-dlp download (above); the
archived-clip-under-new-URL integration test passed. The opt-in live
Facebook test initially failed only on a changed progress-stage string and
was updated accordingly; re-run to confirm green.
