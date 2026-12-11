# Resurface disaster evidence pilot · dataset card and reproduction

Start with `v1/samples.csv` for the claim unit and `v1/evidence.csv` for source relationships. Join on `sample_id`, `post_id`, and the reference asset ID. Each table also has a JSONL representation. `claims.jsonl` is the editable provenance manifest and includes publisher capture links. `v1/` is a derived export. `reference_inventory.csv` can rebuild the documented portable archive without access to our PostgreSQL instance. Explicitly attributed linked reference posts may overlap with the query population.

Use Python 3.11, FFmpeg/ffprobe, curl and the repository dependencies. Run commands from the repository root. With the project virtual environment active:

```bash
python -m src.benchmark.catalog
python -m scripts.export_disaster_benchmark
uvicorn src.api.main:app --host 127.0.0.1 --port 8096
```

A clean checkout can serve attributed investigations and evidence links from the catalog. Media analysis requires local, lawfully accessible files. To reproduce the case manifest’s public-publisher hydration in a permitted environment, run the following. A transfer needs a successful complete decode before it enters the playable inventory. The ffprobe-only state and complete archived decodes are recorded separately.

```bash
python -m scripts.hydrate_disaster_media --transport curl --delay 1
python -m src.benchmark.catalog
python -m scripts.verify_reference_files
python -m src.benchmark.catalog
python -m scripts.export_disaster_benchmark
python -m scripts.evaluate_disaster_retrieval
python -m scripts.benchmark_modalities --text
python -m scripts.ablate_disaster_classifiers
python -m scripts.evaluate_disaster_claims
python -m scripts.stress_disaster_matching
python -m scripts.check_social_website --port 8096
```

With the site running locally, Playwright available to Node and Chromium installed, run `node scripts/check_social_browser.cjs` from the repository root to reproduce the browser checks. Set `PLAYWRIGHT_CHROMIUM_EXECUTABLE_PATH` if using a system Chromium executable.

The exact 13-reference gallery used here includes eight files from the project’s private existing archive. An external user with only the five hydrated linked references will obtain a different gallery. Save the available reference IDs and the gallery size with every metric. The legacy API uses its configured PostgreSQL connection; configure a separate local database for integration tests. The portable social lookup needs no PostgreSQL credentials.

**Reproduce collection.** To repeat the public preview experiment in a fresh output directory run `python -m scripts.social_acquisition_experiment --replay research/experiments/acquisition_results.csv --output data/benchmark_private/replay --delay 1`. To discover new cases, obtain the attributed NepFakeV2 CSV, then run `python -m scripts.collect_disaster_articles PATH_TO_CSV`, inspect publisher quotations and explicitly assign capture roles, and run `python -m scripts.social_acquisition_experiment PATH_TO_CSV`. The original read-only archive snapshot used `python -m scripts.snapshot_reference_archive`. Run `python -m scripts.check_extractor_routing` for offline yt-dlp URL recognition.

**Manual authorized capture.** Run `python -m scripts.import_authorized_capture PRIVATE_MANIFEST.json AUTHORIZED_RECORDING.mp4`. The JSON object needs `original_post_url`, `platform` (Facebook, TikTok or YouTube), `capture_date` (ISO timestamp with offset), `caption`, `capture_method`, `research_use_permission` (creator_authorized, institutionally_authorized or licensed) and `permission_record` (private documentation reference). Include `original_post_datetime` and `timestamp_source` only when observed. Optional `fact_check_url` and `reference_url` record leads. The import stages private bytes, validates the video stream and records the receipt. A submitted clip with unknown ground truth stays outside A/B until review.

**Schema.** `schema.sql` defines events, posts, assets, claims, investigations, references, evidence, annotations, human reviews, machine features, attempts and optional field observations. Additional platform fields such as hashtags, script, uploader type and engagement can be recorded in private post metadata. Store ASR, OCR, embeddings, subtitles, audio signatures, translations or suspected edits under versioned machine features with extraction status. Use field observations with origin and source for granular claim spans, casualty or cause statements, acquisition errors, precision and provenance confidence. Do not populate unobserved attributes. Asset permission flags are independent. See the annotation handbook, datasheet and licensing notes here.

**Citation.** Cite the Resurface project team, “Resurface disaster evidence pilot”, version 1, local research release candidate, December 2026, with the local Git commit. Cite the original fact-checker, earlier publication and discovery source for each used case. Replace the working citation with the deposit DOI and approved author list if a release is authorized.

The full research ablation requires the locally installed research SSCD weights, Whisper-small, EasyOCR language weights and the pinned environment. The public URL workflow functions without those optional weights. After preparing the permitted local assets, run `python -m scripts.score_published_spans` and `python -m scripts.summarize_disaster_pilot` to update the spot checks and results. To regenerate the paper figure use a Python environment with Matplotlib and run `python -m scripts.plot_disaster_pilot`. Gallery membership for the measured experiment is recorded in `../experiments/gallery.json`.

The local-only join of post IDs, evidence links and playable file paths is written to `data/benchmark_private/usable_claim_media.csv`. The frozen event and family assignments are in `group_assignments.csv`. New disjoint groups are assigned by stable hash. A newly discovered link between two frozen partitions requires adjudication and a versioned split change.
