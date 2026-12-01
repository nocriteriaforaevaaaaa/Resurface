# Resurface: Project Context for LLMs

This document is a repository-grounded overview of Resurface. It describes the code and
workflow as they currently appear in this repository; it is not evidence that a
production service is deployed or that any particular evaluation score has been achieved.
Review and draft incident-group counts below were checked against repository artifacts
on 30 November 2026.

## What the project does

Resurface is a Nepal-focused system for checking whether a video circulating as current
news reuses footage already present in a historical repository, possibly with a different
date, place, event claim, crop, border, overlay, or audio track. It combines multimodal
retrieval with context checks and returns one of three labels:

- `old_video_reposted_as_recent`
- `recent_or_correctly_contextualised`
- `insufficient_evidence`

The important interpretation is that `insufficient_evidence` means the repository did not
yield a sufficiently reliable and specific match. It does **not** prove that the video is
new. Resurface is primarily a data-collection, indexing, retrieval, and evidence-reporting
system; the repository does not describe training a project-specific model.

The project name in the repository is Resurface, while the Python distribution and API
title use “Evidence-Grounded Detection of Old Videos Reposted as Recent News.”

## End-to-end workflow

1. **Find historical source videos.** `config/sources.yaml` lists verified YouTube
   channels. `scripts/collect_dataset.py` crawls their publication history within the
   rolling three-year window (`collection_window_years`), downloads videos with `yt-dlp`,
   deduplicates by source URL and SHA-256, and records new videos as `pending`.
   `scripts/collect_seed_videos.py` and `collect_specific_videos()` support explicit,
   targeted seed lists. Collection records metadata; event/location annotation and
   verification are human review tasks.
2. **Discover and review candidates.** `scripts/discover_candidates.py` searches
   YouTube for candidate event videos and writes metadata-only Excel sheets. Its event and
   location values are review hints, not confirmed labels. Reviewer workbooks under
   `data/` track approval, verification, reviewer notes, source metadata, and event
   context. `scripts/merge_reviews.py` combines reviewer sheets, normalizes flags and
   categories, deduplicates URLs, and writes `data/candidate_videos_merged.xlsx`.
   The current merged workbook has 412 unique rows, including 285 marked both approved
   and verified. These are review-sheet statuses only; they do not prove that the videos
   have been imported or indexed. `scripts/build_incident_groups.py` can propose
   heuristic incident clusters from event text, location, hazard type, and date for
   human review; the current draft CSV has 285 rows across 91 proposed incidents.
3. **Import approved videos.** `scripts/import_reviewed_videos.py` has a dry-run default;
   with `--execute`, it imports rows marked both approved and verified. `--reviewer` and
   `--limit` can scope a batch. It skips already-recorded URLs and records imported
   videos as pending. Unlike the basic channel collector, this import path can create
   sources from the reviewed sheet.
4. **Build the historical feature repository.** Run
   `python scripts/build_repository_index.py` to process pending videos. For each video,
   `src/preprocessing/pipeline.py` normalizes media with FFmpeg, extracts scene-based
   keyframes (with dense interval sampling when scene detection is sparse), computes
   OpenCLIP embeddings and perceptual hashes, adds vectors to FAISS, transcribes audio
   with Whisper when present, and runs OCR on up to eight selected frames. Separate
   scripts can build copy-descriptor and landmark-audio indexes; these are optional
   index artifacts and are not established by the ordinary repository-index run. The
   database row becomes `indexed` after its configured feature records have been
   committed.
5. **Submit and investigate a query.** The web UI at `/` accepts a video and caption.
   The API stores a query row, then normally runs the same `src/query/pipeline.py`
   implementation as the CLI. The pipeline normalizes and fingerprints the query,
   searches for candidate footage, reranks candidates, extracts claims, checks context
   and forensic signals, and stores an evidence report. When optional index artifacts
   are available, copy-descriptor search adds copy-focused visual evidence and landmark
   audio matching can corroborate an already visually supported candidate. Geometric
   verification checks local frame correspondences; a separate structure-hint path can
   attempt DISK+LightGlue proof for selected restyled-copy candidates.
6. **Evaluate and improve.** Scripts under `scripts/` build synthetic evaluation cases,
   run evaluation and adversarial tests, compare ablation variants, inspect candidate
   incident groups, and repair or reindex repository artifacts.
   `scripts/build_incident_groups.py` can also compare FAISS keyframe vectors and emit
   candidate shared-footage pairs; neither its incident groups nor similarity pairs
   should be treated as ground truth.

## Architecture and responsibilities

| Area | Main files | Responsibility |
|---|---|---|
| Configuration | `src/config.py`, `.env.example` | Environment-backed settings, model names, thresholds, paths, and remote-storage options. |
| Collection | `src/ingestion/downloader.py`, `config/sources.yaml`, `scripts/redownload_av1.py` | Read source definitions, download videos, deduplicate, and create pending database rows. The AV1 recovery script is dry-run by default and replaces a non-indexed file only after verifying the downloaded codec. |
| Database | `src/db/models.py`, `src/db/schema.sql`, `src/db/session.py` | SQLAlchemy/PostgreSQL records, enums, relationships, and sessions. |
| Preprocessing/features | `src/preprocessing/`, `src/features/` | FFmpeg normalization, keyframes, pHash, OpenCLIP embeddings, Whisper ASR, EasyOCR, copy descriptors, and landmark audio fingerprints. |
| Search index | `src/indexing/faiss_index.py`, `src/retrieval/`, `scripts/reindex_keyframes_only.py`, `scripts/repair_faiss_index.py`, `scripts/build_copy_index.py`, `scripts/build_audio_index.py` | Dense semantic and copy-specific visual retrieval, pHash candidate signals, temporal alignment, optional audio-fingerprint lookup, reranking, and boilerplate suppression. Optional indexes must be built and available; maintenance scripts do not prove the shared indexes are current. |
| Verification | `src/verification/` | Parse dates, event categories, and Nepal place names; compare claims to archival metadata; assess geometric, audio, forensic, and cross-modal evidence. |
| Query orchestration | `src/query/pipeline.py` | Reusable end-to-end query path used by the API and command-line wrapper. |
| HTTP/UI | `src/api/`, `src/api/static/index.html` | FastAPI health/query endpoints and upload-and-report interface. |
| Remote media | `src/storage/remote.py` | Optional Google Drive transfer through rclone for media and FAISS index synchronization. |

### Main database concepts

- `Source` records publisher identity, verification, and reliability tier.
- `Video` records the historical item: URL, publication time, event category,
  location/context, checksum, processing status, and evidence-quality metadata.
- `Keyframe`, `Transcript`, and `OcrResult` hold extracted historical evidence and
  connect indexed frame vectors to database records.
- `QueryPost`, `QueryKeyframe`, `QueryTranscript`, and `QueryOcrResult` hold submitted
  query material and its extracted features.
- `RetrievalCandidate` stores ranked historical candidates and modality-level scores;
  `Decision` stores the final label, confidence, explanation, and forensic information.
- `RerankingWeightSet` stores the active scoring weights in the database.

Processing states include `pending`, `downloading`, `normalising`,
`extracting_features`, `indexed`, `failed`, and `excluded`.

## How matching and decisions work

### Retrieval

- OpenCLIP `ViT-B-32` embeddings (default pretrained weights:
  `laion2b_s34b_b79k`) represent keyframes as normalized 512-dimensional vectors.
  FAISS uses an ID-mapped inner-product index, equivalent to cosine search for these
  normalized vectors.
- Perceptual hashes provide a separate copy-specific visual signal. Candidate
  generation combines FAISS and hash evidence; query processing also checks split-screen
  panels where detected.
- An optional copy-descriptor index (default backend in `src/config.py`: SSCD) targets
  same-footage retrieval rather than semantic similarity. Query-adaptive background
  normalization, temporal alignment, mirrored queries, and configurable region crops
  improve retrieval for some edits. Index absence disables this evidence. The SSCD
  weights are marked research-only/CC BY-NC in the code; the project must select a
  suitable licensed backend before any public or commercial deployment.
- Stage-two scoring combines visual similarity, soft pHash similarity, transcript and
  OCR overlap when available, source/evidence metadata, and temporal ordering. Missing
  text modalities are masked rather than automatically treated as negative evidence.
- ViSiL-style spatio-temporal alignment compares frame sequences. DINOv2 structural
  similarity is an optional additional reranking signal when candidate keyframes and
  model weights are already local; it is not a mandatory query-time download.
- Landmark audio fingerprints can corroborate a candidate when many audio landmark
  hashes align at one time offset. This is separate from ASR transcript comparison and
  cannot independently create or veto a match; the audio index is an optional artifact.

### Claim and forensic checks

- Claim extraction reads the caption, OCR, and transcript to infer a claimed date,
  event category, and location. The code includes Nepali calendar/date and Nepal
  location handling.
- OpenCLIP is also used for zero-shot visual scene/category, synthetic/CGI prompt, and
  caption-consistency signals. Those model outputs are evidence signals, not proof that
  media is authentic or synthetic.
- Forensic analysis checks for signals such as an audio track diverging from a matched
  original, modified text overlays, visual/claim contradiction, and suspected synthetic
  media. Cross-modal entailment reports temporal, spatial, event, and visual consistency
  and a more detailed forensic taxonomy.
- Geometric verification can use SIFT/RANSAC for matching local frame structure. When
  the dual-channel structure hint identifies a possible restyled clip, the pipeline can
  attempt DISK+LightGlue verification across moving, time-consistent frame pairs. A
  structure hint alone is explicitly unproven and should be treated as a human-review
  lead, not a match.
- The final three-way decision has gates for minimum retrieval score, evidence/source
  reliability, and copy identity. Copy identity requires evidence beyond generic visual
  resemblance (for example pHash, DINOv2, or text corroboration). If a sufficiently
  specific match exists but the claimed date, place, or event conflicts with the
  archived context, the result can be `old_video_reposted_as_recent`; if context agrees,
  it can be `recent_or_correctly_contextualised`.

Default retrieval and decision settings live in `.env.example` and `src/config.py`;
notable defaults are FAISS top-k 50, pHash Hamming threshold 10, visual floor 0.65,
minimum final score 0.55, and minimum source reliability 0.4. They are configurable,
not universal accuracy guarantees.

## API and ways to run it

- `uvicorn src.api.main:app --reload` starts the local API and web UI.
- `GET /` serves the upload UI.
- `POST /queries` accepts a video, caption, optional post URL, and an `auto_process`
  option. It returns HTTP 202 with a query ID; automatic processing is enabled by
  default.
- `GET /queries/{query_id}/status` supports status polling.
- `GET /queries/{query_id}/report` returns the decision, explanation, diagnostics,
  candidate scores, and forensic information once processing has completed.
- `GET /health` reports API/database/index health.
- `python scripts/run_query_pipeline.py <query_id>` runs a previously submitted query
  through the same pipeline from the command line.
- `python scripts/build_repository_index.py` processes pending historical videos.

The project requires Python 3.11 or newer. The stack includes FastAPI, SQLAlchemy,
PostgreSQL, FFmpeg, OpenCV, OpenCLIP/PyTorch, FAISS, Whisper, EasyOCR, transformers,
and yt-dlp. Docker Compose defines PostgreSQL 16 plus the API. `requirements.txt`
documents a Whisper installation workaround: install `setuptools<81` before
`openai-whisper` where its build requires it.

## Data and generated artifacts

The `data/` directory contains both review/evaluation material and local processing
directories. The repository snapshot includes multiple candidate/reviewer Excel
workbooks, merged/rechecked sheets, a draft incident-group CSV, and
directories for raw videos, audio, keyframes, OCR, embeddings, evaluation material,
models, query uploads, and FAISS. Treat spreadsheet filenames as workflow artifacts,
not proof that each row has been imported, approved, indexed, or independently verified.
The media contents and database contents were not inspected for this summary.

The current merged reviewer workbook contains 412 unique candidate rows: 286 marked
approved, 367 marked verified, and 285 marked both. The stored
`data/incident_groups_draft.csv` contains 285 rows in 91 heuristic groups (50 singletons,
41 multi-video groups; largest group 43). These counts describe the spreadsheet and
draft CSV only. The generated `data/footage_lineage_pairs.csv` is absent from the current
working tree; when recreated, its similarity-based pairs are leads for review, not
confirmed reuse relationships.

The intended shared setup uses PostgreSQL (for example Neon) for structured records and
Google Drive via rclone for large media. Database rows are shared through the database;
media is archived to Drive after successful processing and can be fetched back when
needed. The FAISS index is a local file copied from/to the remote store.

### Important concurrency constraint

FAISS synchronization is a pull-then-push file workflow, not a distributed transaction
or lock. Concurrent index-building runs can overwrite one another's additions. Coordinate
`build_repository_index.py` so only one worker is writing the shared index at a time.
The team guide also advises coordinating queries around active index updates. Do not
assume a simultaneous write from multiple Colab/laptop workers is safe just because
PostgreSQL accepts concurrent writes.

Read-only query and evaluation paths can tolerate selected Drive pull timeouts or failures
by logging a warning and using an existing local index. That local index may be stale.
This fallback is not used for index-writing operations. `scripts/repair_faiss_index.py`
compares database keyframe vector IDs with FAISS, can re-cut missing frames from normalized
videos, and writes a separate repaired index only after a reproduction gate passes; it
does not overwrite the live index by default. `scripts/reindex_keyframes_only.py` can
densify sparse indexed videos and backfill location fields, while `scripts/redownload_av1.py`
targets AV1-encoded, non-indexed source files that the configured FFmpeg environment
cannot decode. No current shared database/index totals or successful maintenance run were
verified for this document.

## Evaluation and tests

- Copy-descriptor results are saved separately in `reports/copy_bench/summary.md`,
  `reports/copy_bench_regions/summary.md`, and
  `reports/copy_bench_structure/summary.md`. The base SSCD whole-frame report gives
  normalized R@1 90.3%, R@5 97.7%, and 68.6% caught at its zero-false-accusation
  descriptor threshold; these are retrieval benchmark metrics, not three-way API
  accuracy or production false-positive rates. Its frozen split tables contain 224
  development and 280 test clips plus 54 legacy clips.
- `reports/geometric_bench/summary.md` evaluates selected edits on a frozen development
  split. It shows useful gains on some true restyled clips but nonzero verification rates
  on same-incident and other-incident impostors. Treat this as a small selected
  development experiment, not a calibrated identity-verification result.
- No standalone audio-fingerprint benchmark report or current shared audio-index
  coverage was verified. Do not present audio accuracy or latency as established.
- `scripts/make_eval_set.py` generates transformed copies of indexed videos and known
  positive/contextualized examples. Its own documentation warns that these synthetic
  cases are easier than real reposts and produce an optimistic estimate.
- `scripts/evaluate.py` reports decision accuracy, per-class recall, retrieval recall,
  and failure reasons such as retrieval miss, strict threshold, decision error, and
  false match.
- `scripts/run_ablation_study.py` compares six progressively richer retrieval systems;
  `scripts/run_adversarial_stress_test.py` exercises robustness cases.
- `scripts/build_incident_groups.py` writes draft groups and visually similar-footage
  pairs for human review; the groups are explicitly not ground truth.
- The local `data/resurface_test_log (1).xlsx` workbook records 13 manually entered
  exploratory cases (7 Pass, 4 Partial, 2 Fail in its own result field). It has no
  standardized expected-class labels and is not a controlled benchmark; do not treat
  these counts as classification accuracy or compare them directly with the evaluation
  CSVs.
- Tests cover setup/database/index smoke checks, API behavior, retrieval scores,
  temporal alignment, forensic signals, and cross-modal entailment. Some smoke tests
  require a configured PostgreSQL database and index; unit tests exercise core logic.
- The stored evaluation outputs are preliminary and do not establish deployment or
  generalization. Check the exact evaluation data and run the relevant scripts/tests
  before making performance claims.

## Repository map

- `src/`: application, database, ingestion, feature extraction, retrieval, and
  verification code.
- `scripts/`: operational, collection, repair, analysis, and evaluation entry points.
- `scripts/build_incident_groups.py`: draft metadata-based incident clusters and
  optional FAISS visual-similarity pairs for human follow-up.
- `scripts/bench_copy_descriptors.py`, `scripts/bench_geometric.py`: separate
  copy-retrieval and geometric-verification benchmarks; their outputs are not end-to-end
  classification scores.
- `reports/`: stored copy-descriptor and geometric benchmark summaries alongside the
  separate evaluation reports.
- `scripts/repair_faiss_index.py`, `scripts/reindex_keyframes_only.py`, and
  `scripts/redownload_av1.py`: index/media recovery and maintenance utilities.
- `config/sources.yaml`: currently configured source channels and reliability tiers.
- `data/`: review workbooks, local datasets, and generated processing artifacts.
- `docs/TEAM_REVIEW_WORKFLOW.md`: human video-review and team coordination guide.
- `COLAB.md`: Colab setup and shared database/Drive workflow.
- `README.md`: currently only contains the project title/description; it is not a
  complete setup guide.
- `Dockerfile`, `docker-compose.yml`: containerized API and PostgreSQL development
  setup.
- `pyproject.toml`, `requirements.txt`, `requirements-lock.txt`: package metadata,
  dependency declarations, and lock snapshot.

## Documentation drift to keep in mind

The team documents do not fully match the current scripts:

- `docs/TEAM_REVIEW_WORKFLOW.md` and `COLAB.md` describe the reviewed-spreadsheet import
  as a script that still needs to be written / an inline `SeedVideo` workflow. The
  repository now contains `scripts/import_reviewed_videos.py` and
  `scripts/merge_reviews.py`; the importer expects the merged reviewer workbook and
  defaults to a dry run.
- The team guide describes a shared `candidate_videos.xlsx` workflow, while the merge
  script reads `candidate_videos_reviewer*.xlsx` and emits
  `candidate_videos_merged.xlsx`.
- Some docs refer to README setup sections that are not present in the current short
  `README.md`. For operational details, prefer the implementation and the explicit
  instructions in `COLAB.md` / `docs/TEAM_REVIEW_WORKFLOW.md`, while checking the
  discrepancies above before following their import steps.

## Guidance for future implementation work

1. Preserve the three decision labels and the conservative meaning of
   `insufficient_evidence`; a semantic match alone must not be presented as proof of
   footage identity.
2. Keep manual verification and source trust distinct from automated candidate
   discovery. Search hints and model predictions are not ground-truth annotations.
3. Keep the API and CLI on the shared `src/query/pipeline.py` implementation.
4. Preserve database/index/media consistency: FAISS vector IDs join through keyframes
   to videos, and concurrent remote index writes need explicit coordination.
5. Avoid committing `.env`, credentials, raw media, or large generated model/index
   artifacts. Use `.env.example` for setting names and keep secrets outside source
   control.
6. Add evaluation examples that include genuinely unrelated/new videos and difficult
   real reposts; synthetic transformed copies alone do not measure false-positive risk
   or real-world generalization.
