# Resurface Progress Report: Evidence and Authoring Context

**Snapshot date:** 1 December 2026

**Project:** Resurface

**Purpose of this file:** give a report-writing agent a fact-checked account of the
project's current implementation and available progress evidence. This is source
material, not the finished report.

## 1. Reporting rules

Use the repository evidence below; do not fill gaps with plausible-sounding claims.
Distinguish these three things throughout the report:

1. **Implemented in code**: the corresponding modules/scripts exist.
2. **Demonstrated in stored project artifacts**: a report or dataset in the repository
   contains a result. Describe the data size and limitations with the result.
3. **Operationally verified**: a complete run, deployed service, or external review has
   been directly confirmed. This context does not establish operational verification.

The database, live deployment, full media corpus, and contents of raw videos were not
audited for this report context. The tests were not run while preparing it. Do not claim
that all approved spreadsheet records are imported or indexed.

## 2. Project description

Resurface is a Nepal-focused video retrieval and context-verification project. Given a
video circulating as current news and its accompanying caption, the system searches a
historical repository for reused footage, compares the archival and claimed date/place/
event context, and returns:

- `old_video_reposted_as_recent`
- `recent_or_correctly_contextualised`
- `insufficient_evidence`

`insufficient_evidence` means the system did not find a sufficiently reliable and
copy-specific match in the repository. It must not be described as proof that the video is
new. Resurface combines pretrained models and rules with a curated repository; the checked
code does not describe training a new project-specific foundation model.

The Python package and API use the longer title “Evidence-Grounded Detection of Old Videos
Reposted as Recent News.” Use **Resurface** as the project name and the longer title as an
optional subtitle.

## 3. Progress status supported by repository evidence

| Workstream | Evidence-based status | What can safely be said |
|---|---|---|
| Problem definition and system design | Implemented/documented | The project defines a three-outcome workflow and a multimodal historical-retrieval approach. `docs/PROJECT_CONTEXT.md` describes the system map. |
| Source configuration and collection | Code and configuration present | A three-year collection window is configured; `config/sources.yaml` currently lists three verified YouTube channel entries. Collection scripts use `yt-dlp`, metadata recording, URL deduplication, and SHA-256 file deduplication. No current database totals were queried. |
| Candidate discovery and human review | Scripts and review artifacts present | Candidate discovery, reviewer-sheet merging, and approved-video import scripts exist. Six reviewer workbooks are present (three reviewers, two rounds). The merged workbook snapshot checked on 30 November contains 412 unique data rows: 286 marked approved, 367 marked verified, 285 marked both approved and verified, and 5 with undecided approval status. These are spreadsheet states, not proof of database import or indexing. |
| Incident and footage analysis | Draft artifacts and scripts present | `scripts/build_incident_groups.py` writes metadata-based draft incident groups and searches FAISS vectors for possible shared-footage pairs. The stored `data/incident_groups_draft.csv` has 285 rows grouped into 91 draft incidents (50 singletons; largest group 43). These are candidate groupings for human review, not ground truth or verified video lineage. |
| Feature extraction and repository index | Implementation present | The code connects FFmpeg normalization, keyframes, pHash, OpenCLIP embeddings, Whisper transcription, OCR, PostgreSQL records, and FAISS indexing. Current processed-video and FAISS-vector totals were not checked. |
| Copy-specific retrieval | New implementation and stored benchmark artifacts present | An optional copy-descriptor FAISS search complements semantic visual retrieval, with score normalization, temporal alignment, mirror handling, and optional region crops. Stored descriptor benchmarks are promising on transformed clips but are not end-to-end decision accuracy; required indexes and model files were not checked for availability. |
| Audio matching | Implementation present; operation unverified | Landmark audio fingerprints can corroborate an already visually supported candidate at a consistent time offset. Audio is extracted/decoded and fingerprinted in addition to ASR transcription; it is not raw waveform equality, and an absent audio match does not veto a visual match. No standalone audio benchmark report or built shared audio index was verified. |
| Query application/API | Implementation present | FastAPI routes accept query uploads, report status, and expose an evidence report; a web UI is served at `/`. The API and CLI share `src/query/pipeline.py`. The pipeline can use copy-descriptor and audio indexes when available, and can run geometric verification; no live service or full end-to-end run was verified for this context. |
| Context and forensic verification | Implementation and focused tests present | Code extracts claim dates, event categories, and Nepal locations; compares context; and generates forensic/cross-modal signals. A dual-channel structure hint can surface possible restyled footage, with DISK+LightGlue geometric proof attempted for qualifying hints. These are signals and decision rules, not a guarantee of truth or a substitute for human verification. |
| Index/data maintenance | Recovery tools present; operation unverified | `scripts/reindex_keyframes_only.py` densifies sparse keyframes and backfills location metadata; `scripts/repair_faiss_index.py` can build a separately named repaired index after a vector-reproduction gate; `scripts/redownload_av1.py` can replace AV1 files for non-indexed videos after codec verification. Their presence does not establish that these operations were run or that the live database/index is reconciled. |
| Evaluation | Stored, preliminary artifacts present | Evaluation datasets and reports exist (details in §5). Results are small-sample and script/config dependent. A populated manual test-log workbook records 13 exploratory cases, but is not a controlled benchmark. A disjoint `holdout.csv` exists, but no corresponding holdout results report was found in the inspected `data/eval/` files. |
| Deployment/shared infrastructure | Setup instructions present; actual state unknown | Docker Compose describes PostgreSQL and API services. Colab, Neon/PostgreSQL, and Drive/rclone workflows are documented. Do not say these services are deployed or currently shared without separate confirmation. |
| Documentation | Partially out of date | `README.md` is only a short project description. The review/Colab guides still describe spreadsheet import as a future or inline task, although `scripts/merge_reviews.py` and `scripts/import_reviewed_videos.py` now exist. |

## 4. System workflow and method

1. `config/sources.yaml` declares publisher/channel metadata. `scripts/collect_dataset.py`
   and `src/ingestion/downloader.py` collect historical videos within a rolling three-year
   window and create pending database records. Human review remains responsible for
   confirmation of event/location details and inclusion in the verified subset.
2. `scripts/discover_candidates.py` performs metadata-oriented candidate discovery. Its
   event/location fields are hints for reviewers, not ground truth.
   `scripts/merge_reviews.py` merges reviewer workbooks into
   `data/candidate_videos_merged.xlsx`; `scripts/import_reviewed_videos.py` imports rows
   marked both approved and verified.
3. `scripts/build_repository_index.py` processes pending historical videos. The
   preprocessing path normalizes video, selects keyframes, extracts visual and text
   features, stores feature metadata in PostgreSQL, and adds visual vectors to FAISS.
4. A query is normalized and processed for keyframes, visual embeddings, pHash, OCR, and
   ASR. Stage-one retrieval uses FAISS and hash evidence; an optional copy-descriptor
   index adds copy-focused candidate retrieval with background-score normalization,
   mirror handling, and optional region crops. Reranking considers visual, hash, temporal,
   text, and source/evidence signals. Geometric verification can check candidate frames;
   landmark audio fingerprints can independently corroborate a candidate when its sound
   retains a time-aligned recording. These extra index-dependent paths are not evidence
   that their indexes were built or synchronized for the current deployment.
5. Claim extraction uses caption/OCR/transcript evidence to infer date, location, and
   event. The verification code compares this claim with archival video metadata and
   runs forensic/cross-modal checks. Final decisions use thresholds, source/evidence
   quality, and copy-identity evidence rather than generic semantic similarity alone.

Primary implementation locations:

- Database/entities: `src/db/models.py`, `src/db/schema.sql`, `src/db/session.py`
- Collection/import: `src/ingestion/downloader.py`, `scripts/collect_dataset.py`,
  `scripts/merge_reviews.py`, `scripts/import_reviewed_videos.py`
- Feature extraction: `src/preprocessing/`, `src/features/` (including
  `copy_descriptor.py` and `audio_fingerprint.py`)
- Retrieval/indexing: `src/indexing/faiss_index.py`, `src/retrieval/`
- Copy/audio indexing: `src/retrieval/copy_search.py`, `src/retrieval/audio_search.py`,
  `scripts/build_copy_index.py`, `scripts/build_audio_index.py`
- Geometric verification and related benchmark: `src/verification/geometric.py`,
  `scripts/bench_geometric.py`
- Query orchestration and API: `src/query/pipeline.py`, `src/api/`
- Decisions/forensics: `src/verification/`
- Configuration/runtime: `src/config.py`, `.env.example`, `Dockerfile`,
  `docker-compose.yml`

The system defaults include Python 3.11+, PostgreSQL/SQLAlchemy, FastAPI, FFmpeg,
OpenCLIP `ViT-B-32` with `laion2b_s34b_b79k` weights, FAISS, Whisper, and EasyOCR.
Settings and thresholds are configurable; defaults are not performance guarantees.

## 5. Quantitative evidence currently stored in the repository

### 5.1 Review workbook snapshot

Aggregates read from `data/candidate_videos_merged.xlsx`:

- Snapshot checked on 30 November 2026.
- 412 data rows in the merged sheet, produced from six reviewer workbooks.
- 286 have `approved_status=true`.
- 367 have `verified_status=true`.
- 285 have both `approved_status=true` and `verified_status=true`.
- 5 have undecided approval status.

Use these counts only with the explicit label **spreadsheet review status** and the
snapshot date. They are not counts of videos imported, downloaded, processed, or indexed.
The spreadsheet has not been independently re-reviewed as part of this report preparation.

### 5.2 Draft incident-group artifact

The stored `data/incident_groups_draft.csv` has 285 data rows assigned to 91 draft
incident groups: 50 singleton groups, 41 groups with multiple videos, and a largest
group of 43 rows. Thirty-two rows are marked as automatically merged from smaller
metadata clusters. The script uses event text, location, hazard type, and dates to
propose groups; these values are not ground-truth incident labels. Do not present this
artifact as confirmed event annotation or as verified shared-footage lineage. The
separate `data/footage_lineage_pairs.csv` is generated from visual-vector similarity
when the script is run; its pairs also require review. The file is absent in the current
working tree and should not be described as a current, available dataset.

### 5.3 Evaluation split and saved baseline runs

`data/eval/test_set.csv` has 27 queries: 10 expected `old_video_reposted_as_recent`,
10 expected `recent_or_correctly_contextualised`, and 7 expected
`insufficient_evidence`. `data/eval/holdout.csv` also has 27 examples with the same class
counts; an exact row comparison found no shared rows between the two files.
`data/eval/all_rows.csv` has 54 rows, corresponding to the two 27-row sets.

Saved evaluation CSVs each contain 27 rows. Accuracy was calculated directly from their
`expected_label` and `predicted_label` columns:

| Saved artifact | Correct | Accuracy | Old repost | Correct context | Insufficient evidence |
|---|---:|---:|---:|---:|---:|
| `data/eval/phase2_results.csv` | 15/27 | 55.6% | 4/10 | 4/10 | 7/7 |
| `data/eval/results_before_boilerplate.csv` | 20/27 | 74.1% | 8/10 | 8/10 | 4/7 |
| `data/eval/results_after_boilerplate.csv` | 23/27 | 85.2% | 8/10 | 8/10 | 7/7 |

The filenames imply a before/after comparison, but an exact comparison with the current
`test_set.csv` using expected label, expected video ID, and post timestamp did not
establish that these files use the same cases. Treat them as separate saved 27-row result
artifacts; do not claim a causal improvement from the boilerplate change until the
underlying query sets and configurations have been reconciled. None of these results
establishes generalization to real-world traffic or an independently held-out set.

### 5.4 Stored ablation report

`data/eval/ablation_report.md` and `data/eval/ablation_tables.tex` report 27 evaluated
queries. The report's leading values are:

| Variant | Accuracy | Macro-F1 | Retrieval R@1 | Retrieval R@5 | FPR |
|---|---:|---:|---:|---:|---:|
| M1 pHash-only | 44.4% | 0.426 | 70.0% | 80.0% | 0.0% |
| M2 static OpenCLIP | 25.9% | 0.137 | 70.0% | 85.0% | 0.0% |
| M3 multiview/border stripping | 25.9% | 0.137 | 80.0% | 85.0% | 0.0% |
| M4 dynamic modality masking | 74.1% | 0.747 | 75.0% | 90.0% | 0.0% |
| M5 ViSiL spatio-temporal alignment | 81.5% | 0.814 | 70.0% | 90.0% | 0.0% |
| M6 Resurface full | 81.5% | 0.814 | 70.0% | 90.0% | 0.0% |

The stored ablation therefore reports M6 tied with M5 on these aggregate measures; it
does not demonstrate an additional measured gain from the features distinguishing M6
from M5 on this test set. FPR 0.0% is based on only seven expected-negative examples in
this set, not a population-level false-positive guarantee.

The same report lists M6 accuracy by perturbation as 80.0% for border, 80.0% for crop,
71.4% for recompression, 66.7% for wide-format changes, and 100.0% for
`hard_negative_distractor`. Interpret these as small-set results.

### 5.5 Stored adversarial/cross-lingual stress report

`data/eval/adversarial_stress_report.md` reports:

| Scenario | Cases | Baseline M2 | Proposed M6 |
|---|---:|---:|---:|
| Cross-lingual / Nepanglish claims | 14 | 0.0% | 100.0% |
| Geographic out-of-context spoofing | 7 | 0.0% | 100.0% |
| Horizontal mirror-flip evasion | 7 | 0.0% | 85.7% |
| Hybrid AI voiceover and fake overlay | 7 | 0.0% | 57.1% |

These are the values in a stored project-generated stress report, based on 7-14 cases per
scenario. They are preliminary stress-test observations, not evidence of broad
real-world robustness.

### 5.6 Copy-descriptor and geometric-verification benchmarks

The repository now includes separate copy-descriptor benchmark artifacts under
`reports/copy_bench/`, `reports/copy_bench_regions/`, and
`reports/copy_bench_structure/`, plus `reports/geometric_bench/summary.md`. These
benchmarks use the archive snapshot `data/eval/keyframe_map.csv` and transformed or
selected evaluation clips; they are not end-to-end three-label API evaluations, and
their outputs were not reproduced during this context update.

The whole-frame descriptor report (`reports/copy_bench/summary.md`) reports these
video-level results for SSCD:

| SSCD scoring | R@1 | R@5 | R@1 incl. re-uploads | Caught with 0 false accusations | AUC |
|---|---:|---:|---:|---:|---:|
| Raw | 87.5% | 97.3% | 89.8% | 0.0% | 0.908 |
| Normalized | 90.3% | 97.7% | 91.2% | 68.6% | 0.946 |

The frozen split tables contain 224 development clips and 280 test clips, with 54
legacy clips reported separately. The table's zero-false-accusation metric is the
benchmark's descriptor threshold measure against its included impostors/negative clips;
it is not a measured production false-positive rate. The benchmark also reports weak
picture-in-picture performance for some variants and edits, so aggregate retrieval
scores should not obscure edit-specific failures.

The geometric-verification report evaluates six edit types on the frozen development
split. For each edit it reports 16 true-source cases, 7 same-incident impostor cases,
and 16 other-incident impostor cases. DISK+LightGlue with overlay masks verifies 88%
of cartoon-restyled true cases, but also verifies 29% of the selected same-incident
impostors and 38% of selected other-incident picture-in-picture impostors. Mean
candidate-check times are 9.4 s for SIFT, 0.6 s for SIFT with masks, and 8.6 s for
DISK+LightGlue with masks. These nonzero impostor rates and the small, selected
development sample mean this benchmark does not establish a reliable stand-alone
identity verifier. The configured general verifier remains SIFT with overlay masks
disabled; the DISK+LightGlue path is used for the narrower restyle-proof attempt.

The `sscd_adapt` and `sscd_edges` variants have their own stored summary files and show
different trade-offs. Do not mix their scores with the base SSCD results or describe
the derived structure/adapter channels as proof by themselves. `src/config.py` describes
the structure channel as a review hint and requires agreement from a second channel
before a geometric proof attempt.

### 5.7 Exploratory manual test log

The local workbook `data/resurface_test_log (1).xlsx` records 13 numbered cases. Its
`Overall result` field records 7 `Pass`, 4 `Partial`, and 2 `Fail`; the `Predicted label`
field records 12 `old_video_reposted_as_recent` and 1 `insufficient_evidence`. The log
does not provide a standardized expected-class label or a documented, controlled
evaluation protocol, and there are no `recent_or_correctly_contextualised` predictions.
Treat this as a manually recorded exploratory stress log, not classification accuracy,
an independent test set, or a result directly comparable with the saved evaluation CSVs.
Do not reproduce individual video names, edits, reasoning chains, or notes.

### 5.8 Audio-fingerprint implementation status

The system has a landmark-hash audio fingerprint implementation in
`src/features/audio_fingerprint.py`, an optional query lookup in
`src/retrieval/audio_search.py`, and an archive-index builder at
`scripts/build_audio_index.py`. It fingerprints decoded 8 kHz mono audio and looks for
many shared hashes at a consistent time offset. In the decision logic, this is
confirmation only: it can support a candidate that already has moderate visual
copy-descriptor evidence, but it does not create a match alone and absence of a match
does not veto one. It complements, rather than replaces, Whisper ASR and transcript
similarity.

The settings enable this path by default, but it requires a usable `audio_index.npz`;
neither that index's current availability nor its coverage of the archive was checked.
The source comments describe results on a frozen set, but no standalone audio benchmark
report was found among the inspected stored reports. Do not cite numeric audio accuracy
or latency as a verified result.

### 5.9 Evaluation limitations to state prominently

- The test set is small (27 queries); the stored holdout file is separate and disjoint,
  but no holdout result report was found in the inspected evaluation directory.
- `scripts/make_eval_set.py` itself warns that transformed copies of indexed videos are
  easier than real reposts and produce an optimistic estimate. It recommends adding
  genuine unrelated/new videos to measure false matches.
- Results come from different scripts/saved runs and should not be treated as a single
  apples-to-apples score progression without rerunning under one frozen code/config.
- Stored report metrics were read from repository artifacts; they were not reproduced
  by rerunning the benchmark during preparation of this context file.
- The new copy-descriptor and geometric-verification results come from separate
  retrieval/verification experiments and are not directly comparable to the three-way
  decision CSVs or to one another as an end-to-end system score.
- The audio fingerprint path has no separately inspected benchmark report, and its
  shared index has not been operationally verified.
- The manual test log is not controlled or class-balanced and should not be combined
  with the scripted evaluation results or described as a benchmark accuracy.

## 6. Important operational and documentation caveats

- The FAISS index is synchronized through remote file pull/push; it is not a distributed
  lock. Concurrent index-building runs can lose updates. Team documentation recommends
  coordinating index-writing runs.
- Read-only query/evaluation callers now tolerate selected remote-pull timeouts or
  failures by logging a warning and using an existing local index. That local index may
  be stale; this fallback is intentionally not used for index-writing operations.
- New maintenance scripts address sparse keyframes, missing FAISS vectors/orphans, and
  AV1 files that FFmpeg cannot decode in the configured processing environment. These
  are implemented recovery paths, not evidence that a repair, reindex, or replacement
  has been run against the current shared database/index.
- Large media is intended for optional rclone/Google Drive archival; PostgreSQL holds
  structured records. The actual remote, database, and deployment state are unknown.
- `docs/TEAM_REVIEW_WORKFLOW.md` and `COLAB.md` include older directions suggesting the
  spreadsheet importer is not yet a script. Current code includes `merge_reviews.py` and
  `import_reviewed_videos.py`; the latter expects the merged reviewer workbook and
  defaults to dry-run mode.
- `README.md` is currently only a short description. There is no general LaTeX report
  template in the repository; the only `.tex` file found is the generated ablation table
  fragment at `data/eval/ablation_tables.tex`.
- The repository includes eight Python test files, but their existence does not establish
  that they pass. Some smoke tests require a configured PostgreSQL database and index.

## 7. Recommended report framing and next steps

Present the project as an implemented prototype with a functioning research/engineering
pipeline and an accumulating human-reviewed candidate collection. Be precise that
current evaluation is preliminary and limited by small sample sizes and unverified
held-out results.

Reasonable recommended next steps (recommendations, not confirmed commitments):

1. Run the existing 27-row disjoint holdout once against a frozen code and configuration
   snapshot; preserve outputs and record exact environment/settings.
2. Expand evaluation with real reposts, genuinely new/unrelated events, diverse source
   quality, Nepali/English/Romanized captions, and more difficult visual/audio edits;
   include hard same-incident impostors when calibrating copy and geometric thresholds.
3. Publish confusion matrices, per-class precision/recall/F1, retrieval recall, and
   false-positive counts with denominators and dataset provenance.
4. Reconcile M5/M6 definitions and the separate before/after-boilerplate reports so the
   performance claims are apples-to-apples and reproducible.
5. Verify how many reviewed videos are actually in PostgreSQL and indexed in FAISS; do
   not infer this from spreadsheet approval status.
6. Human-review the draft incident groups and any generated footage-lineage pairs;
   preserve corrections separately from the heuristic output.
7. Update the team workflow and Colab docs to reflect the existing merge/import,
   incident-review, and maintenance scripts.
8. Build and verify copy/audio indexes against a documented archive snapshot; report
   coverage and benchmark audio confirmation separately from ASR transcript similarity.
9. Record deployment, shared database/storage, repair/reindex, and test-run evidence only
   after those have been explicitly checked.

## 8. Source map for the report writer

Use these repository artifacts as direct evidence and cite them in the report:

- Purpose/settings: `README.md`, `pyproject.toml`, `src/config.py`,
  `.env.example`
- Sources and collection: `config/sources.yaml`, `src/ingestion/downloader.py`,
  `scripts/collect_dataset.py`
- Review/import: `scripts/discover_candidates.py`, `scripts/merge_reviews.py`,
  `scripts/import_reviewed_videos.py`, `data/candidate_videos_merged.xlsx`,
  `data/review_followups.xlsx`
- Incident/lineage analysis: `scripts/build_incident_groups.py`,
  `data/incident_groups_draft.csv` (heuristic draft; human review required)
- Processing/index: `src/preprocessing/pipeline.py`, `src/features/`,
  `src/indexing/faiss_index.py`, `src/storage/remote.py`,
  `scripts/build_repository_index.py`, `scripts/reindex_keyframes_only.py`,
  `scripts/repair_faiss_index.py`, `scripts/redownload_av1.py`
- Copy/audio retrieval and verification: `src/features/copy_descriptor.py`,
  `src/features/audio_fingerprint.py`, `src/retrieval/copy_search.py`,
  `src/retrieval/audio_search.py`, `src/verification/geometric.py`,
  `scripts/build_copy_index.py`, `scripts/build_audio_index.py`,
  `scripts/train_adapter.py`,
  `scripts/bench_copy_descriptors.py`, `scripts/bench_geometric.py`
- Query/API/decision: `src/query/pipeline.py`, `src/api/`, `src/retrieval/`,
  `src/verification/`
- Evaluation method: `scripts/make_eval_set.py`, `scripts/evaluate.py`,
  `scripts/run_ablation_study.py`, `scripts/run_adversarial_stress_test.py`
- Stored evaluation outputs: `data/eval/test_set.csv`, `data/eval/holdout.csv`,
  `data/eval/phase2_results.csv`, `data/eval/results_before_boilerplate.csv`,
  `data/eval/results_after_boilerplate.csv`, `data/eval/ablation_report.md`,
  `data/eval/ablation_tables.tex`, `data/eval/adversarial_stress_report.md`,
  `reports/copy_bench/summary.md`, `reports/copy_bench_regions/summary.md`,
  `reports/copy_bench_structure/summary.md`, `reports/geometric_bench/summary.md`
- Existing human workflow docs: `docs/TEAM_REVIEW_WORKFLOW.md`, `COLAB.md`
- General architecture companion: `docs/PROJECT_CONTEXT.md`

Never include `.env` values, credentials, personal identifiers from review data, raw
video links, or individual spreadsheet records in the formal report.
