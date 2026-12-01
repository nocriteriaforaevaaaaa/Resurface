# Post–Round 2 Research Audit and Roadmap

**Project:** Evidence-Grounded Detection of Old Videos Reposted as Recent News
**Scope:** full audit of the code, repository state, all 16 review spreadsheets, 6 evaluation CSVs, evaluation reports and tests, plus a feasibility analysis of learning-based approaches and research novelty.
**Date:** 2026-11-27
**Status:** findings are evidence-backed; literature-search tooling was unavailable during this audit, so all novelty claims below are **candidates to verify**, not yet asserted contributions.

This document is the source of truth for the 21 GitHub issues [#49–#69](https://github.com/nocriteriaforaevaaaaa/Resurface/issues?q=is%3Aissue+label%3Aroadmap).

---

## 0. Executive summary

### What we actually have

A substantial, working **retrieval-and-evidence prototype**:

- exact FAISS `IndexFlatIP` over L2-normalised OpenCLIP ViT-B/32 frame embeddings, with stable IDs and vector reconstruction;
- border stripping, multi-view *query* embeddings and 10 pHash variants for crop/mirror/colour robustness;
- scene-midpoint + interval keyframe sampling, Whisper-small ASR, EasyOCR (en/ne), optional DINOv2 structural similarity;
- Smith-Waterman-style local frame alignment, LNDS temporal check, dynamic modality masking, a copy-identity gate to reject semantic lookalikes;
- a structured claim schema (date/location/event), four-dimensional entailment scores, forensic flags, a FastAPI service and an unusually evidence-rich UI;
- 120 reviewed-and-approved repository videos and a 54-query synthetic evaluation set.

**None of this should be thrown away.** The highest-value work is not a new model but **fixing the evidence base, the evaluation, and the almost complete absence of learning**.

### What blocks a research paper today

1. **Round 2 is not actually complete.** One reviewer's entire 82-row batch is blank; required reasons are missing; no consolidated Round-2 master; no inter-annotator agreement is measurable because no video was double-coded.
2. **The published numbers do not measure the deployed system.** Evaluation harnesses bypass the copy-identity gate, pass no text signals, fabricate VLM/ASR/OCR values, hard-code baselines, and report 81.5% while the end-to-end harness reports 55.6% on the same 27 queries. The holdout has never been evaluated.
3. **Nothing is learned.** There is no training loop, loss, fine-tuning, calibration or hard-negative mining in the repository. Every score is a hand-tuned heuristic; `confidence_score` is the reranker's raw weighted sum presented as a probability.
4. **Contradictions are advisory only.** Rule-based claim extraction and hand-set entailment arithmetic are computed *after* the verdict; only a narrow 30-day tampering rule can change the label. There is no NLI/VLM reasoning and no independent contradiction verdict.
5. **Splits, labels and data are too weak.** Test/holdout share incidents; labels are perfectly predictable from caption templates; 10 independent positive sources; 0/7 false positives is not evidence of a low FPR; only four cosmetic transforms are versioned; no real-world reposts, no same-incident/different-recording class, no visually similar hard negatives.
6. **Publishability infrastructure is missing.** No dataset card, licence/rights policy, incident IDs, reproducible experiment manifest, pinned model revisions or provenance for decisions; index/DB updates are non-transactional and the shared FAISS file has no concurrency control.

---

## 1. Audit findings

### 1.1 Dataset and annotations

| Finding | Evidence |
|---|---|
| Reviewer 2's Round 2 is entirely blank (82/82 rows for `verified_real`, `approved_for_dataset`, `confidence_note`, `reviewer_notes`) | `data/candidate_videos_reviewer2_round2.xlsx` |
| Required reasons missing for nearly all negative decisions: reviewer1 36/36, reviewer3 7/8 FALSE/NOT-SURE rows have empty `confidence_note` | Round-2 workbooks vs `docs/TEAM_REVIEW_WORKFLOW.md` §2 |
| Invalid category `after avalance` (3 rows, 2 approved); 2 malformed URLs marked True/True; one URL case mismatch | Round-2 workbooks; `candidate_videos.xlsx` |
| Undecided states unresolved: 9 `NOT SURE`, 2 blank, `"to be thought"`, `"notsure"` | `candidate_videos_merged.xlsx` |
| Approved set is Round-1 only (120 rows); Round 2's 119 approvals have zero overlap and no master sheet; 171/413 auto-candidates never reviewed | `approved_videos_timestamps.xlsx`, Round-2 sheets, `candidate_videos_master_checked.xlsx` |
| No overlap between reviewers in either round → κ mathematically unmeasurable | 56/56/55 and 82/82/81 disjoint URLs |
| `province`, `district`, `municipality`, `assigned_to` absent from all 16 spreadsheets; 17/245 Round-2 locations are just "Nepal" | all workbooks |
| Agent pre-screen vs human agreement weak: κ≈0.21 (reviewer1), κ≈−0.02 (reviewer3) | computed from Round-2 sheets |
| Repository coverage: 4 categories only (flood 58, fire 28, landslide 25, earthquake 9); 0 avalanches though 10 rows existed; 3 verified channels | `config/sources.yaml`, approved export, `repository_reference.csv` |
| Rich review metadata (event_date, matched_event, footage_type, segments, notes) is discarded at import; 120/120 `evidence_quality_score` NULL and `is_verified_subset=True`; only 4/120 districts populated | `scripts/import_reviewed_videos.py:71-90`, live DB |
| No contradiction labels anywhere; "audio" appears 0 times in Round-2 notes | all spreadsheets and eval CSVs |

### 1.2 Footage matching / retrieval

- **No learning:** frozen OpenCLIP/Whisper/EasyOCR/DINOv2; hand-written fusion weights and boosts; no optimizer, loss or training data usage. Fusion defaults to 0.40/0.20/0.20/0.10/0.10 (`schema.sql:225-227`); constants include floor 0.65, anchors 0.885/0.78/0.76, boosts +0.18/+0.22/+0.08/+0.15, gamma 0.75, scramble ×0.85 (`reranking.py`, `temporal_matrix.py`).
- **Asymmetric robustness:** multi-view pooling (clean 0.55 / crop 0.30 / mirror 0.15) and gray-world flip view exist only on the query side (`openclip_embed.py:65-143`); repository index stores one clean view (`preprocessing/pipeline.py:55`). Rotation, 180° flip, arbitrary off-center crop, heavy colour grading and frame interpolation are not handled.
- **Temporal alignment ignores time:** `compute_spatio_temporal_alignment()` receives `query_timestamps`, `candidate_timestamps`, `candidate_duration` but never uses them (`temporal_matrix.py:171-173`). "Symmetric Chamfer" is query→candidate only; a non-monotonic mashup boost (`temporal_matrix.py:292-299`) actively rewards rearranged footage.
- **Copy-identity gate is valuable but unvalidated** (`decision_logic.py:76-120`); its thresholds (hash ≥0.12, DINO ≥0.70, visual ≥0.55 with text ≥0.35) were never fitted, and `dino_score` is not persisted.
- **Forensics is weak:** only FFT radial band ratio and CLIP zero-shot authenticity prompts, combined 0.65/0.35; no ELA, JPEG ghosts, PRNU/noise residual, codec-history or trained forgery classifier. The synthetic flag is suppressed whenever the clip visually matches the archive (`forensics.py:173-178`).
- **Silent capability loss:** DINOv2 uses `local_files_only=True`, is never downloaded by `scripts/download_models.py`, and candidate keyframes are archived after indexing, so structural similarity is silently absent in production.
- **Infrastructure:** rclone index sync is last-write-wins and live queries pull the shared index; stale `lru_cache` hides newly indexed videos (issue #23); reindex leaves orphan vectors (issue #26, measured 186 orphans); index push precedes DB commit.

### 1.3 Contradiction detection, decision and reporting

- Claim extraction is regex + `dateparser` + ~50-item synonym map + flat gazetteer (`claim_extraction.py`); covers 8/18 event categories; BS dates are year-only (July 1 placeholder); multi-location captions return the alphabetically first location; hierarchical place names cause false conflicts (open issue #25).
- "Entailment" is fixed arithmetic: temporal floor 0.25 (not 0.0), spatial rules, event rules with a flood↔landslide exception, and `overall = 0.4·temporal + 0.3·spatial + 0.3·event` — the visual dimension is displayed but excluded (`entailment.py:94-204`). Taxonomy strings are inconsistent (5 advertised, 6 emitted).
- `decide()` runs *before* forensics (`query/pipeline.py:520-538`); a forensic flag can flip `recent_or_correctly_contextualised → old_video_reposted_as_recent` only via a 30-day tampering rule (`:554-585`). Visual-claim contradictions never affect the primary label (open issue #24).
- **The system correctly refuses to equate "no match" with "recent"** (`decision_logic.py:202-205`, UI caveats) — keep this behaviour.
- The report contains links, publication dates, explanation, warnings, forensic flags and candidate scores, but **no matching frames/timestamps/segments**, no structured limitations/uncertainty, no event-date/upload-date distinction, no model/index provenance and no report export. There is no success-path API test.

### 1.4 Evaluation

- 27 queries per split: 10 positives + 10 contextual + 7 insufficient, from only 10 independent source videos; positives are FFmpeg edits of videos already in FAISS (optimistic upper bound admitted in `make_eval_set.py:22-33`).
- Test and holdout share incident keys (earthquake 2022-11-09; floods 2026-10-11/12) → not incident-disjoint.
- Labels are trivially separable: every positive caption says "today" with one fixed timestamp; contextual captions contain the exact publication date; transforms are deterministically paired.
- Harness integrity failures: score-only candidates bypass the identity gate (`decision_logic.py:94-101` via `run_ablation_study.py:237`); M6 is named "VLM + Entailment" but calls neither; baselines are hard-coded `0.0%`; VLM/ASR/OCR are fabricated from ground truth; stress tests use wall-clock time.
- Conflicting headlines: `ablation_report.md` 81.5% vs `phase2_results.csv` 55.6%; holdout never reported; no CIs, significance tests, calibration, localisation metrics or incident-level metrics. FPR 0/7 has Wilson upper bound ≈35%.

---

## 2. What to keep (do not rebuild)

1. Exact FAISS index with stable IDs and vector reconstruction — enables full similarity matrices.
2. Border stripping shared by pHash and CLIP; multi-view query embeddings and pHash variants (make them symmetric, don't replace them).
3. Hybrid scene/interval keyframe sampling with dense-coverage switch.
4. Smith-Waterman local alignment plus single-frame-hub guard (extend with real timestamps; keep as baseline).
5. Dynamic modality masking (missing ASR/OCR must not be penalised).
6. Copy-identity evidence gate — the right safeguard against similar-but-different incidents; fit its thresholds instead of removing it.
7. Separation of poster claim from VLM guess — prevents circular accusations.
8. Cross-lingual token normalisation and ASR hallucination heuristics — useful high-precision baseline.
9. Explicit "no match ≠ recent" language and the structured evidence-rich UI.

---

## 3. Additional dataset work required (not a greenfield design)

Starting from what exists, the minimum publishable path is:

1. **Finish Round 2** (#49): fill the blank batch, mandatory reasons, valid categories, canonical URLs, adjudication log, merged Round-2 master.
2. **Make reliability measurable** (#50): double-code a stratified 10–15% subset by all three reviewers, compute Cohen's/Fleiss' κ with CIs, log resolutions.
3. **Consolidate provenance** (#54): import `incident_id`, reviewed `event_date` (distinct from upload date), `matched_event`, `footage_type`, segment annotations, structured geography, actual evidence-quality scores; populate the currently empty columns.
4. **Annotate contradictions** (#55): multi-label schema for date / location / event description / audio-vs-visual / caption-vs-visual / unrelated compilation / historical footage in false context / none / indeterminate, with evidence spans and "legitimate editing" negative controls.
5. **Expand attacks** (#56): versioned, immutable compound attacks — crop, flip, rotation, compression, borders/logos/tickers, burned-in captions, speed ± pitch, audio replacement, multi-segment rearrangement and combinations — run through the upload path.
6. **Add real data** (#57): 30–50 real reposts, ≥15 same-incident/different-recording pairs, ≥30 visually similar hard negatives, more categories/channels/provinces, rights status per item.
7. **Publish** (#58): dataset card, licence/attribution, CITATION, experiment manifest with model revisions + index hashes, repo hygiene.
8. **Split correctly** (#52): group by incident before splitting; freeze thresholds, evaluate holdout once, report CIs.

---

## 4. Recommended detection architecture

### 4.1 Principle

Incrementally add **learning where the current system is provably heuristic**, not a wholesale replacement. Sequence matters: trustworthy splits → trustworthy baseline → learned fusion → learned representations → learned contradiction reasoning.

### 4.2 Stage A — trustworthy baseline (issues #51, #52, #53, #59)

- Make every harness execute the production path (full evidence objects, real VLM/ASR/OCR, measured baselines, fixed reference times).
- Freeze incident-disjoint splits; re-run the hand-tuned scorer as **Baseline B0**.
- Then train a small **calibrated fusion head** over the existing per-candidate features (visual/chamfer/alignment, pHash, transcript, OCR, metadata, forensic, contradiction, time delta): gradient-boosted trees and a small MLP as competing candidates. This is the highest return per GPU-hour: hundreds of labelled incidents are enough, it runs on CPU, and every input remains inspectable for the report. Fit temperature/isotonic calibration on validation; add an abstention band; record model version per decision.

### 4.3 Stage B — learned, view-invariant incident embeddings (issue #60, conditional)

Only after Stage A and the new hard negatives exist:

- Freeze OpenCLIP/DINOv2 backbones; train low-rank adapters with supervised contrastive loss (InfoNCE/SupCon). Augmentations mirror the real attack distribution (crop, flip, photometric, overlay, compression, temporal subsampling).
- Positives: different edits of the same source, and other recordings of the same incident at the *incident* level. Hard negatives: same disaster category/country/season, different incident.
- Keep a second identical-ID index for structural vectors (engineering tracked in existing issue #29) and compare against the current multi-view heuristic. Ship only if the holdout improvement is significant; record negative results.
- This is the principled replacement for hand-picked pooled views: it learns which invariances matter instead of assuming fixed weights.

### 4.4 Stage C — real temporal alignment (issue #61)

Use the timestamps that are currently passed and ignored: symmetric coverage plus DTW/soft-DTW with explicit speed-ratio and offset estimation. Emit two distinct evidence types — `contiguous_reuse` and `rearranged_compilation` — so a jump-cut montage can be recognised as reuse without being called temporally consistent. Keep Smith-Waterman as the ablation baseline.

### 4.5 Stage D — multimodal contradiction verifier (issues #55, #63)

- Keep the rule-based extractor as an auditable high-precision fallback.
- Add a multilingual verifier (fine-tuned XLM-R-style NLI or a quantised instruction-tuned multilingual model) over claim + OCR + ASR segments + sampled frames; force Nepali decoding where detected and evaluate Nepali WER/CER separately.
- Output a **separate contradiction verdict** (supported / contradicted / indeterminate) with calibrated confidence and evidence spans; never auto-convert a contradiction into the primary archival verdict without an explicit, tested rule.
- Abstain on insufficient evidence; negative controls ensure legitimate editing is not misinformation.

### 4.6 Stage E — forensics and audio (issues #62, #64)

Add ELA, JPEG ghost/double-compression and noise-residual signals, validated per-signal on the new attack set; add acoustic fingerprints/speaker embeddings for redub and tempo detection. Both are supplementary signals feeding the fusion head, not standalone verdicts.

### 4.7 Resource feasibility

All of the above is feasible on a single T4/Colab or a modest CPU box: frozen backbones + adapters, GBDT fusion, and 4-bit inference for a small multilingual model. Avoid training video transformers from scratch, end-to-end diffusion-forensics training, or large LLM fine-tuning until the dataset supports them.

---

## 5. Research novelty — candidates to verify

| Candidate claim | What distinguishes it | Required verification |
|---|---|---|
| **Incident- and provenance-grounded OOC video detection with abstention** | Verified historical source + upload date + incident grouping; three verdicts with "insufficient evidence" instead of forced binary fake/real | Compare to near-duplicate retrieval and multimodal fake-news classifiers; explicit related-work matrix (#68) |
| **Nepali/English incident-level benchmark** | Real reposts + compound edits + same-incident/different-recording + hard negatives, with contradiction labels and κ | Confirm no public Nepali OOC-video benchmark exists; document search queries (#68) |
| **Decoupled verdicts** | Archival reuse and internal contradiction reported independently with their own calibration | Contrast with single-label fake-news formulations |
| **Compound-edit robustness learned from real reposts** | Contrastive adapters + hard negatives instead of fixed multi-view heuristics | Compare against pHash/CLIP/ViSiL-style/SSCD-style baselines on identical splits (#68) |
| **Evidence-linked explainability** | Matching frames/segments, verified dates, limitations and calibrated uncertainty | Evaluate localisation accuracy and report usefulness, not just prose (#66, #67) |

**Honesty constraint:** web-search/arXiv tooling failed during this audit (search returned no results; arXiv API returned 429). Do not write "first" or "novel" anywhere until a systematic related-work search with recorded queries is completed under issue #68.

---

## 6. Phased roadmap and issue index

### Phase 0 — Research integrity (P0, ~1–2 weeks)
| Issue | Topic |
|---|---|
| [#49](https://github.com/nocriteriaforaevaaaaa/Resurface/issues/49) | Complete Round-2 annotations and adjudication |
| [#50](https://github.com/nocriteriaforaevaaaaa/Resurface/issues/50) | Double-coded subset, κ and resolution log |
| [#51](https://github.com/nocriteriaforaevaaaaa/Resurface/issues/51) | Repair evaluation harness (gate bypass, fabricated signals, hard-coded baselines) |
| [#52](https://github.com/nocriteriaforaevaaaaa/Resurface/issues/52) | Incident-disjoint splits, real negatives, holdout once, CIs |
| [#53](https://github.com/nocriteriaforaevaaaaa/Resurface/issues/53) | Calibrate/rename confidence; decision provenance |

Exit criterion: a frozen, versioned dataset + split manifest and one honest baseline number with CIs.

### Phase 1 — Dataset and benchmark (P1, ~3–6 weeks)
| Issue | Topic |
|---|---|
| [#54](https://github.com/nocriteriaforaevaaaaa/Resurface/issues/54) | Consolidate Round 2, provenance/geography/incident IDs in DB |
| [#55](https://github.com/nocriteriaforaevaaaaa/Resurface/issues/55) | Contradiction annotation schema and labels |
| [#56](https://github.com/nocriteriaforaevaaaaa/Resurface/issues/56) | Compound attack benchmark |
| [#57](https://github.com/nocriteriaforaevaaaaa/Resurface/issues/57) | Real reposts, same-incident pairs, hard negatives |
| [#58](https://github.com/nocriteriaforaevaaaaa/Resurface/issues/58) | Dataset card, licensing, experiment manifest, hygiene |

Exit criterion: publishable dataset card + versioned benchmark with incident-disjoint splits.

### Phase 2 — Intelligent detection (P1/P2, ~6–10 weeks)
| Issue | Topic |
|---|---|
| [#59](https://github.com/nocriteriaforaevaaaaa/Resurface/issues/59) | Learned calibrated fusion head (first learned component) |
| [#60](https://github.com/nocriteriaforaevaaaaa/Resurface/issues/60) | Contrastive/adapter feasibility study (conditional) |
| [#61](https://github.com/nocriteriaforaevaaaaa/Resurface/issues/61) | Timestamp-aware symmetric alignment, speed/rearrangement |
| [#62](https://github.com/nocriteriaforaevaaaaa/Resurface/issues/62) | Validated forensic manipulation signals |
| [#63](https://github.com/nocriteriaforaevaaaaa/Resurface/issues/63) | Nepali–English contradiction verifier, independent verdict |
| [#64](https://github.com/nocriteriaforaevaaaaa/Resurface/issues/64) | Acoustic copy/redub detection |
| [#65](https://github.com/nocriteriaforaevaaaaa/Resurface/issues/65) | Incident-level reasoning and evidence aggregation |
| [#69](https://github.com/nocriteriaforaevaaaaa/Resurface/issues/69) | Transactional index/DB and capability reporting |

### Phase 3 — Explainability, evaluation and paper (P1/P2, ~4–6 weeks, partially parallel)
| Issue | Topic |
|---|---|
| [#66](https://github.com/nocriteriaforaevaaaaa/Resurface/issues/66) | Frame/segment evidence, limitations, uncertainty in report |
| [#67](https://github.com/nocriteriaforaevaaaaa/Resurface/issues/67) | Five independent metric suites + statistical protocol |
| [#68](https://github.com/nocriteriaforaevaaaaa/Resurface/issues/68) | Fair baselines, honest ablation naming, literature verification |

### Existing issues to keep in scope
- [#23](https://github.com/nocriteriaforaevaaaaa/Resurface/issues/23) stale keyframe cache; [#26](https://github.com/nocriteriaforaevaaaaa/Resurface/issues/26) orphan vectors — narrow bugs covered systemically by #69.
- [#24](https://github.com/nocriteriaforaevaaaaa/Resurface/issues/24) forensic flags ignored — decision integration covered by #63.
- [#25](https://github.com/nocriteriaforaevaaaaa/Resurface/issues/25) hierarchical place names — required input to #54/#63.
- [#29](https://github.com/nocriteriaforaevaaaaa/Resurface/issues/29) dual-backbone indexing — index plumbing for #60.
- [#34](https://github.com/nocriteriaforaevaaaaa/Resurface/issues/34) attack suite — fold into the versioned benchmark #56.

---

## 7. Immediate next actions (first two weeks)

1. Assign #49 to the three reviewers: fill reviewer 2's 82 rows, add reasons, resolve the 11 undecided states, canonicalise URLs, produce the Round-2 master.
2. In parallel, freeze `data/eval/` and the current repository snapshot; stop tuning thresholds until #52 gives a clean holdout.
3. Fix #51's gate bypass and fabricated values, then re-run and **retract or rewrite** `ablation_report.md` and `adversarial_stress_report.md`.
4. Rename the exposed confidence field (#53) before any external demo.
5. Start #50's double-coded subset while the review context is fresh.

**Do not** start contrastive training or a new model before items 1–4 are done: otherwise the learned system inherits the current evaluation and annotation defects.
