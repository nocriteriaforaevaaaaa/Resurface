---
marp: true
theme: default
paginate: true
---

# Evidence-Grounded Detection of Old Videos Reposted as Recent News
### Nepal-Focused Multimodal Video Provenance & Verification System

**Project Progress Presentation**
Date: 2026-12-01

---

## 1. Problem Statement

- **Out-of-Context (OOC) Video Misinformation:** Authentic historical disaster videos (floods, landslides, fires, earthquakes) are frequently reposted on social media with false, newly fabricated captions claiming they are breaking news.
- **Why Standard Detectors Fail:**
  - Deepfake/manipulation detectors classify these videos as "authentic" because the pixels are genuine.
  - Pure visual copy detectors only check if two clips look alike — they ignore the **claim (date, location, event)** and struggle to separate **same footage** from **same event, different camera**.
- **Low-Resource & Robustness Gap:**
  - Very few provenance-grounded video benchmarks exist for **Nepali/English** disaster news.
  - Real-world reposts undergo heavy edits (crops, mirroring, recompression, text overlays, picture-in-picture, screen recording, colour grading).

---

## 2. Objectives

1. **Build a Verified Historical Repository:** Curate and annotate a multi-year archive of Nepal disaster news videos with verified upload dates, locations, and incident metadata.
2. **Robust Multimodal Retrieval:** Retrieve candidate source videos from the archive even under heavy visual/audio transformations (crop, mirror, compression, overlays, speed changes).
3. **Provenance & Claim Verification:** Extract structured claims (date, location, event) from the query caption, OCR, and ASR, and check them against the historical source.
4. **Evidence-Grounded Three-Way Verdict with Abstention:**
   - `old_video_reposted_as_recent`
   - `recent_or_correctly_contextualised`
   - `insufficient_evidence` (never equate "no match" with "recent")
5. **Rigorous Evaluation & Publishable Contribution:** Establish incident-disjoint benchmarks, fair baselines, and a learned, calibrated verification model.

---

## 3. Proposed Solution

Instead of a black-box binary fake-news classifier, we built an **evidence-grounded retrieval + verification pipeline**:

1. **Retrieve:** Search a FAISS index of verified historical keyframes using multimodal descriptors (OpenCLIP, SSCD + trained adapter, pHash, Whisper ASR, EasyOCR).
2. **Align & Verify:** Perform local temporal alignment (Smith-Waterman + LNDS), geometric verification (SIFT / DISC + LightGlue), and a **Copy-Identity Gate** to reject visually similar but distinct incidents.
3. **Compare Claims:** Extract date, location, and event from the user's caption and compare against the matched historical video's metadata.
4. **Explain & Abstain:** Output one of three verdicts with candidate links, timestamps, entailment scores, and forensic flags — abstaining when evidence is insufficient.

---

## 4. System Architecture

```mermaid
flowchart LR
    Q["Query Video + Caption"] --> PP["Preprocessing & Features\n(FFmpeg, Keyframes, pHash, CLIP, SSCD, Whisper, EasyOCR)"]
    PP --> RET["Candidate Retrieval\n(FAISS IndexFlatIP + Copy/Audio Search)"]
    DB[("Verified Archive\nPostgreSQL + FAISS + rclone")] --> RET
    RET --> ALIGN["Temporal Alignment & Reranking\n(Smith-Waterman, LNDS, Modality Masking)"]
    ALIGN --> GEO["Geometric Verification\n(SIFT / DISC + LightGlue)"]
    GEO --> GATE["Copy-Identity Gate"]
    GATE --> CLAIM["Claim Extraction & Entailment\n(Date, Location, Event)"]
    PP --> FOR["Forensics\n(FFT + CLIP Zero-Shot)"]
    CLAIM --> DEC["Decision Logic\n(3-Way Verdict + Evidence UI)"]
    FOR --> DEC
```

- **Backend & UI:** FastAPI (`src/api/`), PostgreSQL + SQLAlchemy (`src/db/`), rclone remote storage (`src/storage/`), ~6,000 lines of Python in `src/`.

---

## 5. Dataset Preparation

### Archive Curation & Annotation
- **2 Annotation Rounds** across **3 reviewers** (tracked in 16 spreadsheets).
- **Round 1 (Imported):** **120 verified & approved** Nepal disaster videos:
  - Flood: 58 | Fire: 28 | Landslide: 25 | Earthquake: 9
- **Round 2 (In Progress):** 119 additional approvals recorded, awaiting consolidation and Reviewer 2's completion.
- **Incident & Lineage Mapping:** Drafted `incident_groups_draft.csv` and `footage_lineage_pairs.csv` to track same-incident and re-upload relationships.

### Frozen Evaluation Set v1 (`data/eval/frozen_v1/manifest.csv`)
- **518 query clips** with SHA-256 hashes, `incident_id`, and **incident-disjoint splits** (`231 dev`, `287 test`).
- **14 versioned edits** applied to archive clips: `recompress`, `crop_70`, `mirror`, `mirror_crop`, `grade`, `speed_125`, `text_overlay`, `vertical_9x16`, `screen_record`, `pip_40`, `pip_studio`, `cartoon`, `paint_filter`, `combine`.
- **Negatives:** Different-incident clips and same-incident / different-recording impostors.

---

## 6. Preprocessing Pipeline (`src/preprocessing/`)

Every repository and query video passes through a unified preprocessing pipeline:

1. **Video Normalisation (`ffmpeg_utils.py`):** Standardise codec, resolution, and frame rate; strip black borders/letterboxing before visual feature extraction.
2. **Keyframe Extraction (`keyframes.py`):** Hybrid **PySceneDetect** (`ContentDetector`) scene-midpoint sampling with fixed-interval fallback (`MIN_SCENES=2`, `MAX_SCENES=200`, `ensure_dense_coverage=True`).
3. **Visual & Copy Embeddings:**
   - **OpenCLIP ViT-B/32** (multi-view pooling on queries: clean 0.55 / crop 0.30 / mirror 0.15).
   - **SSCD** (`sscd_disc_mixup.torchscript.pt`) + **Contrastive Adapter** (`sscd_adapt`), plus region-level SSCD features.
   - **10 pHash variants** per keyframe for crop/mirror/colour invariance.
   - **DINOv2** (optional structural similarity).
4. **Audio & Text Extraction:**
   - **Whisper-small** ASR transcription (`whisper_asr.py`).
   - **EasyOCR** (Nepali & English) on up to 8 selected frames per video (`ocr.py`).
5. **Indexing:** L2-normalised vectors stored in **FAISS `IndexFlatIP`** with stable IDs and vector reconstruction.

---

## 7. Methodology: Matching, Verification & Decision

1. **Candidate Retrieval & Reranking (`src/retrieval/`):**
   - Multi-modal fusion over visual/Chamfer similarity, pHash, transcript, OCR, and metadata with **dynamic modality masking** (missing ASR/OCR is not penalised).
   - Boilerplate frame filtering (`boilerplate.py`) to ignore generic news intros/outros.
2. **Temporal Alignment (`temporal_matrix.py`, `temporal_network.py`):**
   - Smith-Waterman-style local frame alignment + LNDS temporal consistency + single-frame-hub guard.
3. **Geometric Verification (`src/verification/geometric.py`):**
   - Keypoint matching via **SIFT** (with/without mask) and **DISC + LightGlue** to verify shared scene geometry.
4. **Copy-Identity Gate (`decision_logic.py`):**
   - Filters semantic lookalikes using pHash, DINO/visual, and text thresholds before accepting a match.
5. **Claim Extraction, Entailment & Forensics (`claim_extraction.py`, `entailment.py`, `forensics.py`):**
   - Extracts date (`dateparser` + Bikram Sambat), Nepali/English location gazetteer, and event category.
   - Computes 4D entailment scores + FFT/CLIP forensic flags to produce the final 3-way verdict.

---

## 8. Trained Component Added: Contrastive SSCD Adapter

- **Script:** `scripts/train_adapter.py` (first learned component in the repository).
- **Architecture:** Lightweight residual adapter trained on top of **frozen SSCD** features (trainable on a single Colab T4).
- **Training Objective:** InfoNCE contrastive loss over `(archive frame, synthetic edited frame)` positive pairs, using other frames in the batch as negatives.
- **Leakage Control:** Training frames are strictly restricted to archive videos whose `incident_id` is **not** in the frozen test split.
- **Goal:** Improve robustness to heavy edits and restyling (cartoon, paint, sketch) without retraining the full backbone.

---

## 9. Evaluation of the Evals: Copy-Descriptor Benchmark

Evaluated on **518 frozen clips** (`scripts/bench_copy_descriptors.py`, boilerplate excluded):

| Descriptor | Score Type | R@1 | R@5 | AUC | Caught @ 0 False Accusations |
|---|---|---|---|---|---|
| SSCD (frozen baseline) | raw | 0.810 | 0.927 | 0.846 | 0.000 |
| SSCD (frozen baseline) | normalised | 0.830 | 0.905 | 0.865 | 0.536 |
| **SSCD + Adapter (trained)** | raw | **0.835** | **0.932** | **0.873** | 0.000 |
| **SSCD + Adapter (trained)** | normalised | **0.849** | 0.923 | **0.881** | 0.513 |
| **SSCD + Region Features** | normalised | **0.903** | **0.977** | **0.946** | **0.686** |
| SSCD + Edge Features | normalised | 0.756 | 0.819 | 0.781 | 0.048 |

- **Key Takeaways:**
  - Trained adapter improves R@1 by **+2.5 pts** (raw) / **+1.9 pts** (norm) over frozen SSCD.
  - **Region-level SSCD** is currently the strongest copy descriptor (**0.903 R@1, 0.946 AUC**).
  - Edge features degraded performance (useful negative result).

---

## 10. Evaluation of the Evals: Per-Edit & Geometric Benchmarks

### Per-Edit Breakdown (SSCD + Adapter, Normalised Scores)
- **Strong (R@1 ≥ 0.94):** `combine` (1.00), `mirror` (0.97), `recompress` (0.97), `speed_125` (0.97), `grade` (0.97), `text_overlay` (0.97), `vertical_9x16` (0.97), `crop_70` (0.94), `screen_record` (0.94).
- **Weak / Failing:**
  - **Picture-in-Picture fails:** `pip_40` (R@1 = **0.00**), `pip_studio` (R@1 = **0.19**).
  - **Restyling fails at strict 0-FP threshold:** `cartoon` (R@1 0.94, caught 0.00), `paint_filter` (R@1 0.89, caught 0.03).

### Geometric Verification Benchmark (`reports/geometric_bench/`, dev split)
| Edit | SIFT | SIFT + Mask | DISC + LightGlue + Mask |
|---|---|---|---|
| Recompress / Crop / Overlay / Screen-rec | 1.00 | 1.00 | 1.00 |
| `pip_studio` | 0.75 | 0.69 | 0.75 |
| `cartoon` | 0.00 | 0.00 | **0.88** |
| **False-Accept Rate (Other-Incident Impostors)** | 0.00–0.31 | 0.00–0.25 | **0.00–0.38** |
| **False-Accept Rate (Same-Incident, Diff. Camera)** | 0.00–0.29 | 0.00–0.29 | **0.29** |

- **Finding:** `DISC + LightGlue` solves `cartoon` (0.88), and masking speeds SIFT from **9.4s → 0.6s**, **but** geometric verification alone falsely accepts **19–38% of impostors**.

---

## 11. Summary of All Work Done Till Now

- **Core System (`src/`, ~6,000 LoC):** Full ingestion, preprocessing, FAISS indexing, multimodal retrieval, temporal alignment, geometric verification, copy-identity gate, claim extraction, entailment, forensics, FastAPI service, and evidence UI.
- **Data & Tooling (`scripts/`, `data/`):** Dataset collection/import scripts, boilerplate frame detector, incident grouping draft, 120 imported Round-1 videos, Round-2 review sheets, and **518-clip `frozen_v1` benchmark**.
- **Training & Benchmarking:**
  - Trained contrastive SSCD adapter (`scripts/train_adapter.py`).
  - Built and ran `bench_copy_descriptors.py` (SSCD, Adapter, Regions, Edges) and `bench_geometric.py` (SIFT, SIFT+mask, DISC+LightGlue).
- **Testing & Audit:**
  - Unit tests (`tests/`) for decision logic, text similarity, visual scoring, phase-2 intelligence, entailment, and remote storage.
  - Full internal research audit (`docs/RESEARCH_AUDIT_AND_ROADMAP.md`) identifying 21 concrete GitHub issues (#49–#69).

---

## 12. Honest Gaps & Why Current End-to-End Accuracy Is Not Reportable

1. **Legacy End-to-End Harness Is Unreliable:**
   - Earlier 27-query runs reported conflicting numbers (**81.5%** vs **55.6%**).
   - Audit found the legacy harness bypassed the copy-identity gate, fabricated VLM/ASR/OCR signals, hard-coded baselines, and used template-predictable captions.
2. **No Learned Final Decision / Fusion Model:**
   - Fusion weights (`0.40/0.20/0.20/0.10/0.10`) and gate thresholds are hand-tuned; `confidence_score` is an uncalibrated weighted sum.
3. **Dataset & Annotation Gaps:**
   - Round 2 is incomplete (Reviewer 2's 82 rows blank); no double-coded overlap yet (Cohen's κ unmeasurable).
   - All positive evaluation clips are **synthetic FFmpeg edits** — no real-world reposts evaluated yet; no contradiction labels.
4. **Statistical & Infrastructure Gaps:**
   - No confidence intervals (CIs) or significance tests yet; non-transactional FAISS/DB sync.

---

## 13. Roadmap & Proposed Research Novelty

### Immediate Fix Plan (Before Claiming Paper Numbers)
- **Phase 0 (1–2 weeks):** Complete Round 2 + double-code 10–15% for Cohen's κ; fix end-to-end harness to run the real production path on `frozen_v1` with bootstrap CIs (**Baseline B0**).
- **Phase 1 (3–6 weeks):** Add **30–50 real reposts**, **≥15 same-incident/different-camera pairs**, **≥30 hard negatives**, and **contradiction labels** + dataset card.

### Target Publishable Contributions (Learned Pipeline)
1. **Nepali/English Provenance-Grounded Video OOC Benchmark:** Real reposts + compound edits + same-incident hard negatives + contradiction labels.
2. **Learned 3-Class Reuse Verifier:** Train a lightweight transformer/MLP over frame-similarity matrices + geometric/audio/pHash cues to separate **Same Footage** vs. **Same Incident (Different Recording)** vs. **Different Incident** (fixing the 19–38% geometric impostor rate).
3. **Calibrated Abstention:** Train a calibrated fusion head (GBDT/MLP + temperature/conformal calibration) so `insufficient_evidence` has a guaranteed error bound.
4. **Decoupled Contradiction Verifier:** Multilingual (Nepali/English) NLI verifier reporting claim contradiction independently from archival reuse.
