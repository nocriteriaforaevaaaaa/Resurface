# Supervisor Progress Report

**Project:** Evidence-Grounded Detection of Old Videos Reposted as Recent News (Nepal)
**Date:** 2026-12-01
**Sources:** `docs/RESEARCH_AUDIT_AND_ROADMAP.md` (audit of 2026-11-27), `reports/copy_bench*/summary.md`, `reports/geometric_bench/summary.md`, `data/eval/frozen_v1/manifest.csv`, `scripts/train_adapter.py`, git history (latest commit `6962391`).

> [!NOTE]
> Every number below is copied from a file in the repo. Where something is unmeasured or unreliable, the report says so rather than guessing.

---

## 1. One-paragraph summary

We built a working end-to-end system. A user uploads a video with a caption. We search a repository of about 120 verified Nepal disaster videos for an earlier copy. We then check whether the caption (date, place, event) contradicts the original. The output is one of three verdicts: *old video reposted as recent*, *recent or correctly contextualised*, or *insufficient evidence*. Until about a week ago, this was a pipeline of pre-trained parts with hand-tuned thresholds and no trustworthy evaluation. In the last few days we added a first **benchmark, a frozen evaluation set, a first trained component (a contrastive adapter) and geometric verification**. Several serious gaps remain, mainly the dataset, the end-to-end evaluation and the novelty claim. They are listed in §5, together with the plan to close them.

---

## 2. What has been built

### 2.1 System pipeline (`src/`, about 6,000 lines)

| Stage | What it does | Technology |
|---|---|---|
| Ingestion and preprocessing | Download, ffmpeg normalisation, border stripping, scene and interval keyframe sampling | ffmpeg, PySceneDetect-style sampling |
| Visual embedding | Frame embeddings, multi-view queries (clean, crop, mirror) | OpenCLIP ViT-B/32, DINOv2 (optional) |
| Perceptual hashing | 10 pHash variants for crop, mirror and colour robustness | pHash |
| Audio and text | ASR, Nepali and English OCR | Whisper-small, EasyOCR |
| Indexing | Exact nearest-neighbour search | FAISS `IndexFlatIP` |
| **Copy descriptor** (new) | Copy-detection embedding, tuned for edited re-uploads | SSCD (Meta, CVPR 2022) + our adapter |
| Retrieval and reranking | Candidate retrieval, fusion of visual, text, audio and metadata scores | Hand-written weighted fusion |
| Temporal alignment | Matches frame sequences between query and candidate | Smith-Waterman-style alignment, LNDS check |
| **Geometric verification** (new) | Checks that two frames show the same scene geometry | SIFT, DISC + LightGlue |
| Copy-identity gate | Rejects "similar-looking but different incident" matches | Rule-based, in `decision_logic.py` |
| Claim extraction and entailment | Extracts date, location and event from the caption and compares them with the original | Regex, `dateparser`, gazetteer |
| Forensics | Synthetic or manipulated-content flags | FFT band ratio, CLIP zero-shot prompts |
| Serving | REST API and evidence UI | FastAPI, PostgreSQL, rclone storage |

Design choices that are worth keeping, and that the audit confirms are correct:
- The system **never treats "no match" as "recent"**. It abstains with *insufficient evidence*.
- The copy-identity gate guards against matching a different incident of the same disaster type.
- Missing modalities are masked rather than penalised.
- The poster's claim is kept separate from the model's guess, which avoids circular accusations.

### 2.2 Data and annotation

- 3 reviewers, 2 annotation rounds, 16 spreadsheets.
- **120 reviewed and approved** repository videos (Round 1). Categories: flood 58, fire 28, landslide 25, earthquake 9.
- Round 2 produced 119 more approvals, but these are not yet consolidated (see §5).
- **Frozen evaluation set v1** (`data/eval/frozen_v1/manifest.csv`): **518 query clips** with a SHA-256 hash, an incident ID and a dev/test split (231 dev, 287 test). Each clip is a real archive video with one of 14 versioned edits: recompress, crop, mirror, mirror+crop, colour grade, speed, text overlay, vertical 9:16, screen-record, picture-in-picture (two kinds), cartoon, paint filter and combined edits. Also included are negative clips (a different incident, and the same incident but a different recording).
- Incident grouping draft (`incident_groups_draft.csv`) and footage-lineage pairs (`footage_lineage_pairs.csv`).

### 2.3 Evaluation and training work done so far

This is the part supervisors usually ask about. **There are now some metrics and one trained component**, but they cover the copy-detection sub-task only, not the full verdict.

#### a) Copy-detection benchmark (`scripts/bench_copy_descriptors.py`)

Task: given an edited clip, rank the archive videos and find its source. This is video-level retrieval over the frozen set. R@k means the source is in the top k. "Caught with 0 false accusations" is the share of true copies detected at a threshold that never flags a non-copy.

| Descriptor | Score type | R@1 | R@5 | AUC | Caught, 0 false accusations |
|---|---|---|---|---|---|
| SSCD, frozen (earlier run) | raw | 0.810 | 0.927 | 0.846 | 0.000 |
| SSCD, frozen (earlier run) | normalised | 0.830 | 0.905 | 0.865 | 0.536 |
| **SSCD + adapter (trained)** | raw | **0.835** | 0.932 | 0.873 | 0.000 |
| **SSCD + adapter (trained)** | normalised | **0.849** | 0.923 | 0.881 | 0.513 |
| SSCD with region features | raw | 0.875 | 0.973 | 0.908 | 0.000 |
| SSCD with region features | normalised | **0.903** | 0.977 | **0.946** | **0.686** |
| SSCD with edge features | normalised | 0.756 | 0.819 | 0.781 | 0.048 |

Findings:
- The trained adapter gives a **small gain of about +2.5 points R@1** over frozen SSCD.
- **Region-based matching is currently the best variant** (R@1 0.903, AUC 0.946).
- The edge variant is worse. This is a useful negative result.
- Per-edit results show which transformations the system can and cannot handle (adapter, normalised scores, R@1):
  - Handled well (R@1 ≥ 0.94): mirror, recompress, speed ×1.25, grade, combined, screen-record and text overlay.
  - **Fails on picture-in-picture**: `pip_40` R@1 0.00, `pip_studio` 0.19.
  - Weak on restyling at the strict threshold: cartoon and paint filter reach R@1 of 0.89 to 0.94, but catch about 0% with no false accusations.
  - Vertical 9:16: 0.97 R@1 but only 0.11 caught at the strict threshold.

#### b) Trained component: contrastive adapter (`scripts/train_adapter.py`)
- A small residual adapter on top of **frozen SSCD** features, trained with InfoNCE.
- Positives are (archive frame, synthetic edit of that frame). Other frames in the batch are negatives.
- **Leakage control:** training frames come only from archive videos whose incident is not in the frozen test split.
- This is the first learned element in the repo. The gain is modest (see above).

#### c) Geometric verification benchmark (`reports/geometric_bench`)
Checks whether a candidate match shows the same scene geometry. Verified rate on the dev split (higher is better for true copies):

| Edit | SIFT | SIFT + mask | DISC + LightGlue + mask |
|---|---|---|---|
| recompress, crop, text overlay, screen-record | 1.00 | 1.00 | 1.00 |
| pip_studio | 0.75 | 0.69 | 0.75 |
| **cartoon** | 0.00 | 0.00 | **0.88** |

Cost per candidate check: SIFT 9.4 s, SIFT + mask 0.6 s, DISC + LightGlue + mask 8.6 s.

**Weakness:** the verifier also accepts about **19–38% of other-incident impostors** and 29% of same-incident different-recording impostors. As it stands, geometry alone cannot separate "same footage" from "same scene".

#### d) Tests
Unit tests exist for decision logic, text similarity, visual score, phase-2 intelligence and entailment. There is **no success-path API test**.

---

## 3. What is missing (stated plainly)

| Gap | Status |
|---|---|
| **End-to-end accuracy** (final verdict correct or not) | **Not reliably measured.** The 27-query harness reported 81.5% in one place and 55.6% in another. The audit found that harness bypasses the gate and fabricates some inputs. It has not been re-run on the frozen set. |
| **Learned decision or fusion model** | Not done. The final decision still uses hand-tuned weights. The only trained part is the copy-descriptor adapter. |
| **Calibrated confidence** | `confidence_score` is the reranker's raw weighted sum. It is not a probability. |
| **Statistical rigour** | No confidence intervals or significance tests on any table. |
| **Fair baselines** | CLIP-only and DINOv2-only were run in the benchmark, and the others are hard-coded in the older harness. There is no ViSiL-style comparison. |
| **Real-world test cases** | All positives are synthetic edits of archive videos. We have no real reposts and no real "old video presented as new" cases. This is an optimistic upper bound. |
| **Contradiction detection quality** | Never evaluated. There are no labels. |
| **Forensics** | Weak, not validated. |
| **Annotation reliability** | No video was double-coded, so Cohen's κ cannot be computed. |
| **Novelty** | Not yet verified. See §6. |

---

## 4. Why a plain "accuracy number" is not enough yet

The supervisor will likely ask "what is the accuracy?" The honest answer is:

1. **For copy detection we have numbers** (R@1 0.835 to 0.903, AUC 0.87 to 0.95). They come from synthetic edits and do not yet include confidence intervals.
2. **For the three-way verdict we do not have a defensible number.** The old figures cannot be cited, because the harness did not run the deployed pipeline and the labels were predictable from caption templates.
3. **Small negative sets make false-positive claims weak.** 0 false positives out of 7 has a Wilson 95% upper bound of about 35%.

---

## 5. How to fix it: step by step

### Phase 0: make the numbers trustworthy (1–2 weeks)

| Step | Action | Deliverable |
|---|---|---|
| 0.1 | Finish Round 2 annotation: fill reviewer 2's blank 82 rows, add reasons, fix categories and URLs, build a Round-2 master. | One merged, validated dataset sheet |
| 0.2 | Double-code 10–15% of videos by all three reviewers. Compute Cohen's/Fleiss' κ with confidence intervals. | κ value and a resolution log |
| 0.3 | Fix the evaluation harness. It must run the production path, with no fabricated ASR/OCR/VLM values and measured baselines. | Honest end-to-end script |
| 0.4 | Re-run on the **frozen incident-disjoint split**. Tune on dev, evaluate test **once**. Report bootstrap confidence intervals. | Baseline "B0" table with CIs |
| 0.5 | Rename `confidence_score`, or calibrate it. | No misleading probability in the UI |

### Phase 1: build the evidence that the work is good (3–6 weeks)

| Step | Action | What it proves |
|---|---|---|
| 1.1 | Add **real** reposts (30–50), **same-incident different-recording** pairs (≥15) and **visually similar hard negatives** (≥30). | Results hold outside synthetic edits |
| 1.2 | Add a **compound-attack** set (crop + flip + overlay + audio swap + rearranged segments). | Robustness claim |
| 1.3 | Add contradiction labels (date, location, event). | Lets us evaluate the caption-checking part |
| 1.4 | Write a dataset card with licensing and rights status. | Reproducibility and publishability |

### Phase 2: add the learning that is missing (6–10 weeks)

| Step | Action | Rationale |
|---|---|---|
| 2.1 | **Learned calibrated fusion head**: gradient-boosted trees and a small MLP over existing per-candidate features (visual, pHash, alignment, transcript, OCR, forensic, time delta), with isotonic or temperature calibration and an abstention band. | The cheapest route to a real model. It runs on CPU and keeps every input inspectable. |
| 2.2 | Improve the adapter with hard negatives (same disaster type, different incident) and picture-in-picture augmentation. | Targets the measured weak spots (PiP, restyling) |
| 2.3 | Use real timestamps in alignment (DTW with speed and offset estimation). | The current code receives timestamps and ignores them |
| 2.4 | Multilingual NLI contradiction verifier (Nepali/English), reported as a separate verdict. | Replaces the regex entailment |
| 2.5 | Separate the "same footage" and "same incident" decisions, with a learned model over alignment and gate features. | Fixes the geometric verifier's impostor problem |

### Phase 3: evaluation protocol and paper (4–6 weeks, partly parallel)

- Five independent metric suites:
  - copy retrieval (R@k, AUC);
  - three-way verdict (macro-F1, abstention rate, selective accuracy);
  - calibration (ECE, Brier);
  - evidence localisation;
  - contradiction (precision and recall).
- Fair baselines: pHash, CLIP, DINOv2, SSCD and a ViSiL-style method, all on identical splits.
- Ablations with honest names: full system, without the gate, without the adapter, without geometry, and without text.
- Bootstrap confidence intervals. Evaluate the holdout set once. Report negative results.

---

## 6. Research contribution (candidate, not yet verified)

On its own, a combination of existing models is not a publishable contribution. Plausible contribution claims, each needing verification:

1. **A Nepali/English benchmark for provenance-grounded old-video-as-new detection.** It would include real reposts, same-incident different-recording pairs, hard negatives, contradiction labels and κ.
2. **Distinguishing same footage from the same incident**, using a learned model over alignment and gate features. Plain CLIP retrieval conflates the two cases. Our geometric benchmark shows this is a real problem.
3. **Calibrated abstention.** A learned fusion with an "insufficient evidence" band and error-rate guarantees, which is rarely done for this task.
4. **Decoupled verdicts.** Archival reuse and caption contradiction are reported and calibrated separately.

> [!WARNING]
> No systematic literature search has been completed. The audit warns against the words "first" or "novel" until a related-work matrix with recorded queries exists (issue #68). This is the next thing to do.

---

## 7. Suggested timeline

| Weeks | Milestone |
|---|---|
| 1–2 | Phase 0 complete: clean data, honest baseline B0 with CIs |
| 3–6 | Real reposts, hard negatives, contradiction labels, dataset card |
| 6–10 | Learned fusion head, adapter v2, timestamp-aware alignment |
| 10–14 | Contradiction verifier, full evaluation, baselines and ablations |
| 14–16 | Paper draft |

Do **not** start new model training before Phase 0. Otherwise the learned system inherits the current evaluation and annotation defects.

---

## 8. Points to raise with the supervisor

1. Do they agree that contributions 1–3 in §6 are the target? Which venue (workshop or conference) and deadline?
2. Can we get two more annotators, or at least a time commitment for double-coding?
3. Rights and licensing: can we release the video data, or only URLs and annotations?
4. Compute: is a single Colab T4 enough? The plan assumes frozen backbones plus adapters.
5. Should we aim for the benchmark as the main contribution, with the method as secondary?
