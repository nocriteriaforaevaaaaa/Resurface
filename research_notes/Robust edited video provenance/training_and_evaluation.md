# Training, Fine-tuning and Evaluating a Robust Video Copy/Provenance Detector for a Small Archive (2026)

Context: a student team with about 285 Nepal disaster news videos (growing to about 1,000), a Mac M-series laptop and Colab Pro.
Dates: "pre-2024" means SSCD (CVPR 2022), ISC21 (2021), VCSL (CVPR 2022) and VSC22 (2023). "2024+" means AnyPattern (2024), ICDiff (NeurIPS 2024), CopyNCE (ICCV 2025, arXiv Feb 2026) and the open-licence provenance benchmark (arXiv 2610.04151, Oct 2026).

Note on method: the full texts of the SSCD, VSC22, VCSL and WeChat (VSC22 winner) papers were read through their ar5iv HTML versions. PDF extraction was not possible in this session. Some details were not available in the sources read, and those are listed under Gaps rather than filled in from memory.

## (a) Training recipes: SSCD, VSC22 winners, foundation-model fine-tuning, PEFT, and gains over zero-shot

### Takeaway
SSCD (pre-2024) is the reference recipe: SimCLR-style InfoNCE with a strong augmentation stack, a KoLeo/differential-entropy regularizer (λ=30), batch size 4096 and 100 epochs on 1M unlabelled DISC21 images. The entropy term is the largest single gain (+17.4 µAP). VSC22 winners (2023) built frame-level SSCD-style descriptors and added edit-detection and scene-detection modules, adding about 9 µAP points on validation. A team of this size should not try to reproduce SSCD pretraining. The realistic plan is to use SSCD, ISC21 or DINOv2 off the shelf and, at most, run light contrastive or LoRA adaptation on synthetic copies of their own frames.

### Cited Findings
- **SSCD data:** trained on the DISC2021 training set, about 1M unlabelled images with no copies. A variant was also trained on ImageNet with labels ignored. — [SSCD paper (ar5iv)](https://ar5iv.labs.arxiv.org/html/2202.10261)
- **SSCD augmentation stack (cumulative):**
  - SimCLR defaults: flip, crop, colour jitter, grayscale, Gaussian blur.
  - Strong blur: 50% probability, σ in [1, 5].
  - "Advanced": 10% rotation, 10% text overlay, 20% emoji overlay, 20% JPEG.
  - Mixup and CutMix: 2.5% each, with an InfoNCE loss adapted to mixed images.
  — [SSCD paper](https://ar5iv.labs.arxiv.org/html/2202.10261)
- **SSCD hyperparameters:** entropy weight λ=30 (training became unstable above 40), batch size 4096, 100 epochs, ResNet-50 with 512-d descriptors. SSCDlarge uses ResNeXt-101 with 1024-d descriptors. Multi-GPU training with synchronized batch norm. The paper read in this session does not give GPU count, GPU type or wall-clock time. — [SSCD paper](https://ar5iv.labs.arxiv.org/html/2202.10261)
- **SSCD results on DISC21, µAP (without / with score normalization):**

  | Model | Without | With |
  |---|---|---|
  | SSCD, DISC, adv.+mixup | 61.5 | 72.5 |
  | SSCDlarge | 63.7 | 75.3 |
  | SSCD, ImageNet | 56.8 | 72.2 |
  | DINO ViT-B/16 (zero-shot) | 32.2 | 53.8 |
  | Multigrain (supervised) | 20.5 | 41.7 |
  | SimCLR trunk | 13.1 | 33.9 |

  The abstract reports +48 points absolute over SimCLR. — [SSCD paper](https://ar5iv.labs.arxiv.org/html/2202.10261)
- **SSCD ablations:**
  - Entropy regularization: SimCLR-CD 33.0 → 50.4 µAP (+17.4), or 51.6 → 64.5 with normalization.
  - Advanced augmentations (rotation, text, emoji, JPEG together): 50.4 → 55.5 (+5.1).
  - Mixup/CutMix: 55.5 → 56.8 (+1.3).
  - The paper's prose cites +6.2 for stronger augmentations, which does not match the table.
  — [SSCD paper](https://ar5iv.labs.arxiv.org/html/2202.10261)
- **VSC22 baseline:** SSCD ResNet-50, 512-d, one frame per second, with score normalization (k=1, β=1.2). Phase-2 scores were 60.5% on the descriptor (VCD) track and 44.1% on the matching (VCL) track. — [VSC22 paper (ar5iv)](https://ar5iv.labs.arxiv.org/html/2306.09489)
- **VSC22 Phase-2 top scores (VCD / VCL):** WeChat CV 87.2 / 91.5; Friendship First 85.1 / 77.1; LINE CVL 83.6 / 70.4. — [VSC22 paper](https://ar5iv.labs.arxiv.org/html/2306.09489)
- **WeChat (VSC22 winner) recipe:**
  - Basic model: an image transformer (ViT / Swin-V2 cited) trained self-supervised "following SSCD", with InfoNCE plus KoLeo entropy loss.
  - Added Frame Scene Detection (FSD) and Video Editing Detection (VED). VED uses CLIP ViT-L/16 frame features with a RoBERTa head.
  - Validation ablation: basic model 0.8580 → +FSD 0.9075 → +VED 0.9492.
  - Final descriptor µAP: Phase 1 0.9176, Phase 2 0.8717.
  - Batch size, epochs, GPUs and hours are not reported.
  — [WeChat dual-level paper (ar5iv)](https://ar5iv.labs.arxiv.org/html/2305.12361)
- **LINE (3rd place in both tracks, 2023):** used ISC-dt1, the ISC2021 1st-place image model, as the frame feature extractor. The tracks had 344 participants (descriptor) and 212 (matching). — [LINE 3rd-place report](https://arxiv.org/abs/2304.11964)
- **VSC22 organizers' caveat:** edit-detection classifiers helped some teams but "exploit dataset bias and would fail on subtler edits". — [VSC22 paper](https://ar5iv.labs.arxiv.org/html/2306.09489)
- **ISC21 1st place (Yokoo, DeNA, 2021):** contrastive learning with a large memory bank and hard augmentation, plus "negative embedding subtraction" post-processing (k-NN over a negative set, then subtraction). The public weights `isc_ft_v107` give 256-d embeddings and "need no fine-tuning". The README cites VCSL as showing it to be the best recent frame extractor at the smallest dimensionality. — [arXiv 2112.04323](https://arxiv.org/abs/2112.04323v1); [GitHub README](https://github.com/lyakaap/ISC21-Descriptor-Track-1st/blob/master/README.md)
- **CopyNCE / PixTrace (ICCV 2025; arXiv Feb 2026):** a geometry-guided patch-level contrastive loss. On DISC21 it reports descriptor 72.6% µAP / 68.4% RP90 and matcher 88.7% µAP / 83.9% RP90, and says it improves on SSCD. — [arXiv 2602.17484](https://arxiv.org/abs/2602.17484)
- **Zero-shot foundation models vs copy detectors (2026 benchmark):**
  - At a pair-level false-match rate (FMR) of 10⁻⁷, copy detectors trained on non-commercial data detected up to 75.5% of transformed images.
  - DINOv2, the best permissively licensed method, detected 65.0%.
  - A search summary attributes these figures to the same paper: on a DISC21 subset, SSCD 0.795 µAP and ISC21 0.917 vs DINOv2-S 0.444. I did not verify them in the full text read.
  — [Open-licence provenance benchmark, arXiv 2610.04151](https://arxiv.org/html/2610.04151v1)
- **AnyPattern (2024):** existing ICD models "barely generalize" to novel tamper patterns. Training on 90 seen patterns improved generalization to 10 unseen patterns by about 26.66% µAP, and the ImageStacker in-context method added about 16.75% µAP. — [AnyPattern arXiv 2404.13788](https://arxiv.org/abs/2404.13788)
- **LoRA on self-supervised ViTs:** LoRA on the q/v projections of self-supervised ViTs is proposed as a way to fine-tune without catastrophic forgetting. This is general vision work, not copy detection. — [arXiv 2404.17245](https://arxiv.org/pdf/2404.17245)

### Inferences
- The largest documented gains come from the training *objective* (entropy regularization) and the *augmentation stack*, not from in-domain data. Off-the-shelf SSCD or ISC21 weights already encode both, so in-domain fine-tuning on about 300–1,000 videos should be framed as a small adaptation experiment, not the core contribution.
- A reasonable experimental ladder for a paper:
  1. Zero-shot DINOv2 / CLIP / SSCD / ISC21 frame descriptors at 1 fps.
  2. Add score normalization or negative-embedding subtraction against an unrelated distractor bank.
  3. Add LoRA or last-block fine-tuning with InfoNCE + KoLeo on augmented copies of the team's own frames.
  4. Report the deltas between each step.
- Edit-detection modules like WeChat's VED are probably not worth replicating, because the organizers note they exploit dataset bias.
- "Fine-tuning beats zero-shot" is well supported for copy-specific models over generic self-supervised models (+29 µAP SSCD vs DINO on DISC21). The gain from *further* domain fine-tuning of an already copy-trained model is not well documented.

### Gaps
- GPU count and hours for SSCD, ISC21 1st place and the VSC22 winners were not found in the text read. The SSCD and Yokoo papers may state them in sections not retrieved.
- No published LoRA/adapter copy-detection result (with numbers) was found.
- No clean, published CLIP zero-shot DISC21 µAP was found.

## (b) Augmentation libraries and realistic news-repost edit simulation

### Takeaway
Two sources give an edit taxonomy to copy: the VSC22 query-generation transforms (built with AugLy) and the 2026 benchmark's transform suite (24 video transforms including H.264/H.265 re-encodes, crops and picture-in-picture). AugLy is the natural library: it has class-based video transforms, `Compose` and `OneOf`. VSC22 found the hardest edits are those that mix frames from several videos or add or remove image area (screenshot overlays, crops). Temporal edits were easiest.

### Cited Findings
- **VSC22 query transforms:**
  - Colour: brightness, colour jitter, grayscale.
  - Overlays: emoji, text, frame effects.
  - Stacking: horizontal and vertical.
  - Pixel: blur, noise, pixelize, encoding quality, blending.
  - Spatial: crop, pad, rotate, flip, aspect ratio, rescale.
  - Temporal: speed change, time decimation.
  - Complex: overlay onto a screenshot, "rooms" (video-call grids), perspective + shake.
  - Multi-segment insertion from one or several references.
  - Some transforms were held out to val/test only.
  — [VSC22 paper](https://ar5iv.labs.arxiv.org/html/2306.09489)
- **VSC22 difficulty findings:** hardest were multi-video mixing (rooms) and surface-changing geometry (screenshot overlays, crops). Easiest were temporal edits (speed change, multiple inserted copies). More stacked transforms made matching harder, especially for localization. — [VSC22 paper](https://ar5iv.labs.arxiv.org/html/2306.09489)
- **AugLy video module:** function-based and class-based transforms, e.g. `rotate`, `ColorJitter`, `HorizontalFlip`, `RandomEmojiOverlay`, `RandomIGFilter`, `Shift`, `add_dog_filter`. It has a `Compose` operator and `OneOf` for random selection. The full list is in `augly/video/__init__.py`, which was not fetched. — [AugLy video README](https://github.com/facebookresearch/AugLy/blob/main/augly/video/README.md)
- **2026 benchmark transform suite:**
  - Images: 35 transforms (JPEG, downscale, crops, rotation, text and meme overlays, two chained pipelines).
  - Video: 24 transforms (H.264 and H.265 re-encodes, crops, picture-in-picture).
  - Partial edits: 6,000 images from 500 originals, with edited blobs covering 1/3/10/25% of the area.
  — [arXiv 2610.04151](https://arxiv.org/html/2610.04151v1)
- **AnyPattern:** 100 tamper patterns (90 train / 10 test) generated from DISC21 images. Released on Hugging Face under MIT. — [AnyPattern](https://arxiv.org/abs/2404.13788); [HF dataset](https://huggingface.co/datasets/WenhaoWang/AnyPattern)
- **Generative replicas (ICDiff, NeurIPS 2024):**
  - The D-Rep dataset has 40,000 Stable Diffusion 1.5 image-replica pairs, manually rated 0–5 for replication level.
  - PDF-Embedding beats protocol-driven methods on D-Rep.
  - 10–20% of images from six diffusion models replicate gallery content.
  - Existing ICD models "overlook" diffusion replicas.
  — [ICDiff (NeurIPS 2024)](https://proceedings.neurips.cc/paper_files/paper/2024/hash/1a000ee0f122d0bbd3edb9bf55170ea3-Abstract.html)

### Inferences
- **News-repost edit chain**, mapping VSC22 categories to news practice. Build it as AugLy + ffmpeg, with 1–4 stacked edits per copy:
  - Broadcaster logo or bug plus a lower-third text band (text overlay).
  - Picture-in-picture inside a studio template (overlay onto background).
  - Side-by-side "then vs now" layouts (stacking).
  - Mirror, crop/zoom and letterbox/pillarbox (pad, aspect ratio).
  - Speed change of 0.75–1.5×.
  - Phone screen recording (perspective + shake, moiré noise).
  - Two or three generations of re-encoding (H.264 → H.265, with a CRF sweep).
  - Platform resizing to 360p or 480p.
- Hold out at least one edit family entirely (for example screen recording, or PiP) from training and use it only at test time. This mirrors VSC22's val/test-only transforms and AnyPattern's unseen-pattern protocol, and lets the paper make a generalization claim.
- Diffusion img2img augmentation is supported as a *threat model* (ICDiff). Its value as a *training augmentation* for video copy detection is not established in the sources read. Keep it as an optional robustness test set rather than a core training component.
- Albumentations and torchvision are fine for the cheap on-the-fly frame-level stack (blur, JPEG, colour, crop). AugLy and ffmpeg are needed for codec, temporal and overlay realism.

### Gaps
- The complete AugLy video and image transform lists were not retrieved (the image module has roughly 30+ transforms, but this is unverified here).
- No source quantified the benefit of diffusion-based augmentation for training video copy detectors.

## (c) Hard negatives and class imbalance

### Takeaway
Benchmarks build imbalance in on purpose. VSC22 makes about 77% of queries distractors (no copy). The 2026 benchmark found that near-copies (catalogue images of similar products) dominated false matches. For disaster news, the analogous hard negatives are the same collapsed landmark or flood scene filmed by different crews, and shared newsroom templates (lower-thirds, studio PiP frames). They should be annotated explicitly, not just mined.

### Cited Findings
- **VSC22 split sizes:**

  | Split | Queries | References | Queries with copies | Distractor queries |
  |---|---|---|---|---|
  | Train | 8,404 | 40,311 | 1,929 (about 23%) | 6,475 |
  | Val | 8,295 | 40,318 | 1,926 | — |
  | Test | 8,015 | (val references) | 1,840 | — |

  Videos are YFCC100M clips of at least 5 s and at least 320×320. — [VSC22 paper](https://ar5iv.labs.arxiv.org/html/2306.09489)
- **Effect of distractors:** removing distractor queries raised average finalist scores by about 4%. Submissions scored about 9.4% higher on mAP than on µAP, so the global-threshold µAP is the stricter metric. — [VSC22 paper](https://ar5iv.labs.arxiv.org/html/2306.09489)
- **Near-copy false matches:** in the 2026 benchmark, near-copies in a product catalogue dominated false matches. Geometric verification gave no detection gain under matched calibration. — [arXiv 2610.04151](https://arxiv.org/abs/2610.04151)
- **Negative embedding subtraction (ISC21 winner):** uses a bank of negative descriptors and k-NN to push queries away from look-alike non-copies. — [arXiv 2112.04323](https://www.arxiv.org/pdf/2112.04323)
- **Batch negatives and rank-based regularization:** SSCD uses in-batch negatives (batch 4096) plus entropy regularization, which spreads descriptors apart, rather than explicit hard-negative mining. LINE-style and ISC21 approaches use triplet loss with hard sample mining or a large memory bank. — [SSCD](https://ar5iv.labs.arxiv.org/html/2202.10261); [ISC21 baseline report 2111.08004](https://arxiv.org/pdf/2111.08004v2)
- **Positive vs negative pairs in VCSL:** including negative pairs drops the best overall VCSL F-score to about 61 (ViSiL+TN 61.46), versus about 87 on positive-only query sets. — [VCSL paper](https://ar5iv.labs.arxiv.org/html/2203.02654)

### Inferences
- **Three negative tiers to construct:**
  1. Easy: unrelated news from other events.
  2. Same-event, different-footage: same incident, different camera or outlet, which is exactly where semantic models like DINOv2/CLIP will false-match.
  3. Template negatives: different footage inside the same channel's graphics package, which shares logos and lower-thirds.
- Tiers 2 and 3 should be mined by nearest-neighbour search with a zero-shot model, then verified by humans. This also feeds the annotation-agreement study in (d).
- During fine-tuning, the small archive makes in-batch negatives weak. Use a memory bank or a queue (MoCo-style), and add the tier-2 and tier-3 negatives explicitly. Score normalization against a background bank of unrelated news frames is cheap and was worth about 11–16 µAP in SSCD.
- Keep about 75–80% distractor queries in the test set, following VSC22, and report µAP (global threshold) rather than only per-query mAP.

### Gaps
- No paper specific to news or disaster footage hard negatives was found.

## (d) Data and compute needs; using public datasets

### Takeaway
State-of-the-art copy descriptors were trained on about 1M images (DISC21) or about 40k reference videos (VSC22) with multi-GPU batch sizes of 4096. A 300–1,000-video archive (about 10^4–10^5 frames at 1 fps) cannot support training from scratch, and full fine-tuning risks overfitting and forgetting. Use public-pretrained copy detectors and only lightly adapt (LoRA, or the last block), with strict incident-disjoint splits. Inference cost is trivial at this scale.

### Cited Findings
- **Pretraining-scale data:** SSCD used about 1M DISC21 training images, batch size 4096, 100 epochs. — [SSCD](https://ar5iv.labs.arxiv.org/html/2202.10261)
- **VSC22:** about 40k reference videos and about 8.4k train queries per split. — [VSC22](https://ar5iv.labs.arxiv.org/html/2306.09489)
- **VCSL:**
  - 9,207 copied videos in 122 query sets.
  - 167,508 positive pairs and 281,182 copied segment pairs.
  - 17,416 hours of copied content; average video 364.9 s; 11 topics.
  - Annotation took 30 full-time annotators about 4 months (about 20,000 person-hours). Each step had a second-annotator check plus an author spot check. No inter-annotator agreement statistic is reported.
  — [VCSL](https://ar5iv.labs.arxiv.org/html/2203.02654)
- **AnyPattern:** in-context generalization "does not emerge without the large-scale dataset". — [AnyPattern](https://arxiv.org/abs/2404.13788)
- **Extraction speed:**
  - On one NVIDIA A10G, DINOv2-S takes 2.0 ms per 1024 px image and SSCD R50 takes 2.7 ms per image. DINOv2-S takes 136 ms per 5 s video clip.
  - The ISCC semantic image code takes about 3 s per image on a CPU core.
  — [arXiv 2610.04151, Table 2](https://arxiv.org/html/2610.04151v1)
- **VSC22 runtime limits:** at most 512-d and on average 1 descriptor per second for the descriptor track. The matching track allowed at most 10 s per query on 6 vCPUs + 1 V100. — [VSC22](https://ar5iv.labs.arxiv.org/html/2306.09489)

### Inferences (compute estimates, derived, not published)
- **Archive frame count:** 1,000 videos × an assumed mean of 3 min × 1 fps ≈ 180k frames.
- **Extraction cost:** at about 3 ms per frame on an A10G-class GPU, extraction is about 9 GPU-minutes (excluding decoding). With 10 augmented variants per video it is about 1.5 GPU-hours. An L4 is roughly comparable to an A10G and a T4 is slower; budget maybe 2–3× for a T4. Video decoding and ffmpeg augmentation on CPU will likely dominate wall-clock time, and the Mac can do this offline.
- **LoRA fine-tuning cost:** for a ViT-S/B or ResNet-50 on about 200k augmented frame pairs for a few epochs, plausibly about 2–10 A100-hours. That fits in Colab Pro compute units. Batch size will be about 256–512 instead of 4096, so use a memory queue.
- **Overfitting risk:** with about 300 source videos, many frames per video are near-duplicates of each other, so the effective diversity is far below the frame count. Sample a few keyframes per shot, and validate on held-out *incidents*, not held-out frames.
- **Public data to use:**
  - DISC21 and the VSC22 train split for pretraining or validating the recipe. The VSC22 rules forbid training on evaluated query/reference sets.
  - VCSL as an external segment-level benchmark.
  - FIVR-200K as an incident-level retrieval benchmark (its exact size was not verified in this session).
  - Report results on at least one public benchmark alongside the Nepal archive so reviewers can compare.

### Gaps
- Published GPU-hours for any copy-detection training run were not found in the sources read.
- FIVR-200K and DISC21 query/reference counts were not verified in this session.
- No study was found that quantifies the minimum data needed for domain fine-tuning of copy descriptors.

## (e) Evaluation: metrics, robustness protocols, statistics, annotation agreement

### Takeaway
The field-standard metrics are:
- µAP (micro-AP with one global threshold across all query-reference pairs, distractors included) for detection.
- Segment-level precision/recall/F (VCSL), or the VSC22 segment-µAP variant, for localization.
- RP90 (recall at 90% precision).

The 2026 provenance benchmark sets a newer, more rigorous standard: detection rate at a calibrated false-match rate (10⁻⁷ pair-level, 1% query-level), with thresholds calibrated on held-out negatives, a source-level bootstrap (2,000 replicates), and paired sign-flip tests with Holm correction. Following that standard plus per-transform and per-severity curves would make a strong Q1-style protocol.

### Cited Findings
- **µAP (VSC22 descriptor track):** a single precision-recall curve over all query-reference pairs pooled across queries, so distractor queries penalize the score. VSC22 notes mAP runs about 9.4% higher than µAP. — [VSC22](https://ar5iv.labs.arxiv.org/html/2306.09489)
- **Matching µAP (VSC22 matching track):** precision and recall come from the overlap of predicted and ground-truth time boxes on both the query and reference axes. It uses a square-root "softening" of the VCSL metric. — [VSC22](https://ar5iv.labs.arxiv.org/html/2306.09489)
- **VCSL metric:** frame-level overlap of predicted vs ground-truth boxes on the similarity map, using projected lengths on both temporal axes, with F as the harmonic mean. This replaced the older VCDB segment-count precision/recall. — [VCSL](https://ar5iv.labs.arxiv.org/html/2203.02654)
- **VCSL baselines:** on positive query sets, macro F is 87.40 for DINO+SPD, 86.34 for ViSiL+SPD and 68.33 for DINO+DTW. Overall with negatives, ViSiL+TN reaches 61.46. DTW is consistently weakest. — [VCSL](https://ar5iv.labs.arxiv.org/html/2203.02654)
- **RP90:** reported alongside µAP on DISC21 (CopyNCE 68.4% RP90 for the descriptor). — [arXiv 2602.17484](https://arxiv.org/abs/2602.17484)
- **2026 benchmark statistical protocol:**
  - Thresholds are fixed on one half of the never-registered negative sources and evaluated on the other half.
  - It reports a query-level FMR (1%) and pair-level FMRs (10⁻⁷ and 10⁻⁸).
  - A target is only reported if calibration implies at least 5 false events (27,684 calibration queries resolve to 10⁻⁸).
  - It uses a source-level bootstrap with 2,000 replicates: whole sources are resampled with all their queries, and the threshold is recomputed in each replicate. Watermark results use a 10,000-resample percentile bootstrap.
  - Paired method comparisons use a sign-flip test on per-source differences with Holm adjustment.
  — [arXiv 2610.04151](https://arxiv.org/html/2610.04151v1)
- **Robustness analysis by transform type and number of stacked transforms:** VSC22 analysed performance by transform type and by number of stacked transforms, with more stacking giving lower scores. — [VSC22](https://ar5iv.labs.arxiv.org/html/2306.09489)
- **Unseen-pattern protocol:** AnyPattern trains on 90 patterns and tests on 10 disjoint ones. — [AnyPattern](https://arxiv.org/abs/2404.13788)
- **Human-rated replication levels:** ICDiff uses graded 0–5 replication labels from human annotators. — [ICDiff](https://proceedings.neurips.cc/paper_files/paper/2024/hash/1a000ee0f122d0bbd3edb9bf55170ea3-Abstract.html)

### Inferences (recommended protocol for a journal paper)
- **Primary metrics:**
  - Video-level µAP and RP90 with about 75% distractor queries.
  - Recall@1/@10 for archive retrieval.
  - TPR at fixed FPR (for example 1% query-level), with thresholds calibrated on held-out negative incidents.
  - VCSL-style segment F1 if localization is claimed.
- **Robustness:** for each transform family, plot µAP or TPR at fixed FPR against 3–5 severity levels. Add combined chains of 1, 2, 3 and 4 stacked edits, plus a held-out unseen edit family.
- **Splits:** incident-disjoint (an earthquake, flood or landslide event never appears in both train and test), and outlet-disjoint where possible.
- **Statistics:**
  - Bootstrap 95% CIs resampled at the source-video or incident level (2,000 replicates), not the frame level.
  - McNemar's test, or the sign-flip test, on paired per-query detect/miss decisions at the fixed threshold, with Holm correction across methods.
  - ECE / reliability diagrams if similarity scores are converted to probabilities. No source read here reported ECE for copy detection, so this would be a novel addition rather than a field norm.
- **Annotation:** two or more annotators label a sample of tier-2/3 hard pairs (copy / same-event-different-footage / unrelated) and graded segment boundaries. Report Cohen's κ for two annotators or Fleiss' κ for three or more. VCSL, the largest dataset, reports no κ, so including it would be a strength.
- **Q1-journal norms (TIFS/TMM/IPM):** I could not verify typical reporting practice from journal papers directly. The cited benchmarks (CVPR, NeurIPS, ICCV and arXiv) report µAP, RP90 and segment F, and rarely report CIs or significance tests. The 2026 benchmark is the main exception.

### Gaps
- No IEEE TIFS, TMM or IPM papers were read this session, so claims about "what Q1 journals report" are unverified.
- No copy-detection source using ECE/calibration in the probabilistic sense, or McNemar specifically, was found. The closest is the 2026 benchmark's threshold calibration and sign-flip tests.
