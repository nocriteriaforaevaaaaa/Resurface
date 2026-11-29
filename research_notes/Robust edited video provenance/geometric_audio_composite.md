# Local-feature geometric verification, audio fingerprinting, and composite/PiP-derived video handling for video provenance (as of Nov 2026)

Context: the current system is SIFT+RANSAC with a temporal-consistency rule, OpenCLIP+FAISS retrieval, pHash, and OCR/ASR text overlap, running on an M-series Mac and Colab Pro (T4/A100/L4).

Date flags: [pre-2024] means the work or result is from before 2024. [2024+] means 2024 or later.

## (a) Learned local features and matchers vs SIFT: accuracy, speed, licenses, availability

### Takeaway
For frame-pair verification, the best permissively licensed upgrade is ALIKED+LightGlue or DISK+LightGlue (code and weights Apache-2.0 or BSD-3), all available in kornia. Keep SIFT as a rotation-invariant fallback, because learned matchers drop sharply under in-plane rotation (ALIKED+LG falls from 79.3 to 18.8 AUC@20 on rotated MegaDepth). Avoid SuperPoint for commercial use: its weights and inference file carry a restrictive license. Avoid MASt3R/DUSt3R for the same reason (CC BY-NC-SA 4.0). Dense matchers (RoMa MIT, LoFTR Apache-2.0) are the most robust option for hard pairs but are heavy; use them as a re-check on a few candidates, not as the main matcher.

### Cited Findings
- LightGlue (cvg/LightGlue) ships pretrained weights for SuperPoint, DISK, ALIKED and SIFT, and its example code also imports DoGHardNet. LightGlue's own code and weights are Apache-2.0. DISK is Apache-2.0 and ALIKED is BSD-3-Clause. SuperPoint "follows a different, restrictive license" that covers its pretrained weights and `lightglue/superpoint.py`. [2023 code, still maintained] — [cvg/LightGlue](https://github.com/cvg/LightGlue)
- LightGlue speed per its README: 150 FPS at 1024 keypoints and 50 FPS at 4096 keypoints on an RTX 3080 (compiled, adaptive). About 20 FPS at 512 keypoints on an i7-10700K CPU. It claims a 4–10x speedup over SuperGlue. The README gives no Apple MPS numbers. — [cvg/LightGlue](https://github.com/cvg/LightGlue)
- kornia.feature includes:
  - Learned detect-and-describe: ALIKED, DISK, XFeat, DeDoDe.
  - Classical: SIFT, HardNet/HardNet8, HyNet, SOSNet, KeyNet, SOLD2 lines.
  - Matchers: NN, mutual NN, ratio test, FGINN, AdaLAM, LightGlue (including an ONNX variant) and LoFTR.
  - The docs page states no license terms for the weights. — [kornia feature docs](https://kornia.readthedocs.io/en/latest/feature.html)
- Rotation robustness [2026, arXiv 2604.11809], AUC@20 on rotated vs upright MegaDepth-1500:

  | Pipeline | Rotated | Upright |
  |---|---|---|
  | SP+SuperGlue | 23.8 | 76.5 |
  | SP+LightGlue | 23.9 | 76.4 |
  | ALIKED+LightGlue | 18.8 | 79.3 |
  | Rotation-augmented models (authors' own) | ~81–83 | ~83 |

  The paper notes that SIFT is rotation-invariant by design, through its local rotation frame. It does not study mirror or flip invariance. — [Who Handles Orientation? (arXiv 2604.11809)](https://arxiv.org/html/2604.11809)
- RaCo [2026] reports HPatches 3px repeatability of 44.0% for SIFT and 56.3% for ALIKED. It evaluates ALIKED-N(16) trained with and without extra rotation augmentation. — [RaCo (arXiv 2602.15755)](https://arxiv.org/pdf/2602.15755)
- Mixed evidence from other domains:
  - A 2025 UAV mosaicking study cites reports that SuperPoint+LightGlue produces larger geometric errors than SIFT. — [ISPRS Archives 2025](https://isprs-archives.copernicus.org/articles/XLVIII-2-W11-2025/169/2025/isprs-archives-XLVIII-2-W11-2025-169-2025.pdf)
  - A document-fragment study found SE2-LoFTR and SIFT the most rotation-robust, while SuperPoint-based methods were inconsistent. — [arXiv 2607.03621](https://arxiv.org/pdf/2607.03621)
  - On RUBIK (CVPR 2025), the best detector-based method at very low overlap (ALIKED+LightGlue) reaches only 12.7%. — [RUBIK CVPR 2025 supp.](https://openaccess.thecvf.com/content/CVPR2025/supplemental/Loiseau_RUBIK_A_Structured_CVPR_2025_supplemental.pdf)
- RoMa (Parskatt/RoMa): all code except DINOv2 is MIT, and DINOv2 is Apache-2.0. The README states no license for the weights.
  - Default resolution is 560×560, upsampled to 864×864.
  - The README calls RoMa "too heavy" and offers Tiny RoMa (`tiny_roma_v1_outdoor`, built on XFeat) as a lighter option.
  - Installable as `romatch`. The README gives no CPU/MPS notes or speed numbers. — [Parskatt/RoMa](https://github.com/Parskatt/RoMa)
- RoMa v2 [Nov 2025, arXiv 2511.15706]:
  - Uses DINOv3 features, two-stage training on ten datasets, and a custom CUDA refinement kernel.
  - Claims SOTA accuracy and lower runtime and memory than RoMa.
  - The "~1.7x faster" figure comes only from a third-party summary.
  - The CUDA kernel suggests limited MPS support (inference, not verified).
  - Note that DINOv3 is under Meta's own license rather than Apache (not verified here). — [RoMa v2 arXiv](https://arxiv.org/html/2511.15706v2); [3rd-party summary](https://raw.githubusercontent.com/changh95/visual-slam-roadmap/main/level-05-deep-learning/roma-v2.md)
- LoFTR (zju3dv/LoFTR) [pre-2024]:
  - Apache-2.0, with four ~45MB checkpoints (indoor/outdoor, DS/OT).
  - The OT variant needs SuperGlue code, which cannot be redistributed. The DS variant does not.
  - Integrated in kornia since 0.5.11. — [zju3dv/LoFTR](https://github.com/zju3dv/LoFTR)
- MASt3R is CC BY-NC-SA 4.0, non-commercial only. Its checkpoints also inherit the training-dataset licenses, and the MapFree license is called especially restrictive. DUSt3R is likewise CC BY-NC-SA 4.0. These licenses were seen via HF mirrors and the README; confirm them in the official NAVER repos. [2024+] — [MASt3R HF model card](https://huggingface.co/naver/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric); [DUSt3R LICENSE mirror](https://huggingface.co/spaces/brandonsmart/splatt3r/blob/main/src/mast3r_src/dust3r/LICENSE)

### Inferences
- Under heavy edits (crop, scale, recompression, blur, color grading), detect-then-match learned pipelines (ALIKED/DISK + LightGlue) generally give more inliers than SIFT+ratio test. Run them at moderate resolution (e.g., 1024 px long side, 1–2k keypoints) on MPS or a T4.
- Learned pipelines lose badly when the query is rotated (e.g., a rotated phone recording) and are not mirror-invariant. Practical fix: test-time augmentation. Match the query as-is, horizontally flipped, and at 90°/180°/270° rotations (or use SIFT for those cases), then take the best inlier count.
- SIFT is not mirror-invariant either, so the flipped query is needed for SIFT too.
- Use dense matchers (RoMa/Tiny RoMa, LoFTR) as a second-stage re-check for the top few candidates when sparse matching gives too few inliers (heavy blur, low texture, small PiP inset). They are too heavy to run over every frame pair on a laptop.
- For a commercial or redistributable tool, the permissive stack is ALIKED or DISK + LightGlue, kornia, LoFTR-DS and RoMa. Exclude SuperPoint, SuperGlue, MASt3R and DUSt3R.

### Gaps
- No published MPS (Apple Silicon) or T4 benchmarks were found for LightGlue, ALIKED, RoMa or LoFTR, so the user should time them locally.
- No benchmark specifically measures robustness to compression, overlays, or mirroring for learned matchers vs SIFT in a copy-detection setting.
- The license of RoMa's pretrained weights and kornia's bundled weights is not stated.
- The DINOv3 license for RoMa v2 was not verified.
- Efficient LoFTR availability and license were not checked.

## Local features in image/video copy detection (DISC21, VSC22) and reported gains

### Takeaway
In both the 2021 Image Similarity Challenge (DISC21) and the 2022 Video Similarity Challenge (VSC22), winners relied mainly on strong self-supervised global descriptors plus sub-image or crop matching, which handles overlays and PiP. Explicit SIFT verification helped one top-3 ISC team but was expensive. The VSC22 winners worked on sampled frames and added temporal alignment plus edit or "stacked video" detection. No reliable ASMK result for these benchmarks was found.

### Cited Findings
- ISC2021 / DISC21 setting [pre-2024]: about 60% of queries are transformed with AugLy and about 40% are manually edited. — [ISC2021 results paper](https://ar5iv.labs.arxiv.org/html/2202.04007)
- 1st place, D2LV: "local verification" means splitting images into subparts (YOLOv5 detections, even 4x4 grids, rotations) and matching each part with global descriptors. It works in both directions: split the query (local-to-global) and split the reference (global-to-local). — [DISC21 recap blog (Mishkin)](https://ducha-aiki.github.io/wide-baseline-stereo-blog/posts/2022-02-05-disc21-recap.html)
- 2nd place, Matching track: test-time 2x2 and 3x3 sub-image splits. — [DISC21 recap](https://ducha-aiki.github.io/wide-baseline-stereo-blog/posts/2022-02-05-disc21-recap.html)
- 3rd place, Matching track:
  - Pipeline: YOLOv5 overlay detection, EsViT global retrieval, then SIFT local matching on images resized to 300px (~600 SIFT features each).
  - Search: brute-force faiss in fp16, about 165 GB of memory across 8 V100s.
  - SIFT was much weaker than the global descriptor in Phase I but "significantly raised" the overall score in Phase II.
  - The recap blog concludes that local features, or at least sub-image matching, noticeably improve the score. Exact muAP deltas appear only in image tables and were not extracted. — [DISC21 recap](https://ducha-aiki.github.io/wide-baseline-stereo-blog/posts/2022-02-05-disc21-recap.html)
- VSC22 winners [pre-2024, 2023 workshop]:
  - All winning teams used frames sampled from videos with self-supervised image backbones.
  - Top Descriptor score was 0.8717 µAP vs a 0.6047 baseline.
  - Top Matching score was 0.9153 vs a 0.4411 baseline. — [DrivenData VSC winners blog](https://blog.drivendata.org/blog/meta-vsc-winners)
- VSC22 1st place, both tracks ("do something"):
  - Edit classifier: unedited queries get a tiny-norm random descriptor so they don't match.
  - Traditional methods detect stacked videos and split them into separate videos, and a similar method removes extra borders.
  - Matching track: a filtering classifier plus an "align-refine" model over the video-pair similarity matrix.
  - Code is MIT. Papers: arXiv 2305.12361 (dual-level detection: Video Editing Detection plus Frame Scenes Detection) and arXiv 2305.15679 (similarity alignment model). — [DrivenData blog](https://blog.drivendata.org/blog/meta-vsc-winners); [FeipengMa6/VSC22-Submission](https://github.com/FeipengMa6/VSC22-Submission); [arXiv 2305.12361](https://arxiv.org/abs/2305.12361)
- VSC22 3rd place (LINE):
  - Built on the ISC image-copy model ISCdt1.
  - Edit-type prediction drives test-time augmentation to "de-couple" composite videos, so each descriptor corresponds to content from one reference.
  - A Temporal Network localizes copied frames. — [DrivenData blog](https://blog.drivendata.org/blog/meta-vsc-winners); [arXiv 2304.11964](https://arxiv.org/abs/2304.11964)
- VSC22 2nd place: "feature-compatible progressive learning," an ensemble of six compatible fine-tuned models. — [DrivenData blog](https://blog.drivendata.org/blog/meta-vsc-winners); arXiv 2304.10305

### Inferences
- A copy-detection-trained descriptor such as SSCD or the ISC/VSC winners' models is likely a better retrieval stage than generic OpenCLIP for "same footage" questions. OpenCLIP retrieves semantic look-alikes, which raises false positives for the same place filmed by a different camera.
- Local verification (SIFT or learned features + RANSAC) adds the most value as a precision filter after retrieval, plus an explanation layer for provenance evidence. Count inliers, measure inlier spatial spread, and record the homography.
- Sub-image or crop strategies on both query and reference are what make PiP and overlay cases retrievable at all.

### Gaps
- Exact muAP gains from SIFT verification in ISC2021 were not recoverable from text.
- No source found on ASMK or HOW applied to DISC21 or VSC22.
- No 2024–2026 copy-detection benchmark results using LightGlue-class verification were found.

## Distinguishing same footage from the same place filmed by a different camera

### Takeaway
No dedicated benchmark was found. The practical signals are:
- Matches should fit a single homography or affine model (an edited copy of the same frame) rather than only a fundamental matrix with parallax (a different viewpoint).
- The fit should hold on dynamic content (people, vehicles, smoke, water), not just static buildings.
- The fitted transform should stay consistent across consecutive frames, in step with the reference's time offset.

### Cited Findings
- VSC22 winning matchers localize copies by temporal alignment of frame-similarity matrices (align-refine model, Temporal Network). In effect, they require a consistent diagonal of frame matches over time, which a different camera at the same place would not produce. — [DrivenData blog](https://blog.drivendata.org/blog/meta-vsc-winners); [arXiv 2304.11964](https://arxiv.org/abs/2304.11964)
- VCSL decomposes segment-level copy detection into feature extraction plus temporal alignment, and benchmarks alignment methods: HV (Hough voting), TN (temporal network), DP, DTW and SPD. TransVCL (AAAI 2023) reports SOTA on VCSL. [pre-2024] — [VCSL repo](https://github.com/alipay/VCSL); [VCSL paper](https://arxiv.org/abs/2203.02654); [TransVCL](https://arxiv.org/pdf/2211.13090)

### Inferences
These are reasoned recommendations, not sourced from benchmarks.
- **Model selection test.** Fit both a homography (or similarity/affine) with RANSAC/MAGSAC and a fundamental matrix to the same matches.
  - Edited copies (crop, scale, letterbox, PiP inset, screen recording) are explained by a single homography with a high inlier ratio and low reprojection error.
  - A different camera position yields many matches that only a fundamental matrix with parallax explains.
  - A GRIC-style comparison, or the ratio of H-inliers to F-inliers, is a usable signal.
- **Dynamic-region check.** Mask static background (for example with a segmentation model) or weight matches on moving objects. Transient content such as faces, crowd poses, flames, waves or vehicle positions at the same instant is strong evidence of identical footage. Two cameras will almost never reproduce transient content pixel-aligned.
- **Temporal trajectory agreement.** Across N consecutive matched frames, the transform should vary smoothly (a constant edit, or a slow zoom or pan) and the time offset should be constant. Optical-flow fields of the query, warped by the homography, should agree with the reference's flow. The existing temporal-consistency rule can be extended to require a consistent H over time plus a monotonic time offset.
- **Pixel-level residual after warping.** Warp the reference into the query frame with H and compute SSIM or LPIPS inside the overlap region. Same footage yields low residuals apart from compression, overlays and color grading. A different camera yields large residuals on moving or 3D content.

### Gaps
- No published dataset or method was found that specifically targets "same location, different camera" vs "copy" discrimination in provenance or OSINT work. The H-vs-F, dynamic-region and flow-agreement criteria above are engineering inference.

## (b) Audio fingerprinting for re-uploaded videos

### Takeaway
- Landmark or Shazam-style systems (audfprint, Dejavu; MIT) are good at noise and compression but break under time-stretch or speed change.
- Panako (AGPL-3.0) explicitly handles pitch, tempo and speed change, but it is designed for longer queries and only moderate shifts.
- Chromaprint suits whole-file deduplication, not excerpts or speed changes.
- Neural fingerprints (NAFP 2021; 2025 foundation-model variants) are the most robust to combined distortions, but mature, permissively licensed code is less clear.
- Because news reposts often replace audio or overlay voice-over, audio should be corroborating evidence. A strong audio match is powerful; the absence of one proves nothing.

### Cited Findings
- 2025 benchmark of track-level top-1 hit rate (%), arXiv 2511.05399:

  | Model | Time stretch | Pitch shift | Time + pitch | Noise |
  |---|---|---|---|---|
  | MuQ (unfrozen) | 96 | 94 | 87 | 97 |
  | MERT (unfrozen) | 100 | 92 | 81 | 87 |
  | GraFPrint | 58 | 97 | 67 | 90 |
  | NAFP (Chang et al. 2021) | 39 | 91 | 55 | 84 |
  | Dejavu (peak constellation) | 25 | 91 | 12 | 71 |

  - Dejavu also scores 3% under Encodec compression and 9% under band-pass, but 99% under echo.
  - Its overall score is 49.18%.
  - Speech or voice mixing was not evaluated, and no code license is stated. — [Robust NAFP with Music Foundation Models (arXiv 2511.05399)](https://arxiv.org/html/2511.05399v1)
- PeakNetFP (ISMIR 2025) is a hybrid of spectral peaks and neural contrastive learning. It keeps top-1 hit rate above 90% for time-stretch factors from 50% to 200%, with about 100x fewer parameters than NeuralFP. It states that Panako is unsuitable for short queries or extreme stretching. — [PeakNetFP (arXiv 2506.21086)](https://arxiv.org/html/2506.21086v1)
- Contrastive NAFP precursor (ByteDance, MoCo-style) [pre-2024] tested robustness to speed change and pitch shift. — [arXiv 2010.13540](https://arxiv.org/pdf/2010.13540)
- Panako [pre-2024]:
  - AGPL-3.0. Version 2.1 dates from May 2022, and Version 2.0 added Olaf, a classic Shazam-style implementation.
  - It returns the match offset plus the estimated pitch-shift and time-stretch factors.
  - 2021 update: top-1 true-positive rate for 20 s queries sped up 10% rose from 18% to 83%.
  - An independent thesis found identification only within about ±6% pitch shift. — [JorenSix/Panako](https://github.com/JorenSix/Panako); [ISMIR 2021 LBD](https://archives.ismir.net/ismir2021/latebreaking/000039.pdf); [ISMIR 2014 paper](https://archives.ismir.net/ismir2014/paper/000122.pdf); thesis via [AAU repository](https://etd.aau.edu.et/bitstreams/df217223-5057-4255-8f38-574eff64bf65/download)
- audfprint (Dan Ellis) [pre-2024]:
  - MIT, landmark hashing.
  - Reports a match time offset (23 ms units). By default times alias beyond ~380 s; `--maxtimebits 16` extends this to ~25 min.
  - `--find-time-range` gives the matched spans in both query and reference.
  - Default density is 20 hashes/s, and 7 is said to work well.
  - Rule of thumb: more than 5 or 6 temporally consistent hashes indicates a true match, while chance gives fewer than 1%. — [dpwe/audfprint](https://github.com/dpwe/audfprint)
- Dejavu [pre-2024]:
  - MIT.
  - On the author's small 45-song test: 100% from disk; via laptop microphone, 60% at 1 s, 95.6% at 2 s and 100% at 5 s.
  - It has 109 open issues and no releases, which suggests little maintenance. — [worldveil/dejavu](https://github.com/worldveil/dejavu)
- Chromaprint is "not a general purpose audio fingerprinting solution." It trades robustness for search speed and targets full-file identification and deduplication.
  - One hash item covers about 1.5 s.
  - The maintainer deliberately ignored playback-speed changes.
  - The binary is GPL when built with FFTW3. An older license file says the source is MIT with LGPL-2.1 FFmpeg parts, so it is "LGPL 2.1 as a whole." — [acoustid/chromaprint README](https://github.com/acoustid/chromaprint/blob/master/README.md); [vendored LICENSE](https://rust-digger.code-maven.com/src/chromaprint_sys-1.0.1/chromaprint/LICENSE.md)
- Audio-visual fusion in copy detection [pre-2024]:
  - Classic TRECVID-era systems run separate audio and visual subsystems and merge candidate lists, or fuse at the similarity-search level.
  - Audio is altered by mp3 compression, bandwidth limits and mixing with speech.
  - A 2021 contrastive approach uses late fusion over temporal chunks.
  - No 2024+ fusion work was found. — [Telefonica TRECVID 2011](https://www-nlpir.nist.gov/projects/tvpubs/tv11.papers/telefonica.pdf); [arXiv 2010.08737](https://arxiv.org/pdf/2010.08737v1); [Black et al. CVMP 2021](https://personalpages.surrey.ac.uk/j.collomosse/pubs/Black-CVMP-2021.pdf)

### Inferences
- A practical laptop stack:
  - audfprint (MIT) for fast landmark matching with offsets. Its time offset can cross-check the visual time alignment.
  - Panako for queries that may be sped up or pitch-shifted (for example the 1.25x re-uploads common on TikTok and Reels). Note that AGPL is a problem for distribution.
  - Optionally a neural fingerprint on Colab for hard cases.
- Before fingerprinting, source separation (for example Demucs) can split speech from music and ambience. Fingerprint each stem against the archive: a voice-over masks the original ambience, while added background music can be removed or matched separately. This idea is not benchmarked in the sources found.
- Fusion rule: treat audio as an independent channel. A strong audio match whose offset agrees with the visual offset is near-conclusive. Audio mismatch or absence should not lower a strong visual score, because news reposts often strip or replace audio. A late-fusion design (noisy-OR, or a max over channels with agreement bonuses) fits this asymmetry.

### Gaps
- No benchmark was found for fingerprint robustness to voice-over mixed on top of original audio. This is the key news-repost case.
- License and code availability for the 2025 foundation-model NAFP and for PeakNetFP were not determined.
- No direct head-to-head numbers were found for audfprint vs Panako vs Chromaprint on video re-uploads.

## (c) Composites, PiP, split screen, compilations, overlays and screen recordings

### Takeaway
The proven approach is to split the query into candidate sub-regions before retrieval and verification:
- Detected stacked or tiled layouts, borders, YOLO-style object or region detections, and fixed grids (2x2, 3x3).
- Also split references for the inverse case (a reference inset inside the query).

For long compilations, use segment-level temporal alignment (VCSL-style, e.g., Hough voting, DTW or TransVCL) over frame-similarity matrices. Screen recordings of a phone or monitor add moiré, perspective, bezels and glare. Rectify them with a homography (screen quad detection, or the homography from local matches), and optionally demoiré.

### Cited Findings
- The VSC22 1st-place team detects stacked videos and splits them into separate videos with traditional methods, and removes extra borders similarly. — [DrivenData blog](https://blog.drivendata.org/blog/meta-vsc-winners)
- The VSC22 3rd-place team uses edit-type prediction to "de-couple" composite queries, so descriptors correspond to one reference's content. — [DrivenData blog](https://blog.drivendata.org/blog/meta-vsc-winners)
- ISC2021 top teams used YOLOv5 region detection, grid splits (4x4, 2x2, 3x3) and rotations on query and/or reference sides. The 3rd-place team used YOLOv5 overlay detection. — [DISC21 recap](https://ducha-aiki.github.io/wide-baseline-stereo-blog/posts/2022-02-05-disc21-recap.html)
- A newer paper criticizes multi-region heuristic pipelines for risking error propagation and adding compute overhead. — via [ISC2021 search context](https://ar5iv.labs.arxiv.org/html/2202.04007) (paper not individually verified)
- VCSL (CVPR 2022, Ant Group) [pre-2024]:
  - About 167k copied video pairs with 280k annotated segment pairs.
  - Its metric is copy-overlap-aware segment F-score (the harmonic mean of segment precision and recall).
  - Benchmarked aligners: HV, TN, DP, DTW, SPD.
  - TransVCL (AAAI 2023) claims SOTA. — [alipay/VCSL](https://github.com/alipay/VCSL); [VCSL paper](https://arxiv.org/abs/2203.02654); [TransVCL](https://arxiv.org/pdf/2211.13090)
- Screen recapture:
  - Phone-recorded screen videos show moiré that cut deepfake-detector accuracy by up to 25.4% (DeepMoiréFake, 15 detectors). Synthetic moiré caused a 21.4% drop.
  - Five image and two video demoiréing methods were tested as preprocessing. [2025] — [Through the Lens (arXiv 2510.23225)](https://arxiv.org/html/2510.23225v1)
  - An earlier 2024 study found no tested detector averaging above 68% on moiré-affected captures. — [arXiv 2407.10399](https://arxiv.org/html/2407.10399v1)
  - A demoiréing method for raw screen images and videos notes that video demoiréing is understudied. — [arXiv 2310.20332](https://arxiv.org/pdf/2310.20332)
  - Recapture detection for ID fraud uses deep classifiers. — [EURECOM 2022](https://www.eurecom.fr/publication/7153/download/sec-publi-7153.pdf)

### Inferences
- **PiP and split-screen pipeline.**
  1. Detect rectangular sub-frames: long straight edges and Hough lines, constant borders, or a layout classifier like the VSC edit classifier.
  2. Add grid crops (full, 2x2, 3x3, center crops).
  3. Embed each crop with the copy descriptor and query FAISS. Keep the best-scoring crop per reference.
  4. Verify with local features, restricting matches to the crop.

  Local-feature matching on the full query frame can also discover the inset directly. The RANSAC homography maps the reference frame into a sub-rectangle of the query, and its scale and translation give the PiP box as evidence.
- **Compilations.** Compute a frame-by-frame similarity matrix between query and candidate (at 1–2 fps), then run Hough voting, DTW or TransVCL to extract multiple diagonal segments. Each segment is a separate provenance hit with start and end times. The existing temporal-consistency rule generalizes to "multiple diagonals allowed."
- **Screen recordings.**
  1. Detect the screen quadrilateral with a segmentation or contour detector, or use the homography from LightGlue matches against the candidate reference.
  2. Rectify with a perspective warp, then crop the bezels.
  3. Downsample or low-pass to suppress moiré before computing global descriptors and pHash.

  Local features with RANSAC homography are naturally tolerant of the perspective. Moiré and glare reduce keypoint repeatability, so a dense matcher re-check (RoMa) may help.
- **Text and overlays.** Mask detected text and graphic regions before matching, using OCR boxes the system already produces plus logo and lower-third detectors (as ISC teams did with YOLOv5). Drop keypoints inside overlay masks, so captions shared across different videos don't create false inliers. Inpainting (for example LaMa) is optional. Masking is cheaper and avoids hallucinated texture that could create spurious matches.
- **OCR overlap** remains useful as independent metadata evidence, for example identical burned-in captions or channel bugs. It shows the repost relationship but not that the footage is original.

### Gaps
- No dedicated, published screen-recording ("phone filming a screen playing the video") detector or rectifier for video copy detection was found. Evidence is from deepfake-robustness and demoiréing literature.
- No 2024–2026 benchmark specifically for PiP or split-screen copy detection was found beyond VSC22's composite queries.
- VCSL/TransVCL per-method F-score numbers were not extracted.
- No source was found that quantifies gains from inpainting vs masking overlays before matching.
