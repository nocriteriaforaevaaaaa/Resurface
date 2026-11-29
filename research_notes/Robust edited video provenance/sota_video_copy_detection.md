# State-of-the-art Video Copy Detection (VCD) and Copy Segment Localization (as of Nov 2026)

Context: user's system = ~285 Nepal disaster news videos; OpenCLIP ViT keyframes + FAISS, pHash, optional DINOv2, Smith-Waterman alignment, SIFT+RANSAC; Mac M-series + Colab Pro.

Dating convention: [pre-2024] = published before 2024; [2024+] = 2024 or newer.

## Q1. Meta AI Video Similarity Challenge (VSC 2022 / results 2023): winners, methods, µAP, code

### Takeaway
WeChat CV ("do something") won both tracks: descriptor (VCD) µAP 0.8717 and matching (VCL) segment µAP 0.9153, against an SSCD baseline of 0.6047 and 0.4411. The winning method was an SSCD-style frame-level descriptor (image transformer backbone) plus several additions: a CLIP-based "is this video edited?" classifier, splitting of stacked or collage frames, score normalization, and a learned align-refine model on the similarity matrix. All top-3 codebases are MIT/public on GitHub [pre-2024]. The organizers warn that the edit-classifier trick exploits a bias in how the dataset was built.

### Cited Findings
- **Dataset** [pre-2024]: the train split has 8,404 queries and 40,311 references (2,708 copied segments; 1,929 queries contain copies). Validation has 8,295 queries and 40,318 references. Test has 8,015 queries searched against the validation references (2,519 copied segments). Each split adds 500 human-labeled hard negative pairs. Source videos come from YFCC100M — [Pizzi et al., The 2023 Video Similarity Dataset and Challenge](https://arxiv.org/html/2306.09489v1)
- **Transformations** (AugLy): color (brightness, jitter, grayscale), overlays (emoji, text, frame effects), horizontal/vertical stacking, pixel edits (blur, noise, pixelize, encoding quality, blending), spatial edits (crop, padding, rotate, flip, aspect ratio, rescale), temporal edits (speed change, time decimate), and product-style edits (overlay onto screenshot, "rooms" video-conference grids, perspective transform and shake). Multi-segment edits draw from the same or different references — [Pizzi et al. 2023](https://arxiv.org/html/2306.09489v1)
- **Metrics:** VCD uses micro-AP (µAP) over query–reference pairs, with one global PR curve. VCL uses µAP extended to temporal boxes, where precision and recall are the square root of overlap-area ratios (a change from the VCSL metric) — [Pizzi et al. 2023](https://arxiv.org/html/2306.09489v1)
- **Phase-2 results (VCD / VCL):** WeChat CV 87.2% / 91.5%; Friendship First 85.1% / 77.1%; LINE CVL 83.6% / 70.4%; SSCD baseline 60.5% / 44.1% — [Pizzi et al. 2023](https://arxiv.org/html/2306.09489v1); the same top numbers (0.6047→0.8717 and 0.4411→0.9153) appear in [DrivenData winners blog](https://blog.drivendata.org/blog/meta-vsc-winners)
- **Descriptor leaderboard (Phase 1 / Phase 2 µAP):** do something 0.9176 / 0.8717; FriendshipFirst 0.9197 / 0.8514; cvl-descriptor 0.8534 / 0.8362; Zihao 0.7841 / 0.7729 — [Wang et al., A Dual-level Detection Method for Video Copy Detection, arXiv 2305.12361](https://arxiv.org/abs/2305.12361)
- **Placings:** that leaderboard has FriendshipFirst ahead on Phase 1 (0.9197 vs 0.9176) and "do something" ahead on the Phase 2 final (0.8717 vs 0.8514). DrivenData gives "do something" 1st in both tracks. The paper itself says "we got second place on the Descriptor Track", which apparently refers to Phase 1 — [arXiv 2305.12361](https://arxiv.org/abs/2305.12361); [DrivenData](https://blog.drivendata.org/blog/meta-vsc-winners)
- **Winner's descriptor method:**
  - Frame-level features from an image-transformer backbone, trained self-supervised following SSCD (SimCLR InfoNCE + KoLeo entropy loss).
  - Video Editing Detection (VED): CLIP ViT-L/16 frame features fed into RoBERTa (chinese-roberta-wwm-ext) as a binary edited/unedited classifier. Unedited queries get a small-norm random vector and a negative bias.
  - Frame Scenes Detection (FSD): traditional image processing splits stacked 2- or 4-scene frames.
  - "Score filter normalization" against a background set.
  - Ablation on their own validation split (µAP): basic model 0.8580 → +FSD 0.9075 → +VED 0.9492.
  - Ensembling 4 models gave little gain.
  — [arXiv 2305.12361](https://arxiv.org/abs/2305.12361)
- **Winner's matching method:** takes the video-pair similarity matrix as input. A classifier filters non-copy candidates, then an align-refine model learns matching from local and global features, with stacked-video splitting and edge stripping — [DrivenData](https://blog.drivendata.org/blog/meta-vsc-winners); paper "A Similarity Alignment Model for Video Copy Segment Matching" (arXiv 2305.15679), cited in the [VSC22-Submission repo](https://github.com/FeipengMa6/VSC22-Submission)
- **2nd place (Wenhao Wang, Yifan Sun, Yi Yang):** feature-compatible progressive learning. A base model is trained, then 6 models are trained to be feature-compatible with it, fine-tuned on ground-truth pairs and ensembled. Code: [VSC-DescriptorTrack-Submission](https://github.com/WangWenhao0716/VSC-DescriptorTrack-Submission), [VSC-MatchingTrack-Submission](https://github.com/WangWenhao0716/VSC-MatchingTrack-Submission) — [DrivenData](https://blog.drivendata.org/blog/meta-vsc-winners); paper [arXiv 2304.10305](https://arxiv.org/pdf/2304.10305)
- **3rd place (LINE / Keio, Yokoo et al.):** built on the ISC21 1st-place image descriptor (ISC-dt1). Adds editing-predictor-guided test-time augmentation, frame-consistency weighting, concatenation of adjacent frames + PCA, and Temporal Network localization — [DrivenData](https://blog.drivendata.org/blog/meta-vsc-winners); [code](https://github.com/line/Meta-AI-Video-Similarity-Challenge-3rd-Place-Solution); [arXiv 2304.11964](https://arxiv.org/pdf/2304.11964)
- **Organizers' analysis:**
  - Score normalization (DISC21-style background distribution) was used by WeChat and LINE.
  - Without score normalization, the L2-normalized baseline "completely fails due to spurious empty frame matches".
  - Edited-video classifiers "exploit dataset bias and may not hold for harder real-world transforms".
  - Collage detection was used by WeChat and LINE.
  - Temporal Network localization was used by LINE and Friendship First.
  - Submissions had a limit of 10 s per query on 6 vCPU + 1 V100.
  — [Pizzi et al. 2023](https://arxiv.org/html/2306.09489v1)
- **Common pattern:** the winners all used frame-based image models (not video clip models) with self-supervised backbones, and all reused the [facebookresearch/vsc2022](https://github.com/facebookresearch/vsc2022/) baseline code — [DrivenData](https://blog.drivendata.org/blog/meta-vsc-winners)
- **Availability:** the winner's repo is MIT-licensed and ships Dockerfiles / setup.sh. Matching depends on descriptor outputs. The README does not state whether trained weights are released — [FeipengMa6/VSC22-Submission](https://github.com/FeipengMa6/VSC22-Submission)
- **Later work** [2024+]: Fojcik & Syga (ACIIDS 2025, arXiv 2501.11171) report that the Dual-level winner "shows vulnerability to temporal attacks". Their method keeps comparable µAP with a 56% smaller representation and more than 2× faster inference — [arXiv 2501.11171](https://arxiv.org/abs/2501.11171) (seen via search abstract only; numbers not verified in full text)

### Inferences
- The two transferable lessons for a small news archive are (a) an SSCD-style copy descriptor per frame and (b) background-set score normalization. The VED trick (unedited query → reject) is a VSC-specific shortcut. In news reuse, unedited copies are common and are exactly what should match, so it should not be copied.
- Stacked-frame / collage splitting (FSD gave +5 µAP) is cheap and relevant to news compilations with side-by-side or split-screen layouts.
- The winning matching stack (similarity matrix → learned align-refine) is the learned counterpart of the user's Smith-Waterman step.

### Gaps
- The exact backbone in the winner's "basic model" (the paper says only "image transformer [4,7]", citing ViT and Swin V2) and the descriptor dimension were not stated in the text I read.
- I could not confirm whether pretrained weights for the VSC winners are downloadable (as opposed to training code only).
- No public VSC22 leaderboard updates after 2023 were found. No 2024–2026 paper clearly surpassing 0.8717 / 0.9153 on VSC22 Phase 2 was confirmed.

## Q2. SSCD and DISC21: accuracy, robustness, availability, versus CLIP/DINOv2

### Takeaway
SSCD (CVPR 2022) [pre-2024] is still the reference open copy descriptor. On DISC21 it scores µAP 72.5 (R50, 512-d) and 75.3 (ResNeXt101, 1024-d) with score normalization, against DINO ViT-B/16 at 53.8. An independent Oct-2026 benchmark still ranks DISC21-trained copy detectors (the ISC21 winner and SSCD) above DINOv2, with OpenCLIP B/32 far behind. SSCD's code is MIT, but its weights carry no stated licence and were trained on CC BY-NC data.

### Cited Findings
- **DISC21 µAP (raw / with score normalization)** [pre-2024]:

  | Model | Training data | Dims | µAP | µAP (score norm.) |
  |---|---|---|---|---|
  | SSCD R50 | ImageNet | 512 | 56.8 | 72.2 |
  | SSCD R50 | DISC | 512 | 61.5 | 72.5 |
  | SSCD-large RX101 | DISC | 1024 | 63.7 | 75.3 |
  | DINO ViT-B/16 | ImageNet | 1500 | 32.2 | 53.8 |
  | SimCLR trunk | ImageNet | 2048 | 13.1 | 33.9 |
  | Multigrain | ImageNet | 2048 | 20.5 | 41.7 |
  | HOW | SfM-120k | not listed | 17.3 | 37.2 |

  — [Pizzi et al., SSCD, CVPR 2022 (ar5iv)](https://ar5iv.labs.arxiv.org/html/2202.10261)
- **Copydays CD10K (mAP strong subset / µAP full)** [pre-2024]: SSCD R50 86.6 / 98.1; SSCD-large 93.6 / 97.1; DINO ViT-B/16 82.8 / 92.3; DINO ViT-B/8 86.1 / 88.4; Multigrain 82.3 / 77.3 — [SSCD paper](https://ar5iv.labs.arxiv.org/html/2202.10261)
- **SSCD versus SimCLR:** SSCD "out-performs SimCLR descriptors by 48% absolute" on DISC2021. Its key ingredients are an entropy (KoLeo) regularizer, GeM-style instance-matching pooling, and contrastive training adapted to mixup/mosaic augmentations — [SSCD abstract](https://arxiv.org/abs/2202.10261)
- **Released models:**
  - sscd_disc_blur, sscd_disc_advanced, sscd_disc_mixup (R50, 512-d; the recommended default is disc_mixup)
  - sscd_disc_large (ResNeXt101 32x4, 1024-d)
  - ImageNet-trained variants
  - All ship as TorchScript (`torch.jit.load`, no SSCD code needed).
  - Preprocessing: resize the short edge to 288, or use a 320×320 square.
  - For disc_mixup, cosine > 0.75 ≈ 90% precision for copies on DISC.
  - Centering/whitening on target-domain samples improves accuracy.
  - Code is MIT. The repo has been archived (read-only) since Oct 31, 2023.
  — [facebookresearch/sscd-copy-detection](https://github.com/facebookresearch/sscd-copy-detection)
- **Weight licensing caveat** [2024+]: an Oct-2026 benchmark lists SSCD weights as having "no stated licence; trained on DISC21" (DISC21 repo is CC BY-NC 4.0) and treats them as reference-only. It flags the ISC21 descriptor winner the same way (MIT repo, trained on DISC21). DINOv2-S/B are Apache-2.0 for code and weights; OpenCLIP ViT-B/32 is MIT — [Kazempourradi et al., Soft Bindings benchmark, arXiv 2610.04151](https://arxiv.org/html/2610.04151v1)
- **Independent 2026 image results** (TPR at pair-level FPR 1e-7, 98,985-image registry incl. attacks) [2024+]:

  | Method | TPR |
  |---|---|
  | ISC21 1st | 0.755 |
  | SSCD R50 | 0.712 |
  | SSCD RX101 | 0.703 |
  | DINOv2-B | 0.650 |
  | DINOv2-S | 0.612 |
  | PDQ (dihedral) | 0.546 |
  | PDQ | 0.495 |
  | pHash-256 | 0.492 |
  | pHash (64-bit) | 0.373 |
  | OpenCLIP B/32 | 0.356 |
  | DINOHash-96 | 0.237 |
  | aHash, dHash, wHash, BlockMean, ColorMoment, Blockhash | 0.000 |

  The authors note DISC21 queries share augmentations with these models' training, so DISC21 may overstate the gap, and that DINOv2/CLIP capture semantics rather than copy identity — [arXiv 2610.04151](https://arxiv.org/html/2610.04151v1)
- **ViT with a regional token (RTR, ECCV 2024)** [2024+]: on DISC, µAP 55.39 / R@P90 40.81 with CLS only, rising to 58.66 / 44.96 with an added regional token. Both are below SSCD's score-normalized numbers, but RTR is a video-localization model — [Lu et al., Self-Supervised Video Copy Localization with Regional Token Representation, ECCV 2024](https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/01818.pdf)
- **Informal community test** (150k DISC21 subset): DINOv2 ~64% "accuracy" versus CLIP ~28.45%, at ~70 img/s each. The metric is non-standard, so treat this as weak evidence — [JayyShah/CLIP-DINO-Visual-Similarity](https://github.com/JayyShah/CLIP-DINO-Visual-Similarity)

### Inferences
- The user's primary signal is OpenCLIP ViT. On copy detection it is the weakest learned descriptor in every comparison found (0.356 versus 0.65 for DINOv2-B and 0.71 for SSCD at strict FPR). Moving to DINOv2, which is permissively licensed, or adding SSCD (fine for research or non-commercial use given the license ambiguity) as the matching descriptor should be the biggest single accuracy gain. CLIP can stay for semantic search.
- Score normalization roughly doubled DINO's µAP (32.2→53.8) and added ~11 points to SSCD. With a small archive, a background set of unrelated news frames is cheap to build and high-value.

### Gaps
- I found no DISC21 numbers for SigLIP/SigLIP2, DINOv3, or other 2025–2026 foundation models under the standard µAP protocol.
- The SSCD paper's raw DINOv2 numbers do not exist, since it predates DINOv2. The only DINOv2-versus-SSCD comparison found is the 2026 soft-bindings benchmark (a different protocol).

## Q3. Video-level and segment-level methods: ViSiL, DnS, TransVCL, VCSL, VCDB, FIVR, newer

### Takeaway
For partial-copy segment localization, the reference benchmark is VCSL (CVPR 2022) [pre-2024]. There the best figures are TransVCL (AAAI 2023) at segment F1 66.51 and RTR (ECCV 2024) at 68.83 self-supervised / 71.56 fine-tuned. Among classical aligners, Temporal Network (64.43) and SPD (62.97) beat DTW (50.23) and DP (54.53). DnS/ViSiL target video-level retrieval (FIVR) rather than localization; DnS ships Apache-2.0 pretrained weights.

### Cited Findings
- **VCSL** [pre-2024]:
  - Size: 167k copied pairs originally, plus 45k (2022), ~11k (Mar 2023) and ~90k (Dec 2023) pairs.
  - Features released for 9,207 videos; the test set has 55,530 pairs including 27,765 negatives.
  - Benchmark F-scores with ISC 256-d frame features (updated / original test set): HV 51.37 / 51.73; TN 64.08 / 64.43; DP 54.14 / 54.53; DTW 49.82 / 50.23; SPD 62.34 / 62.97.
  - R-MAC, ViT and DINO features are also released; ViSiL features (>400 GB) are not.
  - Code is MIT (Ant Group).
  — [ant-research/VCSL README](https://github.com/ant-research/VCSL/blob/main/README.md)
- **Segment and video-level comparison** (Recall / Precision / F):

  | Benchmark | Method | Segment-level R / P / F | Video-level F |
  |---|---|---|---|
  | VCSL | HV | 86.94 / 36.82 / 51.73 | 93.77 |
  | VCSL | TN | 62.49 / 66.50 / 64.43 | 90.62 |
  | VCSL | DP | 49.56 / 60.63 / 54.53 | 92.21 |
  | VCSL | DTW | 45.10 / 56.67 / 50.23 | 81.02 |
  | VCSL | SPD | 71.47 / 56.27 / 62.97 | 83.97 |
  | VCSL | TransVCL | 65.59 / 67.46 / 66.51 | 90.06 |
  | VCSL | RTR-ssl (no human labels) | 69.51 / 68.17 / 68.83 | 95.42 |
  | VCSL | RTR-ft | 75.76 / 67.81 / 71.56 | 96.46 |
  | VCDB | HV | segment F 70.81 | not listed |
  | VCDB | TN | segment F 75.21 | not listed |
  | VCDB | DP | segment F 68.37 | not listed |
  | VCDB | DTW | segment F 66.61 | not listed |
  | VCDB | SPD | segment F 76.36 | not listed |
  | VCDB | TransVCL | segment F 75.37 | not listed |
  | VCDB | RTR-ssl | segment F 77.26 | not listed |
  | VCDB | RTR-ft | segment F 78.78 | not listed |

  VCDB has no negative pairs, so video-level precision there is 100%. Other figures from the same paper:
  - TransVCL improved ("TransVCL-imp") reaches 68.76 segment F on VCSL.
  - RTR uses a ViT with an extra regional token, aimed at picture-in-picture, plus a YOLOX-s detector on the similarity map.
  - RTR trains on copy pairs generated self-supervised via a "transitivity property".
  - Code is at github.com/eccv1818rtr/ECCV1818.
  — [Lu et al., ECCV 2024](https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/01818.pdf)
- **Detector versus aligner behavior:** TransVCL and SPD localize precise boundaries (better segment-level F), while HV and DP find hard copies but imprecise boundaries (better video-level F) — [ECCV 2024 RTR paper](https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/01818.pdf)
- **TransVCL** (AAAI 2023 oral) [pre-2024]: attention-enhanced localization over frame-level features with flexible (weak) supervision; a public GitHub org exists — [arXiv 2211.13090](https://arxiv.org/pdf/2211.13090); [AAAI](https://ojs.aaai.org/index.php/AAAI/article/view/25158); [GitHub](https://github.com/transvcl)
- **DnS (Distill-and-Select, IJCV 2022)** [pre-2024]:
  - In specific configurations it reaches "similar mAP with the teacher but is 20 times faster" with ~240× less storage.
  - Pretrained fine-grained attention and binarization students, a coarse-grained student and selector networks are released.
  - License is Apache 2.0.
  - Precomputed feature files are huge (FIVR-200K 406 GB, VCDB 118 GB).
  — [arXiv 2106.13266](https://arxiv.org/abs/2106.13266); [mever-team/distill-and-select](https://github.com/mever-team/distill-and-select)
- **2024–2026 papers listed by a curated index:**
  - RTR (ECCV 2024)
  - Fast Video Deduplication and Localization (TCSVT 2024)
  - iESTA (TCSVT 2025)
  - FiGVCL fine-grained benchmark + method (TPAMI 2025)
  - Extremely Compact Video Representation (Pattern Recognition 2025)
  - Counteracting Temporal Attacks (ACIIDS 2025)
  - VCSA single-frame-annotation localization (ICASSP 2025)
  - MLT-Dedup (KDD 2026)
  - Logic Gate Networks for VCD (ACIIDS 2026)
  - Transformer-based audio-visual VCD (2026)

  None has a code link in the index — [guozihang/awesome-video-copy-localization](https://github.com/guozihang/awesome-video-copy-localization)

### Inferences
- Partial copies and compilations are handled by the localization family (TN, SPD, TransVCL, RTR, VSC winner's align-refine). All of them consume a frame×frame similarity matrix, so the user's Smith-Waterman step sits in the same design slot as DP/DTW. On VCSL, DP/DTW-style aligners are ~10–16 F points behind TN and learned detectors. Temporal Network is in the vsc2022 baseline code and needs no training, which makes it the cheapest upgrade.
- With ~285 videos, fine-tuning TransVCL or RTR is unnecessary. Better frame descriptors plus TN-style alignment captures most of the gain.

### Gaps
- I did not retrieve ViSiL's or DnS's exact FIVR-200K (DSVR/CSVR/ISVR) mAP numbers; see the DnS paper's tables.
- I did not verify the ViSiL repo license.
- I did not retrieve FiGVCL and iESTA numbers or code status.

## Q4. Foundation embeddings (CLIP, DINOv2, SigLIP, newer) versus copy-specific descriptors

### Takeaway
Copy-specific descriptors (SSCD, ISC21 winner, VSC winners' SSCD-trained transformers) beat general foundation models. Among foundation models, DINOv2 is clearly better than CLIP for copy identity: CLIP is semantic and confuses near-duplicates and same-topic content. Every VSC winner fine-tuned with copy-style contrastive training rather than using raw foundation embeddings.

### Cited Findings
- **Images, FPR 1e-7:** ISC21 0.755 > SSCD 0.712 > DINOv2-B 0.650 > PDQ 0.495 ≈ pHash-256 0.492 > OpenCLIP B/32 0.356 — [arXiv 2610.04151](https://arxiv.org/html/2610.04151v1) [2024+]
- **DISC21 µAP (score norm.):** SSCD 72.5 versus DINO v1 ViT-B/16 53.8 — [SSCD paper](https://ar5iv.labs.arxiv.org/html/2202.10261) [pre-2024]
- **Video (2026 benchmark, pair-level 1e-4 TPR):** SSCD mean-pooled 0.697; ISCC Video-256 0.664; DINOv2-S mean 0.653; TMK+PDQF 0.635; vPDQ 0.609; SSCD frame-matched 0.535; DINOv2-S frame-matched 0.523. Recall@1: SSCD mean 0.958, DINOv2-S mean 0.947, vPDQ 0.628 — [arXiv 2610.04151](https://arxiv.org/html/2610.04151v1)
- **Role of CLIP in the VSC winner:** CLIP ViT-L/16 was used only as an *edit classifier*, not as the copy descriptor — [arXiv 2305.12361](https://arxiv.org/abs/2305.12361)

### Inferences
- With only 285 references, the false-match problem is small and DINOv2 alone may be adequate. SSCD is the stronger, cheaper (ResNet50) option if the licensing is acceptable.

### Gaps
- No standard-protocol numbers were found for SigLIP/SigLIP2, DINOv3, or 2025–26 foundation models on DISC21/VSC22/VCSL.

## Q5. Transformation robustness

### Takeaway
Learned frame descriptors survive crop (50–70%), flip and rotation, compression, scaling and photometric edits. Hashes (pHash/PDQ/TMK/vPDQ) fail on crop and rotation. Overlays, screenshots/screen-recording-like edits and especially picture-in-picture remain the hardest cases for all methods. Stacking and collages need explicit splitting, and temporal attacks (speed changes, decimation) hurt frame-matching winners.

### Cited Findings
- **Images** [2024+]:
  - 70%-per-side center crop, Recall@1: SSCD 98%, DINOv2-S 91%, ISCC 12%, PDQ 0%.
  - 15° rotation: PDQ 0%.
  - Dihedral matching recovers flips and 90° rotations for PDQ.
  - 25% padding: only ISCC among hashes survives (100%).
  - Additive noise: PDQ 100%, ISCC 52%.
  - Overlays are the hardest family: background overlay best is ISC21 at 58%, product-eligible best 21%.
  - Screenshots: ISC21 18%, product-eligible best 4%, all hashes 0%.
  - Compression, scaling and photometric changes were handled near-perfectly by all methods.
  — [arXiv 2610.04151](https://arxiv.org/html/2610.04151v1)
- **Video** [2024+]:
  - 50% crop: SSCD mean 0.983, DINOv2-S mean 0.917, SSCD frames 0.917, DINOv2-S frames 0.592, vPDQ 0.000, TMK+PDQF 0.017, ISCC-64 0.025, ISCC-256 0.108.
  - Only frame-level learned descriptors survive 50% crops, rotations and flips.
  - "Picture-in-picture defeats every method (at most 0.200)".
  - Mean-pooling inflates Recall@1 relative to calibrated detection, because clips from the same film average to similar vectors.
  — [arXiv 2610.04151](https://arxiv.org/html/2610.04151v1)
- **Picture-in-picture versus single-vector features:** RTR targets PiP because a single per-frame feature "is inadequate in capturing local information" — [ECCV 2024 RTR](https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/01818.pdf)
- **Stacked/collage frames:** splitting gave +5 µAP for the VSC winner — [arXiv 2305.12361](https://arxiv.org/abs/2305.12361)
- **Temporal attacks:** the VSC winner is vulnerable to temporal attacks — [arXiv 2501.11171](https://arxiv.org/abs/2501.11171)
- **Empty/blank frames** produce spurious matches without score normalization — [Pizzi et al. 2023](https://arxiv.org/html/2306.09489v1)
- **Geometric verification** gave no detection gain under matched false-binding calibration — [arXiv 2610.04151](https://arxiv.org/html/2610.04151v1)

### Inferences
- For news footage, the likely edits are logos/tickers (overlays), re-framing crops, PiP studio insets, split screens, re-encode and speed changes. The weak points are therefore PiP and overlays. Mitigations: multi-crop/region descriptors (e.g., tile the query frame, or detect the inset region, then describe it) and collage splitting.
- SIFT+RANSAC may still help with PiP localization even though it did not raise calibrated detection in the 2026 benchmark.

### Gaps
- I found no per-transformation table for color grading, blur stacking or screen recording on video specifically. The VSC paper lists these transforms but its per-transform breakdown was not retrieved.

## Q6. Practical compute and licenses

### Takeaway
Everything relevant runs on a laptop or a T4. Per-frame GPU extraction is about 2–8 ms per image (DINOv2-S 2.0, SSCD-R50 2.7, ISC21 8.3). SSCD R50 is a ResNet50 (512-d), and the VSC challenge itself imposed 10 s per query on 1 V100.

### Cited Findings
- **Extraction times** (1024 px, GPU batches of 64): DINOv2-S 2.0 ms, SSCD-R50 2.7 ms, ISC21 8.3 ms per image. Hashes on one CPU thread: PDQ 31 ms, wHash 63 ms. Video on one CPU thread: TMK+PDQF 51 ms and vPDQ 132 ms per second of video; frame-level DINOv2-S 136 ms. Cost per 1M images: PDQ ≈ $1.29 (CPU), DINOv2-S $0.66 and ISC21 $2.81 (GPU). Storage: DINOv2-S float descriptor 1.5 kB per asset — [arXiv 2610.04151](https://arxiv.org/html/2610.04151v1)
- **VSC compute limit:** 10 s per query on 6 vCPU + 1 V100 — [Pizzi et al. 2023](https://arxiv.org/html/2306.09489v1)
- **Licenses:**

  | Model or code | License |
  |---|---|
  | SSCD code | MIT; weights unlicensed, DISC21 CC BY-NC |
  | vsc2022 winners | MIT |
  | VCSL code | MIT |
  | DnS | Apache-2.0 |
  | DINOv2 | Apache-2.0 |
  | OpenCLIP B/32 | MIT |
  | PDQ | BSD |
  | pHash | BSD-2 |

  — [SSCD repo](https://github.com/facebookresearch/sscd-copy-detection); [arXiv 2610.04151](https://arxiv.org/html/2610.04151v1); [VSC22-Submission](https://github.com/FeipengMa6/VSC22-Submission); [VCSL](https://github.com/ant-research/VCSL/blob/main/README.md); [DnS](https://github.com/mever-team/distill-and-select)

### Inferences
- At ~1 fps sampling, 285 videos of a few minutes each come to roughly tens of thousands of frames. That is minutes of extraction on Colab T4 and probably well under an hour on an M-series laptop via MPS for SSCD or DINOv2-S. TorchScript SSCD loads without extra dependencies.

### Gaps
- I found no measured Apple Silicon (MPS/CoreML) benchmarks for SSCD, DINOv2 or VSC winner models. I found no model parameter counts or MB sizes for the VSC winner models.
