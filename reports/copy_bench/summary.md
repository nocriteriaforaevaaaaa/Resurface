# Copy-descriptor benchmark

Archive snapshot: `data/eval/keyframe_map.csv`; seed 13; boilerplate frames excluded.

## Evaluation clips (video level)

| Descriptor | Scores | R@1 | R@5 | R@1 incl. re-uploads | Caught with 0 false accusations | AUC |
|---|---|---|---|---|---|---|
| clip | raw | 0.844 | 0.893 | 0.847 | 0.000 | 0.804 |
| clip | norm | 0.849 | 0.898 | 0.856 | 0.138 | 0.854 |
| dinov2_b | raw | 0.851 | 0.916 | 0.856 | 0.000 | 0.865 |
| dinov2_b | norm | 0.873 | 0.924 | 0.873 | 0.080 | 0.878 |
| sscd | raw | 0.860 | 0.958 | 0.862 | 0.000 | 0.907 |
| sscd | norm | 0.889 | 0.960 | 0.891 | 0.542 | 0.927 |

## By split (raw scores): R@1 / caught with 0 false accusations

| Split | n | clip | dinov2_b | sscd |
|---|---|---|---|---|
| frozen_dev | 176 | 0.84 / 0.00 | 0.83 / 0.00 | 0.84 / 0.00 |
| frozen_test | 220 | 0.83 / 0.00 | 0.88 / 0.00 | 0.85 / 0.00 |
| legacy | 54 | 0.93 / 0.00 | 0.81 / 0.00 | 0.96 / 0.00 |

## Frozen set by edit (raw scores): R@1 / caught with 0 false accusations

| Edit | n | clip | dinov2_b | sscd |
|---|---|---|---|---|
| combine | 36 | 0.94 / 0.00 | 0.89 / 0.00 | 0.92 / 0.00 |
| crop_70 | 36 | 0.75 / 0.00 | 0.92 / 0.00 | 0.92 / 0.00 |
| grade | 36 | 0.94 / 0.00 | 1.00 / 0.00 | 0.94 / 0.00 |
| mirror | 36 | 0.97 / 0.00 | 0.97 / 0.00 | 0.97 / 0.00 |
| mirror_crop | 36 | 0.86 / 0.00 | 0.94 / 0.00 | 0.94 / 0.00 |
| pip_40 | 36 | 0.00 / 0.00 | 0.03 / 0.00 | 0.00 / 0.00 |
| recompress | 36 | 0.97 / 0.00 | 0.97 / 0.00 | 0.94 / 0.00 |
| screen_record | 36 | 0.94 / 0.00 | 0.86 / 0.00 | 0.92 / 0.00 |
| speed_125 | 36 | 0.97 / 0.00 | 1.00 / 0.00 | 0.94 / 0.00 |
| text_overlay | 36 | 0.86 / 0.00 | 0.97 / 0.00 | 0.89 / 0.00 |
| vertical_9x16 | 36 | 0.94 / 0.00 | 0.86 / 0.00 | 0.92 / 0.00 |

## By split (norm scores): R@1 / caught with 0 false accusations

| Split | n | clip | dinov2_b | sscd |
|---|---|---|---|---|
| frozen_dev | 176 | 0.84 / 0.15 | 0.85 / 0.07 | 0.85 / 0.47 |
| frozen_test | 220 | 0.83 / 0.11 | 0.90 / 0.09 | 0.90 / 0.55 |
| legacy | 54 | 0.94 / 0.20 | 0.85 / 0.09 | 1.00 / 0.72 |

## Frozen set by edit (norm scores): R@1 / caught with 0 false accusations

| Edit | n | clip | dinov2_b | sscd |
|---|---|---|---|---|
| combine | 36 | 0.97 / 0.19 | 1.00 / 0.17 | 1.00 / 0.94 |
| crop_70 | 36 | 0.78 / 0.06 | 0.97 / 0.06 | 0.94 / 0.22 |
| grade | 36 | 0.97 / 0.22 | 0.97 / 0.08 | 0.97 / 0.53 |
| mirror | 36 | 0.97 / 0.22 | 0.97 / 0.11 | 0.97 / 0.92 |
| mirror_crop | 36 | 0.86 / 0.11 | 0.97 / 0.08 | 0.97 / 0.47 |
| pip_40 | 36 | 0.00 / 0.00 | 0.03 / 0.00 | 0.00 / 0.00 |
| recompress | 36 | 0.97 / 0.22 | 0.97 / 0.14 | 0.97 / 0.92 |
| screen_record | 36 | 0.94 / 0.11 | 0.94 / 0.06 | 0.94 / 0.39 |
| speed_125 | 36 | 0.94 / 0.19 | 0.97 / 0.11 | 0.97 / 0.86 |
| text_overlay | 36 | 0.89 / 0.03 | 0.97 / 0.06 | 0.94 / 0.36 |
| vertical_9x16 | 36 | 0.89 / 0.06 | 0.86 / 0.00 | 0.92 / 0.08 |

## Synthetic edits (frame level): share of edited frames whose source video ranks first

| Edit | clip | dinov2_b | sscd |
|---|---|---|---|
| identity | 0.99 (0.99) | 1.00 (1.00) | 1.00 (1.00) |
| mirror | 0.99 (0.99) | 1.00 (1.00) | 1.00 (1.00) |
| crop_70 | 0.80 (0.42) | 0.88 (0.74) | 0.96 (0.94) |
| crop_50 | 0.43 (0.03) | 0.64 (0.25) | 0.89 (0.46) |
| mirror_crop_70 | 0.74 (0.38) | 0.85 (0.71) | 0.94 (0.94) |
| rotate_10 | 0.94 (0.64) | 0.96 (0.89) | 0.99 (0.99) |
| blur | 0.87 (0.17) | 0.93 (0.83) | 0.99 (0.99) |
| jpeg_q12 | 0.92 (0.28) | 0.97 (0.88) | 0.99 (0.97) |
| text_overlay | 0.82 (0.32) | 0.93 (0.89) | 0.98 (0.97) |
| pip_45 | 0.03 (0.00) | 0.02 (0.00) | 0.39 (0.00) |
| colour_grade | 0.99 (0.95) | 1.00 (1.00) | 1.00 (1.00) |
| grayscale | 0.80 (0.05) | 0.99 (0.92) | 1.00 (1.00) |
| letterbox_vertical | 0.95 (0.68) | 0.96 (0.95) | 0.98 (0.98) |
| screen_record | 0.95 (0.75) | 0.97 (0.92) | 0.99 (0.99) |
| cartoon | 0.24 (0.00) | 0.48 (0.04) | 0.83 (0.11) |

In brackets: also scoring above the 99th percentile of negative-clip frames (a strict threshold).
