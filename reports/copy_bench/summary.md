# Copy-descriptor benchmark

Archive snapshot: `data/eval/keyframe_map.csv`; seed 13; boilerplate frames excluded.

## Evaluation clips (video level)

| Descriptor | Scores | R@1 | R@5 | R@1 incl. re-uploads | Caught with 0 false accusations | AUC |
|---|---|---|---|---|---|---|
| sscd_adapt | raw | 0.835 | 0.932 | 0.855 | 0.000 | 0.873 |
| sscd_adapt | norm | 0.849 | 0.923 | 0.858 | 0.513 | 0.881 |

## By split (raw scores): R@1 / caught with 0 false accusations

| Split | n | sscd_adapt |
|---|---|---|
| frozen_dev | 224 | 0.80 / 0.00 |
| frozen_test | 280 | 0.84 / 0.00 |
| legacy | 54 | 0.96 / 0.00 |

## Frozen set by edit (raw scores): R@1 / caught with 0 false accusations

| Edit | n | sscd_adapt |
|---|---|---|
| cartoon | 36 | 0.94 / 0.00 |
| combine | 36 | 0.92 / 0.00 |
| crop_70 | 36 | 0.92 / 0.00 |
| grade | 36 | 0.97 / 0.00 |
| mirror | 36 | 0.97 / 0.00 |
| mirror_crop | 36 | 0.94 / 0.00 |
| paint_filter | 36 | 0.92 / 0.00 |
| pip_40 | 36 | 0.00 / 0.00 |
| pip_studio | 36 | 0.22 / 0.00 |
| recompress | 36 | 0.97 / 0.00 |
| screen_record | 36 | 0.94 / 0.00 |
| speed_125 | 36 | 0.97 / 0.00 |
| text_overlay | 36 | 0.89 / 0.00 |
| vertical_9x16 | 36 | 0.92 / 0.00 |

## By split (norm scores): R@1 / caught with 0 false accusations

| Split | n | sscd_adapt |
|---|---|---|
| frozen_dev | 224 | 0.82 / 0.46 |
| frozen_test | 280 | 0.85 / 0.50 |
| legacy | 54 | 0.96 / 0.80 |

## Frozen set by edit (norm scores): R@1 / caught with 0 false accusations

| Edit | n | sscd_adapt |
|---|---|---|
| cartoon | 36 | 0.94 / 0.00 |
| combine | 36 | 1.00 / 1.00 |
| crop_70 | 36 | 0.94 / 0.50 |
| grade | 36 | 0.97 / 0.56 |
| mirror | 36 | 0.97 / 0.89 |
| mirror_crop | 36 | 0.97 / 0.69 |
| paint_filter | 36 | 0.89 / 0.03 |
| pip_40 | 36 | 0.00 / 0.00 |
| pip_studio | 36 | 0.19 / 0.00 |
| recompress | 36 | 0.97 / 0.86 |
| screen_record | 36 | 0.94 / 0.53 |
| speed_125 | 36 | 0.97 / 0.92 |
| text_overlay | 36 | 0.97 / 0.67 |
| vertical_9x16 | 36 | 0.97 / 0.11 |

## Synthetic edits (frame level): share of edited frames whose source video ranks first

| Edit | sscd_adapt |
|---|---|
| identity | 1.00 (1.00) |
| mirror | 1.00 (1.00) |
| crop_70 | 0.96 (0.95) |
| crop_50 | 0.89 (0.45) |
| mirror_crop_70 | 0.94 (0.93) |
| rotate_10 | 0.99 (0.99) |
| blur | 1.00 (1.00) |
| jpeg_q12 | 0.99 (0.97) |
| text_overlay | 0.98 (0.97) |
| pip_45 | 0.40 (0.00) |
| colour_grade | 1.00 (1.00) |
| grayscale | 1.00 (1.00) |
| letterbox_vertical | 0.98 (0.97) |
| screen_record | 0.99 (0.99) |
| cartoon | 0.96 (0.53) |
| pencil_sketch | 0.64 (0.19) |
| paint_filter | 0.94 (0.53) |

In brackets: also scoring above the 99th percentile of negative-clip frames (a strict threshold).
