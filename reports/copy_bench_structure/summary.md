# Copy-descriptor benchmark

Archive snapshot: `data/eval/keyframe_map.csv`; seed 13; boilerplate frames excluded.

## Evaluation clips (video level)

| Descriptor | Scores | R@1 | R@5 | R@1 incl. re-uploads | Caught with 0 false accusations | AUC |
|---|---|---|---|---|---|---|
| sscd_edges | raw | 0.720 | 0.796 | 0.731 | 0.000 | 0.731 |
| sscd_edges | norm | 0.756 | 0.819 | 0.758 | 0.048 | 0.781 |

## By split (raw scores): R@1 / caught with 0 false accusations

| Split | n | sscd_edges |
|---|---|---|
| frozen_dev | 224 | 0.71 / 0.00 |
| frozen_test | 280 | 0.73 / 0.00 |
| legacy | 54 | 0.72 / 0.00 |

## Frozen set by edit (raw scores): R@1 / caught with 0 false accusations

| Edit | n | sscd_edges |
|---|---|---|
| cartoon | 36 | 0.78 / 0.00 |
| combine | 36 | 0.94 / 0.00 |
| crop_70 | 36 | 0.86 / 0.00 |
| grade | 36 | 0.97 / 0.00 |
| mirror | 36 | 0.97 / 0.00 |
| mirror_crop | 36 | 0.94 / 0.00 |
| paint_filter | 36 | 0.42 / 0.00 |
| pip_40 | 36 | 0.00 / 0.00 |
| pip_studio | 36 | 0.00 / 0.00 |
| recompress | 36 | 0.97 / 0.00 |
| screen_record | 36 | 0.83 / 0.00 |
| speed_125 | 36 | 0.97 / 0.00 |
| text_overlay | 36 | 0.94 / 0.00 |
| vertical_9x16 | 36 | 0.47 / 0.00 |

## By split (norm scores): R@1 / caught with 0 false accusations

| Split | n | sscd_edges |
|---|---|---|
| frozen_dev | 224 | 0.71 / 0.08 |
| frozen_test | 280 | 0.75 / 0.02 |
| legacy | 54 | 0.96 / 0.07 |

## Frozen set by edit (norm scores): R@1 / caught with 0 false accusations

| Edit | n | sscd_edges |
|---|---|---|
| cartoon | 36 | 0.78 / 0.00 |
| combine | 36 | 1.00 / 0.17 |
| crop_70 | 36 | 0.86 / 0.00 |
| grade | 36 | 0.97 / 0.11 |
| mirror | 36 | 0.97 / 0.14 |
| mirror_crop | 36 | 0.92 / 0.00 |
| paint_filter | 36 | 0.53 / 0.00 |
| pip_40 | 36 | 0.00 / 0.00 |
| pip_studio | 36 | 0.00 / 0.00 |
| recompress | 36 | 0.97 / 0.11 |
| screen_record | 36 | 0.92 / 0.03 |
| speed_125 | 36 | 0.97 / 0.08 |
| text_overlay | 36 | 0.94 / 0.00 |
| vertical_9x16 | 36 | 0.44 / 0.00 |

## Synthetic edits (frame level): share of edited frames whose source video ranks first

| Edit | sscd_edges |
|---|---|
| identity | 1.00 (1.00) |
| mirror | 1.00 (1.00) |
| crop_70 | 0.82 (0.58) |
| crop_50 | 0.26 (0.02) |
| mirror_crop_70 | 0.82 (0.53) |
| rotate_10 | 0.97 (0.79) |
| blur | 0.43 (0.26) |
| jpeg_q12 | 0.98 (0.97) |
| text_overlay | 0.91 (0.75) |
| pip_45 | 0.01 (0.00) |
| colour_grade | 0.99 (0.99) |
| grayscale | 1.00 (1.00) |
| letterbox_vertical | 0.87 (0.62) |
| screen_record | 0.91 (0.79) |
| cartoon | 0.79 (0.44) |
| pencil_sketch | 0.30 (0.10) |
| paint_filter | 0.55 (0.26) |

In brackets: also scoring above the 99th percentile of negative-clip frames (a strict threshold).
