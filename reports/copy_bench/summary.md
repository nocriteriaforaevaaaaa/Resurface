# Copy-descriptor benchmark

Archive snapshot: `data/eval/keyframe_map.csv`; seed 13; boilerplate frames excluded.

## Evaluation clips (video level)

| Descriptor | Scores | R@1 | R@5 | R@1 incl. re-uploads | Caught with 0 false accusations | AUC |
|---|---|---|---|---|---|---|
| sscd | raw | 0.811 | 0.924 | 0.837 | 0.000 | 0.867 |
| sscd | norm | 0.840 | 0.926 | 0.848 | 0.687 | 0.891 |

## By split (raw scores): R@1 / caught with 0 false accusations

| Split | n | sscd |
|---|---|---|
| frozen_dev | 192 | 0.79 / 0.00 |
| frozen_test | 240 | 0.80 / 0.00 |
| legacy | 54 | 0.96 / 0.00 |

## Frozen set by edit (raw scores): R@1 / caught with 0 false accusations

| Edit | n | sscd |
|---|---|---|
| combine | 36 | 0.92 / 0.00 |
| crop_70 | 36 | 0.92 / 0.00 |
| grade | 36 | 0.94 / 0.00 |
| mirror | 36 | 0.97 / 0.00 |
| mirror_crop | 36 | 0.94 / 0.00 |
| pip_40 | 36 | 0.00 / 0.00 |
| pip_studio | 36 | 0.19 / 0.00 |
| recompress | 36 | 0.94 / 0.00 |
| screen_record | 36 | 0.92 / 0.00 |
| speed_125 | 36 | 0.94 / 0.00 |
| text_overlay | 36 | 0.89 / 0.00 |
| vertical_9x16 | 36 | 0.92 / 0.00 |

## By split (norm scores): R@1 / caught with 0 false accusations

| Split | n | sscd |
|---|---|---|
| frozen_dev | 192 | 0.80 / 0.61 |
| frozen_test | 240 | 0.83 / 0.69 |
| legacy | 54 | 1.00 / 0.93 |

## Frozen set by edit (norm scores): R@1 / caught with 0 false accusations

| Edit | n | sscd |
|---|---|---|
| combine | 36 | 1.00 / 0.97 |
| crop_70 | 36 | 0.94 / 0.67 |
| grade | 36 | 0.97 / 0.89 |
| mirror | 36 | 0.97 / 0.97 |
| mirror_crop | 36 | 0.97 / 0.89 |
| pip_40 | 36 | 0.00 / 0.00 |
| pip_studio | 36 | 0.22 / 0.00 |
| recompress | 36 | 0.97 / 0.97 |
| screen_record | 36 | 0.94 / 0.69 |
| speed_125 | 36 | 0.97 / 0.97 |
| text_overlay | 36 | 0.94 / 0.75 |
| vertical_9x16 | 36 | 0.92 / 0.11 |

## Synthetic edits (frame level): share of edited frames whose source video ranks first

| Edit | sscd |
|---|---|
| identity | 1.00 (1.00) |
| mirror | 1.00 (1.00) |
| crop_70 | 0.96 (0.94) |
| crop_50 | 0.89 (0.46) |
| mirror_crop_70 | 0.94 (0.94) |
| rotate_10 | 0.99 (0.99) |
| blur | 0.99 (0.99) |
| jpeg_q12 | 0.99 (0.97) |
| text_overlay | 0.98 (0.97) |
| pip_45 | 0.39 (0.00) |
| colour_grade | 1.00 (1.00) |
| grayscale | 1.00 (1.00) |
| letterbox_vertical | 0.98 (0.98) |
| screen_record | 0.99 (0.99) |
| cartoon | 0.83 (0.11) |

In brackets: also scoring above the 99th percentile of negative-clip frames (a strict threshold).
