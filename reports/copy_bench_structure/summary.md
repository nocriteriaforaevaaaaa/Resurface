# Copy-descriptor benchmark

Archive snapshot: `data/eval/keyframe_map.csv`; seed 13; boilerplate frames excluded.

## Evaluation clips (video level)

| Descriptor | Scores | R@1 | R@5 | R@1 incl. re-uploads | Caught with 0 false accusations | AUC |
|---|---|---|---|---|---|---|

## Synthetic edits (frame level): share of edited frames whose source video ranks first

| Edit | sscd | sscd_edges |
|---|---|---|
| identity | 1.00 (1.00) | 1.00 (1.00) |
| mirror | 1.00 (1.00) | 1.00 (1.00) |
| crop_70 | 0.96 (0.94) | 0.82 (0.58) |
| crop_50 | 0.89 (0.49) | 0.26 (0.02) |
| mirror_crop_70 | 0.94 (0.94) | 0.82 (0.53) |
| rotate_10 | 0.99 (0.99) | 0.97 (0.79) |
| blur | 0.99 (0.99) | 0.43 (0.26) |
| jpeg_q12 | 0.99 (0.97) | 0.98 (0.97) |
| text_overlay | 0.98 (0.97) | 0.91 (0.75) |
| pip_45 | 0.43 (0.00) | 0.01 (0.00) |
| colour_grade | 1.00 (1.00) | 0.99 (0.99) |
| grayscale | 1.00 (1.00) | 1.00 (1.00) |
| letterbox_vertical | 0.98 (0.98) | 0.87 (0.62) |
| screen_record | 0.99 (0.99) | 0.91 (0.79) |
| cartoon | 0.83 (0.12) | 0.79 (0.44) |
| pencil_sketch | 0.12 (0.00) | 0.30 (0.10) |
| paint_filter | 0.85 (0.24) | 0.55 (0.26) |

In brackets: also scoring above the 99th percentile of negative-clip frames (a strict threshold).
