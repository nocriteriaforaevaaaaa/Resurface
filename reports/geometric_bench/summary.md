# Geometric verification benchmark (frozen dev split)

Verified rate. truth should be high; same_incident / other_incident are impostors (must be 0).

## truth

| Edit | sift | sift+mask | disk_lightglue+mask |
|---|---|---|---|
| recompress | 1.00 (n=16) | 1.00 (n=16) | 1.00 (n=16) |
| crop_70 | 1.00 (n=16) | 1.00 (n=16) | 1.00 (n=16) |
| text_overlay | 1.00 (n=16) | 1.00 (n=16) | 1.00 (n=16) |
| screen_record | 1.00 (n=16) | 1.00 (n=16) | 1.00 (n=16) |
| pip_studio | 0.75 (n=16) | 0.69 (n=16) | 0.75 (n=16) |
| cartoon | 0.00 (n=16) | 0.00 (n=16) | 0.88 (n=16) |

## same_incident

| Edit | sift | sift+mask | disk_lightglue+mask |
|---|---|---|---|
| recompress | 0.29 (n=7) | 0.29 (n=7) | 0.29 (n=7) |
| crop_70 | 0.29 (n=7) | 0.29 (n=7) | 0.29 (n=7) |
| text_overlay | 0.29 (n=7) | 0.29 (n=7) | 0.29 (n=7) |
| screen_record | 0.29 (n=7) | 0.29 (n=7) | 0.29 (n=7) |
| pip_studio | 0.29 (n=7) | 0.29 (n=7) | 0.29 (n=7) |
| cartoon | 0.00 (n=7) | 0.00 (n=7) | 0.29 (n=7) |

## other_incident

| Edit | sift | sift+mask | disk_lightglue+mask |
|---|---|---|---|
| recompress | 0.25 (n=16) | 0.25 (n=16) | 0.25 (n=16) |
| crop_70 | 0.19 (n=16) | 0.19 (n=16) | 0.25 (n=16) |
| text_overlay | 0.31 (n=16) | 0.25 (n=16) | 0.25 (n=16) |
| screen_record | 0.31 (n=16) | 0.25 (n=16) | 0.25 (n=16) |
| pip_studio | 0.19 (n=16) | 0.19 (n=16) | 0.38 (n=16) |
| cartoon | 0.00 (n=16) | 0.00 (n=16) | 0.00 (n=16) |

## Mean seconds per candidate check

- sift: 9.4 s
- sift+mask: 0.6 s
- disk_lightglue+mask: 8.6 s
