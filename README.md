# Evidence-Grounded Detection of Old Videos Reposted as Recent News

Nepal-focused multimodal system that detects whether a news video circulating today has
already appeared in a three-year historical repository under a different (older) context,
and produces an evidence-backed decision: **old videoes reposted as recent**, **recent or
correctly contextualised**, or **insufficient evidence**.

## Evaluation clips

The query clips used by `scripts/evaluate.py` are not stored in git (they are large media).
They live on the shared Drive; fetch them before running an evaluation:

```bash
rclone copy gdrive:EvidenceProject/eval/videos data/eval/videos
```

The CSVs in `data/eval/` (test sets and results) stay in git.

The frozen, incident-split evaluation set (`data/eval/frozen_v1/manifest.csv`, built by
`scripts/make_frozen_eval_set.py`) lists clips that are also kept on Drive:

```bash
rclone copy gdrive:EvidenceProject/eval/frozen_v1/videos data/eval/frozen_v1/videos
```

Benchmark score caches (`reports/**/cache_*.pkl`) are regenerable; to skip re-embedding, fetch them:

```bash
rclone copy gdrive:EvidenceProject/eval/bench_caches reports
```

