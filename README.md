# Evidence-Grounded Detection of Old Videos Reposted as Recent News

Nepal-focused multimodal system that detects whether a news video circulating today has
already appeared in a three-year historical repository under a different (older) context,
and produces an evidence-backed decision: **old videoes reposted as recent**, **recent or
correctly contextualised**, or **insufficient evidence**.

## Check a public disaster video link

Start the local evidence service and open http://127.0.0.1:8096. Paste a public Facebook, TikTok or YouTube link. Known posts show the dated investigation and any independently matched frames. A new caption triggers a fresh comparison. Unknown links can return a provider preview or an abstention. The optional authorized upload remains available.

```bash
.venv/bin/python -m src.benchmark.catalog
.venv/bin/uvicorn src.api.main:app --host 127.0.0.1 --port 8096
```

The [dataset card](research/release/README.md) contains hydration, evaluation and export commands. See the [acquisition report](research/experiments/acquisition_report.md) and [measured results](research/RESULTS.md) for coverage and failure cases.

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

