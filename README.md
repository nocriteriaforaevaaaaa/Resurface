# Evidence-Grounded Detection of Old Videos Reposted as Recent News

Nepal-focused multimodal system that detects whether a news video circulating today has
already appeared in a three-year historical repository under a different (older) context,
and produces an evidence-backed decision: **old videoes reposted as recent**, **recent or
correctly contextualised**, or **insufficient evidence**.

## Check a public disaster video link

Start the local evidence service and open http://127.0.0.1:8096. Paste a public Facebook, TikTok, X (Twitter) or YouTube link. Known posts show the dated investigation and any independently matched frames. A new caption triggers a fresh comparison. Unknown links can return a provider preview or an abstention. The optional authorized upload remains available.

YouTube link checks accept downloads up to one hour and 512 MiB. For downloads longer than ten minutes, the archive search samples groups of frames across the timeline. A short insert between sampled sections can be missed.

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

## Nepal disaster map

Open `/map` in the Resurface web app to explore verified disaster events by district, event
type and year. The page loads `data/disaster_map_data/disaster_map_data.json`; its review
CSVs are not used by the page. To regenerate the JSON from the merged review workbook, run
this from `data/disaster_map_data/`:

```bash
python3 build_disaster_map_data.py candidate_videos_merged.xlsx <output_dir>
```

District boundaries are in `data/disaster_map_data/nepal_districts.geojson`, taken from
[UN OCHA’s Nepal Subnational Administrative Boundaries dataset](https://data.humdata.org/dataset/cod-ab-npl)
(COD-AB, 2024 boundaries, 77 districts; not the old 75-district scheme). The source is
Nepal’s Survey Department and the UN Resident Coordinator’s Office; the data is licensed
under [CC BY 3.0 IGO](https://creativecommons.org/licenses/by/3.0/igo/). The map matches
all 77 districts; it maps these data names to boundary names: Chitwan → Chitawan,
Dhanusha → Dhanusa, Kapilvastu → Kapilbastu, Nawalpur → Nawalparasi East,
Parasi → Nawalparasi West, and Tanahun → Tanahu.

The map includes count and main-event-type views, all-year, single-year, range and undated
filters, and district or province summaries. Province shapes are derived once when the map
loads by dissolving shared district edges from that same GeoJSON, grouped by the JSON
district-to-province field; no second boundary dataset is used. Province totals count each
event ID once per province, even when it touches multiple districts in that province.

Benchmark score caches (`reports/**/cache_*.pkl`) are regenerable; to skip re-embedding, fetch them:

```bash
rclone copy gdrive:EvidenceProject/eval/bench_caches reports
```

