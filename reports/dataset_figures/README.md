# Dataset distribution figures

These figures were generated on 2026-12-05 from the live archive (Postgres), `data/candidate_videos_master_checked.xlsx`, `data/incident_groups_draft.csv` and `data/eval/frozen_v1/manifest.csv`. Each figure exists as a PNG (300 dpi) and a PDF; use the PDF in LaTeX.

To regenerate them:

```bash
python scripts/make_dataset_figures.py
```

| Figure | Shows |
| --- | --- |
| `01_videos_by_year_category` | Archive videos by publication year and disaster category |
| `02_category_videos_hours` | Videos and hours of footage per category |
| `03_duration_distribution` | Video length distribution |
| `04_incident_distribution` | Ten largest incidents, and incidents grouped by size |
| `05_sources_reliability` | Videos per source reliability tier, and channel concentration |
| `06_transcript_languages` | Transcript language: videos and words |
| `07_text_evidence_coverage` | Share of videos with speech and with on-screen text, per category |
| `08_curation_funnel` | 533 candidates → 285 approved, with the screening verdicts |
| `09_eval_set_split` | Frozen evaluation clips per edit type, dev vs test |

![Videos by year](01_videos_by_year_category.png)
![Category](02_category_videos_hours.png)
![Duration](03_duration_distribution.png)
![Incidents](04_incident_distribution.png)
![Sources](05_sources_reliability.png)
![Languages](06_transcript_languages.png)
![Text coverage](07_text_evidence_coverage.png)
![Curation](08_curation_funnel.png)
![Eval set](09_eval_set_split.png)
