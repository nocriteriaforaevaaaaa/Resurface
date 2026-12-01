# Instructions for the LaTeX Progress Report Agent

Copy and send the following instruction to the LaTeX editor agent. Attach or grant it
access to `docs/PROGRESS_REPORT_CONTEXT.md` and `docs/PROJECT_CONTEXT.md`, and ideally
the specific evaluation artifacts listed in the context file.

---

## Task

Prepare a **formal project progress report** for Resurface using LaTeX. The report is
intended for an academic/project supervisor audience and should clearly communicate the
problem, work completed, current evidence, limitations, and next steps. It is a progress
report, not a final thesis, product brochure, or journal article.

Use the 1 December 2026 evidence snapshot in the context files. The current branch also
contains incident-grouping, index-recovery, AV1-redownload, read-only remote-index
fallback, copy-descriptor retrieval, audio-fingerprint corroboration, and geometric/
restyled-copy verification work. Describe these as implemented tooling unless an
operational run is explicitly evidenced.

## Required source material

Read these first:

1. `docs/PROGRESS_REPORT_CONTEXT.md` — primary evidence ledger, current aggregate data,
   evaluation results, caveats, and report framing.
2. `docs/PROJECT_CONTEXT.md` — architecture and end-to-end workflow overview.
3. The copy/geometric benchmark summaries identified in the progress context, when
   describing those experimental results.

When checking claims, consult the cited source files and artifacts referenced in the
progress context. In particular, keep the generated evaluation reports distinct from the
underlying scripts and do not silently reconcile their different scores.

## Required report structure

Include:

1. Title page with clearly marked placeholders for institution, department, author(s),
   supervisor, reporting period, and submission date where these details were not
   supplied.
2. Executive summary.
3. Project background, problem statement, aim, and objectives.
4. Scope and methodology.
5. System architecture and implemented workflow.
6. Progress by workstream, distinguishing implemented code from verified operation,
   including incident-grouping, repository/index maintenance, copy-specific retrieval,
   audio fingerprints, and geometric verification.
7. Dataset/review progress using only the aggregated workbook counts supplied; separate
   spreadsheet review status from the heuristic incident-group draft.
8. Preliminary evaluation results with metric denominators, dataset size, and limitations.
9. Risks, constraints, and documentation gaps.
10. Next steps and recommended milestones.
11. Conclusion.
12. References / project evidence list.

Use tables and diagrams only when they improve clarity. A simple architecture diagram is
welcome, but it must match the repository-described flow. Keep the report polished,
readable, and appropriately formal.

## Factual and citation requirements

- Treat `docs/PROGRESS_REPORT_CONTEXT.md` as an evidence guide, not permission to invent
  missing details.
- The stored incident-group CSV is heuristic: report its 285 rows/91 draft groups only
  with an explicit human-review caveat. Do not treat group membership or generated
  similarity pairs as confirmed incident labels or footage lineage.
- `repair_faiss_index.py`, `reindex_keyframes_only.py`, and `redownload_av1.py` are
  maintenance tools, not evidence that the shared database, media, or FAISS index has
  been repaired, reindexed, or fully populated. Read-only fallback to a local index may
  also use stale data; do not frame it as guaranteed synchronization.
- The manual `data/resurface_test_log (1).xlsx` records 13 exploratory cases with 7
  `Pass`, 4 `Partial`, and 2 `Fail` entries in its own result field. Its predicted labels
  are 12 `old_video_reposted_as_recent` and 1 `insufficient_evidence`; it has no
  standardized expected-class labels and no `recent_or_correctly_contextualised`
  predictions. If reported, describe it as a manually recorded stress log, not
  classification accuracy or a controlled benchmark. Do not include individual video
  names, edits, reasoning chains, or notes.
- Clearly distinguish **implemented**, **reported in stored artifacts**, and
  **operationally verified**. Do not state that the system is deployed, that the database
  or FAISS repository contains a particular number of videos, or that all approved rows
  are indexed; those facts were not verified.
- Report the 412/286/367/285/5 values only as current spreadsheet review statuses, not as
  imported or indexed corpus size.
- For performance results, identify the exact saved report/CSV, sample size, class
  counts, and that results were not reproduced during report preparation.
- Note that the 27-row holdout is disjoint from the 27-row test set but no holdout result
  report was found. Do not present test-set scores as holdout/generalization scores.
- Keep the ablation results (M6 81.5%, tied with M5 in that report) separate from the
  saved boilerplate comparison (74.1% and 85.2%). The two boilerplate result files each
  have 27 rows, but their cases did not match the current test split on expected label,
  video ID, and timestamp. Do not claim a controlled before/after improvement without
  reconciling the exact cases and configurations.
- Describe the adversarial results as preliminary small-sample stress tests (7-14 cases
  per scenario), not general robustness guarantees.
- Keep the copy-descriptor and geometric-verification benchmarks distinct from the
  three-way classification evaluation. The base SSCD descriptor report's normalized
  R@1/R@5 and zero-false-accusation threshold result apply only to its archived benchmark
  snapshot, not to production or API accuracy. Include the reported frozen split sizes
  and edit-specific caveats.
- The geometric benchmark is a selected frozen-development experiment with nonzero
  same-incident and other-incident impostor verification rates. Do not frame its
  DISK+LightGlue cartoon-restyle result as a reliable stand-alone verifier.
- Explain that landmark audio fingerprints are implemented as corroborating evidence
  alongside ASR transcript similarity. The audio index's availability/coverage and
  standalone benchmark performance/latency were not verified; do not quote numeric
  audio results.
- Treat all stored copy/geometric reports as reported artifacts, not reproduced results
  or evidence that optional indexes/models are currently available in the shared
  deployment.
- Preserve the meaning of `insufficient_evidence`: it is not proof that the video is
  new.
- Cite repository evidence in a consistent, auditable way. Do not invent academic
  references, authors, publication details, performance numbers, deployment facts, or
  project milestones. If a method reference cannot be verified from supplied sources,
  cite the implementation artifact instead or leave it out.
- Use visible `[TO CONFIRM]` placeholders for missing information, such as reporting
  period, author, supervisor, institution, deployment status, and current database /
  index totals. Do not guess.
- Do not include secrets, `.env` contents, personal reviewer details, raw video links, or
  individual spreadsheet records.

## LaTeX deliverables

Create:

- `docs/progress_report.tex` — complete source, self-contained except for referenced
  figures/bibliography files.
- `docs/progress_report.pdf` — compiled PDF if a LaTeX compiler is available.
- Any required `.bib` or figure files under `docs/`, with only verified references and
  source artifacts.

Use standard packages and avoid obscure dependencies. Compile the document and fix
LaTeX errors if a compiler is available. If compilation is unavailable, state that
explicitly and still provide the complete `.tex` source. Do not edit application code,
evaluation data, existing reports, or the two context files as part of this task.

Before handing off, provide a short checklist of deliverables, compile status, and every
`[TO CONFIRM]` item that still needs input from the project owner.

---
