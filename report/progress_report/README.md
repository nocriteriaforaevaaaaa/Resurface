# Major project progress report (LaTeX)

Overleaf-ready source of the progress report.

## Open in Overleaf
1. Zip this folder (`cd report/progress_report && zip -r ../report.zip main.tex references.bib chapters figures`).
2. In Overleaf, choose **New Project → Upload Project** and select the zip.
3. Under **Menu**, set the compiler to **pdfLaTeX** and the main document to `main.tex`.
4. Use **Share** to invite teammates as editors.

## Structure
- `main.tex` holds the package setup and the title page.
- `chapters/00_frontmatter.tex` holds the approval page, acknowledgements and abstract; the other files in `chapters/` hold one chapter each.
- `figures/` contains the TU logo and the charts. Regenerate the charts in the compact report style with `python scripts/make_dataset_figures.py --report` and `python scripts/make_result_figures.py --report`.
- `references.bib` holds the bibliography (IEEE style).
