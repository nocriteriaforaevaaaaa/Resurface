#!/usr/bin/env python
"""Preliminary-result figures for the progress report, drawn from the saved benchmark JSONs.

    python scripts/make_result_figures.py            # -> reports/result_figures/*.png|pdf
    python scripts/make_result_figures.py --report   # compact, caption-only PDFs for the LaTeX report
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
REPORT = "--report" in sys.argv
OUT = ROOT / ("report/progress_report/figures" if REPORT else "reports/result_figures")
REPORT_SIZE = {"10_descriptor_comparison": (4.6, 3.7), "11_per_edit_recall": (4.6, 4.4)}
ACCENT, MUTED, INK, INK2, GRID = "#2a78d6", "#c9c7bf", "#0b0b0b", "#52514e", "#e6e5e0"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
    "axes.spines.left": False, "axes.edgecolor": GRID, "xtick.color": INK2, "ytick.color": INK2,
    "xtick.major.size": 0, "ytick.major.size": 0, "figure.facecolor": "white", "savefig.facecolor": "white",
})

VARIANTS = [  # (label, report json, note)
    ("OpenCLIP ViT-B/32", "copy_bench/clip", "*"),
    ("DINOv2-B", "copy_bench/dinov2_b", "*"),
    ("SSCD (edge maps)", "copy_bench_structure/sscd_edges", ""),
    ("SSCD", "copy_bench/sscd", ""),
    ("SSCD + trained adapter", "copy_bench/sscd_adapt", ""),
    ("SSCD + region search", "copy_bench_regions/sscd", ""),
]


def load(path: str) -> dict:
    return json.loads((ROOT / "reports" / f"{path}.json").read_text())["clips"]["norm"]


def save(fig, name):
    if REPORT:  # caption-only: drop the headline, subtitle and source line
        if fig._suptitle is not None:
            fig._suptitle.remove()
            fig._suptitle = None
        for t in list(fig.texts):
            t.remove()
        fig.set_size_inches(*REPORT_SIZE[name])
        fig.tight_layout()
        fig.savefig(OUT / f"{name}.pdf")
        plt.close(fig)
        print("wrote", name)
        return
    fig.tight_layout(rect=(0, 0.03, 1, 0.93))
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=300)
    plt.close(fig)
    print("wrote", name)


def fig_descriptors():
    rows = [(lbl + note, load(p)) for lbl, p, note in VARIANTS]
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    y = range(len(rows))
    r1 = [r["R@1"] * 100 for _, r in rows]
    caught = [r["TPR@0FP"] * 100 for _, r in rows]
    best = max(range(len(rows)), key=lambda i: r1[i])
    ax.barh([i + 0.19 for i in y], r1, height=0.36, color=[ACCENT if i == best else "#86b6ef" for i in y], label="Recall@1")
    ax.barh([i - 0.19 for i in y], caught, height=0.36, color=[INK2 if i == best else MUTED for i in y],
            label="Caught with 0 false accusations")
    for i in y:
        ax.text(r1[i] + 1, i + 0.19, f"{r1[i]:.1f}%", va="center", fontsize=8.5, color=INK)
        ax.text(caught[i] + 1, i - 0.19, f"{caught[i]:.1f}%", va="center", fontsize=8.5, color=INK)
    ax.set_yticks(list(y), [lbl for lbl, _ in rows])
    ax.set_xticks([])
    ax.set_xlim(0, 112)
    ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=1 if REPORT else 2, fontsize=8.5)
    fig.suptitle("SSCD with region search finds the source first for 90.3% of edited clips",
                 x=0.01, ha="left", fontsize=12, fontweight="bold", color=INK)
    fig.text(0.01, 0.9, "Video-level copy retrieval on the frozen eval set (normalised scores)", color=INK2, fontsize=9)
    fig.text(0.01, 0.005, "* evaluated on 11 of the 14 edits (no cartoon, paint filter, pip_studio).  "
             "Source: reports/copy_bench*/", color=INK2, fontsize=7.5)
    save(fig, "10_descriptor_comparison")


def fig_per_edit():
    by = load("copy_bench_regions/sscd")["by_edit"]
    order = sorted(by, key=lambda e: by[e]["R@1"])
    fig, ax = plt.subplots(figsize=(8.5, 6.2))
    y = range(len(order))
    ax.barh([i + 0.19 for i in y], [by[e]["R@1"] * 100 for e in order], height=0.36, color=ACCENT, label="Recall@1")
    ax.barh([i - 0.19 for i in y], [by[e]["TPR@0FP"] * 100 for e in order], height=0.36, color=MUTED,
            label="Caught with 0 false accusations")
    for i, e in enumerate(order):
        ax.text(by[e]["R@1"] * 100 + 1, i + 0.19, f"{by[e]['R@1']*100:.0f}%", va="center", fontsize=8, color=INK)
        ax.text(by[e]["TPR@0FP"] * 100 + 1, i - 0.19, f"{by[e]['TPR@0FP']*100:.0f}%", va="center", fontsize=8, color=INK)
    ax.set_yticks(list(y), [e.replace("_", " ") for e in order], fontsize=9)
    if REPORT:
        ax.tick_params(axis="y", labelsize=8)
    ax.set_xticks([])
    ax.set_xlim(0, 112)
    ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=1 if REPORT else 2, fontsize=8.5)
    fig.suptitle("Picture-in-picture and restyling (cartoon, paint) remain the hardest edits",
                 x=0.01, ha="left", fontsize=12, fontweight="bold", color=INK)
    fig.text(0.01, 0.925, "SSCD + region search, per edit type (36 clips each, dev + test)", color=INK2, fontsize=9)
    fig.text(0.01, 0.005, "Source: reports/copy_bench_regions/sscd.json", color=INK2, fontsize=7.5)
    save(fig, "11_per_edit_recall")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    fig_descriptors()
    fig_per_edit()


if __name__ == "__main__":
    main()
