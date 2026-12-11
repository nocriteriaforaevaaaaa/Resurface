#!/usr/bin/env python
"""Dataset distribution figures for the progress report.

Reads the live Postgres archive, the screening spreadsheet and the frozen eval manifest, and
writes PNG (300 dpi) + PDF figures to reports/dataset_figures/.

    python scripts/make_dataset_figures.py            # -> reports/dataset_figures/
    python scripts/make_dataset_figures.py --report   # compact, caption-only PDFs for the LaTeX report
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from sqlalchemy import text  # noqa: E402

from src.db.session import engine  # noqa: E402

REPORT = "--report" in sys.argv
OUT = ROOT / ("report/progress_report/figures" if REPORT else "reports/dataset_figures")
# Report mode drops the in-figure headline, subtitle and source line (the LaTeX caption carries them)
# and redraws each figure at a size meant for a half-width or full-width slot on an A4 page.
REPORT_SIZE = {
    "01_videos_by_year_category": (4.6, 3.0), "03_duration_distribution": (4.6, 3.0),
    "04_incident_distribution": (7.4, 2.7), "05_sources_reliability": (7.4, 2.25),
    "06_transcript_languages": (4.6, 2.8), "07_text_evidence_coverage": (4.6, 2.8),
}

# Validated reference palette (categorical slots 1-4 in fixed order) + neutral ink.
CAT = {"flood": "#2a78d6", "landslide": "#eb6834", "fire": "#1baf7a", "earthquake": "#eda100", "other": "#b4b2a9"}
ORDER = ["flood", "landslide", "fire", "earthquake", "other"]
ACCENT, MUTED = "#2a78d6", "#c9c7bf"
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e6e5e0", "#ffffff"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.spines.left": False, "axes.grid": False, "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE, "axes.titlelocation": "left", "axes.titlesize": 12.5, "axes.titleweight": "bold",
    "axes.titlecolor": INK, "axes.titlepad": 22, "xtick.major.size": 0, "ytick.major.size": 0,
})


def short_label(label: str, n: int = 40) -> str:
    """Incident label without the trailing '(date)' / ' / alt name' part, cut at a word boundary."""
    s = re.split(r" \(| / | - ", label)[0].strip()
    if len(s) <= n:
        return s
    return s[:n].rsplit(" ", 1)[0] + "…"


def words(s: str | None) -> int:
    return len(re.findall(r"\w+", s or ""))


def subtitle(ax, s: str) -> None:
    if REPORT:
        return
    ax.text(0, 1.02, s, transform=ax.transAxes, color=INK2, fontsize=9.5, va="bottom")


def source(fig, s: str) -> None:
    if REPORT:
        return
    fig.text(0.01, 0.005, f"Source: {s}", color=INK2, fontsize=7.5, va="bottom")


def save(fig, name: str) -> None:
    if REPORT:
        if name not in REPORT_SIZE:
            plt.close(fig)
            return
        if fig._suptitle is not None:
            fig._suptitle.remove()
            fig._suptitle = None
        for t in list(fig.texts):
            t.remove()
        for ax in fig.axes:  # headline titles are bold and left-aligned; panel titles stay
            if ax._left_title.get_fontweight() == "bold":
                ax._left_title.set_text("")
        fig.set_size_inches(*REPORT_SIZE[name])
        fig.tight_layout()
        fig.savefig(OUT / f"{name}.pdf")
        plt.close(fig)
        print("wrote", name)
        return
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=300)
    plt.close(fig)
    print("wrote", name)


def hbar_labels(ax, bars, fmt="{:,.0f}", pad=0.6):
    for b in bars:
        w = b.get_width()
        ax.text(w + pad, b.get_y() + b.get_height() / 2, fmt.format(w), va="center", color=INK, fontsize=9)


def load():
    with engine.connect() as c:
        v = pd.read_sql(text(
            "select v.video_id::text vid, v.source_url, v.publication_ts, v.event_category::text cat, "
            "v.duration_seconds::float dur, s.name src, s.reliability_tier tier "
            "from videos v join sources s using(source_id)"), c)
        t = pd.read_sql(text("select video_id::text vid, full_text, language from transcripts"), c)
        o = pd.read_sql(text("select video_id::text vid, cleaned_text from ocr_results"), c)
    t["words"] = t.full_text.map(words)
    o["words"] = o.cleaned_text.map(words)
    df = v.merge(t[["vid", "words", "language"]], on="vid", how="left")
    df = df.merge(o.groupby("vid").words.sum().rename("ocr_words"), on="vid", how="left").fillna({"ocr_words": 0})
    df["year"] = pd.to_datetime(df.publication_ts).dt.year
    return df


def fig_year_category(df):
    ct = pd.crosstab(df.year, df.cat).reindex(columns=ORDER, fill_value=0)
    fig, ax = plt.subplots(figsize=(8, 4.6))
    bottom = pd.Series(0, index=ct.index)
    for c in ORDER:
        ax.bar(ct.index.astype(str), ct[c], bottom=bottom, color=CAT[c], width=0.62,
               edgecolor=SURFACE, linewidth=1.2, label=f"{c} ({ct[c].sum()})")
        bottom += ct[c]
    for x, tot in zip(ct.index.astype(str), bottom):
        ax.text(x, tot + 2, str(tot), ha="center", color=INK, fontweight="bold")
    ax.set_yticks([])
    ax.set_ylim(0, bottom.max() * (1.3 if REPORT else 1.12))
    ax.set_title(f"{bottom.iloc[-1]} of {len(df)} archive videos were published in 2026, mostly floods")
    subtitle(ax, "Archive videos by publication year and disaster category")
    ax.legend(frameon=False, ncol=3 if REPORT else 5, loc="upper left", bbox_to_anchor=(0, 0.99), fontsize=9, handlelength=1, columnspacing=1.2)
    source(fig, "Resurface archive (Postgres videos table), 285 videos")
    save(fig, "01_videos_by_year_category")


def fig_category(df):
    g = df.groupby("cat").agg(n=("vid", "size"), hours=("dur", lambda x: x.sum() / 3600)).reindex(ORDER[::-1])
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.4), sharey=True)
    for ax, col, title, fmt in [(axes[0], "n", "Videos", "{:,.0f}"), (axes[1], "hours", "Hours of footage", "{:.1f}")]:
        bars = ax.barh(g.index, g[col], color=[CAT[c] for c in g.index], height=0.6)
        hbar_labels(ax, bars, fmt, pad=g[col].max() * 0.015)
        ax.set_xticks([])
        ax.set_xlim(0, g[col].max() * 1.18)
        ax.set_title(title, fontsize=10.5, pad=6, color=INK2, fontweight="normal")
    fig.suptitle(f"Floods make up {g.loc['flood','n']/len(df):.0%} of videos and {g.loc['flood','hours']/g.hours.sum():.0%} of footage",
                 x=0.01, ha="left", fontsize=12.5, fontweight="bold", color=INK)
    source(fig, f"Resurface archive, {len(df)} videos, {g.hours.sum():.1f} h")
    save(fig, "02_category_videos_hours")


def fig_duration(df):
    bins = [0, 30, 60, 120, 300, 600, 1200, 1e9]
    labels = ["<30 s", "30–60 s", "1–2 min", "2–5 min", "5–10 min", "10–20 min", ">20 min"]
    counts = pd.cut(df.dur, bins, labels=labels, right=False).value_counts().reindex(labels)
    under5 = counts.iloc[:4].sum()
    fig, ax = plt.subplots(figsize=(8, 4))
    bars = ax.bar(labels, counts, color=[ACCENT] * 4 + [MUTED] * 3, width=0.66)
    if REPORT:
        ax.tick_params(axis="x", labelsize=8.5, labelrotation=30)
    for b in bars:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.2, int(b.get_height()), ha="center", color=INK, fontweight="bold")
    ax.set_yticks([])
    med = df.dur.median()
    ax.set_title(f"Most videos are short: median {int(med // 60)} min {int(med % 60)} s")
    subtitle(ax, f"Videos by length · {under5} of {len(df)} ({under5/len(df):.0%}) under 5 minutes · "
                 f"total {df.dur.sum()/3600:.1f} h, range {df.dur.min():.0f} s – {df.dur.max()/60:.0f} min")
    source(fig, "Postgres videos.duration_seconds")
    save(fig, "03_duration_distribution")


def fig_incidents(df):
    inc = pd.read_csv(ROOT / "data" / "incident_groups_draft.csv")
    m = df.merge(inc[["video_url", "incident_id", "incident_label"]], left_on="source_url", right_on="video_url", how="left")
    sizes = m.incident_id.value_counts()
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), gridspec_kw={"width_ratios": [1.6, 1]})
    top = m.groupby("incident_id").agg(n=("vid", "size"), label=("incident_label", "first")).sort_values("n").tail(10)
    short = [f"{i}  {short_label(lbl)}" for i, lbl in zip(top.index, top.label)]
    bars = axes[0].barh(short, top.n, color=[ACCENT if n == top.n.max() else MUTED for n in top.n], height=0.62)
    hbar_labels(axes[0], bars, pad=0.5)
    axes[0].set_xticks([])
    axes[0].tick_params(axis="y", labelsize=8.5)
    axes[0].set_title("Ten largest incidents (videos)", fontsize=10.5, pad=6, color=INK2, fontweight="normal")
    buckets = pd.cut(sizes, [0, 1, 2, 4, 9, 1000], labels=["1", "2", "3–4", "5–9", "10+"]).value_counts().reindex(["1", "2", "3–4", "5–9", "10+"])
    b2 = axes[1].bar(buckets.index, buckets.values, color=MUTED, width=0.62)
    for b in b2:
        axes[1].text(b.get_x() + b.get_width() / 2, b.get_height() + 0.6, int(b.get_height()), ha="center", color=INK)
    axes[1].set_yticks([])
    axes[1].set_xlabel("videos per incident")
    axes[1].set_title("Incidents by size", fontsize=10.5, pad=6, color=INK2, fontweight="normal")
    fig.suptitle(f"{len(sizes)} incidents; one ({sizes.index[0]}) holds {sizes.iloc[0]} videos, {(sizes == 1).sum()} hold just one",
                 x=0.01, ha="left", fontsize=12.5, fontweight="bold", color=INK)
    source(fig, f"data/incident_groups_draft.csv joined to archive ({m.incident_id.notna().sum()} of {len(df)} videos mapped)")
    save(fig, "04_incident_distribution")


def fig_sources(df):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
    tiers = df.groupby("tier").agg(videos=("vid", "size"), channels=("src", "nunique"))
    blues = ["#184f95", "#256abf", "#3987e5", "#6da7ec", "#9ec5f4"]
    bars = axes[0].bar([f"Tier {t}" for t in tiers.index], tiers.videos, color=blues, width=0.62)
    for b, ch in zip(bars, tiers.channels):
        axes[0].text(b.get_x() + b.get_width() / 2, b.get_height() + 1, f"{int(b.get_height())}", ha="center", color=INK, fontweight="bold")
        axes[0].text(b.get_x() + b.get_width() / 2, 3, f"{ch} ch.", ha="center", color=SURFACE, fontsize=8)
    axes[0].set_yticks([])
    axes[0].set_title("Videos by source reliability tier (1 = most trusted)", fontsize=10, pad=6, color=INK2, fontweight="normal")
    per = df.src.value_counts()
    buckets = pd.cut(per, [0, 1, 2, 4, 100], labels=["1 video", "2 videos", "3–4", "5+"]).value_counts().reindex(["1 video", "2 videos", "3–4", "5+"])
    b2 = axes[1].bar(buckets.index, buckets.values, color=MUTED, width=0.62)
    for b in b2:
        axes[1].text(b.get_x() + b.get_width() / 2, b.get_height() + 2, int(b.get_height()), ha="center", color=INK)
    axes[1].set_yticks([])
    axes[1].set_title("Channels by number of videos contributed", fontsize=10, pad=6, color=INK2, fontweight="normal")
    fig.suptitle(f"{per.size} channels; {(per == 1).sum()} contribute a single video", x=0.01, ha="left",
                 fontsize=12.5, fontweight="bold", color=INK)
    source(fig, "Postgres sources.reliability_tier")
    save(fig, "05_sources_reliability")


def fig_language(df):
    lang_names = {"ne": "Nepali", "en": "English", "hi": "Hindi"}
    lang = df.language.fillna("none")
    group = lang.map(lambda l: lang_names.get(l, "No speech" if l == "none" else "Misdetected / other"))
    group = group.where(df.words > 0, "No speech")
    g = df.assign(g=group).groupby("g").agg(videos=("vid", "size"), words=("words", "sum"))
    order = ["Nepali", "English", "Hindi", "Misdetected / other", "No speech"]
    g = g.reindex(order).fillna(0)
    colors = ["#2a78d6", "#eb6834", "#1baf7a", "#b4b2a9", "#e6e5e0"]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
    for ax, col, title in [(axes[0], "videos", "Videos"), (axes[1], "words", "Transcript words")]:
        bars = ax.barh(order[::-1], g[col][::-1], color=colors[::-1], height=0.6)
        hbar_labels(ax, bars, pad=g[col].max() * 0.015)
        ax.set_xticks([])
        ax.set_xlim(0, g[col].max() * 1.2)
        ax.set_title(title, fontsize=10.5, pad=6, color=INK2, fontweight="normal")
    speech = int((df.words > 0).sum())
    fig.suptitle(f"{speech} of {len(df)} videos contain speech; Nepali holds {g.loc['Nepali','words']/g.words.sum():.0%} of {int(g.words.sum()):,} words",
                 x=0.01, ha="left", fontsize=12.5, fontweight="bold", color=INK)
    source(fig, "Whisper-small transcripts (Postgres transcripts); language = Whisper's detected language")
    save(fig, "06_transcript_languages")


def fig_text_coverage(df):
    g = df.groupby("cat").agg(speech=("words", lambda x: (x > 0).mean()), ocr=("ocr_words", lambda x: (x > 0).mean())).reindex(ORDER[:4])
    fig, ax = plt.subplots(figsize=(8, 3.8))
    x = range(len(g))
    b1 = ax.bar([i - 0.18 for i in x], g.speech * 100, width=0.34, color=ACCENT, label="has speech (ASR)")
    b2 = ax.bar([i + 0.18 for i in x], g.ocr * 100, width=0.34, color=MUTED, label="has on-screen text (OCR)")
    for b in list(b1) + list(b2):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.5, f"{b.get_height():.0f}%", ha="center", color=INK, fontsize=9)
    ax.set_xticks(list(x), g.index)
    ax.set_yticks([])
    ax.set_ylim(0, 112)
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(0, 0.99), ncol=2, fontsize=9)
    ax.set_title("Fire and earthquake footage is often silent: under half has speech")
    subtitle(ax, f"Share of videos with text evidence · overall speech {(df.words > 0).mean():.0%}, OCR {(df.ocr_words > 0).mean():.0%}")
    source(fig, "Whisper transcripts and EasyOCR results per video")
    save(fig, "07_text_evidence_coverage")


def fig_curation():
    m = pd.read_excel(ROOT / "data" / "candidate_videos_master_checked.xlsx")
    verdict = m.agent_verdict.value_counts()
    with engine.connect() as c:
        kept = int(c.execute(text("select count(*) from videos")).scalar())
    fig, ax = plt.subplots(figsize=(8, 3.4))
    stages = [("Candidates found", len(m), MUTED), ("Approved & indexed", kept, ACCENT)]
    ax.barh([s[0] for s in stages][::-1], [s[1] for s in stages][::-1], color=[s[2] for s in stages][::-1], height=0.55)
    for i, (_, n, _) in enumerate(stages[::-1]):
        ax.text(n + 6, i, f"{n}", va="center", color=INK, fontweight="bold")
    ax.set_xticks([])
    ax.set_xlim(0, len(m) * 1.55)
    txt = "Automated screening verdicts\n" + "\n".join(f"{k.replace('_', ' ')}: {v}" for k, v in verdict.items())
    ax.text(len(m) * 1.12, 1, txt, va="center", color=INK2, fontsize=8.5, linespacing=1.5)
    fig.suptitle(f"{kept} of {len(m)} candidate videos ({kept/len(m):.0%}) were approved and indexed",
                 x=0.01, ha="left", fontsize=12.5, fontweight="bold", color=INK)
    fig.text(0.01, 0.87, "Automated frame screening, then human review by 3 reviewers in 2 rounds", color=INK2, fontsize=9.5)
    source(fig, "data/candidate_videos_master_checked.xlsx, Postgres videos")
    save(fig, "08_curation_funnel")


def fig_eval():
    man = pd.read_csv(ROOT / "data" / "eval" / "frozen_v1" / "manifest.csv")
    ct = pd.crosstab(man.edit, man.split)
    order = ["recompress", "screen_record", "crop_70", "mirror", "mirror_crop", "vertical_9x16", "text_overlay",
             "pip_40", "pip_studio", "speed_125", "combine", "grade", "cartoon", "paint_filter", "negative"]
    ct = ct.reindex(order).fillna(0)
    fig, ax = plt.subplots(figsize=(9, 4))
    x = range(len(ct))
    ax.bar([i - 0.2 for i in x], ct["dev"], width=0.38, color=MUTED, label=f"dev ({int(ct['dev'].sum())} clips, {man[man.split=='dev'].incident_id.nunique()} incidents)")
    ax.bar([i + 0.2 for i in x], ct["test"], width=0.38, color=ACCENT, label=f"test ({int(ct['test'].sum())} clips, {man[man.split=='test'].incident_id.nunique()} incidents)")
    ax.set_xticks(list(x), [e.replace("_", " ") for e in ct.index], rotation=40, ha="right", fontsize=8.5)
    ax.set_yticks([0, 10, 20])
    ax.yaxis.grid(True, color=GRID)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(0, 0.99), ncol=2, fontsize=9)
    ax.set_ylim(0, 27)
    ax.set_title(f"Frozen eval set: {len(man)} clips, balanced across 14 edits, split by incident")
    subtitle(ax, "Clips per edit type and split (no incident appears in both splits)")
    source(fig, "data/eval/frozen_v1/manifest.csv")
    save(fig, "09_eval_set_split")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    df = load()
    fig_year_category(df)
    fig_category(df)
    fig_duration(df)
    fig_incidents(df)
    fig_sources(df)
    fig_language(df)
    fig_text_coverage(df)
    fig_curation()
    fig_eval()


if __name__ == "__main__":
    main()
