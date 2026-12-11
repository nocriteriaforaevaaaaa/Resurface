"""Render the paper's descriptive pilot figure using matplotlib and exported measurements."""

import csv
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path("research/experiments")


def read(name):
    with (root / name).open() as f:
        return list(csv.DictReader(f))


if __name__ == "__main__":
    a = read("acquisition_results.csv")
    r = [i for i in read("retrieval_results.csv") if i["gold_in_index"] == "True"]
    m = [i for i in read("modality_results.csv") if i["closed"] == "True"]
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.4), constrained_layout=True)

    def bars(ax, labels, success, total, title):
        ax.barh(
            labels,
            [s / n for s, n in zip(success, total)],
            color="#34736f",
            height=0.55,
        )
        for y, (s, n) in enumerate(zip(success, total)):
            ax.text(s / n + 0.025, y, f"{s}/{n}", va="center", fontsize=9)
        ax.set_xlim(0, 1.24)
        ax.set_xticks([0, 0.5, 1], ["0%", "50%", "100%"])
        ax.set_title(title, loc="left", fontsize=11, fontweight="bold")
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.invert_yaxis()

    platforms = ["Facebook", "TikTok", "YouTube"]
    bars(
        axes[0],
        platforms,
        [
            sum(i["platform"] == p and i["status"] == "preview_only" for i in a)
            for p in platforms
        ],
        [sum(i["platform"] == p for i in a) for p in platforms],
        "Public links returning an embed",
    )
    axes[0].set_xlabel("Share of tested links")
    bars(
        axes[1],
        ["SSCD", "SIFT", "Audio", "pHash"],
        [
            sum(x["sscd_rank"] == "1" for x in m),
            sum(x["rank"] == "1" for x in r),
            sum(x["audio_rank"] == "1" for x in m),
            sum(x["phash_rank"] == "1" for x in r),
        ],
        [len(m), len(r), len(m), len(r)],
        "Labeled reference ranked first",
    )
    axes[1].set_xlabel("Recall@1 on closed-gallery queries")
    fig.savefig(root / "pilot_figure.png", dpi=180)
