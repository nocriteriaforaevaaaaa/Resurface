"""Regenerate acquisition, dataset and model results from measured receipts."""

import csv
import json
import platform
import statistics
import subprocess
from collections import Counter
from contextlib import closing
from importlib.metadata import version
from pathlib import Path
from src.benchmark.catalog import PRIVATE, connect, read_csv

OUT = Path("research/experiments")


def main():
    requests = read_csv(OUT / "acquisition_results.csv")
    cases = [
        json.loads(l)
        for l in Path("research/release/claims.jsonl").read_text().splitlines()
    ]
    cap = {x[k] for x in cases for k in ("query_capture", "reference_capture") if x[k]}
    docs = json.loads((OUT / "publisher_discovery.json").read_text())
    receipts = [
        json.loads(l)
        for l in (PRIVATE / "media_attempts.jsonl").read_text().splitlines()
    ]
    with (OUT / "publisher_transfers.csv").open("w", newline="") as f:
        fields = ("url", "checked_at", "status", "elapsed_seconds", "bytes", "error")
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(receipts)
    overlap = []
    with closing(connect()) as db:
        for item in requests:
            obs = db.execute(
                "SELECT media_status FROM assets WHERE source_url=?", (item["url"],)
            ).fetchone()
            overlap.append(
                dict(
                    platform=item["platform"],
                    url=item["url"],
                    preview=item["status"],
                    local_media=obs[0] if obs else "not_in_catalog",
                )
            )
    with (OUT / "acquisition_overlap.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=overlap[0])
        writer.writeheader()
        writer.writerows(overlap)
    timing = Counter(r["status"] for r in receipts)
    frozen = read_csv(OUT / "extractor_routing.csv")
    report = [
        "# Acquisition pilot · 10–11 December 2026",
        f"The purposive sample contains {len(requests)} distinct supported post URLs. It combines fact-check-linked items, reference posts and a limited set of pre-existing archive records. Facebook and YouTube reached the requested 30. The frozen source manifest yielded fewer TikTok links. A post can remain available even when a preview fails.",
        "",
    ]
    for name in ("Facebook", "TikTok", "YouTube"):
        items = [r for r in requests if r["platform"] == name]
        counts = Counter(r["status"] for r in items)
        titles = sum(r["title_available"] == "True" for r in items)
        med = statistics.median(float(r["seconds"]) for r in items)
        report.append(
            f"- **{name}** — {counts['preview_only']}/{len(items)} provider responses supplied an embed ({counts['preview_only'] / len(items):.1%}); {titles} supplied a nonempty title. Median request time was {med:.2f} seconds. Response categories: {dict(counts)}."
        )
    report.extend(
        [
            "",
            "Every preview attempt produced zero playable files and zero original timestamps. A title is not a verified verbatim caption. The preserved data do not measure exact-caption accuracy or confirmed deletion. No user credentials or signed media URLs were used.",
            "",
            f"Offline dispatch using yt-dlp {frozen[0]['yt_dlp_version']} selected a dedicated extractor on {sum(bool(r['matched_extractors']) for r in frozen)}/{len(frozen)} URLs. Facebook share links account for the unmatched forms in this sample. This test performed no platform downloads. A separate live simulation on the Guwahati Times publisher MP4 returned `generic mp4`. Run `.venv/bin/yt-dlp --ignore-config --simulate --no-playlist --socket-timeout 10 --retries 0 --print '%(extractor)s %(ext)s' https://nepalfactcheck.org/wp-content/uploads/2026/05/The-Guwahati-Times.mp4` to repeat it.",
            "",
            f"Publisher discovery selected {len(docs)} article URLs. {sum(r['status'] == 'article_read' for r in docs)} article pages were read, {sum(bool(r['mp4']) for r in docs)} listed MP4s and {len({u for r in docs for u in r['mp4']})} distinct MP4 links were identified. After reading the surrounding text, {len(cap)} publisher captures were explicitly assigned a role in this dataset. Four had already been recovered in the earlier disaster pilot. Of the {len(receipts)} subsequent transfer attempts, {timing['playable']} completed a full video-stream decode and {timing['failed']} failed. Attempts include retries. See publisher_transfers.csv for elapsed time and transport error; the pre-existing four have no comparable attempt history.",
            "",
            "Production selection: use a documented publisher recording or an authorized private import for pixels, the official preview for an unseen link, and an attributed review when evidence for the exact post exists. The Guwahati reference timed out on one route but decoded after an HTTPS request through the publisher’s other public CDN address. Do not classify transport timeouts as deleted posts. First-party hydration success in this curated subset does not estimate platform-wide download success.",
            "",
            "Reproduction commands, public preview replay and institution-specific access details are in the [dataset card](../release/README.md) and [acquisition methods](../DATA_ACQUISITION_METHODS.md). The raw route results preserve URL, time, client version, response status and each measured field.",
        ]
    )
    report.append(
        "\nWithin the same frozen URL sample, "
        + str(sum(r["local_media"] == "playable" for r in overlap))
        + " links mapped to a separately decoded publisher recording, and "
        + str(sum(r["local_media"] == "archive_decoded" for r in overlap))
        + " to a decoded legacy archive asset. See acquisition_overlap.csv for the per-link join."
    )
    (OUT / "acquisition_report.md").write_text("\n".join(report) + "\n")
    versions = {
        name: version(name)
        for name in [
            "yt-dlp",
            "requests",
            "torch",
            "numpy",
            "faiss-cpu",
            "nepali-datetime",
            "scikit-learn",
            "easyocr",
            "openai-whisper",
        ]
    }
    versions.update(
        python=platform.python_version(),
        curl=subprocess.check_output(["curl", "--version"], text=True).splitlines()[0],
        ffmpeg=subprocess.check_output(["ffmpeg", "-version"], text=True).splitlines()[
            0
        ],
    )
    (OUT / "environment.json").write_text(json.dumps(versions, indent=2) + "\n")
    gallery = []
    from src.benchmark.matching import active_references

    with closing(connect()) as db:
        for r in active_references(db):
            gallery.append(
                {
                    k: r[k]
                    for k in ("id", "source_url", "source_dataset", "publication_date")
                }
            )
        dates = db.execute(
            "SELECT COUNT(*) FROM posts WHERE original_post_date IS NOT NULL"
        ).fetchone()[0]
        unique = db.execute(
            "SELECT COUNT(DISTINCT sha256) FROM assets WHERE local_path IS NOT NULL AND id IN (SELECT id FROM reference_assets UNION SELECT asset_id FROM posts)"
        ).fetchone()[0]
    (OUT / "gallery.json").write_text(json.dumps(gallery, indent=2) + "\n")
    counts = json.loads((OUT / "dataset_counts.json").read_text())
    retrieval = json.loads((OUT / "retrieval_summary.json").read_text())
    visual = read_csv(OUT / "retrieval_results.csv")
    modes = read_csv(OUT / "modality_results.csv")
    closed = [r for r in modes if r["closed"] == "True"]
    blind = json.loads((OUT / "verification_metrics.json").read_text())["test"]
    abl = json.loads((OUT / "no_retrieval_ablation.json").read_text())
    stress = read_csv(OUT / "robustness.csv")
    sources = len({r["investigation"] for r in cases})
    platform_counts = ", ".join(f"{n} {k}" for k, n in counts["platform"].items())
    disaster_counts = ", ".join(
        f"{n} {k.replace(chr(95), chr(32))}" for k, n in counts["disaster_type"].items()
    )
    result = f"""# Results · December 2026 pilot

**Collection.** {counts["claims"]} distinct post–claim records from {sources} published investigations, with {counts["pool"]["A"]} misleading and {counts["pool"]["B"]} supported. The platform counts are {platform_counts}. Disaster counts are {disaster_counts}. Original posting dates are recorded for {dates} posts. The covered chronology includes historical evidence and historical queries outside the proposal’s three-year reference window. {counts["human_double_reviewed"]} cases have independent double annotation.

**What is playable.** {counts["media_status"]["playable"]} of the query posts have playable preserved media, {counts["media_status"]["documented"]} are documentation-only here. The local collection contains {counts["unique_publisher_recordings"]} unique fully decoded publisher files and {counts["documented_pairs_with_distinct_playable_assets"]} cases have a distinct playable query and its documented reference. Pool C has {counts["reference_records"]} source records, with {counts["reference_media"]["archive_decoded"]} fully decoded legacy files and {counts["reference_media"]["playable"]} fully decoded case references. There are {unique} distinct decoded files across all roles. Repeated roles must not be added together. [Counts](experiments/dataset_counts.json)

**Retrieval.** Of {retrieval["queries"]} playable misleading queries tested, {len(closed)} had their labeled target in the {retrieval["references"]}-reference gallery, spanning {retrieval["distinct_closed_families"]} target families. SIFT Recall@1/5/10 was {retrieval["metrics"]["sift"]["recall@1"]:.2f}/{retrieval["metrics"]["sift"]["recall@5"]:.2f}/{retrieval["metrics"]["sift"]["recall@10"]:.2f}, MRR {retrieval["metrics"]["sift"]["mrr"]:.3f}. pHash produced {retrieval["metrics"]["phash"]["recall@1"]:.2f}/{retrieval["metrics"]["phash"]["recall@5"]:.2f}/{retrieval["metrics"]["phash"]["recall@10"]:.2f}, MRR {retrieval["metrics"]["phash"]["mrr"]:.3f}. With one labeled target, AP equals reciprocal rank per query. Median per-query sparse matching time including query feature load was {statistics.median(float(r["seconds"]) for r in visual):.2f} seconds, excluding gallery setup. SSCD ranked the labeled source first on {sum(r["sscd_rank"] == "1" for r in closed)}/{len(closed)}; audio fingerprints on {sum(r["audio_rank"] == "1" for r in closed)}/{len(closed)}. The two Rasuwa posts share a target. These small, retrospective comparisons have no independent family-level confidence interval. [Gallery](experiments/gallery.json) · [Ranks and matching intervals](experiments/retrieval_results.csv) · [Descriptor and audio results](experiments/modality_results.csv)

**Claim verification.** With the investigation and paraphrase withheld, the full verifier decided {round(blind["full"]["coverage"] * blind["full"]["n"])}/{blind["full"]["n"]} held-out claims. Its full-population macro-F1 was {blind["full"]["macro_f1"]:.3f}. Selective error is undefined at zero coverage. The dev majority had macro-F1 {blind["dev_majority"]["macro_f1"]:.3f} and balanced accuracy {blind["dev_majority"]["balanced_accuracy"]:.2f}. The reference-free trained ablations used {abl["dev_count"]} playable dev and {abl["test_count"]} playable test cases. Text, visual, audio and concatenated features yielded macro-F1 values of {", ".join(format(v["macro_f1"], ".3f") for v in abl["metrics"].values())}. These exploratory fits do not establish a classifier for unseen social posts. The experiment files include classwise precision, recall, abstentions and the confusion matrices. [Blind verification](experiments/verification_metrics.json) · [Matched-cohort ablations](experiments/no_retrieval_ablation.json)

**Language and robustness.** On {len(modes)} playable Pool A recordings, a single-frame EasyOCR pass produced text in {sum(int(r["ocr_characters"]) > 0 for r in modes)}; Whisper-small produced nonempty text in {sum(int(r["asr_characters"]) > 0 for r in modes)} first-12-second windows. Neither of two short publisher-quoted Nepali spans was recovered exactly. This is a spot check, not a bilingual WER/CER benchmark. On ten controlled edits of the Ramkot reference, {sum(r["accepted_correct"] == "True" for r in stress)}/{len(stress)} were correctly ranked first and passed geometry. Mirroring and the combined crop/mirror/downsample failed. [Span checks](experiments/published_span_checks.csv) · [Synthetic transformations](experiments/robustness.csv)

**Website.** Six HTTP checks exercised the real background worker. A real TikTok link returned the dated investigation and two corresponding frames. A changed, historical caption abstained. A different caption on the Mugling post produced a temporal and geographical contradiction from independently matched reference footage. A social link outside the case catalog abstained. Chromium separately rendered a misleading and a supported case. These checks measure application behavior; reviewed URL lookup is not a learned prediction. [HTTP receipts](experiments/website_checks.json) · [Browser receipts](experiments/browser_checks.json)

![Public preview and closed-gallery retrieval rates](experiments/pilot_figure.png)

See the [controlled acquisition results](experiments/acquisition_report.md) for the platform denominators. The principal outstanding requirements for publication are recruitment of independent reviewers, correctly contextualized controls from additional events, and permission to release a reproducible gallery.
"""
    (OUT.parent / "RESULTS.md").write_text(result)


if __name__ == "__main__":
    main()
