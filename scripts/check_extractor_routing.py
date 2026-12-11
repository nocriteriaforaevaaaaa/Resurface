"""Offline yt-dlp dispatch on the exact pilot URLs, without requesting social-platform media."""

import csv
from pathlib import Path
from yt_dlp.extractor import gen_extractor_classes
from yt_dlp.version import __version__

if __name__ == "__main__":
    root = Path("research/experiments")
    parsers = [x for x in gen_extractor_classes() if x.ie_key() != "Generic"]
    with (
        (root / "acquisition_results.csv").open() as src,
        (root / "extractor_routing.csv").open("w", newline="") as out,
    ):
        w = csv.writer(out)
        w.writerow(["url", "yt_dlp_version", "matched_extractors", "mode"])
        for row in csv.DictReader(src):
            hits = [x.ie_key() for x in parsers if x.suitable(row["url"])]
            w.writerow(
                [row["url"], __version__, "|".join(hits), "offline URL dispatch only"]
            )
