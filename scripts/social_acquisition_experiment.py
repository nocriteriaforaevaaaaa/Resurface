"""Probe public preview metadata on a reproducible, deliberately selected disaster URL sample."""

import argparse
import csv
import json
import re
import time
from collections import Counter, defaultdict
from html.parser import HTMLParser
from datetime import datetime, timezone
from pathlib import Path

import requests
from src.ingestion.social import identify, metadata

OUT = Path("research/experiments")
DISASTER = re.compile(
    r"flood|landslide|earthquake|glacier|avalanche|wildfire|बाढी|पहिरो|भूकम्प|भुकम्प|हिमपहिरो|आगलागी",
    re.I,
)
FIELDS = [
    "url",
    "platform",
    "source",
    "route",
    "checked_at",
    "seconds",
    "status",
    "http_status",
    "title_available",
    "original_post_timestamp_available",
    "playable_video",
    "error_type",
    "tool",
]


def sample(snapshot, maximum):
    groups = defaultdict(dict)
    with snapshot.open(encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            if not DISASTER.search(row["headline"]):
                continue
            for url in row["external_evidence_urls"].split(" | "):
                try:
                    platform, canonical = identify(url)
                except ValueError:
                    continue
                groups[platform].setdefault(canonical, row["source_url"])
    # Preserve the original fact-check CSV sample first, then fill remaining slots
    # from article links and the local verified source inventory.
    initial = {
        platform: dict(sorted(links.items())) for platform, links in groups.items()
    }

    class ArticleLinks(HTMLParser):
        def handle_starttag(self, tag, attrs):
            if tag == "a":
                try:
                    platform, url = identify(dict(attrs).get("href") or "")
                    initial.setdefault(platform, {}).setdefault(url, article["article"])
                except ValueError:
                    pass

    import hashlib

    inventory = OUT / "publisher_discovery.json"
    if inventory.exists():
        for article in json.loads(inventory.read_text()):
            key = hashlib.sha256(article["article"].encode()).hexdigest()[:20]
            html = Path("data/benchmark_private/articles") / (key + ".html")
            if html.exists():
                ArticleLinks().feed(html.read_text())
    archive = Path("data/benchmark_private/reference_archive.csv")
    if archive.exists():
        with archive.open() as f:
            for rec in csv.DictReader(f):
                if rec["is_verified_subset"] != "True":
                    continue
                try:
                    platform, url = identify(rec["source_url"])
                    initial.setdefault(platform, {}).setdefault(
                        url, "archive:" + rec["video_id"]
                    )
                except ValueError:
                    continue
    cases = Path("research/release/claims.jsonl")
    if cases.exists():
        for line in cases.read_text().splitlines():
            record = json.loads(line)
            platform, url = identify(record["post_url"])
            initial.setdefault(platform, {}).setdefault(url, record["investigation"])
    for platform, links in sorted(initial.items()):
        for url, source in list(links.items())[:maximum]:
            yield platform, url, source


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("snapshot", type=Path, nargs="?")
    p.add_argument(
        "--replay",
        type=Path,
        help="Use URLs and sources from an existing acquisition_results.csv",
    )
    p.add_argument("--output", type=Path, default=OUT)
    p.add_argument("--per-platform", type=int, default=30)
    p.add_argument("--delay", type=float, default=1)
    args = p.parse_args()
    if args.replay:
        with args.replay.open() as replay:
            attempts = [
                (r["platform"], r["url"], r["source"]) for r in csv.DictReader(replay)
            ]
    elif args.snapshot:
        attempts = sample(args.snapshot, args.per_platform)
    else:
        p.error("Provide a snapshot or --replay")
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / "acquisition_results.csv"
    seen = set()
    if path.exists():
        with path.open() as src:
            seen = {r["url"] for r in csv.DictReader(src)}
    with path.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        if not f.tell():
            writer.writeheader()
        for platform, url, source in attempts:
            if url in seen:
                continue
            start = time.monotonic()
            result = metadata(url)
            writer.writerow(
                dict(
                    url=url,
                    platform=platform,
                    source=source,
                    route="provider_oembed",
                    checked_at=datetime.now(timezone.utc).isoformat(),
                    seconds=round(time.monotonic() - start, 3),
                    status=result["status"],
                    http_status=result.get("http_status"),
                    title_available=bool(result.get("title")),
                    original_post_timestamp_available=False,
                    playable_video=False,
                    error_type=result.get("error_type"),
                    tool=f"requests {requests.__version__}",
                )
            )
            f.flush()
            time.sleep(args.delay)
    with path.open() as f:
        rows = list(csv.DictReader(f))
    with (args.output / "acquisition_failures.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(r for r in rows if r["status"] != "preview_only")
    print(json.dumps(dict(Counter(r["status"] for r in rows))))


if __name__ == "__main__":
    main()
