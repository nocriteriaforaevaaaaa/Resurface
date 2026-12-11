"""List publisher-hosted MP4s from Nepal Fact Check article HTML saved by a reviewer.

Usage: python scripts/find_factcheck_recordings.py saved-article.html [more.html ...]
Output: CSV, one candidate recording per article and URL. Review the words around
each embed to identify the platform, claim and whether it is a query or reference.
"""

import argparse
import csv
import sys
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import parse_qsl, urljoin, urlsplit


class ArticleMedia(HTMLParser):
    def __init__(self):
        super().__init__()
        self.article_url = ""
        self.recordings = {}

    def handle_starttag(self, tag, attrs):
        fields = dict(attrs)
        if tag == "link" and "canonical" in (fields.get("rel") or "").lower().split():
            self.article_url = fields.get("href") or ""
        if tag not in {"a", "video", "source"}:
            return
        target = fields.get("href" if tag == "a" else "src") or ""
        url = urljoin("https://nepalfactcheck.org/", target)
        parts = urlsplit(url)
        if (
            parts.scheme == "https"
            and parts.hostname in {"nepalfactcheck.org", "www.nepalfactcheck.org"}
            and parts.path.lower().endswith(".mp4")
        ):
            # WordPress adds a numeric player index to an otherwise identical URL.
            query = parse_qsl(parts.query)
            if len(query) == 1 and query[0][0] == "_" and query[0][1].isdigit():
                parts = parts._replace(query="")
            self.recordings[parts._replace(fragment="").geturl()] = None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("articles", nargs="+", type=Path)
    args = parser.parse_args()
    writer = csv.writer(sys.stdout)
    writer.writerow(["saved_html", "article_url", "publisher_mp4"])
    for path in args.articles:
        article = ArticleMedia()
        article.feed(path.read_text(encoding="utf-8-sig"))
        article.close()
        for url in article.recordings:
            writer.writerow([path.name, article.article_url, url])
        if not article.recordings:
            print(f"{path.name}: no publisher-hosted MP4 found", file=sys.stderr)


if __name__ == "__main__":
    main()
