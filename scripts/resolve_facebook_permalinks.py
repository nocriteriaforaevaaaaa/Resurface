"""Record same-provider redirect evidence for reviewed Facebook share links."""

import csv
import json
import time
from datetime import datetime, timezone
from src.benchmark.catalog import RELEASE, read_csv
from src.ingestion.social import facebook_video_id, identify, resolve_share


def main():
    path = RELEASE / "facebook_permalinks.csv"
    observations = {r["shared_url"]: r for r in read_csv(path)}
    for line in (RELEASE / "claims.jsonl").read_text().splitlines():
        platform, url = identify(json.loads(line)["post_url"])
        if platform != "Facebook" or "/share/" not in url:
            continue
        permalink = resolve_share(url)
        if facebook_video_id(permalink):
            observations[url] = dict(shared_url=url, permalink=permalink,
                                     observed_at=datetime.now(timezone.utc).isoformat(timespec="seconds"))
        time.sleep(0.5)
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="") as f:
        out = csv.DictWriter(f, fieldnames=["shared_url", "permalink", "observed_at"])
        out.writeheader()
        out.writerows(observations[k] for k in sorted(observations))
    tmp.replace(path)
    print(len(observations), "documented Facebook permalinks")


if __name__ == "__main__":
    main()
