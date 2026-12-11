"""Exercise the real localhost HTTP app without writing to the operational database."""

import argparse
import csv
from contextlib import closing
from src.benchmark.catalog import connect
import json
import time
from pathlib import Path
import requests


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--port", type=int, default=8096)
    args = p.parse_args()
    base = f"http://127.0.0.1:{args.port}"
    root = requests.get(base, timeout=6)
    root.raise_for_status()
    assert 'id="social-form"' in root.text
    records = [
        json.loads(x)
        for x in Path("research/release/claims.jsonl").read_text().splitlines()
    ]
    with (
        closing(connect()) as db,
        Path("research/experiments/acquisition_results.csv").open() as f,
    ):
        unknown = next(
            r
            for r in csv.DictReader(f)
            if r["platform"] == "TikTok"
            and not db.execute(
                "SELECT 1 FROM assets WHERE source_url=?", (r["url"],)
            ).fetchone()
        )
    records.append({"sample_id": "unseen-provider-link", "post_url": unknown["url"]})
    results = []
    for index, caption, expected in [
        (2, "", "misleading"),
        (0, "", "misleading"),
        (2, "A historical earthquake retrospective.", "insufficient_evidence"),
        (25, "", "supported"),
        (4, "This footage shows a landslide in Nepal today.", "misleading"),
        (-1, "", "insufficient_evidence"),
    ]:
        record = records[index]
        started = time.monotonic()
        r = requests.post(
            base + "/social/queries",
            data={"url": record["post_url"], "caption": caption},
            timeout=10,
        )
        r.raise_for_status()
        job = r.json()["query_id"]
        stages = []
        while time.monotonic() - started < 230:
            s = requests.get(base + "/social/queries/" + job, timeout=5)
            s.raise_for_status()
            obj = s.json()
            if obj.get("stage") and obj["stage"] not in stages:
                stages.append(obj["stage"])
            if obj["status"] in {"complete", "failed"}:
                break
            time.sleep(0.4)
        assert obj["status"] == "complete", obj.get("reason")
        rpt = obj["report"]
        assert rpt["verdict"] == expected, (record["sample_id"], rpt["verdict"])
        assert bool(rpt["review_url"]) == bool(not caption and index != -1)
        results.append(
            dict(
                sample=record["sample_id"],
                caption_override=bool(caption),
                elapsed=round(time.monotonic() - started, 2),
                verdict=rpt["verdict"],
                mode=rpt["mode"],
                acquisition=rpt["acquisition"],
                subtypes=rpt["subtypes"],
                visual=rpt["visual_status"],
                frame_count=len(rpt["frames"]),
                stages=stages,
            )
        )
    Path("research/experiments/website_checks.json").write_text(
        json.dumps(results, indent=2) + "\n"
    )
    print([(r["sample"], r["verdict"]) for r in results])


if __name__ == "__main__":
    main()
