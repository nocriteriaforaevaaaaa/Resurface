"""Recount saved evidence, optionally replay the portable matcher on private local data.

Run from the repository root with python -m research.nlp.audit [--local].
Prints aggregate JSON only. Never contacts a provider or the production database.
"""
import argparse
import csv
import json
import sqlite3
from collections import Counter
from contextlib import closing
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parents[2]
PILOT = BASE / "research/experiments"
PRIVATE = BASE / "data/benchmark_private"


def rows(path):
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def split_audit(manifest):
    def sources(split, keys):
        return {r[k] for r in manifest if r["split"] == split for k in keys if r[k]}

    def overlap(*keys):
        return len(sources("dev", keys) & sources("test", keys))

    result = {
        "primary_video_overlap": overlap("expected_video_id"),
        "primary_incident_overlap": overlap("incident_id"),
        "all_video_overlap": overlap("expected_video_id", "other_video_id", "also_correct_video_id"),
        "all_incident_overlap": overlap("incident_id", "other_incident_id"),
        "edited_file_hash_overlap": overlap("sha256"),
    }
    for split, opposite in (("dev", "test"), ("test", "dev")):
        other = sources(opposite, ["expected_video_id"])
        subset = [r for r in manifest if r["split"] == split]
        result[split] = {
            "rows": len(subset),
            "labels": Counter(r["expected_label"] for r in subset),
            "distinct_nonempty_captions": len(sources(split, ["caption"])),
            "primary_incidents": len(sources(split, ["incident_id"])),
            "secondary_from_opposite_primary": Counter(
                r["edit"] for r in subset if r["other_video_id"] in other
            ),
        }
    return result


def descriptor_audit(manifest):
    # Compare identical queries. Resample whole primary incidents, never single edits.
    key = {"frozen_v1/" + r["video_path"]: r["incident_id"] for r in manifest
           if r["split"] == "test" and r["expected_video_id"]}
    ids = sorted(set(key.values()))
    samples = np.random.default_rng(42).integers(len(ids), size=(10000, len(ids)))
    summary = {}
    for model in ("copy_bench/sscd", "copy_bench/sscd_adapt", "copy_bench_regions/sscd"):
        data = json.loads((BASE / "reports" / (model + ".json")).read_text())
        queries = [r for r in data["clips"]["norm"]["per_query"] if r["set"] == "frozen_test"]
        scores = {r["clip"]: int(r["rank"] == 1) for r in queries}
        if len(scores) != len(queries) or scores.keys() != key.keys():
            raise ValueError(f"Test queries differ for {model}")
        per_source = np.array([np.mean([scores[k] for k in scores if key[k] == i]) for i in ids])
        item = dict(top1=sum(scores.values()), queries=len(scores), primary_incidents=len(ids),
                    misses=Counter(r["edit"] for r in queries if r["rank"] != 1))
        if not summary:
            baseline = per_source
        else:
            diff = (per_source - baseline) * 100
            item["mean_difference_pp"] = round(float(diff.mean()), 2)
            item["primary_incident_bootstrap_95_pp"] = np.quantile(
                diff[samples].mean(axis=1), [.025, .975]).round(2).tolist()
        summary[model] = item
    return summary


def connected_groups(records, aliases):
    """Count units under the pilot's declared family, claimed-event and alias links."""
    parent = {}

    def root(x):
        while parent.setdefault(x, x) != x:
            x = parent[x]
        return x

    for row in records:
        family = row["family_id"]
        parent[root(family)] = root(row["claimed_event"])
        if family in aliases:
            parent[root(family)] = root(aliases[family])
    groups = {}
    for row in records:
        key = root(row["family_id"])
        if groups.setdefault(key, row["split"]) != row["split"]:
            raise ValueError("A connected pilot group crosses splits")
    return {split: sorted(Counter(root(r["family_id"]) for r in records
                                  if r["split"] == split).values(), reverse=True)
            for split in set(groups.values())}


def public_audit():
    manifest = rows(BASE / "data/eval/frozen_v1/manifest.csv")
    blind = rows(PILOT / "blind_claim_predictions.csv")
    records = [json.loads(line) for line in (BASE / "research/release/v1/samples.jsonl").read_text().splitlines()]
    if {r["sample_id"] for r in records} != {r["sample"] for r in blind}:
        raise ValueError("Public records and predictions are from different releases")
    aliases = {r["family_id"]: r["event_id"] for r in rows(BASE / "research/release/footage_events.csv")}
    return {
        "pilot_group_sizes": connected_groups(records, aliases),
        "frozen": split_audit(manifest),
        "normalized_retrieval": descriptor_audit(manifest),
        "blind": {split: {
            "text": Counter(r["input_source"] for r in blind if r["split"] == split),
            "full": Counter(r["full"] for r in blind if r["split"] == split),
            "media_and_date": sum(r["media"] == r["timestamp_known"] == "True"
                                  for r in blind if r["split"] == split),
            "any_historical_candidates": sum(int(r["historical_eligible"]) > 0
                                             for r in blind if r["split"] == split),
            "pool_and_label": Counter(r["pool"] + "/" + r["verdict"]
                                      for r in records if r["split"] == split),
        } for split in ("dev", "test")},
        "subtypes_nonexclusive": Counter(t for r in records for t in json.loads(r["subtypes"])),
    }


def replay():
    import cv2
    from src.benchmark.consistency import claim_outcome, compare
    from src.benchmark.matching import active_references, features, rank

    cv2.setRNGSeed(42)
    with closing(sqlite3.connect((PRIVATE / "benchmark.sqlite3").as_uri() + "?mode=ro", uri=True)) as db:
        db.row_factory = sqlite3.Row
        current_ids = {r["id"] for r in active_references(db)}
        frozen = json.loads((PILOT / "gallery.json").read_text())
        local = {r["id"]: r for r in active_references(db, distractors=10**6)}
        refs = [local[r["id"]] for r in frozen]
        if any(any(r[k] != v for k, v in saved.items()) for r, saved in zip(refs, frozen)):
            raise ValueError("Reference metadata changed. Recheck frozen gallery.")
        queries = db.execute("""
            SELECT c.sample_id,c.split,p.original_post_date AS posted,p.caption,a.local_path,a.sha256,
              (SELECT value_json FROM machine_features m
               WHERE m.asset_id=a.id AND m.extractor='EasyOCR' LIMIT 1) AS ocr
            FROM claims c JOIN posts p ON p.id=c.post_id JOIN assets a ON a.id=p.asset_id
            ORDER BY c.sample_id""").fetchall()
        gallery = [(r, features(r["local_path"], r["sha256"])) for r in refs]
        counts = {"dev": Counter(), "test": Counter()}
        predictions = {}
        for q in queries:
            n = counts[q["split"]]
            n["rows"] += 1
            claim = q["caption"] or (json.loads(q["ocr"]) if q["ocr"] else "")
            if q["caption"]:
                n["caption"] += 1
            eligible = [(r, f) for r, f in gallery if r["sha256"] != q["sha256"]]
            ranked = []
            if q["local_path"]:
                n["media"] += 1
                ranked = rank(features(q["local_path"], q["sha256"]), eligible)
            predictions[q["sample_id"]] = {r["reference_id"] for r in ranked}
            for mode in ("retrospective", "as_of"):
                pool = ranked if mode == "retrospective" else [
                    r for r in ranked if q["posted"] and r["published"] and r["evidence_available_on"]
                    and max(r["published"][:10], r["evidence_available_on"][:10]) < q["posted"][:10]
                ]
                if pool and pool[0]["verified"]:
                    n[mode + "_verified"] += 1
                    checks = compare(claim, q["posted"], pool[0])
                    n[mode + "_affirmative"] += int(checks["affirmative"])
                    verdict = claim_outcome(checks)["verdict"]
                else:
                    verdict = "insufficient_evidence"
                n[mode + "_" + verdict] += 1

        # Join publisher links only after ranking. Check how many are actually usable as of posting.
        targets = dict(db.execute("SELECT sample_id,reference_id FROM evidence"))
        by_id = {r["id"]: r for r in refs}
        availability = Counter()
        for q in queries:
            key = targets[q["sample_id"]]
            if key not in predictions[q["sample_id"]]:
                continue
            ref = by_id[key]
            availability["distinct_assets_in_gallery"] += 1
            if not q["posted"]:
                availability["missing_post_date"] += 1
            elif ref["publication_date"] and ref["publication_date"][:10] < q["posted"][:10]:
                availability["source_predates_post"] += 1
                if ref["evidence_available_on"] and ref["evidence_available_on"][:10] < q["posted"][:10]:
                    availability["both_predate_post"] += 1
        availability.setdefault("both_predate_post", 0)
        return dict(gallery=len(refs), current_gallery_overlap=len(current_ids & set(by_id)),
                    original_captions=sum(bool(q["caption"]) for q in queries),
                    human_reviews=db.execute("SELECT count(*) FROM human_reviews").fetchone()[0],
                    by_split=counts, linked_queries=availability)


def local_jobs():
    jobs = [json.loads(p.read_text()) for p in (PRIVATE / "jobs").glob("*/status.json")]
    reports = [j["report"] for j in jobs if j.get("status") == "complete" and j.get("report")]
    return dict(states=Counter(j["status"] for j in jobs),
                distinct_urls=len({r["canonical_url"] for r in reports if r.get("canonical_url")}),
                verdicts=Counter(r["verdict"] for r in reports),
                footage=Counter(r["footage_identity"] for r in reports),
                distinct_flagged_urls=len({r["canonical_url"] for r in reports if r["verdict"] == "misleading"}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local", action="store_true", help="Requires the private pilot snapshot and features")
    args = parser.parse_args()
    report = public_audit()
    if args.local:
        report.update(private_replay=replay(), saved_jobs=local_jobs())
    print(json.dumps(report, indent=2, sort_keys=True))
