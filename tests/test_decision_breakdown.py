"""The result page's "How Resurface decided" account and the ranking-score breakdown."""

from types import SimpleNamespace

import pytest

from src.benchmark.explain import explain
from src.retrieval.reranking import RerankScores

WEIGHTS = SimpleNamespace(w_visual=0.4, w_hash=0.2, w_transcript=0.2, w_ocr=0.1, w_metadata=0.1)


def _misleading_report(**overrides):
    report = {
        "verdict": "misleading",
        "footage_identity": "verified footage match",
        "claim": "LANDSLIDES IN BAGMATI PROVINCE",
        "claimed_location": "Bagmati",
        "reference_location": "Banke, Bardiya, Surkhet (western Nepal)",
        "reference_date": "2021-10-21",
        "post_date": "2026-12-15",
        "geographical_consistency": "contradicted",
        "temporal_consistency": "unknown",
        "event_consistency": "unknown",
        "claimed_event": "landslide",
        "match": {"url": "https://www.youtube.com/watch?v=ref", "query_span": [3.0, 8.0],
                  "reference_span": [12.0, 16.0]},
        "repository_search": {"candidates": [{
            "url": "https://www.youtube.com/watch?v=ref", "title": "huge flood at karnali river",
            "verified": True, "score": 0.5434, "threshold": 0.256, "geo_inliers": 219,
            "geo_pairs_tried": 3, "geo_pairs_passed": 3, "event_type": "flood",
        }]},
    }
    report.update(overrides)
    return report


def test_misleading_verdict_names_both_checks_and_the_wrong_place():
    bd = explain(_misleading_report())["decision_breakdown"]
    assert bd["headline"] == "Misleading"
    assert "Bagmati" in bd["summary"] and "western Nepal" in bd["summary"]
    assert "21 Oct 2021" in bd["summary"]
    assert [c["ok"] for c in bd["checks"]] == [True, True]
    footage, claim = bd["steps"]
    assert footage["status"] == "pass" and claim["status"] == "fail"
    sscd = next(m for m in footage["metrics"] if m["key"] == "copy")
    assert (sscd["value"], sscd["threshold"]) == (0.5434, 0.256)
    sift = next(m for m in footage["metrics"] if m["key"] == "points")
    assert sift["value"] == 219 and sift["threshold"] > 0
    facets = {f["key"]: f for f in claim["facets"]}
    assert facets["geographical"]["status"] == "contradicted"
    # No date in the caption: never shown as a caption claim, but the gap is explained.
    assert facets["temporal"]["claimed"] is None
    assert facets["temporal"]["status"] == "not_claimed"
    assert "15 Dec 2026" in facets["temporal"]["note"]
    assert bd["short"] == "Old video from western Nepal, shared as Bagmati."
    assert bd["years_older"] == 5
    # Landslide vs flood is wording, not a contradiction, and is labelled as such.
    assert facets["event"]["status"] == "differs"


def test_breakdown_never_changes_the_verdict_and_skips_claim_without_a_match():
    report = explain({"verdict": "insufficient_evidence", "footage_identity": "no verified match",
                      "claim": "Flood in Rasuwa today"})
    assert report["verdict"] == "insufficient_evidence"
    bd = report["decision_breakdown"]
    assert bd["headline"] == "Not enough evidence"
    assert bd["steps"][0]["status"] == "fail"
    assert bd["steps"][1]["status"] == "skipped"
    assert [c["ok"] for c in bd["checks"]] == [False, False]


def test_detector_scores_are_listed_with_weights_and_contributions():
    retrieval = RerankScores(visual_score=0.66, hash_score=0.2, transcript_score=0.0,
                             ocr_score=0.0, metadata_score=0.6).breakdown(WEIGHTS, has_transcript=False)
    retrieval.update(video_title="Archive copy", video_url="https://www.youtube.com/watch?v=other",
                     candidates_scored=61, min_final_score_for_match=0.55)
    report = _misleading_report(upload_detection={"label": "old_video_reposted_as_recent",
                                                  "retrieval": retrieval, "transcript_similarity": 0.0})
    det = explain(report)["decision_breakdown"]["detector"]
    assert det["final"] == pytest.approx(retrieval["final"])
    assert sum(s["contribution"] for s in det["signals"]) == pytest.approx(det["final"])
    assert {s["key"] for s in det["signals"]} == {"visual", "hash", "transcript", "ocr", "metadata"}
    assert det["same_video_as_match"] is False  # the page then says which video was scored


def test_explain_failure_is_contained():
    report = explain({"verdict": "misleading", "footage_identity": "verified footage match",
                      "repository_search": {"candidates": "not-a-list-of-dicts"}})
    assert report["verdict"] == "misleading"
    assert "error" in report["decision_breakdown"]


@pytest.mark.parametrize("kwargs, temporal", [
    (dict(visual_score=.9, hash_score=0, transcript_score=.2, ocr_score=.05, metadata_score=.8), 1.0),
    (dict(visual_score=.9, hash_score=0, transcript_score=.2, ocr_score=.05, metadata_score=.8), .4),
    (dict(visual_score=.3, hash_score=0, transcript_score=.9, ocr_score=.9, metadata_score=.8), 1.0),
    (dict(visual_score=.5, hash_score=.6, transcript_score=.4, ocr_score=0, metadata_score=.5), .8),
])
def test_breakdown_reproduces_the_ranking_score(kwargs, temporal):
    scores = RerankScores(**kwargs)
    bd = scores.breakdown(WEIGHTS, temporal_alignment=temporal)
    assert bd["final"] == scores.final_score(WEIGHTS, temporal_alignment=temporal)
    penalty = 0.85 if temporal < 0.5 else 1.0
    assert sum(bd["contributions"].values()) * penalty == pytest.approx(bd["final"])
