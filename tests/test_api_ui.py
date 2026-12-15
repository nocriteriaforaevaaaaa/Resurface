"""Smoke tests for the web UI shell and the new status endpoint."""
from fastapi.testclient import TestClient

from src.api.main import app

client = TestClient(app)


def test_root_serves_upload_ui():
    response = client.get("/")

    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
    assert "Resurface" in response.text
    assert 'id="form"' in response.text
    assert "/queries" in response.text


def test_unknown_query_status_returns_404():
    response = client.get("/queries/00000000-0000-0000-0000-000000000000/status")

    assert response.status_code == 404
    assert response.json()["detail"] == "Query not found"


def test_unknown_query_report_returns_404():
    response = client.get("/queries/00000000-0000-0000-0000-000000000000/report")

    assert response.status_code == 404
    assert "decision" in response.json()["detail"].lower()


def test_malformed_query_id_returns_400():
    response = client.get("/queries/not-a-uuid/status")

    assert response.status_code == 400
    assert "uuid" in response.json()["detail"].lower()


def test_direct_report_exposes_existing_evidence_blocks_without_changing_native_score():
    from src.api.routes.query import _evidence_block
    from src.api.schemas import EvidenceReportResponse
    from src.db.models import Decision, DecisionLabel

    segment = {"n": 3, "q_start": 2.0, "q_end": 8.0, "c_start": 100.0, "c_end": 106.0}
    decision = Decision(
        label=DecisionLabel.old_video_reposted_as_recent,
        confidence_score=0.72,
        explanation="Native explanation",
        evidence_report={
            "geometric": {"verified": True, "inliers": 42, "pairs_passed": 2, "pairs_tried": 2},
            "copy": {"score": 0.4, "threshold": 0.256, "aligned_segment": segment},
            "audio": "not-a-dict",
            "provenance": {"geometric_verification_ran": True},
        },
    )

    report = EvidenceReportResponse(
        query_id="00000000-0000-0000-0000-000000000000",
        label=decision.label.value,
        confidence_score=float(decision.confidence_score),
        matched_video_id=None,
        explanation=decision.explanation,
        geometric=_evidence_block(decision, "geometric"),
        copy_evidence=_evidence_block(decision, "copy"),
        audio=_evidence_block(decision, "audio"),
        structure_hint=_evidence_block(decision, "structure_hint"),
        provenance=_evidence_block(decision, "provenance"),
    )

    assert report.label == "old_video_reposted_as_recent"
    assert report.confidence_score == 0.72
    assert report.geometric["verified"] is True
    assert report.copy_evidence["aligned_segment"] == segment
    assert report.audio is None
    assert report.structure_hint is None
    assert report.provenance["geometric_verification_ran"] is True
    # Older reports/clients that do not supply the newer blocks remain valid.
    assert report.claim_assessment is None
    assert report.timing is None


def test_match_timing_passes_through_reliable_span_points_and_none():
    from src.query.pipeline import _match_timing

    segment = {"n": 3, "q_start": 2.0, "q_end": 8.0, "c_start": 100.0, "c_end": 106.0}
    timing = _match_timing(
        verified_match=True,
        copy_evidence={
            "score": 0.4,
            "threshold": 0.256,
            "needs_geometric_confirmation": False,
            "aligned_segment": segment,
            "matched_points": [
                {"query_ts": 2.0, "archive_ts": 100.0},
                {"query_ts": 8.0, "archive_ts": 106.0},
            ],
        },
        geometric={"verified": False, "passed_pairs": []},
        retrieval_matches=[(0, 99.0)],
        query_timestamps=[1.0, 5.0, 9.0],
    )
    assert timing["span"]["query_start_s"] == 2.0
    assert timing["span"]["archive_end_s"] == 106.0
    assert timing["span"]["aligned_frames"] == 3
    assert timing["pair_range"] is None
    assert {(p["query_ts"], p["archive_ts"]) for p in timing["points"]} >= {(2.0, 100.0), (8.0, 106.0), (1.0, 99.0)}

    point_timing = _match_timing(
        verified_match=True,
        copy_evidence=None,
        geometric={
            "verified": True,
            "passed_pairs": [{"query_ts": 4.0, "candidate_ts": 44.0}],
        },
        retrieval_matches=[],
        query_timestamps=[4.0],
    )
    assert point_timing["span"] is None
    assert point_timing["pair_range"] is None
    assert point_timing["points"] == [
        {"query_ts": 4.0, "archive_ts": 44.0, "source": "geometric"}
    ]

    pair_timing = _match_timing(
        verified_match=True,
        copy_evidence=None,
        geometric={
            "verified": True,
            "passed_pairs": [
                {"query_ts": 4.0, "candidate_ts": 44.0},
                {"query_ts": 9.0, "candidate_ts": 49.0},
            ],
        },
        retrieval_matches=[],
        query_timestamps=[4.0, 9.0],
    )
    assert pair_timing["span"] is None
    assert pair_timing["pair_range"]["query_end_s"] == 9.0
    assert pair_timing["pair_range"]["archive_start_s"] == 44.0

    rejected_timing = _match_timing(
        verified_match=True,
        copy_evidence={
            "score": 0.4,
            "threshold": 0.256,
            "needs_geometric_confirmation": False,
            "aligned_segment": segment,
        },
        geometric={"verified": False, "passed_pairs": []},
        geometric_rejected=True,
        retrieval_matches=[],
        query_timestamps=[1.0],
    )
    assert rejected_timing["span"] is None

    assert _match_timing(
        verified_match=False,
        copy_evidence={"score": 1.0, "threshold": 0.1, "aligned_segment": segment},
        geometric={"verified": True, "passed_pairs": [{"query_ts": 1.0, "candidate_ts": 2.0}]},
        retrieval_matches=[(0, 2.0)],
        query_timestamps=[1.0],
    ) is None


def test_direct_upload_result_keeps_native_score_and_missing_span_wording():
    response = client.get("/")

    assert response.status_code == 200
    for needle in [
        "Direct-upload decision score",
        "not comparable with URL-check conclusions",
        "Matched clip times — aligned span",
        "Matched frame points — not a continuous span",
        "Timing was not established",
        "directMatchTiming",
        "Location recorded for the matched archive video",
        "Archive publication date",
        "Published fact-check",
        "What could not be checked",
    ]:
        assert needle in response.text, needle
