"""Offline invariants for the research pilots. No private DB or platform access."""
import hashlib
import json
from collections import Counter

import numpy as np
import pytest

from research.nlp import audit, link_titles, scope


def test_replay_public_counts_and_secondary_overlap():
    saved = json.loads((scope.ROOT / "audit_snapshot.json").read_text())
    recomputed = audit.public_audit()
    assert recomputed == {key: saved[key] for key in recomputed}
    assert recomputed["frozen"]["primary_video_overlap"] == 0
    assert recomputed["frozen"]["all_video_overlap"] > 0


def test_connected_groups_reject_alias_bridge():
    example = [
        dict(family_id="a", claimed_event="x", split="dev"),
        dict(family_id="b", claimed_event="y", split="test"),
    ]
    with pytest.raises(ValueError, match="crosses splits"):
        audit.connected_groups(example, {"a": "y"})


def test_scope_split_and_checkpoint():
    rows = scope.load_examples()
    train = [r for r in rows if r["split"] == "train"]
    test = [r for r in rows if r["split"] == "test"]
    assert not {r["group"] for r in train} & {r["group"] for r in test}
    assert set(Counter(r["group"] for r in rows).values()) == {6}
    model = json.loads(scope.MODEL.read_text())
    assert model["training_sha256"] == hashlib.sha256(json.dumps(train, sort_keys=True).encode()).hexdigest()
    assert model["synthetic_only"] and scope.score("An undated recording", model) is None
    assert scope.score("हिजोको बाढी", model) is None
    pred = [int(scope.score(r["text"], model) > 0) for r in test]
    saved = json.loads((scope.ROOT / "scope_results.json").read_text())
    assert saved["dataset_sha256"] == hashlib.sha256(scope.PAIRS.read_bytes()).hexdigest()
    assert scope.metrics([r["label"] for r in test], pred) == saved["scores"]["char_logistic_paired"]["all"]


def test_pair_accuracy_requires_both_sides():
    result = scope.metrics([1, 0, 1, 0], [1, 1, 1, 0])
    assert result["both_correct"] == 1
    assert result["false_positive"] == 1
    with pytest.raises(ValueError):
        scope.metrics([1], [1])


def test_title_model_is_symmetric_and_normalizes_digits():
    model = json.loads(link_titles.MODEL.read_text())
    first, second = "बाढी २०२१", "Flood in 2021"
    assert link_titles.clean(first) == "बाढी 2021"
    assert link_titles.score(first, second, model) == pytest.approx(link_titles.score(second, first, model))
    with pytest.raises(ValueError):
        link_titles.score("", second, model)


def test_title_ties_and_unanswerable_queries():
    items = [dict(event=i) for i in ("flood", "quake", "flood")]
    left, right = np.triu_indices(3, k=1)
    scores, _ = link_titles.evaluate(items, left, right, np.zeros(3))
    assert scores["skipped"] == 1
    assert scores["eligible_queries"] == 2
    assert scores["mean_over_events"] == .5
