from uuid import uuid4

from src.benchmark import frame_lookup as frames


def test_mapping_survives_fresh_workers_and_excludes_current_boilerplate(monkeypatch, tmp_path):
    index = tmp_path / "copy.faiss"
    index.write_bytes(b"index")
    video = uuid4()
    groups = {str(video): {"12": 2.5, "23": 7}}
    monkeypatch.setattr(frames, "CACHE", tmp_path / "cache")
    monkeypatch.setattr(frames, "_fetch", lambda: groups)
    monkeypatch.setattr(frames, "boilerplate_vector_ids", lambda: {12})
    assert frames.frame_lookup(index) == {23: (video, 7.0)}

    def no_network():
        raise AssertionError("Expected a cached lookup")

    monkeypatch.setattr(frames, "_fetch", no_network)
    monkeypatch.setattr(frames, "boilerplate_vector_ids", lambda: {23})
    assert frames.frame_lookup(index) == {12: (video, 2.5)}


def test_mapping_refreshes_when_reindexed_expired_or_corrupt(monkeypatch, tmp_path):
    index = tmp_path / "copy.faiss"
    index.write_bytes(b"index")
    video = uuid4()
    monkeypatch.setattr(frames, "CACHE", tmp_path / "cache")
    monkeypatch.setattr(frames, "boilerplate_vector_ids", frozenset)
    samples = iter([1, 2, 3, 4])
    monkeypatch.setattr(frames, "_fetch", lambda: {str(video): {"42": next(samples)}})
    assert frames.frame_lookup(index)[42] == (video, 1.0)
    index.write_bytes(b"new index")
    assert frames.frame_lookup(index)[42] == (video, 2.0)
    (frames.CACHE / "copy.faiss.json").write_text("{")
    assert frames.frame_lookup(index)[42] == (video, 3.0)
    monkeypatch.setattr(frames, "MAX_AGE", 0)
    assert frames.frame_lookup(index)[42] == (video, 4.0)
