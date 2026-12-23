import subprocess

from src.storage import remote


def test_interactive_reads_share_budget_and_keep_local_index(tmp_path, monkeypatch):
    monkeypatch.setattr(remote.settings, "data_dir", tmp_path)
    monkeypatch.setattr(remote.settings, "use_remote_storage", True)
    monkeypatch.setattr(remote, "is_configured", lambda: True)
    clock = iter([0, 4, 4, 15])
    monkeypatch.setattr(remote, "time", type("Clock", (), {"monotonic": lambda: next(clock)}))
    calls = []

    def fetch(cmd, **kwargs):
        calls.append(kwargs["timeout"])
        if len(calls) == 2:
            raise subprocess.TimeoutExpired(cmd, kwargs["timeout"])
        (tmp_path / "one").touch()

    monkeypatch.setattr(remote.subprocess, "run", fetch)
    index = tmp_path / "index"
    index.touch()
    with remote.interactive_reads():
        assert remote.pull(index, tolerate_failure=True) == index
        assert remote.ensure_local(tmp_path / "one").exists()
        assert not remote.ensure_local(tmp_path / "two").exists()
        assert not remote.ensure_local(tmp_path / "three").exists()
        assert remote.ensure_local(tmp_path / "one").exists()
    assert calls == [15, 11]
    assert remote._remaining.get() is None
