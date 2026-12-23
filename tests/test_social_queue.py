import asyncio
import json
import os
import uuid

from src.api.routes import social


def test_long_running_check_is_live_until_worker_stops(tmp_path, monkeypatch):
    monkeypatch.setattr(social, "JOBS", tmp_path)
    key = uuid.uuid4()
    folder = tmp_path / str(key)
    folder.mkdir()
    social.save(folder, {"status": "processing"})
    old = social.time.time() - 300
    os.utime(folder / "status.json", (old, old))
    monkeypatch.setattr(social, "active", {key: None})
    assert social.status(key)["status"] == "processing"
    social.active.clear()
    assert social.status(key)["status"] == "failed"


def test_queue_limits_parallelism_and_resumes_only_matching_checks(tmp_path, monkeypatch):
    async def scenario():
        release = asyncio.Event()
        started = []

        async def fake_run(folder, payload):
            started.append(folder.name)
            await release.wait()

        monkeypatch.setattr(social, "JOBS", tmp_path)
        monkeypatch.setattr(social, "run", fake_run)
        monkeypatch.setattr(social, "slots", asyncio.Semaphore(2))
        monkeypatch.setattr(social, "active", {})
        monkeypatch.setattr(social, "workers", set())

        async def submit(caption="", previous=None):
            return await social.submit("https://x.com/example/status/123", caption,
                                       False, None, False, None, previous)

        first = await submit()
        key = uuid.UUID(first["query_id"])
        assert (await submit(previous=key))["query_id"] == str(key)
        assert (await submit("new claim", key))["query_id"] != str(key)
        third = await submit()
        await asyncio.sleep(0)
        assert len(started) == 2
        assert social.status(uuid.UUID(third["query_id"]))["status"] == "queued"
        release.set()
        await asyncio.gather(*social.workers)
        assert len(started) == 3
        assert not social.active

    asyncio.run(scenario())


def _fake_worker(monkeypatch, script):
    """Run ``script`` in place of the verification worker, keeping run()'s pipes."""
    real_exec = asyncio.create_subprocess_exec

    async def fake_exec(*_args, **kwargs):
        return await real_exec(social.sys.executable, "-c", script, **kwargs)

    monkeypatch.setattr(social, "ensure_catalog", lambda: None)
    monkeypatch.setattr(social.asyncio, "create_subprocess_exec", fake_exec)


def _run(tmp_path):
    folder = tmp_path / "job"
    folder.mkdir()
    asyncio.run(social.run(folder, {"url": "https://www.facebook.com/reel/1", "uploaded": "clip"}))
    return json.loads((folder / "status.json").read_text(encoding="utf-8"))


def test_report_over_one_megabyte_completes(tmp_path, monkeypatch):
    # A verified Facebook reel produced a 1.1 MB report line (embedded evidence frames).
    # The old 1 MB stream limit turned that match into "Media processing unavailable".
    _fake_worker(monkeypatch, (
        "import json,sys;sys.stdin.read();"
        "print(json.dumps({'stage':'Comparing'}));"
        "print(json.dumps({'report':{'verdict':'misleading','frames':['x'*1_500_000]}}))"
    ))
    status = _run(tmp_path)
    assert status["status"] == "complete"
    assert status["report"]["verdict"] == "misleading"
    assert len(status["report"]["frames"][0]) == 1_500_000


def test_worker_crash_reports_exit_code(tmp_path, monkeypatch):
    _fake_worker(monkeypatch, "import sys;sys.stdin.read();sys.exit(3)")
    status = _run(tmp_path)
    assert status["status"] == "failed"
    assert "exit code 3" in status["reason"]
