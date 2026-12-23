import asyncio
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
