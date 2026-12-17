"""Event-driven SSE: no idle snapshots, no lost terminal state or cross-session wakeups."""

import asyncio
import json
from concurrent.futures import ThreadPoolExecutor

import pytest

from agent.web.server import Run
from agent.web.updates import RunUpdates


def test_worker_broadcast_isolated_late_join_and_disconnect():
    async def verify():
        a, b = RunUpdates(), RunUpdates()
        a_version = a.revision()
        tasks = [asyncio.create_task(a.after(a_version)) for _ in range(3)]
        other = asyncio.create_task(b.after(b.revision()))
        await asyncio.sleep(0)
        tasks.pop().cancel()
        with ThreadPoolExecutor(1) as pool:
            await asyncio.get_running_loop().run_in_executor(pool, a.changed)
        await asyncio.wait_for(asyncio.gather(*tasks), timeout=1)
        # Change between snapshot and registration must also wake a late subscriber.
        await asyncio.wait_for(a.after(a_version), timeout=1)
        assert not other.done()
        other.cancel()
        with pytest.raises(asyncio.CancelledError):
            await other
        assert not a._waiters and not b._waiters

    asyncio.run(verify())


def test_token_buffer_skips_analysis_and_preserves_every_unicode_chunk():
    run = Run("test")
    run.stage("llm_client", "model", "analysis")
    before = run.updates.revision()
    run.token("скрыто")
    assert run.updates.revision() == before and not run.snapshot()["reply"]
    run.stage("llm_client", "model", "generation")
    tokens = ["а", "💡", " ", "данные\n"] * 3000
    for tok in tokens:
        run.token(tok)
    assert run.snapshot()["reply"] == "".join(tokens)
    assert json.loads(json.dumps(run.snapshot(), ensure_ascii=False))["reply"] == "".join(tokens)


def test_http_stream_has_no_idle_snapshots_and_survives_a_disconnected_viewer(monkeypatch):
    from threading import Event

    import httpx

    from agent.agent import Agent
    from agent.llm import FakeLLM
    from agent.web import server

    model_entered = Event()
    release = Event()

    def model(_messages):
        model_entered.set()
        if not release.wait(5):
            raise RuntimeError("fixture timed out")
        return "готово"

    monkeypatch.setattr(server, "build", lambda *_: Agent(FakeLLM(model), "system"))

    async def verify():
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=server.create_app()),
            base_url="http://localhost",
            headers={"x-harness": "1"},
        ) as client:
            response = await client.post("/api/sessions", json={"skills": []})
            path = "/api/sessions/" + response.json()["id"]
            await client.post(path + "/send", json={"text": "test"})
            assert await asyncio.to_thread(model_entered.wait, 2)
            observed = 0
            both = asyncio.Event()
            original = Run.snapshot

            def counted(run):
                nonlocal observed
                observed += 1
                if observed == 2:
                    both.set()
                return original(run)

            monkeypatch.setattr(Run, "snapshot", counted)
            viewers = [asyncio.create_task(client.get(path + "/stream")) for _ in range(2)]
            try:
                await asyncio.wait_for(both.wait(), 2)
                # The old 100 ms polling loop would rebuild at least four more snapshots.
                await asyncio.sleep(0.25)
                assert observed == 2
                viewers[0].cancel()
                with pytest.raises(asyncio.CancelledError):
                    await viewers[0]
                release.set()
                result = await asyncio.wait_for(viewers[1], 2)
                frames = [
                    json.loads(s[6:])["run"]
                    for s in result.text.splitlines()
                    if s.startswith("data: ")
                ]
                assert frames[-1]["status"] == "done" and frames[-1]["reply"] == "готово"
                assert len(frames[-1]["events"]) == 1
            finally:
                release.set()
                for viewer in viewers:
                    viewer.cancel()
                await asyncio.gather(*viewers, return_exceptions=True)

    asyncio.run(verify())
