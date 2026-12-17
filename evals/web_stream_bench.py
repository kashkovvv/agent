"""Measure SSE delivery, not model latency. Run: python -m evals.web_stream_bench"""

import argparse
import asyncio
import json
from statistics import median
from threading import Event
from time import perf_counter
from unittest.mock import patch

import httpx

from agent.agent import Agent
from agent.llm import FakeLLM
from agent.web import server


async def sample(delay: float) -> tuple[int, float]:
    release = Event()
    stream_started = asyncio.Event()
    calls = 0

    def model(_messages):
        if not release.wait(5):
            raise RuntimeError("benchmark timed out")
        return "ok"

    original = server.Run.snapshot

    def measured(run):
        nonlocal calls
        calls += 1
        stream_started.set()
        return original(run)

    with patch.object(server, "build", lambda *_: Agent(FakeLLM(model), "system")):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=server.create_app()),
            base_url="http://localhost",
            headers={"x-harness": "1"},
        ) as client:
            start = await client.post("/api/sessions", json={"skills": []})
            start.raise_for_status()
            path = "/api/sessions/" + start.json()["id"]
            msg = await client.post(path + "/send", json={"text": "benchmark"})
            msg.raise_for_status()
            try:
                with patch.object(server.Run, "snapshot", measured):
                    pending = asyncio.create_task(client.get(path + "/stream"))
                    await asyncio.wait_for(stream_started.wait(), timeout=2)
                    await asyncio.sleep(delay)
                    completed = perf_counter()
                    release.set()
                    result = await asyncio.wait_for(pending, timeout=2)
                    delivery_ms = (perf_counter() - completed) * 1000
            finally:
                release.set()
            result.raise_for_status()
            frames = [
                json.loads(line[6:])["run"]
                for line in result.text.splitlines()
                if line.startswith("data: ")
            ]
            if frames[-1]["status"] != "done" or frames[-1]["reply"] != "ok":
                raise RuntimeError("missing final SSE frame")
            return calls, delivery_ms


def token_sample(count: int = 30000) -> float:
    run = server.Run("benchmark")
    run.stage("llm_client", "fixture", "generation")
    started = perf_counter()
    for _ in range(count):
        run.token("фрагмент")
    if len(run.snapshot()["reply"]) != len("фрагмент") * count:
        raise RuntimeError("incomplete token buffer")
    return (perf_counter() - started) * 1000


async def main(repetitions: int) -> None:
    delays = (0.32, 0.35, 0.38, 0.43, 0.47)
    results = [await sample(delays[i % len(delays)]) for i in range(repetitions)]
    tokens = [token_sample() for _ in range(repetitions)]
    print(
        json.dumps(
            {
                "repetitions": repetitions,
                "median_30000_token_chunks_ms": round(median(tokens), 2),
                "snapshots_per_stream": [x[0] for x in results],
                "median_snapshots": median(x[0] for x in results),
                "gate_release_to_http_complete_ms": [round(x[1], 2) for x in results],
                "median_delivery_ms": round(median(x[1] for x in results), 2),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repetitions", type=int, default=5, choices=range(1, 101))
    asyncio.run(main(parser.parse_args().repetitions))
