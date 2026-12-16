"""Loopback-only workspace for a single local operator."""

import asyncio
import json
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path
from threading import Thread
from time import monotonic
from typing import Literal
from uuid import uuid4

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware

from agent.agent import Agent
from agent.cli import _model_error, _safe_event
from agent.config import build_agent, load_config
from agent.llm import AICREW_KEY, OPENROUTER_KEY, AICrewLLM, OpenAICompatLLM, _api_settings
from agent.menu import MODELS
from agent.progress import observer
from agent.runtime import project_root
from agent.types import LLMClient
from agent.web import demo

DIST = Path(__file__).resolve().parents[2] / "web" / "dist"


class Settings(BaseModel):
    provider: Literal["aicrew", "openrouter", "demo"] = "aicrew"
    model: str = Field(default="nemo-think", min_length=1, max_length=150, pattern=r"^[\w.:/-]+$")
    analysis: str = Field(default="nemo-fast", min_length=1, max_length=150, pattern=r"^[\w.:/-]+$")
    skills: list[Literal["clarification", "testing", "review"]] = ["clarification"]
    files: bool = False
    execute_tests: bool = False
    example: Literal["clarification", "testing", "review"] = "clarification"


class Message(BaseModel):
    text: str = Field(min_length=1, max_length=50000)


class Cancelled(BaseException):
    """Stop at a harness boundary, including between streamed chunks."""


def build(settings: Settings, workspace: Path | None) -> Agent:
    main: LLMClient
    analysis: LLMClient
    if settings.provider == "demo":
        main = demo.client(settings.example)
        analysis = demo.client(settings.example)
    else:
        factory = AICrewLLM if settings.provider == "aicrew" else OpenAICompatLLM
        main = factory(settings.model, timeout=60)
        analysis = factory(settings.analysis, timeout=60)
    config = load_config("bare", extra_skills=settings.skills)
    if settings.execute_tests and workspace and settings.provider != "demo":
        config.tools = ["list_directory", "read_file", "write_file", "run_tests", "fix_source"]
    elif settings.files and workspace and settings.provider != "demo":
        config.tools = ["list_directory", "read_file"]
    return build_agent(config, main, skill_llm_client=analysis, workspace=workspace or ".")


@dataclass
class Run:
    text: str
    status: str = "running"
    reply: str = ""
    error: str = ""
    questions: list[str] = field(default_factory=list)
    started: float = field(default_factory=monotonic)
    ms: int = 0
    active: dict = field(default_factory=dict)
    events: list[dict] = field(default_factory=list)
    cancelled: bool = False
    partial: str = ""
    skill: str = ""

    def stage(self, kind: str, name: str, phase: str) -> None:
        if self.cancelled:
            raise Cancelled
        if kind == "skill":
            self.skill = name
        if kind == "llm_client" and phase == "generation":
            self.skill = ""
        self.active = {"kind": kind, "name": name, "phase": phase, "skill": self.skill}

    def token(self, text: str) -> None:
        if self.cancelled:
            raise Cancelled
        if self.active.get("phase") == "generation":
            self.partial += text

    def snapshot(self) -> dict:
        running = self.status == "running"
        return {
            "text": self.text,
            "status": self.status,
            "reply": self.partial if running else self.reply,
            "active": self.active if running else None,
            "questions": self.questions,
            "events": self.events,
            "error": self.error,
            "ms": self.ms,
        }


@dataclass
class Session:
    settings: Settings
    id: str = field(default_factory=lambda: uuid4().hex)
    agent: Agent | None = None
    runs: list[Run] = field(default_factory=list)

    @property
    def busy(self) -> bool:
        return bool(self.runs and self.runs[-1].status == "running")

    def snapshot(self) -> dict:
        return {
            "id": self.id,
            "settings": self.settings.model_dump(),
            "runs": [r.snapshot() for r in self.runs],
        }

    def execute(self, run: Run, workspace: Path | None) -> None:
        token = observer.set(run)
        state = "error"
        try:
            if self.agent is None:
                self.agent = build(self.settings, workspace)
            agent = self.agent
            # A failed or cancelled turn must never appear in the model's next request.
            checkpoint = deepcopy(agent._skills_states)
            size = len(agent.history)
            agent.trace.clear()
            try:
                reply = agent.send(run.text)
                if run.cancelled:
                    raise Cancelled
                for event in agent.trace:
                    if event.name == "clarification" and event.data.get("questions"):
                        run.questions = [line.partition(". ")[2] for line in reply.splitlines()]
                run.reply = reply
                state = "waiting" if run.questions else "done"
            finally:
                if state == "error":
                    del agent.history[size:]
                    agent._skills_states = checkpoint
        except Cancelled:
            state = "cancelled"
        except Exception as exc:  # noqa: BLE001 - Keep backend exceptions private.
            if run.cancelled:
                state = "cancelled"
            elif isinstance(exc, ValueError) and "API_KEY" in str(exc):
                run.error = (
                    "Ключ провайдера не настроен. Проверьте .env на сервере или выберите деморежим."
                )
            else:
                run.error = _model_error(exc, self.settings.provider)
        finally:
            observer.reset(token)
            run.events = self.events()
            run.partial = ""
            run.ms = round((monotonic() - run.started) * 1000)
            run.status = state

    def events(self) -> list[dict]:
        if not self.agent:
            return []
        events = []
        for e in self.agent.trace:
            item = _safe_event(
                e, ["read_file", "list_directory", "write_file", "run_tests", "fix_source"]
            )
            if self.settings.execute_tests and e.kind == "tool":
                if e.status == "ok" and "path" in e.data:
                    item["data"]["path"] = e.data["path"]
                if e.name == "run_tests":
                    item["data"].update(
                        {
                            k: e.data[k]
                            for k in ("dependencies", "cases", "timed_out")
                            if k in e.data
                        }
                    )
            events.append(item)
        return events


def create_app(workspace: Path | None = None, runtime_root: Path | None = None) -> FastAPI:
    if runtime_root:
        project_root(runtime_root.resolve())
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    app.add_middleware(
        TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost", "testserver"]
    )
    sessions: dict[str, Session] = {}

    @app.middleware("http")
    async def local(request: Request, call_next):
        origin = request.headers.get("origin")
        if origin and origin != f"{request.url.scheme}://{request.headers.get('host')}":
            return Response(status_code=403)
        if request.method != "GET" and request.headers.get("x-harness") != "1":
            return Response(status_code=403)
        response = await call_next(request)
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; frame-ancestors 'none'; base-uri 'none'"
        )
        response.headers["Cache-Control"] = "no-store"
        return response

    def get(sid: str) -> Session:
        if sid not in sessions:
            raise HTTPException(404, "Сессия недоступна. Начните новую.")
        return sessions[sid]

    @app.get("/api/info")
    async def info():
        env = _api_settings()
        return {
            "models": MODELS,
            "examples": demo.PROMPTS,
            "runtime": bool(runtime_root),
            "workspace": workspace.name if workspace else None,
            "configured": {
                "aicrew": bool(env.get(AICREW_KEY)),
                "openrouter": bool(env.get(OPENROUTER_KEY)),
            },
        }

    @app.get("/api/sessions")
    async def history():
        return [s.snapshot() for s in reversed(sessions.values())]

    @app.post("/api/sessions")
    async def create(settings: Settings):
        if len(sessions) >= 40:
            raise HTTPException(409, "Удалите одну из 40 сессий, чтобы создать новую.")
        if settings.execute_tests and (
            not runtime_root
            or settings.files
            or settings.provider == "demo"
            or "testing" not in settings.skills
        ):
            raise HTTPException(400, "Для запуска нужен отдельный проект и скилл тестирования.")
        if settings.files and (not workspace or settings.provider == "demo"):
            raise HTTPException(400, "Чтение файлов недоступно.")
        if settings.provider == "demo":
            settings.skills = [settings.example]
            settings.model = settings.analysis = "FakeLLM"
        session = Session(settings)
        if settings.execute_tests and runtime_root:
            try:
                (runtime_root / session.id).mkdir(mode=0o700)
            except OSError:
                raise HTTPException(409, "Невозможно создать папку проекта.") from None
        sessions[session.id] = session
        return session.snapshot()

    @app.delete("/api/sessions/{sid}")
    async def delete(sid: str):
        if get(sid).busy:
            raise HTTPException(409, "Дождитесь окончания хода.")
        del sessions[sid]
        return {"ok": True}

    @app.post("/api/sessions/{sid}/send")
    async def send(sid: str, message: Message):
        session = get(sid)
        if session.busy or sum(s.busy for s in sessions.values()) >= 2:
            raise HTTPException(409, "Агент занят. Дождитесь окончания текущего хода.")
        if not message.text.strip() or message.text.strip() == "/readonly":
            raise HTTPException(400, "Введите задачу.")
        if len(session.runs) >= 80:
            raise HTTPException(409, "Достигнут лимит ходов. Начните новую сессию.")
        run = Run(message.text)
        session.runs.append(run)
        folder = (
            runtime_root / sid if session.settings.execute_tests and runtime_root else workspace
        )
        Thread(target=session.execute, args=(run, folder), daemon=True).start()
        return session.snapshot()

    @app.post("/api/sessions/{sid}/stop")
    async def stop(sid: str):
        session = get(sid)
        if session.busy:
            session.runs[-1].cancelled = True
        return {"ok": True}

    @app.get("/api/sessions/{sid}/stream")
    async def stream(sid: str):
        session = get(sid)
        if not session.runs:
            raise HTTPException(404)
        index = len(session.runs) - 1
        run = session.runs[index]

        async def frames():
            previous = ""
            while True:
                data = run.snapshot()
                if data["status"] == "running":
                    data["events"] = session.events()
                payload = json.dumps({"index": index, "run": data}, ensure_ascii=False)
                if payload != previous:
                    yield f"data: {payload}\n\n"
                    previous = payload
                if data["status"] != "running":
                    break
                await asyncio.sleep(0.10)

        return StreamingResponse(frames(), media_type="text/event-stream")

    if DIST.is_dir():
        app.mount("/", StaticFiles(directory=DIST, html=True))
    return app
