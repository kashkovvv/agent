"""Loopback-only workspace for a single local operator."""

import asyncio
import json
from copy import deepcopy
from dataclasses import dataclass, field
from hashlib import sha256
from pathlib import Path
from threading import Event as Signal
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
from agent.catalog import CATALOG
from agent.cli import _model_error, _safe_event
from agent.config import build_agent, load_config
from agent.llm import AICREW_KEY, OPENROUTER_KEY, AICrewLLM, OpenAICompatLLM, _api_settings
from agent.menu import MODELS
from agent.programs import available
from agent.progress import observer
from agent.runtime import project_root
from agent.tools import _workspace_path
from agent.types import LLMClient
from agent.web import demo
from agent.workspaces import access, project
from skills.notes import NotesJob

DIST = Path(__file__).resolve().parents[2] / "web" / "dist"


class Settings(BaseModel):
    provider: Literal["aicrew", "openrouter", "demo"] = "aicrew"
    model: str = Field(default="nemo-think", min_length=1, max_length=150, pattern=r"^[\w.:/-]+$")
    analysis: str = Field(default="nemo-fast", min_length=1, max_length=150, pattern=r"^[\w.:/-]+$")
    skills: list[str] = ["clarification"]
    automatic: bool = False
    mode: Literal["none", "read", "write", "execute"] = "none"
    project: str = ""
    create: bool = True
    ask: bool = True
    files: bool = False
    execute_tests: bool = False
    example: Literal["clarification", "testing", "review"] = "clarification"


class AccessUpdate(BaseModel):
    mode: Literal["none", "read", "write", "execute"]
    ask: bool


class NotesInput(BaseModel):
    source: str = Field(min_length=1, max_length=4096)
    reference: str | None = Field(default=None, min_length=1, max_length=4096)


class Message(BaseModel):
    notes: NotesInput | None = None
    text: str = Field(min_length=1, max_length=50000)


class Decision(BaseModel):
    id: str
    allow: bool
    session: bool = False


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
        main = factory(settings.model, timeout=None)
        analysis = factory(settings.analysis, timeout=None)
    if settings.automatic and settings.provider != "demo":
        config = load_config("auto")
        config.available = settings.skills
        config.tools = access(settings.mode)
        if settings.files:
            config.tools = access("read")
        agent = build_agent(config, main, skill_llm_client=analysis, workspace=workspace or ".")
        agent.ask = settings.ask
        return agent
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
    id: str = field(default_factory=lambda: uuid4().hex)
    approval: dict | None = None
    signal: Signal = field(default_factory=Signal)
    allowed: bool | str = False
    notes: NotesInput | None = None
    artifacts: dict[str, tuple[str, str]] = field(default_factory=dict)

    def approve(self, action: str, target: str) -> bool | str:
        self.signal.clear()
        self.allowed = False
        self.approval = {"id": uuid4().hex, "action": action, "target": target}
        while not self.cancelled and not self.signal.wait(timeout=0.25):
            pass
        self.approval = None
        if self.cancelled:
            raise Cancelled
        return self.allowed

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
            "id": self.id,
            "approval": self.approval,
            "artifacts": list(self.artifacts),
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
    notes_agent: Agent | None = None
    folder: Path | None = None
    runs: list[Run] = field(default_factory=list)

    @property
    def busy(self) -> bool:
        return bool(self.runs and self.runs[-1].status == "running")

    def snapshot(self) -> dict:
        return {
            "id": self.id,
            "settings": self.settings.model_dump(),
            "grants": sorted(self.agent.permissions.grants) if self.agent else [],
            "blocked": len(self.agent.permissions.blocked) if self.agent else 0,
            "runs": [r.snapshot() for r in self.runs],
        }

    def execute(self, run: Run, workspace: Path | None) -> None:
        token = observer.set(run)
        state = "error"
        try:
            if run.notes:
                assert workspace and self.folder == workspace
                factory = AICrewLLM if self.settings.provider == "aicrew" else OpenAICompatLLM
                client = factory(self.settings.model, timeout=None)
                job = NotesJob(workspace, client, run.notes.source, run.notes.reference)
                self.notes_agent = job.agent
                run.reply = job.run()
                if run.cancelled:
                    raise Cancelled
                for ext in ("tex", "pdf", "markdown"):
                    path = job.result.get(ext)
                    if path:
                        content = _workspace_path(workspace, path).read_bytes()
                        run.artifacts[ext] = (path, sha256(content).hexdigest())
                state = job.agent.outcome
                return
            if self.agent is None:
                self.agent = build(self.settings, workspace)
            agent = self.agent
            # A failed or cancelled turn must never appear in the model's next request.
            checkpoint = deepcopy(agent._skills_states)
            memory = deepcopy(agent.memory)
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
                state = "waiting" if run.questions else agent.outcome
            finally:
                if state == "error":
                    del agent.history[size:]
                    agent._skills_states = checkpoint
                    agent.memory = memory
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
            self.notes_agent = None
            run.partial = ""
            run.ms = round((monotonic() - run.started) * 1000)
            run.status = state

    def events(self) -> list[dict]:
        agent = self.notes_agent or self.agent
        if not agent:
            return []
        events = []
        for number, e in enumerate(agent.trace, 1):
            item = _safe_event(e, access("execute"))
            item.update(session_id=self.id, run_id=self.runs[-1].id, sequence=number)
            if (self.settings.execute_tests or self.settings.mode != "none") and e.kind == "tool":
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

    @app.post("/api/models/{provider}")
    def models(provider: Literal["aicrew", "openrouter"]):
        from agent.llm import provider_models

        try:
            return provider_models(provider)
        except Exception:  # noqa: BLE001 - Keep provider credentials and endpoint errors private.
            raise HTTPException(503, "Каталог недоступен. Сохранены локальные модели.") from None

    @app.get("/api/info")
    async def info():
        env = _api_settings()
        return {
            "models": MODELS,
            "catalog": {
                key: {"label": v.label, "description": v.description, "version": v.version}
                for key, v in CATALOG.items()
            },
            "languages": available(),
            "root": str(runtime_root) if runtime_root else None,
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
        if settings.automatic and "skills" not in settings.model_fields_set:
            settings.skills=list(CATALOG)
        if set(settings.skills) - CATALOG.keys():
            raise HTTPException(422, "Неизвестный навык.")
        if (
            settings.automatic
            and runtime_root
            and settings.provider != "demo"
            and not settings.files
            and "mode" not in settings.model_fields_set
            and settings.create
            and not settings.project
        ):
            settings.mode = "execute"
        if settings.automatic and settings.execute_tests:
            raise HTTPException(400, "Несовместимые режимы")
        if settings.mode != "none" and (
            not settings.automatic
            or not runtime_root
            or settings.files
            or settings.provider == "demo"
        ):
            raise HTTPException(400, "Режим недоступен")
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
        if settings.mode != "none" and runtime_root:
            settings.project = settings.project.strip() or session.id
            try:
                session.folder = project(runtime_root, settings.project, create=settings.create)
            except (OSError, ValueError):
                raise HTTPException(400, "Проверьте имя проекта и режим создания папки.") from None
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

    @app.post("/api/sessions/{sid}/permissions")
    async def permissions(sid: str, change: AccessUpdate):
        session = get(sid)
        if session.busy or not session.folder or not session.settings.automatic:
            raise HTTPException(409, "Нужна свободная сессия проекта")
        if session.folder.resolve() != session.folder or not session.folder.is_dir():
            raise HTTPException(409, "Папка была изменена")
        if session.agent:
            session.agent.configure_access(change.mode, change.ask)
        session.settings.mode, session.settings.ask = change.mode, change.ask
        return session.snapshot()

    @app.post("/api/sessions/{sid}/send")
    async def send(sid: str, message: Message):
        session = get(sid)
        if session.busy or sum(s.busy for s in sessions.values()) >= 2:
            raise HTTPException(409, "Агент занят. Дождитесь окончания текущего хода.")
        if not message.text.strip() or message.text.strip().split(" ", 1)[0] in {
            "/readonly",
            "/permissions",
        }:
            raise HTTPException(400, "Введите задачу.")
        if len(session.runs) >= 80:
            raise HTTPException(409, "Достигнут лимит ходов. Начните новую сессию.")
        if session.folder and (
            not session.folder.is_dir() or session.folder.resolve() != session.folder
        ):
            raise HTTPException(409, "Папка проекта была изменена или перемещена.")
        if session.folder and any(s.busy and s.folder == session.folder for s in sessions.values()):
            raise HTTPException(409, "Этот проект уже занят.")
        if session.agent:
            session.agent.trace.clear()
        if message.notes:
            if not session.folder or session.settings.mode not in {"write", "execute"}:
                raise HTTPException(400, "Для конспекта выберите проект с разрешением записи.")
            if not message.notes.source.strip():
                raise HTTPException(400, "Укажите источник конспекта.")
        run = Run(message.text, notes=message.notes)
        session.runs.append(run)
        folder = (
            runtime_root / sid if session.settings.execute_tests and runtime_root else workspace
        )
        Thread(target=session.execute, args=(run, session.folder or folder), daemon=True).start()
        return session.snapshot()

    @app.get("/api/sessions/{sid}/notes/{rid}/{kind}")
    async def download(sid: str, rid: str, kind: str):
        session = get(sid)
        folder = session.folder
        run = next((r for r in session.runs if r.id == rid), None)
        if not folder or not run or run.status not in {"done", "partial"} or kind not in run.artifacts:
            raise HTTPException(404)
        name, digest = run.artifacts[kind]
        try:
            if folder.resolve() != folder:
                raise ValueError
            path = _workspace_path(folder, name)
            if not path.is_file() or path.stat().st_size > 32_000_000:
                raise ValueError
            content = path.read_bytes()
            if sha256(content).hexdigest() != digest:
                raise ValueError
        except (ValueError, OSError):
            raise HTTPException(410, "Файл изменён или недоступен.") from None
        return Response(content, media_type="application/octet-stream",
                        headers={"Content-Disposition": f'attachment; filename="{path.name}"'})

    @app.post("/api/sessions/{sid}/approve")
    async def approve(sid: str, decision: Decision):
        session = get(sid)
        run = session.runs[-1] if session.busy else None
        if not run or not run.approval or decision.id != run.approval["id"] or run.signal.is_set():
            raise HTTPException(409, "Запрос уже закрыт.")
        if decision.session and (not decision.allow or run.approval["action"] == "fix_source"):
            raise HTTPException(400, "Недопустимая область разрешения")
        run.allowed = "session" if decision.session else decision.allow
        run.signal.set()
        return {"ok": True}

    @app.post("/api/sessions/{sid}/stop")
    async def stop(sid: str):
        session = get(sid)
        if session.busy:
            session.runs[-1].cancelled = True
            session.runs[-1].signal.set()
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
                data["grants"] = sorted(session.agent.permissions.grants) if session.agent else []
                data["blocked"] = len(session.agent.permissions.blocked) if session.agent else 0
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
