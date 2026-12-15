"""Полноэкранный запуск агента и диалог в терминале."""

import asyncio
import json
import os
import sys
from time import monotonic
from typing import ClassVar

from rich.markdown import Markdown
from rich.text import Text
from textual import events, on, work
from textual.app import App, ComposeResult
from textual.containers import Horizontal, VerticalScroll
from textual.widgets import (
    Button,
    Checkbox,
    Collapsible,
    Footer,
    Input,
    Label,
    RichLog,
    Select,
    Static,
    TextArea,
)

from agent.config import load_config
from agent.menu import MODELS, PROXY_VARIABLES


class Composer(TextArea):
    def on_key(self, event: events.Key) -> None:
        if event.key in ("pageup", "pagedown"):
            event.prevent_default()
            event.stop()
            log = self.app.query_one("#log", RichLog)
            if event.key == "pageup":
                log.scroll_page_up()
            else:
                log.scroll_page_down()
        elif event.key in ("enter", "ctrl+j", "shift+enter"):
            event.prevent_default()
            event.stop()
            if event.key == "enter":
                self.app.query_one("#send", Button).press()
            else:
                self.insert("\n")


class AgentApp(App):
    TITLE = "Agent"
    BINDINGS: ClassVar = [
        ("ctrl+s", "start", "Диалог"),
        ("ctrl+n", "reset", "Новый диалог"),
        ("f2", "settings", "Настройки"),
        ("ctrl+q", "quit", "Выход"),
    ]
    CSS = """
    Screen { background: #10151e; color: #e4e9f2; }
    #title { background: #1b2534; color: #72e2c6; padding: 0 2; text-style: bold; }
    #settings { padding: 1 2; scrollbar-color: #428777; }
    Label { color: #aac3dd; margin-top: 1; }
    Select, Input { width: 100%; }
    Checkbox { width: auto; border: none; padding: 0 1; }
    #actions { height: 3; background: #1b2534; padding-left: 1; }
    Button { margin-right: 1; min-width: 13; }
    #start { background: #206b60; color: white; }
    #log { padding: 1 2; scrollbar-color: #428777; }
    #status { color: #77dec3; padding-left: 2; }
    #message { margin: 0 1; width: 1fr; }
    #compose { height: 5; }
    .hidden { display: none; }
    """

    process: asyncio.subprocess.Process | None = None
    started: float | None = None
    generation = 0

    def compose(self) -> ComposeResult:
        yield Static("◆  AGENT    /    Настройки", id="title", markup=False)
        with VerticalScroll(id="settings"):
            yield Label("Провайдер")
            yield Select(
                [("AICrew", "aicrew"), ("OpenRouter", "openrouter")],
                value="aicrew",
                allow_blank=False,
                id="provider",
            )
            yield Label("Режим работы")
            yield Select(
                [
                    ("clarification · скил уточнений", "clarification"),
                    ("prompt_only · правила в промпте", "prompt_only"),
                    ("bare · базовый агент", "bare"),
                    ("Свой YAML", "custom"),
                ],
                value="clarification",
                allow_blank=False,
                id="config",
            )
            yield Input(placeholder="Путь к YAML", id="path", classes="hidden")
            for key, title in [("model", "Модель ответа"), ("analysis", "Модель уточнений")]:
                yield Label(title, id=f"{key}-label")
                yield Select([("nemo-think", "nemo-think")], allow_blank=False, id=key)
                yield Input(placeholder="ID модели", id=f"{key}-id", classes="hidden")
            yield Checkbox("Показывать трассу", True, id="trace")
            yield Checkbox("Кэш ответов", True, id="cache")
            yield Checkbox("Без прокси", True, id="direct")
            yield Checkbox("Без рассуждений при анализе", id="fast")
            with Collapsible(title="Таймаут и файлы"):
                for key, title in [
                    ("timeout", "Таймаут в секундах · 60"),
                    ("trace-file", "Файл трассы JSONL"),
                    ("cache-dir", "Каталог кэша"),
                    ("workspace", "Рабочая папка инструментов"),
                ]:
                    yield Label(title)
                    yield Input(id=key)
        with Horizontal(id="actions"):
            yield Button("Начать ↵", id="start")
            yield Button("Проверить YAML", id="check")
        yield RichLog(id="log", wrap=True, min_width=1, classes="hidden")
        yield Static("", id="status", classes="hidden", markup=False)
        with Horizontal(id="compose", classes="hidden"):
            yield Composer(
                placeholder="Сообщение…  Enter отправить · Ctrl+J новая строка", id="message"
            )
            yield Button("Отправить", id="send")
        yield Footer()

    def on_mount(self) -> None:
        self.set_interval(0.12, self.tick)
        self.models()

    def choice(self, key: str) -> str:
        return str(self.query_one("#" + key, Select).value)

    def field(self, key: str) -> str:
        return self.query_one("#" + key, Input).value.strip()

    def checked(self, key: str) -> bool:
        return self.query_one("#" + key, Checkbox).value

    @on(Select.Changed, "#provider")
    def models(self) -> None:
        provider = self.choice("provider")
        options = [(m, m) for m in MODELS[provider]] + [("Свой ID…", "custom")]
        for key in ("model", "analysis"):
            widget = self.query_one("#" + key, Select)
            widget.set_options(
                options if key == "model" else [("Как для ответа", "same"), *options]
            )
            widget.value = (
                options[0][1]
                if key == "model"
                else ("nemo-fast" if provider == "aicrew" else "same")
            )
        self.query_one("#direct", Checkbox).value = provider == "aicrew"
        self.visibility()

    @on(Select.Changed)
    def visibility(self) -> None:
        config = self.choice("config")
        skills = config in ("clarification", "custom")
        self.query_one("#path").display = config == "custom"
        self.query_one("#analysis-label").display = skills
        self.query_one("#analysis").display = skills
        self.query_one("#fast").display = skills and self.choice("provider") == "openrouter"
        for key in ("analysis", "model"):
            self.query_one(f"#{key}-id").display = (skills or key == "model") and self.choice(
                key
            ) == "custom"

    def arguments(self, check: bool = False) -> list[str]:
        name = self.choice("config")
        if name == "custom":
            name = self.field("path")
            if not name:
                raise ValueError("Введите путь к YAML")
        config = load_config(name)
        provider = self.choice("provider")
        args = [f"--provider={provider}", f"--config={name}"]
        if config.tools and provider == "aicrew":
            raise ValueError("Для инструментов выберите OpenRouter")
        if self.field("workspace"):
            args.append("--workspace=" + self.field("workspace"))
        if check:
            return [*args, "--check-config"]
        for key, flag in [("model", "--model"), ("analysis", "--analysis-model")]:
            value = self.choice(key)
            if key == "analysis" and (not config.skills or value == "same"):
                continue
            if value == "custom":
                value = self.field(key + "-id")
                if not value:
                    raise ValueError("Введите ID модели")
            args.append(f"{flag}={value}")
        if config.skills and provider == "openrouter" and self.checked("fast"):
            args.append("--analysis-no-reasoning")
        if self.checked("trace"):
            args.append("--trace")
        if not self.checked("cache"):
            args.append("--no-cache")
        for key in ("timeout", "trace-file", "cache-dir"):
            if value := self.field(key):
                args.append(f"--{key}={value}")
        return [*args, "--json-stdio"]

    @on(Button.Pressed, "#check")
    @work
    async def check_yaml(self) -> None:
        try:
            args = self.arguments(check=True)
            proc = await asyncio.create_subprocess_exec(
                sys.executable, "-m", "agent", *args, stdout=-1, stderr=-2
            )
            result, _ = await proc.communicate()
            self.notify(
                result.decode().strip(), severity="error" if proc.returncode else "information"
            )
        except (ValueError, OSError) as exc:
            self.notify(str(exc), severity="error")

    def show_chat(self, chat: bool) -> None:
        for key in ("settings", "actions", "log", "compose", "status"):
            self.query_one("#" + key).display = chat == (key in ("log", "compose", "status"))
        if chat:
            self.query_one("#message").focus()
        else:
            self.query_one("#provider").focus()

    @on(Button.Pressed, "#start")
    async def action_start(self) -> None:
        if not self.query_one("#settings").display:
            return
        try:
            args = self.arguments()
            direct = self.checked("direct")
            env = {
                k: v
                for k, v in os.environ.items()
                if not direct or k.lower() not in PROXY_VARIABLES
            }
            self.process = await asyncio.create_subprocess_exec(
                sys.executable,
                "-m",
                "agent",
                *args,
                env=env,
                stdin=-1,
                stdout=-1,
                stderr=-2,
                limit=16 * 1024 * 1024,
            )
        except (ValueError, OSError) as exc:
            self.notify(str(exc), severity="error")
            return
        self.show_chat(True)
        self.query_one("#log", RichLog).clear()
        title = "   /   ".join(
            a.split("=", 1)[1]
            for a in args
            if a.startswith(("--provider=", "--config=", "--model="))
        )
        self.query_one("#title", Static).update("◆  AGENT   /   " + title)
        self.query_one("#status", Static).update("Готов к диалогу   ·   F2 настройки")
        self.receive(self.process, self.generation)

    @work
    async def receive(self, proc: asyncio.subprocess.Process, generation: int) -> None:
        assert proc.stdout
        log = self.query_one("#log", RichLog)
        async for line in proc.stdout:
            if generation != self.generation:
                return
            try:
                frame = json.loads(line)
            except ValueError:
                log.write(Text(line.decode(errors="replace").strip(), style="salmon1"))
                continue
            if not isinstance(frame, dict) or not {"reply", "error", "trace"} <= frame.keys():
                log.write(Text(line.decode(errors="replace").strip(), style="salmon1"))
                continue
            if frame["reply"]:
                log.write(Text("◆ Агент", style="bold #72e2c6"))
                log.write(Markdown(frame["reply"], code_theme="monokai"))
            if frame["trace"]:
                log.write(Text(frame["trace"], style="#92a7bf"))
            if frame["error"]:
                log.write(Text(frame["error"], style="salmon1"))
            self.started = None
            self.query_one("#status", Static).update("Готов к диалогу")
        if generation == self.generation:
            self.started = None
            self.query_one("#status", Static).update("Сеанс завершён · Ctrl+N начать заново")

    def tick(self) -> None:
        if self.started is not None:
            elapsed = monotonic() - self.started
            symbol = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"[int(elapsed * 8) % 10]
            self.query_one("#status", Static).update(f"{symbol} Думаю…  {elapsed:.1f} с")

    @on(Button.Pressed, "#send")
    async def send_message(self) -> None:
        proc = self.process
        text = self.query_one(Composer).text.strip()
        if text == "/exit":
            await self.action_settings()
            return
        if not text or self.started is not None or not proc or proc.returncode is not None:
            return
        assert proc.stdin
        proc.stdin.write((json.dumps(text) + "\n").encode())
        self.started = monotonic()
        self.tick()
        self.query_one("#log", RichLog).write(Text("\n› " + text, style="bold #a3c6ff"))
        self.query_one(Composer).clear()
        self.query_one("#message").focus()

    async def on_unmount(self) -> None:
        await self.stop_session()

    async def stop_session(self) -> None:
        self.generation += 1
        self.started = None
        proc, self.process = self.process, None
        if proc and proc.returncode is None:
            try:
                proc.terminate()
            except ProcessLookupError:
                pass
            await proc.wait()

    async def action_settings(self) -> None:
        await self.stop_session()
        self.show_chat(False)
        self.query_one("#title", Static).update("◆  AGENT    /    Настройки")
        self.query_one(Composer).clear()

    async def action_reset(self) -> None:
        await self.action_settings()
        await self.action_start()


def main() -> None:
    AgentApp().run()


if __name__ == "__main__":
    main()
