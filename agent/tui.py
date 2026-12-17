"""Полноэкранный запуск агента и диалог в терминале."""

import argparse
import asyncio
import json
import os
import shutil
import subprocess
import sys
from math import cos, tau
from pathlib import Path
from time import monotonic
from typing import ClassVar

from rich.console import Console, ConsoleOptions, RenderResult
from rich.markdown import CodeBlock, Markdown
from rich.segment import Segment
from rich.style import Style
from rich.text import Text
from textual import events, on, work
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Grid, Horizontal, Vertical, VerticalScroll
from textual.content import Content
from textual.selection import Selection
from textual.strip import Strip
from textual.widgets import (
    Button,
    Checkbox,
    Footer,
    Input,
    Label,
    OptionList,
    RichLog,
    Select,
    Static,
    TextArea,
)
from textual.widgets._select import SelectCurrent, SelectOverlay

from agent.catalog import CATALOG
from agent.config import load_config
from agent.llm import DEFAULT_TIMEOUT
from agent.menu import MODELS, PROXY_VARIABLES, SKILL_LABELS
from agent.tools import TOOL_REGISTRY
from agent.workspaces import access

# Two square pixels per terminal cell, top and bottom respectively.
_CAT = (
    "                      ",
    "   LL        LL    W  ",
    "   LPL      LPL   WWW ",
    "   LPPVVVVVVPPV    W  ",
    "  LVVVVVVVVVVVVS      ",
    "  LVVDDDDDDDDVVS   LL ",
    "  LVDDWWDDWWDDVS  LV  ",
    "  VSDDEEDDEEDVVS LVVV ",
    "   VSPPDPPDPPSV    VS ",
    "    SSSVVVVSSS    VS  ",
    "     VVLWWLVVV   VS   ",
    "     VVVLLVVVVVSVS    ",
    "    LLLVSSVLLLSSS     ",
    "                      ",
)
_PIXELS = {
    " ": "#0c0911",
    "D": "#190d2c",
    "S": "#7440bb",
    "V": "#9f62ee",
    "L": "#d3abff",
    "P": "#ff9ed7",
    "W": "#fffaff",
    "E": "#78efff",
}


def pixel_cat(blink: bool = False) -> Text:
    sprite = Text(no_wrap=True)
    for row in range(0, len(_CAT), 2):
        if row:
            sprite.append("\n")
        top, bottom = _CAT[row : row + 2]
        if blink and row == 2:
            top = top.replace("WWW", " W ")
        if blink and row == 6:
            top = top.replace("W", "D")
        for a, b in zip(top, bottom, strict=True):
            sprite.append("▀", style=f"{_PIXELS[a]} on {_PIXELS[b]}")
    return sprite


def thinking_frame(elapsed: float) -> Text:
    """A travelling crest with a softer second ripple, driven by the session clock."""
    colors = (
        "#7854ad",
        "#9064cf",
        "#a779ea",
        "#bb8bff",
        "#cda4ff",
        "#dac0ff",
        "#ade2ef",
        "#82f5db",
    )
    wave = Text(no_wrap=True)
    for column in range(15):
        phase = tau * (column / 15 - elapsed / 2.4)
        height = 0.5 + 0.32 * cos(phase) + 0.18 * cos(3 * phase)
        level = round(7 * height)
        wave.append("▁▂▃▄▅▆▇█"[level], style=colors[level])
    wave.append("  Думаю…", style="bold #dfc7ff")
    wave.append(f"  {elapsed:6.1f} с", style="#b6a8cc")
    return wave


def _cli_env(*, direct: bool = False) -> dict[str, str]:
    """Use the launcher's package even when the working directory contains another agent."""
    source = Path(__file__).resolve()
    if not source.is_file():
        raise ValueError(
            "Файлы TUI изменились. Вернитесь в ветку интерфейса и перезапустите agent-tui."
        )
    env = {k: v for k, v in os.environ.items() if not direct or k.lower() not in PROXY_VARIABLES}
    paths = [str(source.parent.parent)]
    if env.get("PYTHONPATH"):
        paths.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(paths)
    return env


class PathInput(Input):
    """Complete local paths without changing the working directory."""

    browsing = False
    matches: tuple[str, ...] = ()
    selected = 0

    def _choices(self) -> tuple[str, ...]:
        value = self.value
        if value in (".", "..", "~"):
            return (value + os.sep,)
        folder, prefix = os.path.split(value)
        parent = Path(folder or ".").expanduser()
        suffixes = {"path": (".yaml", ".yml"), "trace-file": (".jsonl",)}
        choices = []
        for entry in parent.iterdir():
            if not entry.name.startswith(prefix):
                continue
            if entry.name.startswith(".") and not prefix.startswith("."):
                continue
            directory = entry.is_dir()
            if not directory and entry.suffix.lower() not in suffixes.get(self.id or "", ()):
                continue
            candidate = value + entry.name[len(prefix) :] + (os.sep if directory else "")
            if candidate != value:
                choices.append(candidate)
        return tuple(sorted(choices, key=str.casefold))

    def _show_hint(self) -> None:
        if self.parent is None:
            return
        hint = self.parent.query_one(f"#{self.id}-hint", Static)
        text = Text()
        try:
            if self.value:
                text.append(os.path.abspath(Path(self.value).expanduser()), style="#90e7e1")
            else:
                text.append(f"Относительно {Path.cwd()} или полный путь. ~ — домашняя папка.")
        except RuntimeError:
            text.append("Не удалось определить домашнюю папку.")
        if self.matches:
            text.append(
                f"\n↑ ↓  {self.selected + 1}/{len(self.matches)}   Tab — выбрать   Esc — отменить"
            )
            start = max(0, min(self.selected - 1, len(self.matches) - 4))
            for index, value in enumerate(self.matches[start : start + 4], start):
                active = index == self.selected
                text.append("\n")
                text.append(
                    ("› " if active else "  ") + value, style="bold #90e7e1" if active else ""
                )
        elif self.browsing:
            text.append("\nНет совпадений · Backspace — удалить символ · Esc — отменить")
        elif self.value:
            text.append("\nTab — дополнить путь · Esc — перейти дальше")
        else:
            text.append("\n./ и Tab — показать содержимое · Tab — следующее поле")
        hint.update(text)
        hint.display = True
        hint.scroll_visible(animate=False)

    def on_focus(self) -> None:
        self._show_hint()

    def on_blur(self) -> None:
        self.browsing = False
        self.matches = ()
        if self.parent is None:
            return
        self.parent.query_one(f"#{self.id}-hint").display = False

    def _refresh_matches(self) -> None:
        self.selected = 0
        try:
            self.matches = self._choices()
        except (OSError, RuntimeError, ValueError):
            self.matches = ()
            if not self.browsing:
                self.notify("Не удалось открыть папку. Проверьте путь и права доступа.")

    def on_input_changed(self) -> None:
        if not self.value:
            self.browsing = False
            self.matches = ()
        if self.has_focus:
            if self.browsing:
                self._refresh_matches()
            self._show_hint()

    def on_key(self, event: events.Key) -> None:
        key = event.key
        if key == "tab" and self.value and self.cursor_at_end:
            if not self.browsing:
                self._refresh_matches()
                if not self.matches:
                    return
                self.browsing = True
                if len(self.matches) > 1:
                    event.stop()
                    event.prevent_default()
                    self._show_hint()
                    return
            elif not self.matches:
                return
        elif key == "escape":
            if self.browsing:
                self.browsing = False
                self.matches = ()
                self._show_hint()
            else:
                self.screen.focus_next()
            event.stop()
            event.prevent_default()
            return
        elif not self.matches or key not in ("up", "down", "enter"):
            return

        event.stop()
        event.prevent_default()
        if key in ("up", "down"):
            self.selected = (self.selected + (1 if key == "down" else -1)) % len(self.matches)
            self._show_hint()
        else:
            self.browsing = False
            self.value = self.matches[self.selected]
            self.cursor_position = len(self.value)
            self.matches = ()


class ConfigSelect(Select[str]):
    """Keep the dropdown open for skills, with exclusive standalone configurations."""

    choices = (
        ("Уточнения", "clarification"),
        ("Ревью кода", "review"),
        ("Тестирование", "testing"),
        ("bare · без скилов", "bare"),
        ("Авто · универсальный помощник", "auto"),
        ("prompt_only · промпт", "prompt_only"),
        ("Свой YAML", "custom"),
    )
    selected: tuple[str, ...] = ()

    def __init__(self) -> None:
        super().__init__(
            self.choices,
            value="clarification",
            allow_blank=False,
            type_to_search=False,
            id="config",
            tooltip="Клик или пробел — отметить скил. Esc — закрыть список.",
        )

    def sync_choices(self) -> None:
        # Select.value tracks the primary config, including programmatic changes.
        if not self.selected or self.selected[0] != self.value:
            self.selected = (str(self.value),)
        overlay = self.query_one(SelectOverlay)
        for index, (label, key) in enumerate(self.choices):
            mark = "✓" if key in self.selected else " "
            overlay.replace_option_prompt_at_index(index, Text(f"[{mark}] {label}"))
        labels = [label for label, key in self.choices if key in self.selected]
        if len(labels) > 1:
            labels = [
                label
                for key, label in (
                    ("clarification", "Уточнения"),
                    ("review", "Ревью"),
                    ("testing", "Тесты"),
                )
                if key in self.selected
            ]
        self.query_one(SelectCurrent).update(" + ".join(labels))

    @on(SelectOverlay.UpdateSelection)
    def toggle_choice(self, event: SelectOverlay.UpdateSelection) -> None:
        event.stop()
        event.prevent_default()
        key = self.choices[event.option_index][1]
        if key in SKILL_LABELS:
            active = set(self.selected).intersection(SKILL_LABELS)
            active.symmetric_difference_update({key})
            self.selected = tuple(k for k in SKILL_LABELS if k in active) or ("bare",)
        else:
            self.selected = (key,)
            self.expanded = False
            self.focus()
        if self.value == self.selected[0]:
            self.post_message(self.Changed(self, self.value))
        else:
            self.value = self.selected[0]
        self.sync_choices()
        self.query_one(SelectOverlay).highlighted = event.option_index

    def on_key(self, event: events.Key) -> None:
        if self.expanded and event.key == "space":
            event.stop()
            event.prevent_default()
            self.query_one(SelectOverlay).action_select()


class SettingSwitch(Checkbox):
    def render(self) -> Content:
        badge = " ВКЛ  " if self.value else " ВЫКЛ "
        colors = "#0c0911 on #90e7e1" if self.value else "#e2d9ee on #49395d"
        return Content.from_markup(f"[bold {colors}]{badge}[/]  {self.label.plain}")


class CopyableCode(CodeBlock):
    def __rich_console__(self, console: Console, options: ConsoleOptions) -> RenderResult:
        style = Style(
            color="#f5eaff",
            bgcolor="#492c70",
            bold=True,
            meta={"copy_code": self.text.plain},
        )
        yield Text(" Копировать код ", style=style)
        yield from super().__rich_console__(console, options)


class ReplyMarkdown(Markdown):
    elements: ClassVar = {**Markdown.elements, "fence": CopyableCode, "code_block": CopyableCode}


def clipboard_command() -> list[str] | None:
    if sys.platform == "darwin":
        return ["pbcopy"]
    if sys.platform == "win32":
        return ["clip.exe"]
    if os.environ.get("WAYLAND_DISPLAY") and shutil.which("wl-copy"):
        return ["wl-copy"]
    if os.environ.get("DISPLAY") and shutil.which("xclip"):
        return ["xclip", "-selection", "clipboard"]
    return None


class ChatLog(RichLog):
    """Use the same rendered rows for mouse hit testing, highlighting and copying."""

    def render_line(self, y: int) -> Strip:
        line = super().render_line(y)
        left, top = self.scroll_offset
        row = top + y
        start = len(self.lines[row].crop(0, left).text) if left and row < len(self.lines) else 0
        selection = self.text_selection
        if selection and (span := selection.get_span(row)):
            first, last = span
            text = line.text
            a = line.index_to_cell_position(min(len(text), max(0, first - start)))
            b = (
                line.cell_length
                if last == -1
                else line.index_to_cell_position(min(len(text), max(0, last - start)))
            )
            if b > a:
                highlight = Style(color="#110a1c", bgcolor="#c29aff")
                middle = Strip(Segment.apply_style(line.crop(a, b), post_style=highlight))
                line = Strip.join([line.crop(0, a), middle, line.crop(b)])
        return line.apply_offsets(start, row)

    def get_selection(self, selection: Selection) -> tuple[str, str]:
        first = selection.start.y if selection.start else 0
        last = selection.end.y if selection.end else len(self.lines) - 1
        rows = []
        for row in range(first, min(last + 1, len(self.lines))):
            text = self.lines[row].text
            begin = selection.start.x if selection.start and row == first else 0
            end = selection.end.x if selection.end and row == last else len(text)
            rows.append(text.rstrip(" ")[begin:end])
        return "\n".join(rows), ""

    def clear(self) -> "ChatLog":
        if self.is_mounted and self.text_selection:
            self.screen.clear_selection()
        return super().clear()


class Composer(TextArea):
    def __init__(self) -> None:
        super().__init__(
            id="message",
            placeholder="Сообщение…  Enter отправить · Ctrl+J новая строка · ↑ история",
        )
        self.sent: list[str] = []
        self.position = 0
        self.draft = ""

    def reset_input(self, *, new_session: bool = False) -> None:
        if new_session:
            self.sent.clear()
        self.position = len(self.sent)
        self.draft = ""
        self.load_text("")

    def recall(self, index: int) -> None:
        if self.position == len(self.sent):
            self.draft = self.text
        self.position = index
        self.load_text(self.draft if index == len(self.sent) else self.sent[index])
        self.move_cursor(self.document.end)

    def action_cursor_up(self, select: bool = False) -> None:
        row = self.wrapped_document.location_to_offset(self.cursor_location).y
        if not select and row == 0 and self.position > 0:
            self.recall(self.position - 1)
        else:
            super().action_cursor_up(select)

    def action_cursor_down(self, select: bool = False) -> None:
        row = self.wrapped_document.location_to_offset(self.cursor_location).y
        if (
            not select
            and row == self.wrapped_document.height - 1
            and self.position < len(self.sent)
        ):
            self.recall(self.position + 1)
        else:
            super().action_cursor_down(select)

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


class SessionTitle(Static):
    """Keep the conversation header compact. Show session details on hover."""

    def configure(self, args: list[str]) -> None:
        options = dict(arg.split("=", 1) for arg in args if "=" in arg)
        config = options["--config"]
        self.mode = SKILL_LABELS.get(
            config,
            {
                "auto": "Авто",
                "bare": "Чат",
                "prompt_only": "Промпт",
            }.get(config, Path(config).stem),
        )
        if "--skill" in options:
            self.mode = "Навыки"
        self.model = options["--model"]
        self.provider = "AICrew" if options["--provider"] == "aicrew" else "OpenRouter"
        self.details = [f"{self.provider} · {self.model}"]
        if analysis := options.get("--analysis-model"):
            self.details.append(f"Модель навыков · {analysis}")
        for flag, label in (("--skill=", "Навыки"), ("--tool=", "Инструменты")):
            values = [arg.removeprefix(flag) for arg in args if arg.startswith(flag)]
            if values:
                if flag == "--skill=":
                    values.insert(0, config)
                self.details.append(label + " · " + ", ".join(values))
        self.set_workspace(options.get("--workspace", ""))

    def set_workspace(self, path: str) -> None:
        self.folder = (Path(path).name or Path.cwd().name) if path else ""
        self.tooltip = Text("\n".join([*self.details, path]).rstrip())
        self.refresh()

    def render(self) -> Text:
        width = self.size.width
        if not width or not hasattr(self, "mode"):
            return Text()
        title = Text(" AGENT ", style="bold #110a1c on #c29aff", no_wrap=True)
        mode = Text(self.mode, style="bold #d6afff")
        mode.truncate(max(4, width // 4), overflow="ellipsis")
        title.append("  ").append(mode)
        folder = Text(self.folder, style="#90e7e1")
        folder.truncate(min(36, width // 3), overflow="ellipsis")
        room = width - title.cell_len - 2
        if folder and room >= folder.cell_len + 11:
            room -= folder.cell_len + 2
        else:
            folder = Text()
        if room > 2:
            title.append("  ")
            model = Text(self.model, style="#f3edff")
            provider = Text(self.provider + " · ", style="#b7a5cd")
            if provider.cell_len + model.cell_len <= room:
                title.append(provider)
                room -= provider.cell_len
            model.truncate(room, overflow="ellipsis")
            title.append(model)
        if folder:
            title.append(" " * (width - title.cell_len - folder.cell_len - 1)).append(folder)
        title.truncate(width, overflow="ellipsis")
        return title


class AgentApp(App):
    TITLE = "Agent"
    automatic = False
    _auto_tools = False
    BINDINGS: ClassVar = [
        Binding(
            "ctrl+shift+c,ctrl+insert,f6", "copy_selection", "Копировать", show=False, priority=True
        ),
        ("ctrl+s", "start", "Начать"),
        ("ctrl+n", "reset", "Новый диалог"),
        ("f2", "settings", "Завершить диалог → настройки"),
        ("ctrl+q", "quit", "Выход"),
    ]
    ENABLE_COMMAND_PALETTE = False
    CSS = """
    Screen { background: #0c0911; color: #ece7fa; }
    #settings, #log { padding: 1 2; scrollbar-color: #7957a3; scrollbar-size: 1 1; }
    #welcome {
        width: 100%; max-width: 84; height: 9; border: solid #9767df;
        border-title-color: #d4adff; border-title-style: bold; padding: 0 2;
    }
    #mascot { width: 24; height: 7; }
    #summary {
        width: 1fr; height: 7; border-left: solid #65428d; padding-left: 3;
        color: #d5cce6; text-wrap: nowrap; text-overflow: ellipsis;
    }
    .narrow #mascot { display: none; }
    .narrow #summary { border: none; padding: 0; }
    .short #welcome { display: none; }
    #title {
        background: #201331; margin: 1 2 0 2; height: 1;
        text-wrap: nowrap; text-overflow: ellipsis;
    }
    #settings { align-horizontal: center; }
    #fields, #switches, #utilities, #advanced, #actions {
        width: 100%; max-width: 84; height: auto;
    }
    #fields, #switches { grid-size: 2; grid-rows: auto; grid-gutter: 1 4; margin-top: 1; }
    #fields > Vertical { height: auto; }
    .stack #fields, .stack #switches { grid-size: 1; }
    Label { color: #d4b8ff; text-style: bold; }
    .path-hint { height: auto; color: #cbbce1; }
    #advanced Label { margin: 1 0 0 0; }
    #fields Label { margin-bottom: 1; }
    #utilities { height: 1; margin-top: 1; grid-size: 2; grid-gutter: 0 4; }
    #utilities Button { margin: 0; width: 100%; }
    #utilities Button:focus { text-style: bold; background-tint: transparent; }
    .stack #utilities { grid-size: 1; grid-gutter: 1 0; height: 3; }
    #check-result { width: 100%; max-width: 84; height: auto; margin-top: 1; color: #90e7e1; }
    #check-result.failed { color: #ffa89c; }
    #tools, #available-skills { height: auto; }
    #tools Checkbox { margin-top: 1; }
    #tool-info { color: #cbbce1; margin-top: 1; }
    #actions { align-horizontal: center; margin-top: 1; height: 3; }
    #start { width: 39; max-width: 100%; height: 3; margin: 0; }
    .roomy #utilities, .roomy #utilities Button { height: 3; }
    .roomy Select, .roomy Select > SelectCurrent { height: 3; }
    .roomy Select > SelectCurrent { padding: 1 2; }
    .short #settings { padding: 0 2; }
    .short #fields { margin-top: 0; }
    SettingSwitch { width: 100%; }
    Select, Input { width: 100%; max-width: 84; height: 1; }
    Select > SelectCurrent, Input {
        border: none; background: #21182f; color: #f3edff; padding: 0 1; height: 1;
    }
    .keyboard Select:focus > SelectCurrent, .keyboard Input:focus,
    .pointer SelectCurrent:hover, .pointer Input:hover {
        border: none; background: #553583; color: #ffffff; text-style: bold;
    }
    Select .arrow { width: 2; color: #d3abff; }
    SelectOverlay { background: #171020; border: solid #9264ca; padding: 0 1; }
    /* Give the overlay its own hover target so Textual stops at the menu. */
    SelectOverlay:hover { border: solid #c29aff; }
    Toast { background: #21182f; color: #f3edff; border-left: thick #bf98ff; }
    Tooltip { background: #302144; color: #f3edff; }
    SelectOverlay > .option-list--option-highlighted { background: #563584; color: #ffffff; }
    Checkbox, Checkbox:focus {
        width: 100%; border: none; background: transparent; padding: 0; color: #e4dcf4;
    }
    .keyboard Checkbox:focus, .pointer Checkbox:hover { background: #41285e; color: #f7edff; }
    Checkbox > .toggle--button { color: #a293b4; background: #21182f; }
    Checkbox.-on > .toggle--button { color: #90e7e1; }
    Button, Button:focus {
        height: 1; border: none; margin-right: 2; min-width: 0; padding: 0 1;
        background: #302144; color: #ece3ff;
    }
    #start { background: #c29aff; color: #0c0911; }
    .keyboard Button:focus, .keyboard #start:focus,
    .pointer Button:hover, .pointer #start:hover {
        background: #e1c7ff; color: #0c0911; text-style: bold;
    }
    #log { background: #0c0911; color: #e4dcf4; }
    #status { color: #d9c0ff; margin: 0 2; }
    #compose {
        height: 5; margin: 0 2; border: solid #885bbd; padding: 0 1;
    }
    #message, #message:focus { border: none; background: #0c0911; padding: 0; width: 1fr; }
    #message .text-area--placeholder { color: #b6a7cd; }
    #message .text-area--cursor { background: #d6afff; color: #0c0911; }
    .keyboard #send:focus, .pointer #send:hover { color: #0c0911; }
    #send { height: 3; width: 13; margin: 0; color: #0c0911; background: #c29aff; }
    Footer, FooterKey { background: #0c0911; color: #b5a8c9; }
    Footer { padding-left: 1; }
    FooterKey > .footer-key--key { background: #0c0911; color: #c89dff; }
    .hidden { display: none; }
    """

    process: asyncio.subprocess.Process | None = None
    started: float | None = None
    generation = 0
    settings_revision = 0
    approval_id: str | None = None

    def compose(self) -> ComposeResult:
        yield SessionTitle(id="title", classes="hidden")
        with VerticalScroll(id="settings"):
            with Horizontal(id="welcome"):
                yield Static(pixel_cat(), id="mascot")
                yield Static(id="summary", markup=False)
            with Grid(id="fields"):
                for key, title, choices in [
                    ("provider", "Провайдер", [("AICrew", "aicrew"), ("OpenRouter", "openrouter")]),
                    ("config", "Конфигурация", []),
                    ("model", "Модель ответа", [("nemo-think", "nemo-think")]),
                    ("analysis", "Модель навыков", [("nemo-fast", "nemo-fast")]),
                ]:
                    with Vertical(id=key + "-field"):
                        yield Label(title, id=key + "-label", name=title)
                        if key == "config":
                            yield ConfigSelect()
                        else:
                            yield Select(choices, value=choices[0][1], allow_blank=False, id=key)
                        if key == "config":
                            yield PathInput(
                                placeholder="./configs/bare.yaml · Tab", id="path", classes="hidden"
                            )
                            yield Static(id="path-hint", classes="hidden path-hint")
                        elif key != "provider":
                            yield Input(placeholder="ID модели", id=key + "-id", classes="hidden")
            with Grid(id="switches"):
                yield SettingSwitch("Показывать трассу", True, id="trace")
                yield SettingSwitch("Кэш ответов", True, id="cache")
                yield SettingSwitch("Без прокси", True, id="direct")
                yield SettingSwitch(
                    "Без рассуждений", id="fast", tooltip="Без рассуждений при анализе"
                )
            with Grid(id="utilities"):
                yield Button(
                    "Опции и инструменты",
                    id="more",
                    tooltip="Таймаут, файлы, рабочая папка и доступ к инструментам",
                )
                yield Button(
                    "Проверить без API",
                    id="check",
                    tooltip="Проверить YAML, скилы и инструменты без запросов к модели",
                )
            yield Static("", id="check-result", classes="hidden", markup=False)
            with Vertical(id="advanced", classes="hidden"):
                with Vertical(id="available-skills"):
                    for i, skill in enumerate(CATALOG.values()):
                        yield SettingSwitch("Авто · " + skill.label, True, id=f"available-{i}")
                    yield SettingSwitch("Подтверждать запись и запуск", True, id="ask")
                yield Static(id="tool-info", markup=False)
                with Vertical(id="tools"):
                    yield SettingSwitch("Показывать содержимое каталогов", id="list_directory")
                    yield SettingSwitch("Читать файлы", id="read_file")
                    yield SettingSwitch("Поиск по тексту проекта", id="search_workspace")
                    yield SettingSwitch("Обзор дерева проекта", id="list_workspace")
                    yield SettingSwitch(
                        "Внутренний браузер · только разрешённые страницы", id="browser"
                    )
                    yield SettingSwitch("Создавать и перезаписывать файлы", id="write_file")
                    yield SettingSwitch("Запускать pytest в .venv (Linux, bwrap)", id="run_tests")
                    yield SettingSwitch(
                        "Исправлять исходники после провала pytest", id="fix_source"
                    )
                    yield SettingSwitch("Запускать программы · Linux, bwrap", id="run_program")
                    yield SettingSwitch("Выполнять Python без песочницы", id="run_python")
                for key, title in [
                    ("timeout", f"Таймаут в секундах · {DEFAULT_TIMEOUT:g}"),
                    ("trace-file", "Файл трассы JSONL"),
                    ("cache-dir", "Каталог кэша"),
                    ("workspace", "Рабочая папка инструментов"),
                    ("max-tool-calls", "Лимит инструментов на ход"),
                ]:
                    yield Label(title, id=key + "-label")
                    if key == "max-tool-calls":
                        yield Input(id=key, placeholder="Из YAML или 12", type="integer")
                    elif key == "timeout":
                        yield Input(id=key, placeholder=f"{DEFAULT_TIMEOUT:g}")
                    else:
                        examples = {
                            "trace-file": "./trace.jsonl · пусто — не сохранять",
                            "cache-dir": "./evals/cache · каталог кэша",
                            "workspace": "./src или ~/project/src · пусто — текущая папка",
                        }
                        yield PathInput(id=key, placeholder=examples[key] + " · Tab")
                        yield Static(id=key + "-hint", classes="hidden path-hint")
            with Horizontal(id="actions"):
                yield Button(
                    "Начать диалог",
                    id="start",
                    tooltip="Открыть новый диалог с выбранными параметрами · Ctrl+S",
                )
        yield ChatLog(id="log", wrap=True, min_width=1, classes="hidden")
        yield Static("", id="status", classes="hidden", markup=False)
        with Horizontal(id="compose", classes="hidden"):
            yield Composer()
            yield Button("Отправить", id="send", tooltip="Отправить · Enter")
        yield Footer()

    def on_resize(self, event: events.Resize) -> None:
        self.screen.set_class(event.size.width < 68, "narrow")
        self.screen.set_class(event.size.height < 30, "short")
        self.screen.set_class(event.size.width < 54, "stack")
        self.screen.set_class(event.size.width >= 68 and event.size.height >= 36, "roomy")

    @on(Button.Pressed, "#more")
    def toggle_advanced(self) -> None:
        advanced = self.query_one("#advanced")
        advanced.display = not advanced.display
        self.update_options_label()
        if advanced.display:
            self.query_one("#read_file").focus()

    def update_options_label(self) -> None:
        advanced = self.query_one("#advanced")
        count = sum(self.checked(key) for key in TOOL_REGISTRY if self.query("#" + key))
        closed = f"Опции · инструментов {count}" if count else "Опции и инструменты"
        self.query_one("#more", Button).label = "Скрыть опции" if advanced.display else closed

    async def on_event(self, event: events.Event) -> None:
        # Keep keyboard focus intact while the pointer previews another control.
        if isinstance(event, (events.MouseMove, events.MouseDown, events.Key)) and (
            not event.is_forwarded or isinstance(event, events.MouseEvent)
        ):
            pointer = not isinstance(event, events.Key)
            if pointer != self.screen.has_class("pointer"):
                self.screen.set_class(pointer, "pointer")
                self.screen.set_class(not pointer, "keyboard")
            if isinstance(event, events.MouseMove) and isinstance(self.focused, OptionList):
                index = self.screen.get_style_at(*event.screen_offset).meta.get("option")
                if isinstance(index, int):
                    self.focused.highlighted = index
        await super().on_event(event)

    def on_mount(self) -> None:
        if self.automatic:
            self.query_one(ConfigSelect).value = "auto"
        self.screen.add_class("keyboard")
        self.set_interval(4.5, self.blink)
        self.status_line = self.query_one("#status", Static)
        self.set_interval(1 / 20, self.tick)
        self.models()

    def choice(self, key: str) -> str:
        return str(self.query_one("#" + key, Select).value)

    def field(self, key: str) -> str:
        widget = self.query_one("#" + key, Input)
        value = widget.value.strip()
        if isinstance(widget, PathInput) and value.startswith("~"):
            try:
                return str(Path(value).expanduser())
            except RuntimeError as exc:
                raise ValueError("Не удалось определить домашнюю папку") from exc
        return value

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
        picker = self.query_one(ConfigSelect)
        picker.sync_choices()
        selected = picker.selected
        config = self.choice("config")
        if (config == "auto") != self._auto_tools:
            self._auto_tools = config == "auto"
            for key in access("execute"):
                if self.query("#" + key):
                    self.query_one("#" + key, Checkbox).value = self._auto_tools
            self.query_one("#workspace", Input).placeholder = (
                "Пусто — новый проект · или путь к существующему"
                if self._auto_tools
                else "./src или ~/project/src · пусто — текущая папка"
            )
        self.query_one("#available-skills").display = config == "auto"
        browser = self.query_one("#browser", Checkbox)
        browser.display = config == "auto"
        if config != "auto":
            browser.value = False
        location = Path.cwd()
        directory = str(location)
        if location.is_relative_to(Path.home()):
            directory = "~/" + str(location.relative_to(Path.home()))
        summary = Text("\nAgent · Настройка диалога\n", style="bold #c498ff")
        summary.append(directory + "\n", style="#b5a8c9")
        summary.append(
            "Тестирование, затем независимое ревью результатов."
            if "review" in selected and "testing" in selected
            else {
                "auto": "Навыки выбираются по задаче. Запись и запуск с подтверждением.",
                "clarification": "Скил уточнит недостающие требования.",
                "prompt_only": "Уточнениями управляет системный промпт.",
                "bare": "Запрос сразу получит модель ответа.",
                "testing": "Подготовить тесты и проверить граничные случаи.",
                "review": "Найти ошибки и предложить исправления.",
                "custom": "Параметры будут загружены из YAML.",
            }[config],
            style="not bold #e5dcfa",
        )
        summary.append("\nПробел  отметить скил    Esc  закрыть список", style="#90e7e1")
        self.query_one("#summary", Static).update(summary)
        for name in ("write_file", "run_python", "run_tests", "fix_source", "run_program"):
            switch = self.query_one("#" + name, Checkbox)
            switch.disabled = ("review" in selected and "testing" not in selected) or (
                config == "auto" and name == "run_python"
            )
            if switch.disabled:
                switch.value = False
        self.update_options_label()
        self.query_one("#tool-info", Static).update(
            "Ревью работает только на чтение. Данные файлов могут попасть в модель."
            if "review" in selected and "testing" not in selected
            else "Нужна модель с поддержкой инструментов. Данные файлов могут попасть в модель. "
            "Разрешайте выполнение кода только в изолированной среде."
        )
        skills = "clarification" in selected or config in ("custom", "auto")
        self.query_one("#path").display = config == "custom"
        self.query_one("#analysis-field").display = skills
        self.query_one("#analysis").display = skills
        self.query_one("#fast").display = skills and self.choice("provider") == "openrouter"
        for key in ("analysis", "model"):
            self.query_one(f"#{key}-id").display = (skills or key == "model") and self.choice(
                key
            ) == "custom"

    def arguments(self, check: bool = False) -> list[str]:
        name, *extra = self.query_one(ConfigSelect).selected
        if name == "custom":
            name = self.field("path")
            if not name:
                raise ValueError("Введите путь к YAML")
        config = load_config(name, extra_skills=extra)
        provider = self.choice("provider")
        args = [f"--provider={provider}", f"--config={name}"]
        if name == "auto":
            args.append("--access=none")
            if self.checked("browser"):
                args.append("--browser")
            if self.checked("ask"):
                args.append("--ask")
            args.extend(
                f"--disable-skill={key}"
                for i, key in enumerate(CATALOG)
                if not self.checked(f"available-{i}")
            )
        args.extend(f"--skill={key}" for key in extra)
        args.extend(
            f"--tool={key}" for key in TOOL_REGISTRY if self.query("#" + key) and self.checked(key)
        )
        if self.field("workspace"):
            args.append("--workspace=" + self.field("workspace"))
        if value := self.field("max-tool-calls"):
            args.append("--max-tool-calls=" + value)
        if check:
            return [*args, "--check-config"]
        for key, flag in [("model", "--model"), ("analysis", "--analysis-model")]:
            value = self.choice(key)
            if key == "analysis" and (
                not self.query_one("#analysis").display
                or (not config.skills and name != "auto")
                or value == "same"
            ):
                continue
            if value == "custom":
                value = self.field(key + "-id")
                if not value:
                    raise ValueError("Введите ID модели")
            args.append(f"{flag}={value}")
        if config.skills and self.query_one("#fast").display and self.checked("fast"):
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
    @work(exclusive=True, group="config-check")
    async def check_yaml(self) -> None:
        try:
            args = self.arguments(check=True)
            revision = self.settings_revision
            proc = await asyncio.create_subprocess_exec(
                sys.executable, "-P", "-m", "agent", *args, env=_cli_env(), stdout=-1, stderr=-2
            )
            result, _ = await proc.communicate()
            if revision != self.settings_revision:
                return
            message = result.decode().strip()
            failed = bool(proc.returncode)
        except (ValueError, OSError) as exc:
            message, failed = str(exc), True
        report = self.query_one("#check-result", Static)
        report.set_class(failed, "failed")
        report.update(
            ("Ошибка проверки" if failed else "Конфигурация проверена без API") + "\n" + message
        )
        report.display = True
        report.scroll_visible()

    @on(Input.Changed)
    @on(Checkbox.Changed)
    @on(Select.Changed)
    def clear_report(self) -> None:
        self.settings_revision += 1
        self.query_one("#check-result").display = False

    def check_action(self, action: str, parameters: tuple[object, ...]) -> bool | None:
        if action in ("start", "settings", "reset"):
            return self.query_one("#settings").display == (action == "start")
        return super().check_action(action, parameters)

    def show_chat(self, chat: bool) -> None:
        self.screen.clear_selection()
        for key in ("settings", "title", "log", "compose", "status"):
            self.query_one("#" + key).display = chat == (key != "settings")
        self.refresh_bindings()
        if chat:
            self.query_one("#message").focus()
        else:
            self.query_one("#provider").focus()

    @on(Button.Pressed, "#start")
    async def action_start(self) -> None:
        if not self.query_one("#settings").display:
            return
        await self.start_session()

    async def start_session(self) -> None:
        try:
            args = self.arguments()
            env = _cli_env(direct=self.checked("direct"))
            self.process = await asyncio.create_subprocess_exec(
                sys.executable,
                "-P",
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
            self.show_chat(False)
            return
        self.show_chat(True)
        self.query_one(Composer).reset_input(new_session=True)
        self.query_one("#log", RichLog).clear()
        self.query_one(SessionTitle).configure(args)
        self.ready()
        self.receive(self.process, self.generation)

    def ready(self) -> None:
        status = Text(" Жду ввода ", style="bold #0c0911 on #90e7e1")
        status.append("  Ctrl+Shift+C / F6 · копировать", style="#b7a5cd")
        self.status_line.update(status)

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
            if isinstance(frame, dict) and "workspace" in frame:
                self.query_one(SessionTitle).set_workspace(frame["workspace"])
                log.write(Text("Проект · " + frame["workspace"], style="#b7a5cd"))
                continue
            if isinstance(frame, dict) and "progress" in frame:
                self.phase = frame["progress"]
                continue
            if isinstance(frame, dict) and "approval" in frame:
                self.approval_id = frame["id"]
                log.write(Text(frame["approval"], style="bold #ffd29e"))
                self.started = None
                self.status_line.update("Подтверждение · да / нет · варианты в запросе")
                continue
            if not isinstance(frame, dict) or not {"reply", "error", "trace"} <= frame.keys():
                log.write(Text(line.decode(errors="replace").strip(), style="salmon1"))
                continue
            if frame["reply"]:
                log.write(Text("\n Агент ", style="bold #0c0911 on #c29aff"))
                log.write(ReplyMarkdown(frame["reply"], code_theme="monokai"))
            if frame["trace"]:
                log.write(Text(frame["trace"], style="#b7a5cd"))
            if frame["error"]:
                log.write(Text(frame["error"], style="salmon1"))
            self.started = None
            self.ready()
        if generation == self.generation:
            self.started = None
            self.status_line.update("Сеанс завершён · Ctrl+N начать заново")

    async def on_click(self, event: events.Click) -> None:
        code = self.screen.get_style_at(*event.screen_offset).meta.get("copy_code")
        if not isinstance(code, str):
            return
        if not self.screen.get_selected_text():
            await self._copy_text(code)

    async def action_copy_selection(self) -> None:
        text = self.screen.get_selected_text()
        if not text and isinstance(self.focused, (TextArea, Input)):
            text = self.focused.selected_text
        if text:
            await self._copy_text(text)

    async def _copy_text(self, text: str) -> None:
        command = clipboard_command()
        if command:
            try:
                proc = await asyncio.create_subprocess_exec(
                    *command,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                try:
                    async with asyncio.timeout(3):
                        await proc.communicate(
                            text.encode("utf-16" if sys.platform == "win32" else "utf-8")
                        )
                finally:
                    if proc.returncode is None:
                        try:
                            proc.kill()
                        except ProcessLookupError:
                            pass
                        await proc.wait()
                if proc.returncode:
                    raise subprocess.CalledProcessError(proc.returncode, command)
            except (OSError, subprocess.SubprocessError):
                self.notify("Не удалось скопировать текст", severity="error")
                return
            self.notify("Текст скопирован", timeout=2)
        else:
            self.copy_to_clipboard(text)
            self.notify("Текст передан терминалу · требуется поддержка OSC 52", timeout=3)

    def blink(self) -> None:
        mascot = self.query_one("#mascot", Static)
        if self.query_one("#settings").display and mascot.region.width:
            mascot.update(pixel_cat(blink=True))
            self.set_timer(0.16, lambda: mascot.update(pixel_cat()))

    def tick(self) -> None:
        if self.started is not None:
            self.status_line.update(
                thinking_frame(monotonic() - self.started) + "  " + getattr(self, "phase", "")
            )

    @on(Button.Pressed, "#send")
    async def send_message(self) -> None:
        proc = self.process
        composer = self.query_one(Composer)
        text = composer.text.strip()
        if text == "/exit":
            await self.action_settings()
            return
        if (
            (not text and not self.approval_id)
            or self.started is not None
            or not proc
            or proc.returncode is not None
        ):
            return
        assert proc.stdin
        approval = self.approval_id
        self.approval_id = None
        proc.stdin.write(
            (json.dumps({"id": approval, "answer": text} if approval else text) + "\n").encode()
        )
        self.phase = ""
        self.started = monotonic()
        self.tick()
        log = self.query_one("#log", RichLog)
        if approval:
            composer.reset_input()
            composer.focus()
            return
        log.write(Text("\n Вы ", style="bold #0c0911 on #90e7e1"))
        log.write(Text(text, style="#f9f3ff"))
        composer.sent.append(text)
        composer.reset_input()
        composer.focus()

    async def on_unmount(self) -> None:
        await self.stop_session()

    async def stop_session(self) -> None:
        self.generation += 1
        self.approval_id = None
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
        self.query_one(Composer).reset_input(new_session=True)

    async def action_reset(self) -> None:
        await self.stop_session()
        await self.start_session()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Полноэкранный диалог с агентом. Ctrl+Q для выхода."
    )
    parser.add_argument("--config", choices=("auto", "clarification"), default="auto")
    app = AgentApp()
    app.automatic = parser.parse_args(argv).config == "auto"
    app.run()


if __name__ == "__main__":
    main()
