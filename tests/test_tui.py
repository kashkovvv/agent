import asyncio
import json
from pathlib import Path

import pytest
from textual.widgets import Button, Checkbox, Input, RichLog, Select

from agent import cli
from agent.llm import FakeLLM
from agent.tui import AgentApp, Composer
from evals.cache import CachedLLM


def test_settings() -> None:
    async def run() -> None:
        app = AgentApp()
        async with app.run_test(size=(65, 20)) as pilot:
            await pilot.pause()
            assert "--analysis-model=nemo-fast" in app.arguments()
            assert app.checked("direct")
            app.query_one("#provider", Select).value = "openrouter"
            app.query_one("#config", Select).value = "bare"
            await pilot.pause()
            assert not app.checked("direct")
            assert not app.query_one("#analysis").display
            app.query_one("#model", Select).value = "custom"
            app.query_one("#cache", Checkbox).value = False
            await pilot.pause()
            with pytest.raises(ValueError, match="ID"):
                app.arguments()
            app.query_one("#model-id", Input).value = "test/id"
            assert "--model=test/id" in app.arguments()
            assert "--no-cache" in app.arguments()
            assert "--check-config" in app.arguments(check=True)

    asyncio.run(run())


def test_json_dialogue(monkeypatch, capsys) -> None:
    fake = FakeLLM(["Ответ\n2", "OK"])
    monkeypatch.setattr(cli, "AICrewLLM", lambda **kwargs: fake)
    messages = iter(["Пункт\n2", "Дальше", "/exit"])
    monkeypatch.setattr("builtins.input", lambda: json.dumps(next(messages)))
    assert cli.main(["--provider=aicrew", "--model=test", "--json-stdio", "--no-cache"]) == 0
    frames = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert frames[0] == {"reply": "Ответ\n2", "trace": "", "error": None}
    assert fake.calls[1].messages[-2]["content"] == "Ответ\n2"


def test_full_screen_cached_chat(tmp_path: Path, monkeypatch) -> None:
    # A different checkout in cwd must not replace the CLI paired with this TUI.
    other = tmp_path / "agent"
    other.mkdir()
    (other / "__init__.py").touch()
    (other / "__main__.py").write_text("raise SystemExit('unknown --json-stdio')")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("AICREW_API_KEY", "offline-test")
    cache = CachedLLM(FakeLLM(["Готово"]), "nemo-think", tmp_path / "aicrew")
    cli.build_agent(cli.load_config("bare"), llm_client=cache).send("a\nb")

    async def run() -> None:
        app = AgentApp()
        async with app.run_test() as pilot:
            app.query_one("#config", Select).value = "bare"
            app.query_one("#cache-dir", Input).value = str(tmp_path)
            await pilot.press("ctrl+s")
            assert app.query_one(Composer).has_focus
            await pilot.press("a", "ctrl+j", "b")
            assert app.query_one(Composer).text == "a\nb"
            await pilot.press("enter")
            log = app.query_one(RichLog)
            async with asyncio.timeout(8):
                while not any("Готово" in line.text for line in log.lines):
                    await pilot.pause(0.05)
            assert app.started is None
            assert any("Ход:" in line.text for line in log.lines)
            await pilot.press("up")
            assert app.query_one(Composer).text == "a\nb"
            proc = app.process
            await pilot.press("f2")
            assert proc and proc.returncode is not None
            assert app.query_one("#settings").display

    asyncio.run(run())


def test_settings_fit_short_and_wide_terminals() -> None:
    async def run() -> None:
        app = AgentApp()
        async with app.run_test(size=(184, 45)) as pilot:
            await pilot.pause()
            provider = app.query_one("#provider")
            banner = app.query_one("#welcome")
            assert banner.region.width == 2 * provider.region.width + 4
            assert banner.region.x == provider.region.x == app.query_one("#actions").region.x
            await pilot.resize_terminal(60, 22)
            await pilot.pause()
            assert not banner.display
            assert app.query_one("#start").region.bottom <= 21
            await pilot.click("#provider")
            await pilot.press("down", "enter")
            assert app.choice("provider") == "openrouter"

    asyncio.run(run())


def test_copy_individual_code_blocks(monkeypatch) -> None:
    from agent.tui import ReplyMarkdown

    monkeypatch.setattr("agent.tui.clipboard_command", lambda: None)

    async def run() -> None:
        app = AgentApp()
        async with app.run_test(size=(90, 36)) as pilot:
            app.show_chat(True)
            await pilot.pause()
            log = app.query_one(RichLog)
            log.write(ReplyMarkdown("Пример\n\n```py\nif x:\n    f()\n```\n\n~~~sh\npwd\n~~~"))
            await pilot.pause()
            buttons = [
                (line.text.index("Копировать код"), y)
                for y, line in enumerate(app.screen._compositor.render_strips())
                if "Копировать код" in line.text
            ]
            assert len(buttons) == 2
            for point, expected in zip(buttons, ["if x:\n    f()\n", "pwd\n"], strict=True):
                await pilot.click(offset=point)
                assert app.clipboard == expected

    asyncio.run(run())


def test_pixel_switch_and_wait_indicator() -> None:
    from time import monotonic

    from agent.tui import SettingSwitch

    async def run() -> None:
        app = AgentApp()
        async with app.run_test() as pilot:
            switch = app.query_one("#trace", SettingSwitch)
            assert "ВКЛ" in switch.render().plain
            await pilot.click("#trace")
            assert "ВЫКЛ" in switch.render().plain
            assert "--trace" not in app.arguments()
            app.show_chat(True)
            app.started = monotonic()
            app.tick()
            await pilot.pause()
            assert any("Думаю…" in row.text for row in app.screen._compositor.render_strips())

    asyncio.run(run())


def test_plain_controls_have_space_and_centered_start() -> None:
    async def run() -> None:
        app = AgentApp()
        async with app.run_test(size=(184, 45)) as pilot:
            await pilot.pause()
            start = app.query_one("#start").region
            assert start.height == 3 and abs(start.center[0] - 92) <= 1
            assert app.query_one("#check").region.bottom < start.y
            assert app.query_one("#trace").region.bottom < app.query_one("#direct").region.y
            for key in ("provider", "config", "model", "analysis"):
                label = app.query_one(f"#{key}-label").region
                assert label.height == 1
                assert app.query_one("#" + key).region.y == label.bottom + 1
            assert app.query_one("#provider").region.height == 3
            for key in ("more", "check", "start"):
                button = app.query_one("#" + key, Button)
                lines = str(button.label).splitlines()
                assert len(lines) == 1
                if key == "start":
                    rendered = app.screen._compositor.render_strips()
                    for y, line in enumerate(lines, start=start.y + 1):
                        assert rendered[y].text[start.x : start.right].strip() == line.strip()
                assert all(len(line) <= button.content_size.width for line in lines)
            await pilot.click("#trace")
            assert not app.checked("trace")
            assert "ВЫКЛ" in app.query_one("#trace", Checkbox).render().plain
            await pilot.click("#more")
            assert app.query_one("#advanced").display
            assert app.query_one("#read_file").has_focus

    asyncio.run(run())


def test_reset_stays_in_chat(monkeypatch) -> None:
    from unittest.mock import Mock

    async def run() -> None:
        app = AgentApp()
        async with app.run_test() as pilot:
            await pilot.press("ctrl+s")
            screen = "\n".join(line.text for line in app.screen._compositor.render_strips())
            assert screen.lower().count("настройки") == 1
            assert "Отправить" in screen
            assert "Ctrl+J новая строка" in screen
            first = app.process
            assert first is not None
            await pilot.press("ctrl+s")
            assert app.process is first
            transitions = Mock(wraps=app.show_chat)
            monkeypatch.setattr(app, "show_chat", transitions)
            await pilot.press("a", "ctrl+n")
            transitions.assert_called_once_with(True)
            assert first.returncode is not None
            assert app.process is not None and app.process is not first
            assert app.query_one(Composer).text == ""
            assert app.query_one(Composer).has_focus

    asyncio.run(run())


def test_thinking_wave_moves_without_shifting_the_timer() -> None:
    from agent.tui import thinking_frame

    frames = [thinking_frame(t).plain for t in (0, 0.6, 2.4, 99.9, 100.0)]
    assert frames[0][:15] != frames[1][:15]
    assert frames[0][:15] == frames[2][:15]
    assert len({len(frame) for frame in frames}) == 1
    assert frames[-1].endswith("100.0 с")


def test_history_arrows_restore_draft_and_respect_multiline_input() -> None:
    async def run() -> None:
        app = AgentApp()
        async with app.run_test() as pilot:
            app.show_chat(True)
            editor = app.query_one(Composer)
            editor.sent.extend(["first", "second"])
            editor.reset_input()
            await pilot.press("a", "ctrl+j", "b", "up")
            assert editor.text == "a\nb" and editor.cursor_location[0] == 0
            await pilot.press("up")
            assert editor.text == "second"
            await pilot.press("up")
            assert editor.text == "first"
            await pilot.press("down", "down")
            assert editor.text == "a\nb"
            await pilot.press("f2")
            assert not editor.sent

    asyncio.run(run())


def test_model_menu_intercepts_hover_and_click_above_yaml_button(monkeypatch) -> None:
    from unittest.mock import Mock

    async def run() -> None:
        app = AgentApp()
        async with app.run_test(size=(172, 44)) as pilot:
            button = app.query_one("#check", Button)
            press = Mock(wraps=button.press)
            monkeypatch.setattr(button, "press", press)
            await pilot.click("#analysis", offset=(2, 1))
            menu = app.query_one("#analysis SelectOverlay")
            point = (menu.region.x + 4, button.region.y + 1)
            assert menu.region.contains(*point) and button.region.contains(*point)
            option = (
                app.screen._compositor.render_strips()[point[1]]
                .text[menu.region.x + 1 : menu.region.right - 1]
                .split()[0]
            )
            await pilot.hover(offset=point)
            assert not button.mouse_hover
            await pilot.click(offset=point)
            assert app.choice("analysis") == option
            press.assert_not_called()

    asyncio.run(run())


def test_hover_moves_between_settings_without_changing_values() -> None:
    async def run() -> None:
        app = AgentApp()
        async with app.run_test(size=(172, 44)) as pilot:
            trace = app.query_one("#trace", Checkbox)
            cache = app.query_one("#cache", Checkbox)
            await pilot.click("#trace")
            assert trace.has_focus
            await pilot.hover("#cache")
            await pilot.pause()
            assert trace.styles.background.a == 0
            assert cache.styles.background.a == 1
            assert not trace.value and cache.value
            await pilot.hover("#analysis", offset=(2, 1))
            await pilot.pause()
            assert cache.styles.background.a == 0
            assert app.query_one("#analysis SelectCurrent").mouse_hover
            await pilot.press("tab")
            assert cache.has_focus and cache.styles.background.a == 1

    asyncio.run(run())


def test_offline_tool_check_and_provider_change(tmp_path, monkeypatch) -> None:
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)

    async def run() -> None:
        app = AgentApp()
        async with app.run_test(size=(120, 55)) as pilot:
            app.query_one("#provider", Select).value = "openrouter"
            await pilot.pause()
            await pilot.click("#more")
            await pilot.pause()
            for key in ("read_file", "write_file", "run_python"):
                assert not app.checked(key)
                app.query_one("#" + key, Checkbox).value = True
                assert f"--tool={key}" in app.arguments()
            app.query_one("#workspace", Input).value = str(tmp_path)
            await pilot.pause()
            await pilot.click("#check")
            await app.workers.wait_for_complete()
            report = app.query_one("#check-result")
            assert report.display
            assert "read_file, write_file, run_python" in str(report.render())
            assert not app.process
            app.query_one("#provider", Select).value = "aicrew"
            await pilot.pause()
            assert not report.display
            assert app.checked("run_python")
            assert "--tool=run_python" in app.arguments()
            for mode in ("testing", "review"):
                app.query_one("#config", Select).value = mode
                await pilot.pause()
                assert not app.query_one("#analysis").display
                assert f"--config={mode}" in app.arguments()
                assert not any(arg.startswith("--analysis") for arg in app.arguments())
            assert "--tool=read_file" in app.arguments()
            for name in ("run_python", "write_file"):
                assert app.query_one("#" + name).disabled
                assert not app.checked(name)
            app.query_one("#config", Select).value = "testing"
            await pilot.pause()
            assert not app.query_one("#run_python").disabled
            assert not app.checked("run_python")

    asyncio.run(run())


@pytest.mark.parametrize("width", [48, 84, 184])
def test_advanced_fields_align_with_buttons(width: int) -> None:
    async def run() -> None:
        app = AgentApp()
        async with app.run_test(size=(width, 60)) as pilot:
            await pilot.click("#more")
            await pilot.pause()
            left = app.query_one("#more").region.x
            right = app.query_one("#check").region.right
            previous = app.query_one("#tools").region
            for key in ("timeout", "trace-file", "cache-dir", "workspace"):
                label = app.query_one(f"#{key}-label").region
                field = app.query_one(f"#{key}").region
                assert label.x == field.x == left
                assert field.right == right
                assert label.y == previous.bottom + 1
                assert field.y == label.bottom
                previous = field

    asyncio.run(run())


def test_settings_buttons_do_not_invert_label_after_click() -> None:
    async def run() -> None:
        app = AgentApp()
        async with app.run_test(size=(110, 55)) as pilot:
            for selector in ("#more", "#more", "#check"):
                await pilot.click(selector)
                await app.workers.wait_for_complete()
                await pilot.hover("#provider")
                await pilot.pause(0.25)
                button = app.query_one(selector, Button)
                x, y = button.region.center
                assert not app.screen.get_style_at(int(x), int(y)).reverse

    asyncio.run(run())


def test_path_completion_and_navigation(tmp_path, monkeypatch):
    from agent.tui import PathInput

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    (tmp_path / "source files").mkdir()
    (tmp_path / "source.py").touch()
    (tmp_path / "a.jsonl").touch()
    (tmp_path / "ab.jsonl").touch()
    (tmp_path / "a.txt").touch()
    (tmp_path / "demo.yaml").touch()

    async def run():
        app = AgentApp()
        async with app.run_test(size=(110, 60)) as pilot:
            await pilot.click("#more")
            field = app.query_one("#workspace", PathInput)
            field.focus()
            await pilot.press("s", "o", "tab")
            assert field.value == "source files/"
            assert str(tmp_path / "source files") in str(app.query_one("#workspace-hint").render())
            await pilot.press("escape")
            assert not app.query_one("#workspace-hint").display
            trace = app.query_one("#trace-file", PathInput)
            trace.focus()
            await pilot.press("a", "tab")
            assert trace.matches == ("a.jsonl", "ab.jsonl")
            await pilot.press("down", "tab")
            assert trace.value == "ab.jsonl"
            await pilot.press("tab")
            assert app.query_one("#cache-dir").has_focus
            await pilot.press("~", "/", "s", "tab")
            assert f"--cache-dir={tmp_path / 'source files'}" in app.arguments()
            app.query_one("#config", Select).value = "custom"
            await pilot.pause()
            yaml = app.query_one("#path", PathInput)
            yaml.focus()
            await pilot.press("d", "tab")
            assert yaml.value == "demo.yaml"

    asyncio.run(run())


def test_multi_skill_picker():
    async def run():
        app = AgentApp()
        async with app.run_test(size=(110, 50)) as pilot:
            picker = app.query_one("#config", Select)
            await pilot.click("#config")
            menu = app.query_one("#config SelectOverlay")
            await pilot.click(menu, offset=(4, 3))
            assert picker.expanded
            assert "--config=clarification" in app.arguments()
            assert "--skill=testing" in app.arguments()
            app.query_one("#run_python", Checkbox).value = True
            await pilot.press("up", "space")
            assert "--skill=review" in app.arguments(check=True)
            assert not app.query_one("#run_python").disabled
            assert "--tool=run_python" in app.arguments()
            app.query_one("#list_directory", Checkbox).value = True
            app.query_one("#max-tool-calls", Input).value = "17"
            assert "--tool=list_directory" in app.arguments(check=True)
            assert "--max-tool-calls=17" in app.arguments(check=True)
            await pilot.press("up", "enter")
            assert "--config=review" in app.arguments()
            assert not app.query_one("#analysis").display
            await pilot.press("down", "space")
            assert "--config=testing" in app.arguments()
            assert not app.query_one("#run_python").disabled
            await pilot.press("down", "space", "escape")
            assert not picker.expanded
            assert "--config=bare" in app.arguments()
            await pilot.click("#config")
            await pilot.press("home", "space", "down", "space", "escape")
            assert "--skill=review" in app.arguments()
            await pilot.click("#config")
            await pilot.press("end", "up", "enter")
            assert "--config=prompt_only" in app.arguments()
            assert not any(a.startswith("--skill=") for a in app.arguments())

    asyncio.run(run())


def test_path_menu_filters_while_typing_and_recovers_after_no_match(tmp_path, monkeypatch):
    from agent.tui import PathInput

    monkeypatch.chdir(tmp_path)
    for name in ("bin", "boot", "etc"):
        (tmp_path / name).mkdir()

    async def run():
        app = AgentApp()
        async with app.run_test(size=(110, 60)) as pilot:
            await pilot.click("#more")
            field = app.query_one("#cache-dir", PathInput)
            field.focus()
            await pilot.press(".", "/", "tab", "down", "down", "b")
            assert field.matches == ("./bin/", "./boot/")
            assert field.selected == 0
            await pilot.press("z")
            assert not field.matches
            await pilot.press("backspace", "o")
            assert field.matches == ("./boot/",)
            await pilot.press("enter")
            assert field.value == "./boot/"
            assert not field.browsing

    asyncio.run(run())


def test_copy_mouse_selection_in_chat(monkeypatch):
    from agent.tui import ReplyMarkdown

    monkeypatch.setattr("agent.tui.clipboard_command", lambda: None)

    async def run():
        app = AgentApp()
        async with app.run_test(size=(90, 36)) as pilot:
            app.show_chat(True)
            await pilot.pause()
            log = app.query_one(RichLog)
            log.write(ReplyMarkdown("Выбери **этот текст** здесь"))
            log.write("Строка два")
            await pilot.pause()
            x, y = log.content_region.offset
            await pilot.mouse_down(offset=(x + 7, y))
            await pilot.hover(offset=(x + 16, y))
            await pilot.mouse_up(offset=(x + 16, y))
            await pilot.press("ctrl+shift+c")
            assert app.clipboard == "этот текст"
            await pilot.mouse_down(offset=(x + 5, y + 1))
            await pilot.hover(offset=(x + 17, y))
            await pilot.mouse_up(offset=(x + 17, y))
            await pilot.press("ctrl+insert")
            assert app.clipboard == " здесь\nСтрока"
            await pilot.click(offset=(x + 2, y))
            assert not app.screen.get_selected_text()
            await pilot.press("ctrl+shift+c")
            assert app.clipboard == " здесь\nСтрока"

    asyncio.run(run())


def test_copy_scrolled_code_and_draft(monkeypatch):

    from agent.tui import ReplyMarkdown

    monkeypatch.setattr("agent.tui.clipboard_command", lambda: None)

    async def run():
        app = AgentApp()
        async with app.run_test(size=(80, 25)) as pilot:
            app.show_chat(True)
            await pilot.pause()
            log = app.query_one(RichLog)
            log.write("\n".join(f"Строка {i}" for i in range(50)))
            log.write(ReplyMarkdown("```py\nprint(12345)\n```"))
            log.scroll_end(animate=False)
            await pilot.pause()
            assert log.scroll_y > 0
            x, y = next(
                (line.text.index("12345"), i)
                for i, line in enumerate(app.screen._compositor.render_strips())
                if "12345" in line.text
            )
            await pilot.mouse_down(offset=(x + 1, y))
            await pilot.hover(offset=(x + 3, y))
            await pilot.mouse_up(offset=(x + 3, y))
            await pilot.press("f6")
            assert app.clipboard == "234"
            log.clear()
            assert app.screen.get_selected_text() is None
            composer = app.query_one(Composer)
            composer.focus()
            composer.load_text("Черновик")
            await pilot.press("shift+right", "shift+right", "ctrl+shift+c")
            assert app.clipboard == "Че"
            assert composer.text == "Черновик"

    asyncio.run(run())


def test_clipboard_helper_receives_exact_text(tmp_path, monkeypatch):
    import sys

    target = tmp_path / "clipboard.txt"
    helper = [
        sys.executable,
        "-c",
        "import pathlib,sys; pathlib.Path(sys.argv[1]).write_bytes(sys.stdin.buffer.read())",
        str(target),
    ]
    monkeypatch.setattr("agent.tui.clipboard_command", lambda: helper)

    async def run():
        app = AgentApp()
        async with app.run_test():
            await app._copy_text("Пример\n    отступ")
            assert (
                target.read_text(encoding="utf-16" if sys.platform == "win32" else "utf-8")
                == "Пример\n    отступ"
            )

    asyncio.run(run())


def test_auto_tools_and_explicit_opt_out(capsys) -> None:
    from agent.workspaces import access

    async def run() -> None:
        app = AgentApp()
        app.automatic = True
        async with app.run_test(size=(110, 60)) as pilot:
            await pilot.pause()
            assert "--ask" in app.arguments()
            assert not app.checked("run_python")
            for key in access("execute"):
                assert app.checked(key)
                app.query_one("#" + key, Checkbox).value = False
            await pilot.pause()
            args = app.arguments(check=True)
        assert cli.main(args) == 0
        assert "Инструменты: нет" in capsys.readouterr().out

    asyncio.run(run())


def test_compact_session_title() -> None:
    from agent.tui import SessionTitle

    async def run() -> None:
        app = AgentApp()
        app.automatic = True
        async with app.run_test(size=(110, 30)) as pilot:
            app.query_one("#workspace", Input).value = "./workspace/"
            app.show_chat(True)
            title = app.query_one(SessionTitle)
            title.configure(app.arguments())
            for width in (110, 60, 40, 28, 110):
                await pilot.resize_terminal(width, 24)
                await pilot.pause()
                line = app.screen._compositor.render_strips()[title.region.y].text
                assert "Авто" in line and "nemo-" in line
                assert "read_file" not in line and "/" not in line
                if width >= 40:
                    assert "workspace" in line and "nemo-think" in line
                if width >= 60:
                    assert "AICrew" in line
            assert "read_file" in str(title.tooltip)
            title.set_workspace("/tmp/новый проект")
            assert "новый проект" in title.render().plain

    asyncio.run(run())
