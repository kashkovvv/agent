"""Offline transcript for manual clipboard checks. Run with python tests/tui_demo.py."""

from rich.text import Text

from agent.tui import AgentApp, ChatLog, ReplyMarkdown


class ClipboardDemo(AgentApp):
    def on_mount(self) -> None:
        super().on_mount()
        self.show_chat(True)
        self.call_after_refresh(self.populate)

    def populate(self) -> None:
        log = self.query_one(ChatLog)
        for i in range(1, 51):
            log.write(Text(f"Строка истории {i}"))
        log.write(Text("Вы · Покажи пример"))
        log.write(ReplyMarkdown("Агент · Выбери **этот текст** здесь.\n\n```py\nprint(12345)\n```"))
        log.write(Text("Первая строка\nВторая строка"))
        log.write(Text("[tool] read_file | ok | 2 мс | path=demo.py", style="#b7a5cd"))
        self.ready()


if __name__ == "__main__":
    ClipboardDemo().run()
