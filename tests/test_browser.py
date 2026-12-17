"""Public browser policy tests, with no external requests."""

import json
import socket
import struct
from pathlib import Path

import pytest

from agent import browser
from agent.config import build_agent, load_config
from agent.llm import FakeLLM
from agent.progress import observer
from agent.types import LLMResponse
from agent.workspaces import access


@pytest.fixture
def allow(monkeypatch):
    monkeypatch.setenv(browser.ORIGIN_CONFIG, '{"example":"https://example.com/docs"}')


@pytest.mark.parametrize(
    "url",
    [
        "http://example.com/",
        "https://example.com/?private=1",
        "https://example.com/x#location",
        "https://example.com:443/",
        "https://example.com/a/../b",
        "https://127.0.0.1/",
        "https://device.local/",
        "https://user@example.com/",
        "https://example.com/%2f",
    ],
)
def test_only_canonical_public_https_path(url):
    with pytest.raises(ValueError):
        browser._url(url)


@pytest.mark.parametrize("value", ["127.0.0.1", "10.1.1.1", "100.64.0.1", "224.1.1.1", "192.0.2.1"])
def test_mixed_public_and_nonpublic_dns_answers_are_rejected(monkeypatch, value):
    def records(host, port, family, kind, proto):
        assert (host, port, family, kind, proto) == (
            "example.com.",
            443,
            socket.AF_INET,
            socket.SOCK_STREAM,
            socket.IPPROTO_TCP,
        )
        return [(family, kind, proto, "", (ip, 443)) for ip in (value, "93.184.215.14")]

    monkeypatch.setattr(browser.socket, "getaddrinfo", records)
    with pytest.raises(ValueError, match="public"):
        browser._public_ipv4("example.com")


def test_sanitized_page_has_no_external_resources():
    destination = browser._url("https://example.com/docs")
    injected = (
        '<head><meta http-equiv="refresh" content="0;url=https://other.example/"></head>'
        '<main><h1 data-secret="credential">Public title</h1><script>hidden</script>'
        '<form action="https://other.example"><button>ignored</button></form>'
        '<embed src="https://other.example/a">After embed'
        '<a href="https://other.example">Link text</a>'
        '<img src="file:///private.txt"><pre>before\x1b[31m\u202eafter</pre></main>'
    )
    page = browser._page(destination, {"body": injected, "mime": "text/html"})
    assert "Public title" in page and "After embed" in page and "Link text" in page
    assert "Content-Security-Policy" in page and "default-src 'none'" in page
    assert not any(
        word in page
        for word in (
            "other.example",
            "credential",
            "<script",
            "<form",
            "private.txt",
            "\x1b",
            "\u202e",
        )
    )


def test_browser_actions_require_single_call_approval(allow, tmp_path, monkeypatch):
    monkeypatch.setattr(browser, "_binary", lambda: Path("/fixture/chrome"))
    fetched = []
    monkeypatch.setattr(
        browser,
        "_fetch",
        lambda url: fetched.append(url) or {"mime": "text/plain", "body": "Public text"},
    )
    monkeypatch.setattr(browser, "_render", lambda page, *_a, **_kw: page)

    class Listener:
        decision: str = "session"
        calls: list[tuple[str, str]]

        def __init__(self):
            self.calls = []

        def approve(self, name, target):
            self.calls.append((name, target))
            return self.decision

        def stage(self, *_):
            pass

    def request(name, **args):
        return LLMResponse(
            "",
            tool_calls=[
                {
                    "id": "browser-call",
                    "type": "function",
                    "function": {"name": name, "arguments": json.dumps(args)},
                }
            ],
        )

    def send(name, **args):
        config = load_config("auto")
        config.tools = list(browser.BROWSER_TOOLS)
        agent = build_agent(config, FakeLLM([request(name, **args), "OK"]), workspace=tmp_path)
        agent.ask = False
        agent.permissions.grants.add(name)
        reply = agent.send("Сними публичную страницу")
        return reply, next(e for e in agent.trace if e.name == name and e.kind == "tool")

    listener = Listener()
    token = observer.set(listener)
    try:
        assert not set(access("execute")) & set(browser.BROWSER_TOOLS)
        _, lookup = send("browser_targets")
        assert lookup.status == "ok" and not listener.calls and not fetched
        _, denied = send("browser_read", target="example")
        assert denied.data["approval"] == "denied" and not fetched
        listener.decision = "once"
        _, ok = send("browser_read", target="example")
        assert ok.data["approval"] == "granted" and len(fetched) == 1
        assert ok.data["browser_target"] == "example"
        assert listener.calls == [("browser_read", "example · example.com")] * 2
        _, bad = send("browser_read", target="https://example.com/?credential=x")
        assert bad.status == "error" and len(fetched) == 1 and len(listener.calls) == 2
        assert "credential" not in repr(bad.data)
    finally:
        observer.reset(token)


def test_screenshot_workspace_not_followed_after_render(allow, tmp_path, monkeypatch):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    sibling = tmp_path / "sibling"
    sibling.mkdir()
    moved = tmp_path / "moved"
    monkeypatch.setattr(browser, "_binary", lambda: Path("/fixture/chrome"))
    monkeypatch.setattr(browser, "_fetch", lambda _: {"mime": "text/plain", "body": "Public"})

    def render(*_a, **_kw):
        workspace.rename(moved)
        workspace.symlink_to(sibling)
        return b"\x89PNG\r\n\x1a\n" + b"\x00\x00\x00\x0dIHDR" + struct.pack(">II", 20, 20)

    monkeypatch.setattr(browser, "_render", render)
    with pytest.raises(OSError):
        browser.browser_screenshot(workspace, target="example")
    assert not list(sibling.iterdir()) and not list(moved.iterdir())


def test_real_chromium_dom_and_png_offline(allow, tmp_path, isolated, monkeypatch):
    if not browser.browser_configured():
        pytest.skip("Needs system Chrome or Chromium")
    monkeypatch.setattr(
        browser,
        "_fetch",
        lambda _: {
            "mime": "text/html",
            "body": "<title>Source title &amp; text</title><h1>Isolated Chromium</h1><script>not content</script>",
        },
    )
    result = browser.browser_read(tmp_path, target="example")
    assert "Isolated Chromium" in result["text"] and "not content" not in result["text"]
    assert result["title"] == "Source title & text"
    saved = browser.browser_screenshot(tmp_path, target="example")
    png = tmp_path / saved["path"]
    assert png.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    assert saved["bytes"] == png.stat().st_size and saved["width"] == 1280


@pytest.mark.parametrize("status", [200, 302])
def test_https_request_pins_ipv4_preserves_tls_hostname_and_does_not_redirect(monkeypatch, status):
    import io

    seen = []
    packet = (
        f"HTTP/1.1 {status} Fixture\r\nContent-Type: text/plain\r\nContent-Length: 2\r\n"
        "Location: https://other.example/\r\n\r\nok"
    ).encode()

    class Channel:
        def __enter__(self):
            return self

        def __exit__(self, *_a):
            pass

        def settimeout(self, timeout):
            assert timeout == 4

        def connect(self, address):
            seen.append(address)

        def sendall(self, data):
            seen.append(data)

        def makefile(self, mode):
            assert mode == "rb"
            return io.BytesIO(packet)

    class TLS:
        def wrap_socket(self, channel, *, server_hostname):
            seen.append(server_hostname)
            return channel

    monkeypatch.setattr(browser, "_public_ipv4", lambda h: "93.184.215.14")
    monkeypatch.setattr(browser.socket, "socket", lambda family, type: Channel())
    monkeypatch.setattr(browser.ssl, "create_default_context", TLS)
    if status == 200:
        assert browser._fetch_on_worker("https://example.com/docs") == {
            "body": "ok",
            "mime": "text/plain",
        }
    else:
        with pytest.raises(ValueError, match="redirects are not followed"):
            browser._fetch_on_worker("https://example.com/docs")
    assert len(seen) == 3 and seen[:2] == [("93.184.215.14", 443), "example.com"]
    assert seen[-1].startswith(b"GET /docs HTTP/1.1\r\nHost: example.com\r\n")
    assert b"Cookie:" not in seen[-1] and b"Authorization:" not in seen[-1]
