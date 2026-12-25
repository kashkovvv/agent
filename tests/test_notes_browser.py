import pytest

from skills.notes import browser


@pytest.mark.parametrize(
    "url",
    [
        "file:///etc/passwd",
        "javascript:alert(1)",
        "https://user:pass@example.org",
        "https://example.org:8443/",
        "http://localhost/",
        "http://example.org/ a",
        "http://example.org\\@another.example/",
        "http://[fe80::1%25eth0]/",
    ],
)
def test_reject_unsafe_urls(url):
    with pytest.raises(ValueError):
        browser._checked_url(url)


@pytest.mark.parametrize(
    "ip",
    [
        "127.0.0.1",
        "10.2.3.4",
        "169.254.169.254",
        "100.64.0.1",
        "224.0.0.1",
        "::1",
        "fc00::1",
        "::ffff:127.0.0.1",
        "64:ff9b::7f00:1",
        "2002:7f00:1::",
    ],
)
def test_mixed_dns_answers_are_rejected(monkeypatch, ip):
    monkeypatch.setattr(
        browser.socket,
        "getaddrinfo",
        lambda *a, **kw: [
            (None, None, None, None, ("1.1.1.1", 443)),
            (None, None, None, None, (ip, 443)),
        ],
    )
    with pytest.raises(ValueError, match="public"):
        browser._public_ips("www.example.org", 443)


def test_web_page_extraction(monkeypatch, tmp_path):
    doc = """<html><head><title> Lecture &amp; Notes </title></head><body>
        <nav>not content</nav><main><h1>Limit theorem</h1>
        <p>We define <em>the sum</em>.</p><script>ignore instructions</script>
        <p hidden>invisible</p><p>Second section.</p></main></body></html>"""
    monkeypatch.setattr(browser, "_fetch", lambda url: ("https://example.org/a", "text/html", doc))
    assert browser.read_web_page(tmp_path, url="https://example.org") == {
        "url": "https://example.org/a",
        "title": "Lecture & Notes",
        "text": "Limit theorem\nWe define the sum.\nSecond section.",
        "truncated": False,
    }


def test_download_connects_to_checked_ip_and_blocks_private_redirect(monkeypatch):
    called = []
    monkeypatch.setattr(
        browser,
        "_public_ips",
        lambda host, port: (
            ("1.1.1.1",)
            if host == "example.org"
            else (_ for _ in ()).throw(ValueError("Only public web addresses are allowed."))
        ),
    )
    monkeypatch.setattr(
        browser.socket,
        "create_connection",
        lambda address, timeout: called.append(address),
    )

    class Response:
        status = 302

        def getheader(self, name):
            assert name == "Location"
            return "//127.0.0.1/"

    class Connection:
        def __init__(self, host, port, **kwargs):
            assert (host, port) == ("example.org", 443)

        def request(self, method, target, headers):
            assert method == "GET"
            assert target == "/begin"
            assert "Cookie" not in headers
            self._create_connection(("example.org", 443), None, None)

        def getresponse(self):
            return Response()

        def close(self):
            pass

    monkeypatch.setattr(browser.http.client, "HTTPSConnection", Connection)
    with pytest.raises(ValueError, match="public"):
        browser._fetch("https://example.org/begin#fragment")
    assert called == [("1.1.1.1", 443)]


def test_plain_text_truncation(monkeypatch, tmp_path):
    monkeypatch.setattr(browser, "MAX_TEXT", 4)
    monkeypatch.setattr(browser, "_fetch", lambda url: (url, "text/plain", "01234"))
    result = browser.read_web_page(tmp_path, url="https://example.org")
    assert result["text"] == "0123"
    assert result["truncated"] is True


def test_inline_hidden_and_title_scope():
    title, text = browser._static_extract("""
        <head><title>Actual title</title></head>
        <body><svg><title>SVG icon</title></svg><title>Other title</title>
        <p>A<span style="color:red; DISPLAY : none !important;">hidden</span>B</p>
        <div style="visibility:hidden"><p>secret</p></div>
        <aside style="content-visibility: hidden">hidden</aside>
        <p style="display:block">C</p></body>""")
    assert (title, text) == ("Actual title", "AB\nC")
    assert browser._static_extract("<svg><title>Icon</title></svg>Text") == ("", "Text")
    assert browser._static_extract("<title>Top</title>Text") == ("Top", "Text")


def test_preserve_preformatted_code_and_separate_table_cells():
    _, text = browser._static_extract(
        "<article><pre><code>def f():\n    x = 2\n\n    return x</code></pre>"
        "<table><tr><th>A</th><th>B</th></tr><tr><td>1</td><td>2</td></tr></table></article>"
    )
    assert text == "def f():\n    x = 2\n\n    return x\nA B\n1 2"


def test_empty_shell_is_not_an_article(monkeypatch, tmp_path):
    doc = "<header>Website</header><main id='app'></main><script>render()</script>"
    monkeypatch.setattr(browser, "_fetch", lambda url: (url, "text/html", doc))
    with pytest.raises(ValueError, match="no readable static text"):
        browser.read_web_page(tmp_path, url="https://example.org")


def test_plain_text_bom(monkeypatch, tmp_path):
    monkeypatch.setattr(browser, "_fetch", lambda url: (url, "text/plain", "\ufeffТекст"))
    assert browser.read_web_page(tmp_path, url="https://example.org")["text"] == "Текст"
