"""Bounded, read-only extraction of public web pages without a shared browser session."""

from __future__ import annotations

import http.client
import ipaddress
import re
import socket
import ssl
import time
from html.parser import HTMLParser
from itertools import groupby
from pathlib import Path
from urllib.parse import quote, urljoin, urlsplit, urlunsplit

MAX_BYTES = 2_000_000
MAX_TEXT = 80_000
MAX_REDIRECTS = 5
TIMEOUT = 15.0
_REDIRECTS = {301, 302, 303, 307, 308}
_BLOCK = {
    "article",
    "aside",
    "blockquote",
    "br",
    "div",
    "footer",
    "h1",
    "h2",
    "h3",
    "h4",
    "h5",
    "h6",
    "header",
    "hr",
    "li",
    "main",
    "p",
    "pre",
    "section",
    "tr",
}
_SKIP = {
    "head",
    "script",
    "style",
    "template",
    "noscript",
    "nav",
    "footer",
    "iframe",
    "svg",
    "canvas",
    "form",
    "object",
    "embed",
}
_VOID = {
    "area",
    "base",
    "br",
    "col",
    "embed",
    "hr",
    "img",
    "input",
    "link",
    "meta",
    "param",
    "source",
    "track",
    "wbr",
}


def _checked_url(raw: str) -> str:
    if not raw or len(raw) > 4096 or re.search(r"[\x00-\x20\x7f\\]", raw):
        raise ValueError("Invalid URL.")
    try:
        parsed = urlsplit(raw)
        host, port = parsed.hostname, parsed.port
        if not host or parsed.username is not None or parsed.password is not None:
            raise ValueError
        if parsed.scheme not in {"http", "https"}:
            raise ValueError
        expected = 443 if parsed.scheme == "https" else 80
        if port not in {None, expected}:
            raise ValueError
        if "%" in host:
            raise ValueError
        if ":" in host:
            ipaddress.IPv6Address(host)
            authority = f"[{host}]"
        else:
            authority = host.encode("idna").decode("ascii")
            labels = authority.rstrip(".").split(".")
            if len(labels) < 2 or any(
                not re.fullmatch(r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?", label, re.IGNORECASE)
                for label in labels
            ):
                raise ValueError
    except (ValueError, UnicodeError):
        raise ValueError("Use a public HTTP(S) URL without credentials or a custom port.") from None
    path = quote(parsed.path or "/", safe="/%:@!$&'()*+,;=-._~")
    query = quote(parsed.query, safe="/?%:@!$&'()*+,;=-._~")
    return urlunsplit((parsed.scheme, authority, path, query, ""))


def _public_ips(host: str, port: int) -> tuple[str, ...]:
    answers = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    ips = tuple(dict.fromkeys(str(answer[4][0]) for answer in answers))
    if not ips:
        raise ValueError("The page hostname has no addresses.")
    for raw in ips:
        addr = ipaddress.ip_address(raw)
        if isinstance(addr, ipaddress.IPv6Address):
            if addr.ipv4_mapped is not None:
                addr = addr.ipv4_mapped
            elif not addr in ipaddress.IPv6Network("2000::/3") or any(
                addr in ipaddress.IPv6Network(net) for net in ("2001::/32", "2002::/16")
            ):
                raise ValueError("Only public web addresses are allowed.")
        if not addr.is_global or addr.is_multicast or addr.is_reserved:
            raise ValueError("Only public web addresses are allowed.")
    return ips


def _fetch(initial: str) -> tuple[str, str, str]:
    deadline = time.monotonic() + TIMEOUT
    url = _checked_url(initial)

    def remaining() -> float:
        timeout = deadline - time.monotonic()
        if timeout <= 0:
            raise TimeoutError("The page request timed out.")
        return timeout

    for redirect in range(MAX_REDIRECTS + 1):
        parsed = urlsplit(url)
        host = parsed.hostname
        assert host is not None
        port = 443 if parsed.scheme == "https" else 80
        remaining()
        ips = _public_ips(host, port)
        connection: http.client.HTTPConnection
        if parsed.scheme == "https":
            connection = http.client.HTTPSConnection(
                host, port, timeout=remaining(), context=ssl.create_default_context()
            )
        else:
            connection = http.client.HTTPConnection(host, port, timeout=remaining())

        def pinned_connect(_address, _timeout, _source, ips=ips, port=port):
            for ip in ips:
                try:
                    # A numeric, vetted IP is used for the TCP connection. Keep the
                    # original hostname on the HTTP connection for Host and TLS SNI.
                    return socket.create_connection((ip, port), timeout=remaining())
                except OSError as error:
                    last_error = error
            raise last_error

        connection._create_connection = pinned_connect  # type: ignore[attr-defined]
        target = parsed.path + (f"?{parsed.query}" if parsed.query else "")
        try:
            connection.request(
                "GET",
                target,
                headers={
                    "Accept": "text/html, application/xhtml+xml, text/plain",
                    "Accept-Encoding": "identity",
                    "User-Agent": "AgentNotes/1.0",
                    "Connection": "close",
                },
            )
            response = connection.getresponse()
            if response.status in _REDIRECTS:
                location = response.getheader("Location")
                if not location or redirect == MAX_REDIRECTS:
                    raise ValueError("Invalid or excessive page redirects.")
                next_url = _checked_url(urljoin(url, location))
                if parsed.scheme == "https" and urlsplit(next_url).scheme != "https":
                    raise ValueError("The page redirected to an insecure connection.")
                url = next_url
                continue
            if not 200 <= response.status < 300:
                raise ValueError(f"The page returned HTTP {response.status}.")
            media = response.headers.get_content_type()
            if media not in {"text/html", "application/xhtml+xml", "text/plain"}:
                raise ValueError("This URL does not return a text page.")
            if response.getheader("Content-Encoding", "identity").lower() != "identity":
                raise ValueError("The page uses unsupported content encoding.")
            pieces: list[bytes] = []
            size = 0
            while size <= MAX_BYTES:
                remaining()
                part = response.read1(min(65536, MAX_BYTES + 1 - size))
                if not part:
                    break
                size += len(part)
                pieces.append(part)
            if size > MAX_BYTES:
                raise ValueError("The page exceeds the maximum download size.")
            data = b"".join(pieces)
            encoding = response.headers.get_content_charset() or "utf-8-sig"
            try:
                document = data.decode(encoding, errors="replace")
            except (LookupError, UnicodeError):
                document = data.decode("utf-8-sig", errors="replace")
            if len(document) > MAX_BYTES:
                raise ValueError("The decoded page exceeds the maximum size.")
            return url, media, document
        finally:
            connection.close()
    raise ValueError("Too many page redirects.")


_INVISIBLE = re.compile(
    r"(?:^|;)\s*(?:display\s*:\s*none|visibility\s*:\s*(?:hidden|collapse)|"
    r"content-visibility\s*:\s*hidden)\s*(?:!\s*important\s*)?(?:;|$)",
    re.IGNORECASE,
)


class _PageParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.title: list[str] = []
        self.all_text: list[tuple[bool, str]] = []
        self.primary: list[tuple[bool, str]] = []
        self._stack: list[tuple[str, bool, bool]] = []
        self._hidden_depth = self._primary_depth = self._pre_depth = 0
        self._title_at = 0
        self._body_started = False
        self.has_content = False

    def _append(self, text: str) -> None:
        if not self._hidden_depth:
            chunk = (bool(self._pre_depth), text)
            self.all_text.append(chunk)
            if self._primary_depth:
                self.primary.append(chunk)

    def handle_starttag(self, tag, attrs):
        attributes = dict(attrs)
        hidden = (
            tag in _SKIP
            or tag == "title"
            or "hidden" in attributes
            or (attributes.get("aria-hidden") or "").lower() == "true"
            or bool(_INVISIBLE.search(attributes.get("style") or ""))
        )
        if not hidden:
            if tag in _BLOCK:
                self._append("\n")
            elif tag in {"td", "th"}:
                self._append(" ")
        if tag in _VOID:
            return
        if len(self._stack) >= 512:
            raise ValueError("The page HTML has excessive nesting.")
        if tag == "body":
            self._body_started = True
        if (
            tag == "title"
            and not self.title
            and not self._body_started
            and all(name in {"html", "head"} for name, _, _ in self._stack)
        ):
            self._title_at = len(self._stack) + 1
        primary = tag in {"article", "main"}
        self._stack.append((tag, hidden, primary))
        self._hidden_depth += hidden
        self._primary_depth += primary
        self._pre_depth += tag == "pre"

    def handle_endtag(self, tag):
        # HTML permits omitted closing tags. Find the nearest matching parent.
        found = next(
            (i for i in range(len(self._stack) - 1, -1, -1) if self._stack[i][0] == tag), None
        )
        if found is None:
            return
        visible = not self._hidden_depth
        while len(self._stack) > found:
            if self._title_at == len(self._stack):
                self._title_at = 0
            name, hidden, primary = self._stack.pop()
            self._hidden_depth -= hidden
            self._primary_depth -= primary
            self._pre_depth -= name == "pre"
        if visible and tag in _BLOCK:
            self._append("\n")

    def handle_startendtag(self, tag, attrs):
        self.handle_starttag(tag, attrs)
        self.handle_endtag(tag)

    def handle_data(self, data):
        if self._title_at:
            self.title.append(data)
        elif not self._hidden_depth:
            if data.strip() and not any(name == "header" for name, _, _ in self._stack):
                self.has_content = True
            self._append(data if self._pre_depth else re.sub(r"\s+", " ", data))


def _render_text(chunks: list[tuple[bool, str]]) -> str:
    lines = []
    for pre, group in groupby(chunks, key=lambda item: item[0]):
        text = "".join(value for _, value in group)
        if pre:
            lines.append(text.strip("\r\n"))
        else:
            lines.extend(" ".join(line.split()) for line in text.splitlines() if line.strip())
    return "\n".join(lines)


def _static_extract(document: str) -> tuple[str, str]:
    parser = _PageParser()
    parser.feed(document)
    parser.close()
    title = " ".join("".join(parser.title).split())
    if not parser.has_content:
        return title, ""
    body = _render_text(parser.primary)
    return title, body if body.strip() else _render_text(parser.all_text)


def read_web_page(workspace: Path, *, url: str) -> dict:
    """Read a public HTML or text page; never use browser cookies or page scripts."""
    del workspace
    try:
        final_url, media, document = _fetch(url)
    except (OSError, http.client.HTTPException) as error:
        raise ValueError(f"Could not read the public page: {error}") from error
    document = document.removeprefix("\ufeff")
    title, body = ("", document.strip()) if media == "text/plain" else _static_extract(document)
    if media != "text/plain" and (
        re.search(
            r"(?i)^(just a moment|checking your browser|security verification|вы не робот|проверка браузера)",
            title,
        )
        or (
            len(body) < 1500
            and re.search(
                r"(?i)verify (?:that )?you are human|подтвердите, что вы не робот|enable javascript and cookies to continue",
                body,
            )
        )
    ):
        raise ValueError("Access verification required. Provide a local export.")
    if not body:
        raise ValueError(
            "The page has no readable static text. Provide an export or paste its text."
        )
    return {
        "url": final_url,
        "title": title[:300],
        "text": body[:MAX_TEXT],
        "truncated": len(body) > MAX_TEXT,
    }
