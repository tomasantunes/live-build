"""Web search for API documentation, and safe download of the pages it finds.

Search results and links can point anywhere, so pages are only downloaded from
public internet addresses, with limits on size and time.
"""

import ipaddress
import math
import re
import time
import urllib.parse
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeoutError
from html.parser import HTMLParser

import requests
from requests.adapters import HTTPAdapter
from urllib3.connection import HTTPConnection, HTTPSConnection
from urllib3.connectionpool import HTTPConnectionPool, HTTPSConnectionPool
from urllib3.exceptions import NewConnectionError

SEARCH_URL = "https://html.duckduckgo.com/html/"
HEADERS = {
    "User-Agent": "Mozilla/5.0 (compatible; api-docs-reader/1.0)",
    "Accept-Language": "en",
}
CONNECT_AND_READ_TIMEOUT = (5, 10)
PAGE_DEADLINE_SECONDS = 20
# For all searches and pages of a request. What is not ready by then is left out.
LOOKUP_DEADLINE_SECONDS = 40
# DuckDuckGo refuses searches that arrive together.
SECONDS_BETWEEN_SEARCHES = 1
MAX_PAGE_BYTES = 3 * 1024 * 1024
MAX_REDIRECTS = 5
RESULTS_PER_QUERY = 4
PAGES_PER_QUERY = 2
# Shorter pages are usually error messages, or documentation that needs JavaScript to appear.
MIN_PAGE_CHARS = 300
PASSAGE_CHARS = 1200
TEXT_TYPES = ("text/", "application/json", "application/yaml", "application/x-yaml", "application/xhtml")


class DocsError(Exception):
    pass


def find_docs(queries, urls=()):
    """Read the given urls and the best results for each query.

    Returns (pages, problems): pages are {"url", "title", "text"}, problems are short texts.
    """
    deadline = time.monotonic() + LOOKUP_DEADLINE_SECONDS
    pages, problems = [], []
    pool = ThreadPoolExecutor(max_workers=8)
    try:
        groups = [([{"url": url, "title": url}], 1, url) for url in urls]
        downloads = {url: pool.submit(read_page, url) for url in urls}
        for index, query in enumerate(queries):
            if index:
                time.sleep(SECONDS_BETWEEN_SEARCHES)
            try:
                results = pool.submit(search, query).result(timeout=max(0, deadline - time.monotonic()))
            except FutureTimeoutError:
                problems.append(f"{query}: the search took too long")
                continue
            except DocsError as exc:
                problems.append(f"{query}: {exc}")
                continue
            groups.append((results, PAGES_PER_QUERY, query))
            for result in results:
                if result["url"] not in downloads:
                    downloads[result["url"]] = pool.submit(read_page, result["url"])

        used = set()
        for results, wanted, label in groups:
            found = 0
            for result in results:
                if found == wanted:
                    break
                if result["url"] in used:
                    found += 1
                    continue
                try:
                    text = downloads[result["url"]].result(timeout=max(0, deadline - time.monotonic()))
                except (DocsError, FutureTimeoutError):
                    continue
                used.add(result["url"])
                found += 1
                pages.append({**result, "text": text})
            if not found:
                problems.append(f"{label}: no readable page was found")
    finally:
        pool.shutdown(wait=False, cancel_futures=True)  # Do not wait for pages that are too slow.
    return pages, problems


def search(query):
    """Return up to RESULTS_PER_QUERY results as [{"url", "title"}]."""
    try:
        response = requests.post(
            SEARCH_URL,
            data={"q": query},
            headers=HEADERS,
            timeout=CONNECT_AND_READ_TIMEOUT,
        )
    except requests.RequestException as exc:
        raise DocsError("the search engine could not be reached") from exc
    if response.status_code != 200:
        # DuckDuckGo answers 202 when it wants to slow down automatic searches.
        raise DocsError(f"the search engine refused the search (status {response.status_code})")

    parser = _ResultsParser()
    parser.feed(response.text)
    results, seen = [], set()
    for href, title in parser.results:
        url = _result_url(href)
        if url and url not in seen:
            seen.add(url)
            results.append({"url": url, "title": " ".join(title.split())[:200] or url})
    if not results:
        raise DocsError("the search returned no results")
    return results[:RESULTS_PER_QUERY]


def read_page(url):
    """Return the readable text of a public web page."""
    deadline = time.monotonic() + PAGE_DEADLINE_SECONDS
    url = _raw_github_url(url)
    with requests.Session() as session:
        session.trust_env = False  # No proxies or .netrc passwords for pages found on the web.
        session.mount("http://", _PublicOnlyAdapter())
        session.mount("https://", _PublicOnlyAdapter())
        try:
            for _ in range(MAX_REDIRECTS + 1):
                _check_url(url)
                if time.monotonic() > deadline:
                    raise DocsError("the page took too long to download")
                with session.get(
                    url,
                    headers=HEADERS,
                    timeout=CONNECT_AND_READ_TIMEOUT,
                    stream=True,
                    allow_redirects=False,
                ) as response:
                    if response.is_redirect:
                        url = urllib.parse.urljoin(url, response.headers["Location"])
                        continue
                    if response.status_code != 200:
                        raise DocsError(f"the page answered with status {response.status_code}")
                    text = _response_text(response, deadline)
                    break
            else:
                raise DocsError("the page redirects too many times")
        except (requests.RequestException, UnicodeError, ValueError) as exc:
            raise DocsError("the page could not be downloaded") from exc
    if len(text) < MIN_PAGE_CHARS:
        raise DocsError("the page has almost no text")
    return text


def relevant_excerpt(text, terms, max_chars):
    """The start of a page and the passages that match the terms best, in their original order."""
    if len(text) <= max_chars:
        return text

    passages, current = [], ""
    for line in text.splitlines(keepends=True):
        for start in range(0, len(line), PASSAGE_CHARS):
            piece = line[start:start + PASSAGE_CHARS]
            if current and len(current) + len(piece) > PASSAGE_CHARS:
                passages.append(current)
                current = ""
            current += piece
    passages.append(current)

    # "markers" should also find "marker".
    terms = {term[:-1] if len(term) > 4 and term.endswith("s") and not term.endswith("ss") else term for term in terms}
    counts = [{term: passage.lower().count(term) for term in terms} for passage in passages]
    # A term found everywhere on the page says little about where the answer is.
    weights = {
        term: math.log(1 + len(passages) / (1 + sum(1 for count in counts if count[term]))) for term in terms
    }
    scores = [sum(weights[term] * min(count[term], 4) for term in terms) for count in counts]

    omitted = "[...]\n"
    chosen, used = {0}, len(passages[0]) + len(omitted)
    for index in sorted(range(1, len(passages)), key=lambda index: -scores[index]):
        size = len(passages[index]) + len(omitted)
        if used + size <= max_chars:
            chosen.add(index)
            used += size

    parts, previous = [], -1
    for index in sorted(chosen):
        if index != previous + 1:
            parts.append(omitted)
        parts.append(passages[index])
        previous = index
    return "".join(parts)[:max_chars]


def _response_text(response, deadline):
    content_type = response.headers.get("Content-Type", "text/html").lower()
    if not content_type.startswith(TEXT_TYPES):
        raise DocsError("the page is not text")

    body = bytearray()
    for chunk in response.iter_content(65536):
        body.extend(chunk)
        if len(body) >= MAX_PAGE_BYTES:
            break
        if time.monotonic() > deadline:
            raise DocsError("the page took too long to download")

    encoding = response.encoding if "charset" in content_type else "utf-8"
    try:
        text = bytes(body[:MAX_PAGE_BYTES]).decode(encoding or "utf-8", errors="replace")
    except LookupError:
        text = bytes(body[:MAX_PAGE_BYTES]).decode("utf-8", errors="replace")
    if "html" not in content_type:
        return text.strip()

    parser = _PageTextParser()
    parser.feed(text)
    return parser.text()


def _check_url(url):
    parts = urllib.parse.urlsplit(url)
    if parts.scheme not in {"http", "https"} or not parts.hostname:
        raise DocsError("the address is not a web page")
    if parts.username or parts.password or parts.port not in {None, 80, 443}:
        raise DocsError("the address is not allowed")


def _result_url(href):
    """The real address of a result, which DuckDuckGo may wrap in a link of its own."""
    parts = urllib.parse.urlsplit(urllib.parse.urljoin(SEARCH_URL, href))
    host = parts.hostname or ""
    if host == "duckduckgo.com" or host.endswith(".duckduckgo.com"):
        target = urllib.parse.parse_qs(parts.query).get("uddg", [""])[0]
        parts = urllib.parse.urlsplit(target)
        host = parts.hostname or ""
        if host == "duckduckgo.com" or host.endswith(".duckduckgo.com"):
            return ""  # An advert.
    return parts.geturl() if parts.scheme in {"http", "https"} and host else ""


def _raw_github_url(url):
    match = re.match(r"https://github\.com/([^/]+/[^/]+)/blob/([^?#]+)", url)
    return f"https://raw.githubusercontent.com/{match[1]}/{match[2]}" if match else url


def _is_public_address(address):
    ip = ipaddress.ip_address(address.split("%", 1)[0])
    ip = getattr(ip, "ipv4_mapped", None) or ip
    return ip.is_global and not ip.is_multicast


class _PublicOnlyConnection:
    """Checks the address actually connected to, so a changing DNS answer cannot get around it."""

    def _new_conn(self):
        connection = super()._new_conn()
        if not _is_public_address(connection.getpeername()[0]):
            connection.close()
            raise NewConnectionError(self, "Only public internet addresses are allowed.")
        return connection


class _PublicHTTPConnection(_PublicOnlyConnection, HTTPConnection):
    pass


class _PublicHTTPSConnection(_PublicOnlyConnection, HTTPSConnection):
    pass


class _PublicHTTPPool(HTTPConnectionPool):
    ConnectionCls = _PublicHTTPConnection


class _PublicHTTPSPool(HTTPSConnectionPool):
    ConnectionCls = _PublicHTTPSConnection


class _PublicOnlyAdapter(HTTPAdapter):
    def init_poolmanager(self, *args, **kwargs):
        super().init_poolmanager(*args, **kwargs)
        self.poolmanager.pool_classes_by_scheme = {"http": _PublicHTTPPool, "https": _PublicHTTPSPool}


class _ResultsParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.results = []
        self._in_result = False

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == "a" and "result__a" in (attrs.get("class") or "").split():
            self.results.append([attrs.get("href") or "", ""])
            self._in_result = True

    def handle_endtag(self, tag):
        if tag == "a":
            self._in_result = False

    def handle_data(self, data):
        if self._in_result:
            self.results[-1][1] += data


class _PageTextParser(HTMLParser):
    """Readable text of a page, keeping the line breaks inside code samples."""

    SKIPPED = {"script", "style", "noscript", "svg", "nav", "footer", "template", "iframe"}
    BLOCKS = {
        "p", "div", "section", "article", "li", "ul", "ol", "table", "tr", "br", "pre", "dt", "dd",
        "h1", "h2", "h3", "h4", "h5", "h6", "blockquote", "main", "header",
    }

    def __init__(self):
        super().__init__()
        self._parts = []
        self._skipping = []
        self._pre_depth = 0

    def handle_starttag(self, tag, attrs):
        if tag in self.SKIPPED:
            self._skipping.append(tag)
        elif not self._skipping:
            if tag == "pre":
                self._pre_depth += 1
            if tag in self.BLOCKS:
                self._parts.append("\n")
            if tag in {"td", "th"}:
                self._parts.append(" | ")

    def handle_endtag(self, tag):
        if tag in self._skipping:
            # Also closes skipped tags left open inside this one.
            while self._skipping.pop() != tag:
                pass
        elif not self._skipping:
            if tag == "pre":
                self._pre_depth = max(0, self._pre_depth - 1)
            if tag in self.BLOCKS:
                self._parts.append("\n")

    def handle_data(self, data):
        if not self._skipping:
            self._parts.append(data if self._pre_depth else re.sub(r"\s+", " ", data))

    def text(self):
        self.close()
        lines = (line.rstrip() for line in "".join(self._parts).splitlines())
        return "\n".join(line for line in lines if line).strip()
