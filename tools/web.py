"""Public web search and bounded, SSRF-resistant HTML retrieval."""

from __future__ import annotations

import ipaddress
import logging
import re
import ssl
import socket
from time import sleep
from urllib.parse import parse_qsl, urljoin, urlsplit, urlunsplit

import certifi
import urllib3
from bs4 import BeautifulSoup
from ddgs import DDGS
from ddgs.exceptions import DDGSException

from core.memory import MemoryStore
from core.safety import RiskClassification
from tools.registry import ToolContext, ToolExecutionError, tool

logger = logging.getLogger(__name__)

_MAX_QUERY_LENGTH = 500
_MAX_RESULTS = 10
_MAX_URL_LENGTH = 2048
_MAX_RESPONSE_BYTES = 1_000_000
_MAX_PAGE_TEXT_CHARS = 12_000
_MAX_RESEARCH_TEXT_CHARS = 4_000
_MIN_RESEARCH_PAGES = 3
_MAX_RESEARCH_PAGES = 5
_MAX_REDIRECTS = 5
_SEARCH_TIMEOUT = 10
_SEARCH_ATTEMPTS = 2
_SEARCH_RETRY_DELAY = 0.35
_CONNECT_TIMEOUT = 3.05
_READ_TIMEOUT = 8.0
_REDIRECT_STATUSES = {301, 302, 303, 307, 308}
_SENSITIVE_QUERY_KEYS = {
    "access-token",
    "access_token",
    "api-key",
    "api_key",
    "apikey",
    "auth",
    "auth_token",
    "authorization",
    "credential",
    "client_secret",
    "key",
    "password",
    "refresh_token",
    "secret",
    "sig",
    "signature",
    "token",
}
_SECRET_VALUE_PATTERN = re.compile(
    r"\b(?:sk-[A-Za-z0-9_-]{16,}|sk_(?:live|test)_[A-Za-z0-9]{16,}|"
    r"AIza[0-9A-Za-z_-]{30,}|gh[pousr]_[A-Za-z0-9_]{20,}|"
    r"glpat-[A-Za-z0-9_-]{20,}|(?:AKIA|ASIA)[A-Z0-9]{16}|"
    r"xox[baprs]-[A-Za-z0-9-]{20,}|Bearer\s+\S{16,})\b",
    re.IGNORECASE,
)
_LOCAL_HOST_SUFFIXES = (
    ".localhost",
    ".local",
    ".internal",
    ".intranet",
    ".lan",
    ".home",
    ".home.arpa",
    ".arpa",
    ".test",
    ".onion",
)


def _reject_sensitive_data(value: str) -> None:
    if MemoryStore.contains_sensitive_information(value) or _SECRET_VALUE_PATTERN.search(
        value
    ):
        raise ToolExecutionError(
            "Requests containing credentials or sensitive personal information are refused."
        )


def _canonical_host(host: str) -> str:
    normalized = host.rstrip(".").lower()
    if (
        not normalized
        or "%" in normalized
        or "\\" in normalized
        or normalized == "localhost"
        or normalized.endswith(_LOCAL_HOST_SUFFIXES)
    ):
        raise ToolExecutionError("Only public webpage hosts can be fetched.")
    try:
        address = ipaddress.ip_address(normalized)
        return address.compressed
    except ValueError:
        pass
    try:
        canonical = normalized.encode("idna").decode("ascii")
    except UnicodeError:
        raise ToolExecutionError("The webpage URL has an invalid hostname.") from None
    labels = canonical.split(".")
    if len(canonical) > 253 or any(
        not label
        or len(label) > 63
        or re.fullmatch(r"[a-z0-9](?:[a-z0-9-]*[a-z0-9])?", label) is None
        for label in labels
    ):
        raise ToolExecutionError("The webpage URL has an invalid hostname.")
    return canonical


def _resolve_public_host(host: str, port: int) -> tuple[str, ...]:
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        if "." not in host:
            raise ToolExecutionError("Only public webpage hosts can be fetched.")
        try:
            resolved = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
        except (OSError, UnicodeError):
            raise ToolExecutionError("The webpage host could not be resolved.") from None
        addresses = {entry[4][0] for entry in resolved}
        if not addresses:
            raise ToolExecutionError("The webpage host has no public address.")
        public_addresses: set[str] = set()
        for resolved_address in addresses:
            try:
                address = ipaddress.ip_address(resolved_address)
            except ValueError:
                raise ToolExecutionError(
                    "The webpage host resolved to an invalid address."
                ) from None
            if not address.is_global:
                raise ToolExecutionError("Only public webpage hosts can be fetched.")
            public_addresses.add(address.compressed)
        return tuple(sorted(public_addresses))
    if not address.is_global:
        raise ToolExecutionError("Only public webpage hosts can be fetched.")
    return (address.compressed,)


def _validated_url(url: str) -> tuple[str, str, int, tuple[str, ...]]:
    if not isinstance(url, str) or not url or len(url) > _MAX_URL_LENGTH:
        raise ToolExecutionError("A valid public HTTP or HTTPS URL is required.")
    _reject_sensitive_data(url)
    try:
        parsed = urlsplit(url)
        port = parsed.port
    except ValueError:
        raise ToolExecutionError("The webpage URL is invalid.") from None
    scheme = parsed.scheme.lower()
    if scheme not in {"http", "https"} or not parsed.hostname:
        raise ToolExecutionError("Only public HTTP and HTTPS webpages can be fetched.")
    if parsed.username is not None or parsed.password is not None:
        raise ToolExecutionError("Webpage URLs must not contain credentials.")
    if "\\" in parsed.netloc:
        raise ToolExecutionError("The webpage URL is invalid.")
    host = _canonical_host(parsed.hostname)
    expected_port = 80 if scheme == "http" else 443
    if port not in {None, expected_port}:
        raise ToolExecutionError("Only standard HTTP and HTTPS ports can be fetched.")
    for key, _ in parse_qsl(parsed.query, keep_blank_values=True):
        if key.casefold() in _SENSITIVE_QUERY_KEYS:
            raise ToolExecutionError("URLs containing credential parameters are refused.")
    _reject_sensitive_data(parsed.query)
    addresses = _resolve_public_host(host, expected_port)
    netloc = f"[{host}]" if ":" in host else host
    if port is not None:
        netloc = f"{netloc}:{port}"
    safe_url = urlunsplit((scheme, netloc, parsed.path or "/", parsed.query, ""))
    return safe_url, host, expected_port, addresses


def web_search(query: str, max_results: int = 5) -> list[dict[str, str]]:
    """Search DuckDuckGo and return only bounded, public result links."""
    if not isinstance(query, str) or not query.strip() or len(query) > _MAX_QUERY_LENGTH:
        raise ToolExecutionError("Search query must contain 1 to 500 characters.")
    if not isinstance(max_results, int) or isinstance(max_results, bool) or not (
        1 <= max_results <= _MAX_RESULTS
    ):
        raise ToolExecutionError("max_results must be between 1 and 10.")
    _reject_sensitive_data(query)

    rows: list[dict[str, str]] = []
    for attempt in range(_SEARCH_ATTEMPTS):
        try:
            with DDGS(timeout=_SEARCH_TIMEOUT) as search:
                response = search.text(query.strip(), max_results=max_results)
                rows = list(response or [])[:max_results]
            break
        except DDGSException as exc:
            if attempt + 1 == _SEARCH_ATTEMPTS:
                logger.warning("Web search failed after retries (%s)", type(exc).__name__)
                raise ToolExecutionError(
                    "Web search is temporarily unavailable. Please try again shortly."
                ) from None
            logger.info("Web search temporarily failed (%s); retrying.", type(exc).__name__)
            sleep(_SEARCH_RETRY_DELAY)

    results: list[dict[str, str]] = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        title = str(row.get("title") or "").strip()[:300]
        candidate_url = row.get("href") or row.get("url")
        snippet = str(row.get("body") or row.get("snippet") or "").strip()[:1000]
        if not title or not isinstance(candidate_url, str):
            continue
        try:
            safe_url = _validated_url(candidate_url)[0]
        except ToolExecutionError:
            continue
        results.append({"title": title, "url": safe_url, "snippet": snippet})
    return results


def _connection_pool(
    scheme: str,
    address: str,
    host: str,
    port: int,
) -> urllib3.HTTPConnectionPool | urllib3.HTTPSConnectionPool:
    timeout = urllib3.Timeout(connect=_CONNECT_TIMEOUT, read=_READ_TIMEOUT)
    if scheme == "https":
        return urllib3.HTTPSConnectionPool(
            address,
            port,
            timeout=timeout,
            maxsize=1,
            block=True,
            server_hostname=host,
            assert_hostname=host,
            cert_reqs=ssl.CERT_REQUIRED,
            ca_certs=certifi.where(),
        )
    return urllib3.HTTPConnectionPool(
        address,
        port,
        timeout=timeout,
        maxsize=1,
        block=True,
    )


def _read_bounded_response(response: urllib3.response.HTTPResponse) -> bytes:
    content_length = response.headers.get("Content-Length")
    if content_length is not None:
        try:
            if int(content_length) > _MAX_RESPONSE_BYTES:
                raise ToolExecutionError("The webpage exceeds the response size limit.")
        except ValueError:
            pass

    chunks: list[bytes] = []
    total = 0
    for chunk in response.stream(amt=8192, decode_content=True):
        if not chunk:
            continue
        total += len(chunk)
        if total > _MAX_RESPONSE_BYTES:
            raise ToolExecutionError("The webpage exceeds the response size limit.")
        chunks.append(chunk)
    return b"".join(chunks)


def _page_text(html: str) -> tuple[str, str]:
    soup = BeautifulSoup(html, "html.parser")
    title = soup.title.get_text(" ", strip=True) if soup.title else ""
    if not title:
        title_meta = soup.find("meta", attrs={"property": "og:title"})
        if title_meta is not None:
            title = str(title_meta.get("content") or "").strip()
    descriptions = []
    for attributes in (
        {"name": "description"},
        {"property": "og:description"},
        {"name": "twitter:description"},
    ):
        meta = soup.find("meta", attrs=attributes)
        if meta is not None:
            description = str(meta.get("content") or "").strip()
            if description and description not in descriptions:
                descriptions.append(description)
    for element in soup(
        ["script", "style", "noscript", "svg", "template", "iframe", "nav", "footer"]
    ):
        element.decompose()
    text = " ".join([*descriptions, *soup.stripped_strings])[:_MAX_PAGE_TEXT_CHARS]
    if not text:
        raise ToolExecutionError("The webpage did not contain readable text.")
    return title[:300] or "Untitled webpage", text


def fetch_page(url: str) -> dict[str, str]:
    """Fetch and extract readable text from a public HTML page."""
    current_url = url
    for redirect_count in range(_MAX_REDIRECTS + 1):
        safe_url, host, port, addresses = _validated_url(current_url)
        parsed = urlsplit(safe_url)
        request_target = parsed.path or "/"
        if parsed.query:
            request_target += "?" + parsed.query
        host_header = f"[{host}]" if ":" in host else host
        pool: urllib3.HTTPConnectionPool | urllib3.HTTPSConnectionPool | None = None
        response: urllib3.response.HTTPResponse | None = None
        try:
            pool = _connection_pool(parsed.scheme, addresses[0], host, port)
            response = pool.urlopen(
                "GET",
                request_target,
                headers={
                    "Accept": "text/html,application/xhtml+xml",
                    "Host": host_header,
                    "User-Agent": "INNOVA/1.0 (public webpage reader)",
                },
                timeout=urllib3.Timeout(
                    connect=_CONNECT_TIMEOUT,
                    read=_READ_TIMEOUT,
                ),
                retries=False,
                redirect=False,
                preload_content=False,
                decode_content=True,
            )
            if response.status in _REDIRECT_STATUSES:
                location = response.headers.get("Location")
                if not location:
                    raise ToolExecutionError("The webpage returned an invalid redirect.")
                if redirect_count == _MAX_REDIRECTS:
                    raise ToolExecutionError("The webpage exceeded the redirect limit.")
                current_url = urljoin(safe_url, location)
                continue
            if not 200 <= response.status < 300:
                raise ToolExecutionError(
                    f"The webpage could not be retrieved (HTTP {response.status})."
                )
            content_type = response.headers.get("Content-Type", "").split(";", 1)[0]
            if content_type and content_type.strip().casefold() not in {
                "text/html",
                "application/xhtml+xml",
            }:
                raise ToolExecutionError("The URL did not return an HTML webpage.")
            content = _read_bounded_response(response)
            html = content.decode("utf-8", errors="replace")
            title, text = _page_text(html)
            return {"title": title, "url": safe_url, "text": text}
        except urllib3.exceptions.TimeoutError:
            raise ToolExecutionError("The webpage request timed out.") from None
        except urllib3.exceptions.HTTPError as exc:
            logger.info("Webpage request failed (%s)", type(exc).__name__)
            raise ToolExecutionError(
                f"The webpage could not be retrieved ({type(exc).__name__})."
            ) from None
        except OSError as exc:
            logger.info("Webpage request failed (%s)", type(exc).__name__)
            raise ToolExecutionError(
                f"The webpage could not be retrieved ({type(exc).__name__})."
            ) from None
        finally:
            if response is not None:
                response.close()
            if pool is not None:
                pool.close()
    raise ToolExecutionError("The webpage exceeded the redirect limit.")


def web_research(
    query: str,
    max_results: int = 8,
    pages_to_read: int = 3,
) -> dict[str, object]:
    """Search and read bounded content from distinct public websites."""
    if not isinstance(pages_to_read, int) or isinstance(pages_to_read, bool) or not (
        _MIN_RESEARCH_PAGES <= pages_to_read <= _MAX_RESEARCH_PAGES
    ):
        raise ToolExecutionError("pages_to_read must be between 3 and 5.")
    if not isinstance(max_results, int) or isinstance(max_results, bool) or not (
        1 <= max_results <= _MAX_RESULTS
    ):
        raise ToolExecutionError("max_results must be between 1 and 10.")

    candidate_count = min(_MAX_RESULTS, max(max_results, pages_to_read * 3))
    raw_results = web_search(query, candidate_count)
    search_results: list[dict[str, str]] = []
    seen_sites: set[str] = set()
    for result in raw_results:
        hostname = (urlsplit(result["url"]).hostname or "").casefold()
        site = hostname[4:] if hostname.startswith("www.") else hostname
        if not site or site in seen_sites:
            continue
        seen_sites.add(site)
        search_results.append(result)

    page_sources: list[dict[str, object]] = []
    retrieved_count = 0
    for result in search_results[:_MAX_RESEARCH_PAGES]:
        if retrieved_count >= pages_to_read:
            break
        try:
            page = fetch_page(result["url"])
        except ToolExecutionError:
            page_sources.append(
                {
                    "title": result["title"],
                    "url": result["url"],
                    "text": result["snippet"],
                    "retrieved": False,
                    "note": "The page could not be retrieved; this source is a search snippet only.",
                }
            )
            continue
        page_sources.append(
            {
                "title": page["title"] or result["title"],
                "url": page["url"],
                "text": page["text"][:_MAX_RESEARCH_TEXT_CHARS],
                "retrieved": True,
            }
        )
        retrieved_count += 1

    return {
        "query": query.strip(),
        "search_results": search_results,
        "page_sources": page_sources,
    }


@tool(
    name="web_search",
    description="Search the public web with DuckDuckGo for current or factual information.",
    input_schema={
        "type": "object",
        "properties": {
            "query": {"type": "string", "minLength": 1, "maxLength": _MAX_QUERY_LENGTH},
            "max_results": {
                "type": "integer",
                "minimum": 1,
                "maximum": _MAX_RESULTS,
                "default": 5,
            },
        },
        "required": ["query"],
        "additionalProperties": False,
    },
    risk=RiskClassification.SAFE,
)
def _web_search_tool(
    _context: ToolContext,
    query: str,
    max_results: int = 5,
) -> list[dict[str, str]]:
    del _context
    return web_search(query, max_results)


@tool(
    name="fetch_page",
    description="Read a public HTTP or HTTPS webpage and return bounded readable text.",
    input_schema={
        "type": "object",
        "properties": {
            "url": {"type": "string", "minLength": 1, "maxLength": _MAX_URL_LENGTH}
        },
        "required": ["url"],
        "additionalProperties": False,
    },
    risk=RiskClassification.SAFE,
)
def _fetch_page_tool(_context: ToolContext, url: str) -> dict[str, str]:
    del _context
    return fetch_page(url)


@tool(
    name="web_research",
    description=(
        "Search the public web, then read bounded content from distinct websites "
        "for a source-based answer."
    ),
    input_schema={
        "type": "object",
        "properties": {
            "query": {"type": "string", "minLength": 1, "maxLength": _MAX_QUERY_LENGTH},
            "max_results": {
                "type": "integer",
                "minimum": 1,
                "maximum": _MAX_RESULTS,
                "default": 8,
            },
            "pages_to_read": {
                "type": "integer",
                "minimum": _MIN_RESEARCH_PAGES,
                "maximum": _MAX_RESEARCH_PAGES,
                "default": 3,
            },
        },
        "required": ["query"],
        "additionalProperties": False,
    },
    risk=RiskClassification.SAFE,
)
def _web_research_tool(
    _context: ToolContext,
    query: str,
    max_results: int = 8,
    pages_to_read: int = 3,
) -> dict[str, object]:
    del _context
    return web_research(query, max_results, pages_to_read)
