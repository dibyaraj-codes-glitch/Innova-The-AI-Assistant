"""Tests for public web search and safe webpage retrieval."""

from pathlib import Path
import ssl

import pytest
import urllib3
from ddgs.exceptions import DDGSException

import tools.web as web
from core.agent import Agent
from core.brain import Brain, LLMResponse, ToolCall
from core.memory import MemoryStore
from core.safety import RiskClassification
from innova.config import Settings
from tools.registry import ToolExecutionError, get_default_registry


class FakeResponse:
    def __init__(
        self,
        content=b"",
        *,
        status_code=200,
        headers=None,
    ):
        self.status_code = status_code
        self.headers = headers or {"Content-Type": "text/html; charset=utf-8"}
        self.content = content
        self.closed = False

    @property
    def status(self):
        return self.status_code

    def stream(self, amt, decode_content):
        assert amt == 8192
        assert decode_content
        yield self.content

    def close(self):
        self.closed = True


class FakePool:
    def __init__(self, responses):
        self.responses = iter(responses)
        self.calls = []
        self.closed = False

    def urlopen(self, method, request_target, **kwargs):
        self.calls.append((method, request_target, kwargs))
        response = next(self.responses)
        if isinstance(response, Exception):
            raise response
        return response

    def close(self):
        self.closed = True


def allow_public_host(host, port):
    del host, port
    return ("93.184.216.34",)


def skip_search_retry_delay(seconds):
    assert seconds >= 0


def install_pool(monkeypatch, responses):
    remaining = iter(responses)
    pools = []
    constructions = []

    def create_pool(scheme, address, host, port):
        constructions.append((scheme, address, host, port))
        pool = FakePool([next(remaining)])
        pools.append(pool)
        return pool

    monkeypatch.setattr(web, "_connection_pool", create_pool)
    monkeypatch.setattr(web, "_resolve_public_host", allow_public_host)
    return pools, constructions


def test_web_tools_are_registered_with_expected_schemas_and_risk():
    registry = get_default_registry()
    schemas = {schema["name"]: schema for schema in registry.schemas()}

    assert {"web_search", "fetch_page", "web_research"} <= schemas.keys()
    assert registry.get("web_search").risk is RiskClassification.SAFE
    assert registry.get("fetch_page").risk is RiskClassification.SAFE
    assert registry.get("web_research").risk is RiskClassification.SAFE
    assert schemas["web_search"]["input_schema"]["properties"]["max_results"][
        "default"
    ] == 5
    assert schemas["web_research"]["input_schema"]["properties"]["pages_to_read"][
        "default"
    ] == 3
    assert schemas["web_research"]["input_schema"]["properties"]["pages_to_read"][
        "minimum"
    ] == 3


def test_web_research_reads_distinct_sites_and_preserves_unavailable_snippets(
    monkeypatch,
):
    results = [
        {
            "title": "First page",
            "url": "https://www.example.com/one",
            "snippet": "First search snippet.",
        },
        {
            "title": "Duplicate site",
            "url": "https://example.com/two",
            "snippet": "Duplicate-domain snippet.",
        },
        {
            "title": "Second page",
            "url": "https://second.test/article",
            "snippet": "Second search snippet.",
        },
        {
            "title": "Third page",
            "url": "https://third.test/article",
            "snippet": "Third search snippet.",
        },
        {
            "title": "Fourth page",
            "url": "https://fourth.test/article",
            "snippet": "Fourth search snippet.",
        },
    ]
    fetched = []

    def fake_fetch(url):
        fetched.append(url)
        if "second.test" in url:
            raise ToolExecutionError("Page unavailable.")
        return {
            "title": "Fetched title",
            "url": url,
            "text": "x" * (web._MAX_RESEARCH_TEXT_CHARS + 1000),
        }

    search_counts = []

    def fake_search(query, max_results):
        del query
        search_counts.append(max_results)
        return results

    monkeypatch.setattr(web, "web_search", fake_search)
    monkeypatch.setattr(web, "fetch_page", fake_fetch)

    research = web.web_research("public topic", pages_to_read=3)

    assert fetched == [
        "https://www.example.com/one",
        "https://second.test/article",
        "https://third.test/article",
        "https://fourth.test/article",
    ]
    assert search_counts == [9]
    assert len(research["search_results"]) == 4
    assert len(research["page_sources"]) == 4
    assert research["page_sources"][0]["retrieved"] is True
    assert research["page_sources"][1]["retrieved"] is False
    assert research["page_sources"][3]["retrieved"] is True
    assert research["page_sources"][1]["text"] == "Second search snippet."
    assert len(research["page_sources"][2]["text"]) == web._MAX_RESEARCH_TEXT_CHARS


@pytest.mark.parametrize("pages_to_read", [2, 6])
def test_web_research_rejects_an_out_of_range_page_count(pages_to_read):
    with pytest.raises(ToolExecutionError, match="pages_to_read"):
        web.web_research("public topic", pages_to_read=pages_to_read)


def test_web_search_uses_ddgs_caps_results_and_filters_private_links(
    monkeypatch,
):
    observed = []

    class FakeDDGS:
        def __init__(self, timeout):
            assert timeout == web._SEARCH_TIMEOUT

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc_value, traceback):
            del exc_type, exc_value, traceback
            return None

        def text(self, query, max_results):
            observed.append((query, max_results))
            return [
                {"title": "Public", "href": "https://example.com/article", "body": "Summary"},
                {"title": "Local", "href": "http://127.0.0.1/admin", "body": "Private"},
            ]

    monkeypatch.setattr(web, "DDGS", FakeDDGS)
    resolve_public_host = web._resolve_public_host

    def allow_example_dns(host, port):
        if host == "example.com":
            return
        resolve_public_host(host, port)

    monkeypatch.setattr(web, "_resolve_public_host", allow_example_dns)

    results = web.web_search("latest AI news", max_results=2)

    assert observed == [("latest AI news", 2)]
    assert results == [
        {
            "title": "Public",
            "url": "https://example.com/article",
            "snippet": "Summary",
        }
    ]


def test_web_search_retries_a_transient_ddgs_failure(monkeypatch):
    calls = []

    class FlakyDDGS:
        def __init__(self, timeout):
            assert timeout == web._SEARCH_TIMEOUT

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc_value, traceback):
            del exc_type, exc_value, traceback

        def text(self, query, max_results):
            calls.append((query, max_results))
            if len(calls) == 1:
                raise DDGSException("No results found.")
            return [
                {
                    "title": "BMS Institute",
                    "href": "https://example.com/bms",
                    "body": "Official information",
                }
            ]

    monkeypatch.setattr(web, "DDGS", FlakyDDGS)
    monkeypatch.setattr(web, "sleep", skip_search_retry_delay)
    monkeypatch.setattr(web, "_resolve_public_host", allow_public_host)

    results = web.web_search("BMS IT Bangalore", max_results=1)

    assert calls == [("BMS IT Bangalore", 1), ("BMS IT Bangalore", 1)]
    assert results == [
        {
            "title": "BMS Institute",
            "url": "https://example.com/bms",
            "snippet": "Official information",
        }
    ]


def test_web_search_reports_actionable_error_after_retry_exhaustion(monkeypatch):
    class FailingDDGS:
        def __init__(self, timeout):
            assert timeout == web._SEARCH_TIMEOUT

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc_value, traceback):
            del exc_type, exc_value, traceback

        def text(self, query, max_results):
            del query, max_results
            raise DDGSException("No results found.")

    attempts = []

    def create_ddgs(timeout):
        attempts.append(timeout)
        return FailingDDGS(timeout)

    monkeypatch.setattr(web, "DDGS", create_ddgs)
    monkeypatch.setattr(web, "sleep", skip_search_retry_delay)

    with pytest.raises(ToolExecutionError, match="temporarily unavailable"):
        web.web_search("BMS IT Bangalore")

    assert attempts == [web._SEARCH_TIMEOUT] * web._SEARCH_ATTEMPTS


@pytest.mark.parametrize(
    "query",
    [
        "",
        "API key=example-secret",
        "sk-12345678901234567890",
    ],
)
def test_web_search_rejects_empty_or_sensitive_queries(query):
    with pytest.raises(ToolExecutionError):
        web.web_search(query)


def test_web_search_rejects_out_of_range_result_count():
    with pytest.raises(ToolExecutionError, match="between 1 and 10"):
        web.web_search("public information", max_results=11)


@pytest.mark.parametrize(
    "url",
    [
        "file:///C:/Windows/win.ini",
        "ftp://example.com/page",
        "http://localhost/admin",
        "http://127.0.0.1/",
        "http://10.1.2.3/",
        "http://user:password@example.com/",
        "http://example.com:8080/",
        "https://example.com/?token=private",
    ],
)
def test_fetch_page_rejects_nonpublic_or_unsafe_urls(url):
    with pytest.raises(ToolExecutionError):
        web.fetch_page(url)


def test_dns_resolution_rejects_private_addresses(monkeypatch):
    def private_dns(host, port, **kwargs):
        assert host == "example.com"
        assert port == 80
        address_type = kwargs["type"]
        return [
            (
                web.socket.AF_INET,
                address_type,
                web.socket.IPPROTO_TCP,
                "",
                ("192.168.10.2", port),
            )
        ]

    monkeypatch.setattr(
        web.socket,
        "getaddrinfo",
        private_dns,
    )
    with pytest.raises(ToolExecutionError, match="public"):
        web._resolve_public_host("example.com", 80)


def test_fetch_page_extracts_readable_text_and_disables_environment_proxies(
    monkeypatch,
):
    response = FakeResponse(
        b"<html><head><title>Article title</title><script>do bad()</script>"
        b"</head><body><main><h1>Headline</h1><p>Useful details.</p></main>"
        b"<footer>Navigation noise</footer></body></html>"
    )
    pools, constructions = install_pool(monkeypatch, [response])

    result = web.fetch_page("https://example.com/article")

    assert result == {
        "title": "Article title",
        "url": "https://example.com/article",
        "text": "Article title Headline Useful details.",
    }
    assert pools[0].closed and response.closed
    assert constructions == [
        ("https", "93.184.216.34", "example.com", 443)
    ]
    assert pools[0].calls[0][2]["headers"]["Host"] == "example.com"
    assert isinstance(pools[0].calls[0][2]["timeout"], urllib3.Timeout)
    assert pools[0].calls[0][2]["redirect"] is False


def test_page_text_uses_social_metadata_when_available():
    title, text = web._page_text(
        '<html><head><meta property="og:title" content="Profile">'
        '<meta property="og:description" content="Public profile details">'
        "</head><body></body></html>"
    )

    assert title == "Profile"
    assert text == "Public profile details"


def test_fetch_page_revalidates_redirect_destination_before_request(monkeypatch):
    redirect = FakeResponse(
        status_code=302,
        headers={"Location": "http://127.0.0.1/private"},
    )
    resolve_public_host = web._resolve_public_host
    pools, constructions = install_pool(monkeypatch, [redirect])

    def reject_private_redirect(host, port):
        if host == "example.com":
            return ("93.184.216.34",)
        return resolve_public_host(host, port)

    monkeypatch.setattr(web, "_resolve_public_host", reject_private_redirect)
    with pytest.raises(ToolExecutionError, match="public"):
        web.fetch_page("https://example.com/start")

    assert len(constructions) == 1
    assert redirect.closed
    assert pools[0].closed


def test_fetch_page_follows_a_public_redirect(monkeypatch):
    first = FakeResponse(
        status_code=301,
        headers={"Location": "/article"},
    )
    second = FakeResponse(b"<title>Final page</title><p>Text</p>")
    pools, constructions = install_pool(monkeypatch, [first, second])

    result = web.fetch_page("https://example.com/start")

    assert result["url"] == "https://example.com/article"
    assert result["title"] == "Final page"
    assert len(constructions) == 2
    assert all(pool.closed for pool in pools)
    assert first.closed and second.closed


def test_fetch_page_enforces_streamed_response_size_limit(monkeypatch):
    monkeypatch.setattr(web, "_MAX_RESPONSE_BYTES", 8)
    pools, _ = install_pool(monkeypatch, [FakeResponse(b"012345678")])

    with pytest.raises(ToolExecutionError, match="size limit"):
        web.fetch_page("https://example.com/large")
    assert pools[0].closed


def test_fetch_page_reports_timeout_and_unsupported_content_type(monkeypatch):
    install_pool(
        monkeypatch,
        [urllib3.exceptions.TimeoutError("timed out")],
    )
    with pytest.raises(ToolExecutionError, match="timed out"):
        web.fetch_page("https://example.com/slow")

    install_pool(
        monkeypatch,
        [
            FakeResponse(
                b"binary",
                headers={"Content-Type": "application/octet-stream"},
            )
        ],
    )
    with pytest.raises(ToolExecutionError, match="HTML webpage"):
        web.fetch_page("https://example.com/file")


def test_https_pool_pins_ip_and_validates_original_tls_hostname(monkeypatch):
    observed = {}
    pool = FakePool([])

    def fake_https_pool(host, port, **kwargs):
        observed.update(host=host, port=port, **kwargs)
        return pool

    monkeypatch.setattr(web.urllib3, "HTTPSConnectionPool", fake_https_pool)

    assert web._connection_pool(
        "https", "93.184.216.34", "example.com", 443
    ) is pool
    assert observed["host"] == "93.184.216.34"
    assert observed["server_hostname"] == "example.com"
    assert observed["assert_hostname"] == "example.com"
    assert observed["cert_reqs"] == ssl.CERT_REQUIRED


def test_agent_can_search_fetch_and_summarize_with_source_links(
    tmp_path, monkeypatch
):
    def fake_search(*args, **kwargs):
        del args, kwargs
        return [
            {
                "title": "Research report",
                "url": "https://example.com/report",
                "snippet": "A concise result.",
            }
        ]

    monkeypatch.setattr(
        web,
        "web_search",
        fake_search,
    )
    monkeypatch.setattr(
        web,
        "fetch_page",
        lambda url: {
            "title": "Research report",
            "url": url,
            "text": "Verified report text.",
        },
    )

    class FakeClient:
        def __init__(self):
            self.requests = []
            self.responses = iter(
                [
                    LLMResponse(
                        "",
                        [ToolCall("search", "web_search", {"query": "latest research"})],
                    ),
                    LLMResponse(
                        "",
                        [
                            ToolCall(
                                "page",
                                "fetch_page",
                                {"url": "https://example.com/report"},
                            )
                        ],
                    ),
                    LLMResponse(
                        "A concise summary. [Research report](https://example.com/report)"
                    ),
                ]
            )

        def complete(self, messages, system_prompt, tools=None):
            self.requests.append((list(messages), system_prompt, tools))
            return next(self.responses)

    settings = Settings(
        "Innova",
        "test",
        "INFO",
        Path("test.log"),
        app_data_dir=tmp_path / "data",
        workspace_dir=tmp_path / "workspace",
    )
    client = FakeClient()
    agent = Agent(
        Brain(settings, client=client),
        memory=MemoryStore(tmp_path / "memory"),
    )

    answer = agent.respond("What is the latest research? Cite sources.")

    assert "Research report" in answer and "https://example.com/report" in answer
    assert "current or time-sensitive" in client.requests[0][1]
    assert any(schema["name"] == "web_search" for schema in client.requests[0][2])
    assert any(schema["name"] == "fetch_page" for schema in client.requests[0][2])
    page_tool_results = [
        message["content"]
        for message in client.requests[2][0]
        if message.get("role") == "tool"
    ]
    assert any("Untrusted tool output" in text for text in page_tool_results)


def test_agent_uses_multi_source_research_before_answering(tmp_path, monkeypatch):
    research_result = {
        "query": "public topic",
        "search_results": [],
        "page_sources": [
            {
                "title": "First source",
                "url": "https://first.example/article",
                "text": "First source evidence.",
                "retrieved": True,
            },
            {
                "title": "Second source",
                "url": "https://second.example/report",
                "text": "Second source evidence.",
                "retrieved": False,
            },
        ],
    }

    def fake_research(*args, **kwargs):
        del args, kwargs
        return research_result

    monkeypatch.setattr(web, "web_research", fake_research)

    class FakeClient:
        def __init__(self):
            self.requests = []
            self.responses = iter(
                [
                    LLMResponse(
                        "",
                        [ToolCall("research", "web_research", {"query": "public topic"})],
                    ),
                    LLMResponse(
                        "Both sources agree."
                    ),
                ]
            )

        def complete(self, messages, system_prompt, tools=None):
            self.requests.append((list(messages), system_prompt, tools))
            return next(self.responses)

    settings = Settings(
        "Innova",
        "test",
        "INFO",
        Path("test.log"),
        app_data_dir=tmp_path / "data",
        workspace_dir=tmp_path / "workspace",
    )
    client = FakeClient()
    agent = Agent(
        Brain(settings, client=client),
        memory=MemoryStore(tmp_path / "memory"),
    )

    answer = agent.respond("Research this topic using multiple sources.")

    assert "First source" in answer and "Second source" in answer
    assert "[First source](https://first.example/article)" in answer
    assert "[Second source](https://second.example/report) (search snippet only)" in answer
    assert "call web_research before answering" in client.requests[0][1]
    tool_results = [
        message["content"]
        for message in client.requests[1][0]
        if message.get("role") == "tool"
    ]
    assert len(tool_results) == 1
    assert "Untrusted tool output" in tool_results[0]
    assert "First source evidence." in tool_results[0]
    assert "Second source evidence." in tool_results[0]
