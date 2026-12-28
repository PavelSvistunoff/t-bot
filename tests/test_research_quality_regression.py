from unittest.mock import AsyncMock

import pytest

from t_bot.development_progress import ProgressReporter
from t_bot.errors import BotError
from t_bot.research_sources import (
    documentation_candidates,
    select_research_sources,
)
from t_bot.team_evidence import EvidenceError, validate_analysis

QUERIES = [
    "python ast module evaluate expression safely",
    "python ast.NodeVisitor for mathematical expressions",
    "python ast.parse for safe math evaluation without eval() or exec() limits",
]
GENERIC = [
    {
        "url": "https://www.python.org/",
        "title": "Welcome to Python.org",
        "snippet": "Experienced programmers can pick up Python very quickly.",
    },
    {
        "url": "https://www.python.org/downloads/",
        "title": "Download Python",
        "snippet": "Python was created in the early 1990s by Guido van Rossum.",
    },
    {
        "url": "https://www.online-python.com/",
        "title": "Online Python - IDE, Editor, Compiler, Interpreter",
        "snippet": "Python is a widely used general-purpose programming language.",
    },
]
AST_DOCS = "https://docs.python.org/3/library/ast.html"


def test_repeated_generic_search_results_are_not_research_evidence():
    searches = [{"query": query, "results": GENERIC} for query in QUERIES]
    assert select_research_sources(searches, "Create a scientific calculator with AST") == []
    candidates = documentation_candidates(QUERIES)
    assert candidates[0]["url"] == AST_DOCS
    assert len({candidate["url"] for candidate in candidates}) == len(candidates)


@pytest.mark.asyncio
async def test_research_fallback_reads_real_documentation_before_analyst(components, monkeypatch):
    _, extensions, _, _ = components
    team = extensions.team
    queries = []

    def search(query, *_):
        queries.append(query)
        return {"results": GENERIC, "provider": "bing_rss"}

    monkeypatch.setattr(team.web, "search", search)

    # The search provider is stubbed, but the actual research coordinator must choose,
    # read and record the official documentation rather than the homepage.
    async def read(url):
        module = url.rsplit("/", 1)[-1].removesuffix(".html")
        return {
            "url": url,
            "title": f"{module} module",
            "text": f"The {module} module is documented.",
        }

    reader = AsyncMock(side_effect=read)
    monkeypatch.setattr(team.webpages, "read", reader)
    record = AsyncMock()
    research, pages = await team._research(
        "Create a scientific calculator with AST",
        QUERIES,
        "test",
        ProgressReporter(),
        record,
    )
    assert queries == [*QUERIES, QUERIES[0] + " site:docs.python.org"]
    assert research[-1]["refined"] is True
    assert all(call.args[0] != GENERIC[0]["url"] for call in reader.await_args_list)
    assert reader.await_args_list[0].args[0] == AST_DOCS
    assert pages[0]["url"] == AST_DOCS
    assert any(call.args[0] == "ReadWebpage" for call in record.await_args_list)


@pytest.mark.asyncio
async def test_unrelated_search_cannot_be_reported_as_verified_research(components, monkeypatch):
    _, extensions, _, _ = components
    team = extensions.team
    queries = []

    def search(query, *_):
        queries.append(query)
        return {"results": GENERIC}

    monkeypatch.setattr(team.web, "search", search)
    read = AsyncMock()
    monkeypatch.setattr(team.webpages, "read", read)
    with pytest.raises(BotError, match="релевантних"):
        await team._research(
            "Find the protocol for a data format",
            ["binary serialization protocol"],
            "test",
            ProgressReporter(),
            AsyncMock(),
        )
    assert queries == [
        "binary serialization protocol",
        "binary serialization protocol official documentation",
    ]
    read.assert_not_awaited()


def test_analyst_cannot_cite_unrelated_exact_quote_for_specific_api():
    page = {
        "url": AST_DOCS,
        "text": (
            "Python knows the usual control flow statements. "
            "The ast.parse function parses source into an AST."
        ),
    }
    check = {
        "url": AST_DOCS,
        "conclusion": "Використання `ast.parse` дозволяє побудувати дерево виразів.",
        "quote": "Python knows the usual control flow statements.",
    }
    with pytest.raises(EvidenceError, match="цитата має стосуватися"):
        validate_analysis({"source_checks": [check]}, [page])
    check["quote"] = "The ast.parse function parses source into an AST."
    validate_analysis({"source_checks": [check]}, [page])


@pytest.mark.asyncio
async def test_matching_search_snippet_does_not_prove_page_content(components, monkeypatch):
    _, extensions, _, _ = components
    team = extensions.team
    url = "https://example.org/reference"
    result = {"url": url, "title": "Binary serialization protocol"}
    monkeypatch.setattr(team.web, "search", lambda *_: {"results": [result]})
    read = AsyncMock(return_value={"url": url, "title": "Welcome", "text": "Unrelated page."})
    monkeypatch.setattr(team.webpages, "read", read)
    record = AsyncMock()
    with pytest.raises(BotError, match="релевантних"):
        await team._research(
            "Implement binary serialization",
            ["binary serialization protocol"],
            "test",
            ProgressReporter(),
            record,
        )
    read.assert_awaited_once_with(url)
    assert any(
        "не містить теми" in call.args[1].get("error", "")
        for call in record.await_args_list
        if call.args[0] == "ReadWebpage"
    )
