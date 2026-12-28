"""Bounded relevance ranking with fair selection across search queries."""

import re
from urllib.parse import urlsplit

MAX_RESEARCH_PAGES = 3

# Stable, well-known Python Library Reference pages. Other technologies and Python
# modules still use the ordinary bounded search; do not invent a documentation URL.
_PYTHON_REFERENCES = {
    "ast",
    "collections",
    "datetime",
    "decimal",
    "io",
    "json",
    "math",
    "operator",
    "os",
    "pathlib",
    "re",
    "sqlite3",
    "statistics",
    "unittest",
}
_SHORT_TECHNICAL_TERMS = {"ai", "db", "go", "io", "js", "os", "qt", "re", "ui"}

_SEARCH_WORDS = {
    "python",
    "documentation",
    "docs",
    "official",
    "reference",
    "guide",
    "example",
    "examples",
    "the",
    "and",
    "for",
    "with",
    "using",
    "use",
    "tool",
    "read",
}


def _terms(text: str) -> set[str]:
    words = re.findall(r"[a-zа-яіїєґ0-9]{2,}", text.casefold())
    return {
        word for word in words if len(word) >= 3 or word in _SHORT_TECHNICAL_TERMS
    } - _SEARCH_WORDS


def _relevance(result: dict, query_terms: set[str], request_terms: set[str]) -> int:
    try:
        parts = urlsplit(result["url"])
    except ValueError:
        return -100
    text = " ".join((result.get("title", ""), result.get("snippet", ""), parts.path))
    terms = _terms(text)
    matches = query_terms & terms
    if query_terms and not matches:
        return -100
    if (
        query_terms
        and parts.path.rstrip("/") in {"", "/downloads", "/download"}
        and not query_terms & _terms(result.get("title", ""))
    ):
        return -100
    score = 4 * len(matches) + min(3, len(request_terms & terms))
    if parts.hostname and parts.hostname.startswith("docs."):
        score += 3
    return score


def _query_terms(search: dict) -> set[str]:
    query = re.sub(r"\bsite:\S+", "", search.get("query", ""))
    return set(_python_modules(query)) or _terms(query)


def _rank_sources(search: dict, request_terms: set[str]) -> list[dict]:
    query_terms = _query_terms(search)
    candidates = [
        (_relevance(result, query_terms, request_terms), result)
        for result in search.get("results", [])
        if isinstance(result.get("url"), str)
    ]
    return [
        result
        for score, result in sorted(candidates, key=lambda pair: pair[0], reverse=True)
        if score >= 0
    ]


def select_research_sources(research: list[dict], request: str) -> list[dict]:
    """Prefer topical documents, then round-robin unique URLs across query groups.

    A specific search with no matching topics is a failed search, not evidence.
    Generic searches may still return broad documentation pages.
    """
    request_terms = _terms(request)
    groups = [_rank_sources(search, request_terms) for search in research]
    selected: list[dict] = []
    seen: set[str] = set()
    while len(selected) < MAX_RESEARCH_PAGES:
        progressed = False
        for group in groups:
            while group and group[0]["url"] in seen:
                group.pop(0)
            if not group:
                continue
            result = group.pop(0)
            seen.add(result["url"])
            selected.append(result)
            progressed = True
            if len(selected) == MAX_RESEARCH_PAGES:
                break
        if not progressed:
            break
    return selected


def _python_modules(query: str) -> list[str]:
    """Recognize explicitly named standard-library modules in Python searches."""
    if not re.search(r"\bpython\b", query, re.IGNORECASE):
        return []
    words = re.findall(r"[a-zA-Z_]\w*", query)
    return list(dict.fromkeys(word for word in words if word in _PYTHON_REFERENCES))


def documentation_candidates(queries: list[str]) -> list[dict]:
    """Offer official Python library references, verified by the ordinary page reader."""
    results = []
    seen: set[str] = set()
    for query in queries:
        for module in _python_modules(query):
            url = f"https://docs.python.org/3/library/{module}.html"
            if url in seen:
                continue
            seen.add(url)
            results.append(
                {
                    "url": url,
                    "title": f"Python {module} documentation",
                    "snippet": "",
                    "reference_module": module,
                }
            )
            if len(results) == MAX_RESEARCH_PAGES:
                return results
    return results


def fallback_sources(
    queries: list[str], research: list[dict], request: str, seen: set[str]
) -> list[dict]:
    """Prefer known official references on retry and fill remaining slots with topical results."""
    candidates = documentation_candidates(queries) + select_research_sources(research, request)
    selected: list[dict] = []
    for result in candidates:
        if result["url"] in seen or any(item["url"] == result["url"] for item in selected):
            continue
        selected.append(result)
        if len(selected) >= MAX_RESEARCH_PAGES:
            break
    return selected


def source_matches_page(result: dict, page: dict, research: list[dict]) -> bool:
    """Confirm that the page still contains a topic which justified selecting it."""
    module = result.get("reference_module")
    content = page.get("title", "") + " " + page.get("text", "")
    if module:
        return bool(re.search(r"(?<!\w)" + re.escape(module) + r"(?!\w)", content))
    topics: set[str] = set()
    for search in research:
        if any(candidate["url"] == result["url"] for candidate in search.get("results", [])):
            topics.update(_query_terms(search))
    return not topics or bool(topics & _terms(content))


def refined_query(queries: list[str]) -> str | None:
    """Try once more with topical terms and documentation intent, never an unbounded search."""
    query = next((query for query in queries if _terms(query)), "")
    if not query:
        return None
    suffix = " site:docs.python.org" if _python_modules(query) else " official documentation"
    return query[: 500 - len(suffix)] + suffix


def claim_identifiers(conclusion: str) -> set[str]:
    claim = re.sub(r"https?://\S+", "", conclusion)
    identifiers = set(re.findall(r"`([a-zA-Z_]\w*(?:\.[a-zA-Z_]\w*)*)(?:\(\))?`", claim))
    identifiers.update(re.findall(r"\b[a-zA-Z_]\w*(?:\.[a-zA-Z_]\w*)+\b", claim))
    return identifiers


def identifier_match(identifier: str, text: str) -> re.Match[str] | None:
    """Збіг повної назви з урахуванням регістру й меж ідентифікатора."""
    return re.search(r"(?<![\w.])" + re.escape(identifier) + r"(?!\w)", text)


def quote_mentions_identifiers(conclusion: str, quote: str) -> bool:
    """Лексична перевірка щонайменше одного явно названого ідентифікатора."""
    identifiers = claim_identifiers(conclusion)
    return not identifiers or any(identifier_match(name, quote) for name in identifiers)


MAX_PASSAGES_PER_PAGE = 18
MAX_PASSAGE_CHARS = 750


def _passage_candidates(text: str) -> list[str]:
    """Take overlapping contiguous source excerpts without changing punctuation."""
    words = list(re.finditer(r"\S+", text))
    candidates = []
    for start in range(0, len(words), 40):
        first = words[start].start()
        end = words[min(start + 60, len(words)) - 1].end()
        excerpt = text[first : min(end, first + MAX_PASSAGE_CHARS)]
        if excerpt.strip():
            candidates.append(excerpt)
    return list(dict.fromkeys(candidates))


def research_passages(pages: list[dict], request: str) -> list[dict]:
    """Offer bounded, topical selections whose quotes are always actual page text."""
    terms = _terms(request)
    passages = []
    for page_number, page in enumerate(pages, 1):
        if not page.get("url"):
            continue
        candidates = _passage_candidates(page.get("text", ""))
        ranked = sorted(candidates, key=lambda quote: len(terms & _terms(quote)), reverse=True)
        for index, quote in enumerate(ranked[:MAX_PASSAGES_PER_PAGE], 1):
            passages.append(
                {"evidence_id": f"P{page_number}-{index}", "url": page["url"], "quote": quote}
            )
    return passages
