"""Public web search with bounded inputs and provider-independent results."""

from xml.etree import ElementTree

import httpx
from ddgs import DDGS
from ddgs.exceptions import DDGSException

from t_bot.errors import BotError
from t_bot.webpage import validate_url


class WebSearch:
    def __init__(self, timeout_seconds: int, max_results: int):
        self.timeout_seconds = timeout_seconds
        self.max_results = max_results

    def search(self, query: str, max_results: int | None = None) -> dict:
        if max_results is None:
            max_results = min(5, self.max_results)
        query = query.strip()
        if not query or len(query) > 500:
            raise BotError("Пошуковий запит має містити від 1 до 500 символів.")
        if not 1 <= max_results <= self.max_results:
            raise BotError(f"max_results має бути від 1 до {self.max_results}.")
        provider = "ddgs"
        try:
            results = DDGS(timeout=self.timeout_seconds).text(
                query,
                max_results=max_results,
                backend="duckduckgo,brave,yahoo",
            )
        except DDGSException:
            results = []
        normalized = self._normalize(results, max_results)
        if not normalized:
            normalized = self._normalize(self._bing_rss(query), max_results)
            provider = "bing_rss"
        return {
            "query": query,
            "results": normalized,
            "provider": provider,
        }

    def _bing_rss(self, query: str) -> list[dict]:
        try:
            with httpx.Client(
                timeout=self.timeout_seconds,
                trust_env=False,
                headers={"Accept-Encoding": "identity"},
            ) as client:
                with client.stream(
                    "GET", "https://www.bing.com/search", params={"q": query, "format": "rss"}
                ) as response:
                    response.raise_for_status()
                    if (
                        response.headers.get("content-encoding", "identity").strip().lower()
                        != "identity"
                    ):
                        raise BotError("Пошуковий сервіс повернув стиснуту відповідь.")
                    body = bytearray()
                    for chunk in response.iter_bytes():
                        if len(body) + len(chunk) > 262144:
                            raise BotError("Web-пошук повернув завелику відповідь.")
                        body.extend(chunk)
            content = body.decode("utf-8-sig")
            uppercase = content.upper()
            if "\x00" in content or "<!DOCTYPE" in uppercase or "<!ENTITY" in uppercase:
                raise BotError("Пошуковий сервіс повернув непідтримуваний XML.")
            feed = ElementTree.fromstring(content)
            if feed.tag != "rss":
                raise BotError("Пошуковий сервіс повернув неочікуваний формат.")
            return [
                {
                    "title": item.findtext("title", ""),
                    "href": item.findtext("link", ""),
                    "body": item.findtext("description", ""),
                }
                for item in feed.findall("./channel/item")
            ]
        except (httpx.HTTPError, UnicodeError, ElementTree.ParseError) as exc:
            raise BotError(
                "Web-пошук тимчасово недоступний: пошуковий сервіс відхилив запит "
                "або перевищено час очікування. Спробуйте пізніше."
            ) from exc

    @staticmethod
    def _normalize(results: list[dict], max_results: int) -> list[dict]:
        normalized = []
        seen: set[str] = set()
        for result in results:
            if not isinstance(result, dict):
                continue
            reference = result.get("href")
            if not isinstance(reference, str):
                continue
            try:
                url = validate_url(reference)
            except BotError:
                continue
            if len(url) > 2000 or url in seen:
                continue
            seen.add(url)
            normalized.append(
                {
                    "title": str(result.get("title", ""))[:300],
                    "url": url,
                    "snippet": str(result.get("body", ""))[:1000],
                }
            )
            if len(normalized) == max_results:
                break
        return normalized
