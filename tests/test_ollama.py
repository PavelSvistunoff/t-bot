import httpx
import pytest

from t_bot.errors import BotError
from t_bot.ollama import Ollama


async def test_missing_model_and_unavailable_service():
    client = Ollama("http://localhost:11434")
    await client.client.aclose()

    def transport(request):
        return httpx.Response(200, json={"models": [{"name": "available"}]})

    client.client = httpx.AsyncClient(
        base_url="http://localhost:11434", transport=httpx.MockTransport(transport)
    )
    try:
        with pytest.raises(BotError, match="відсутня"):
            await client.require_model("missing")
    finally:
        await client.close()

    async def offline(request):
        raise httpx.ConnectError("offline")

    client.client = httpx.AsyncClient(
        base_url="http://localhost:11434", transport=httpx.MockTransport(offline)
    )
    try:
        with pytest.raises(BotError, match="Ollama"):
            await client.models()
    finally:
        await client.close()


@pytest.mark.parametrize(
    "path, malformed",
    [
        ("/api/tags", []),
        ("/api/tags", {"models": [None]}),
        ("/api/show", {"capabilities": None}),
        ("/api/chat", {"message": None}),
    ],
)
async def test_malformed_provider_responses_are_reported_as_bot_errors(path, malformed):
    def transport(request):
        valid = {
            "/api/tags": {"models": [{"name": "available"}]},
            "/api/show": {"capabilities": ["completion"]},
            "/api/chat": {"message": {"content": "{}"}},
        }
        return httpx.Response(
            200, json=malformed if request.url.path == path else valid[request.url.path]
        )

    client = Ollama("http://localhost:11434")
    await client.close()
    client.client = httpx.AsyncClient(
        base_url="http://localhost:11434", transport=httpx.MockTransport(transport)
    )
    try:
        with pytest.raises(BotError):
            await client.generate("available", "test")
    finally:
        await client.close()


async def test_large_response_is_closed_before_more_data_is_read(monkeypatch):
    class Chunks(httpx.AsyncByteStream):
        closed = False

        async def __aiter__(self):
            yield b" " * 9
            raise AssertionError("should stop before reading another chunk")

        async def aclose(self):
            self.closed = True

    stream = Chunks()
    monkeypatch.setattr("t_bot.ollama.MAX_RESPONSE_BYTES", 8)

    def transport(request):
        assert request.headers["accept-encoding"] == "identity"
        return httpx.Response(200, stream=stream)

    client = Ollama("http://localhost:11434")
    await client.client.aclose()
    client.client = httpx.AsyncClient(
        base_url="http://localhost:11434",
        transport=httpx.MockTransport(transport),
        headers={"Accept-Encoding": "identity"},
    )
    try:
        with pytest.raises(BotError, match="ліміт"):
            await client.models()
    finally:
        await client.close()
    assert stream.closed


async def test_response_deadline_covers_streaming(monkeypatch):
    import asyncio

    class SlowResponse(httpx.AsyncByteStream):
        closed = False

        async def __aiter__(self):
            await asyncio.sleep(1)
            yield b'{"models":[]}'

        async def aclose(self):
            self.closed = True

    stream = SlowResponse()
    client = Ollama("http://localhost:11434")
    await client.client.aclose()
    monkeypatch.setattr(client, "timeout_seconds", 0.01)
    client.client = httpx.AsyncClient(
        base_url="http://localhost:11434",
        transport=httpx.MockTransport(lambda request: httpx.Response(200, stream=stream)),
    )
    try:
        with pytest.raises(BotError, match="Ollama"):
            await client.models()
    finally:
        await client.close()
    assert stream.closed


@pytest.mark.parametrize(
    "change",
    ["none", "digest", "no_digest", "expired", "missing", "failed_chat", "invalid_chat"],
)
async def test_generation_revalidates_installed_models_and_reuses_only_matching_capabilities(
    change, monkeypatch
):
    now = 10.0
    models = [{"name": "available", "digest": "first"}]
    calls = []
    chat_status = 503 if change == "failed_chat" else 200
    chat_content = "" if change == "invalid_chat" else "{}"
    monkeypatch.setattr("t_bot.ollama.monotonic", lambda: now)

    def transport(request):
        calls.append(request.url.path)
        match request.url.path:
            case "/api/tags":
                return httpx.Response(200, json={"models": models})
            case "/api/show":
                return httpx.Response(200, json={"capabilities": ["completion"]})
            case "/api/chat":
                return httpx.Response(chat_status, json={"message": {"content": chat_content}})
            case _:
                raise AssertionError(request.url.path)

    ollama = Ollama("http://localhost:11434")
    await ollama.close()
    async with httpx.AsyncClient(
        base_url="http://localhost:11434", transport=httpx.MockTransport(transport)
    ) as ollama.client:
        if change in {"failed_chat", "invalid_chat"}:
            with pytest.raises(BotError):
                await ollama.generate("available", "one")
            chat_status, chat_content = 200, "{}"
        else:
            assert await ollama.generate("available", "one") == "{}"
        assert calls == ["/api/tags", "/api/show", "/api/chat"]
        calls.clear()

        if change == "missing":
            models.clear()
            with pytest.raises(BotError, match="відсутня"):
                await ollama.generate("available", "two")
            assert calls == ["/api/tags"]
            return
        if change == "digest":
            models[0]["digest"] = "second"
        if change == "no_digest":
            models[0].pop("digest")
        if change == "expired":
            now += 30

        assert await ollama.generate("available", "two") == "{}"
        expected = ["/api/tags", "/api/chat"]
        if change != "none":
            expected.insert(1, "/api/show")
        assert calls == expected
