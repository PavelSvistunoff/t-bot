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
