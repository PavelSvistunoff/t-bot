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
