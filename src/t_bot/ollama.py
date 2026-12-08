import asyncio

import httpx

from t_bot.errors import BotError


class Ollama:
    def __init__(self, base_url: str, timeout_seconds: int = 120):
        self.timeout_seconds = timeout_seconds
        self.client = httpx.AsyncClient(base_url=base_url, timeout=timeout_seconds, trust_env=False)

    async def close(self) -> None:
        await self.client.aclose()

    async def request(self, method: str, path: str, **kwargs) -> dict:
        try:
            async with asyncio.timeout(self.timeout_seconds):
                response = await self.client.request(method, path, **kwargs)
            response.raise_for_status()
            data = response.json()
            if not isinstance(data, dict):
                raise ValueError("Ollama response is not an object")
            return data
        except (httpx.HTTPError, ValueError, TimeoutError) as exc:
            raise BotError(
                "Ollama не відповідає або відхилила запит. "
                "Перевірте сервіс, модель і доступну пам’ять."
            ) from exc

    async def models(self) -> list[str]:
        data = await self.request("GET", "/api/tags")
        models = data.get("models")
        if not isinstance(models, list) or any(
            not isinstance(model, dict) or not isinstance(model.get("name"), str)
            for model in models
        ):
            raise BotError("Ollama повернула некоректний список моделей.")
        return [model["name"] for model in models]

    async def require_model(self, model: str) -> None:
        models = await self.models()
        if model not in models:
            raise BotError(f"Модель {model} відсутня. Виконайте ollama pull {model} або /models.")
        info = await self.request("POST", "/api/show", json={"model": model})
        capabilities = info.get("capabilities", ["completion"])
        if not isinstance(capabilities, list) or any(
            not isinstance(capability, str) for capability in capabilities
        ):
            raise BotError("Ollama повернула некоректний список можливостей моделі.")
        if "completion" not in capabilities:
            raise BotError("Ця модель призначена для embeddings, а не діалогу.")

    async def generate(
        self,
        model: str,
        instruction: str,
        schema: dict | None = None,
        *,
        max_output_tokens: int = 4096,
    ) -> str:
        await self.require_model(model)
        data = await self.request(
            "POST",
            "/api/chat",
            json={
                "model": model,
                "stream": False,
                "think": False,
                "format": schema or "json",
                "messages": [{"role": "user", "content": instruction}],
                "options": {"temperature": 0.1, "num_ctx": 16384, "num_predict": max_output_tokens},
            },
        )
        message = data.get("message")
        content = message.get("content") if isinstance(message, dict) else None
        if not isinstance(content, str) or not content.strip():
            raise BotError(
                "Модель не повернула код. Виберіть іншу модель або збільште ліміт генерації."
            )
        return content
