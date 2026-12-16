"""A single-call capability for follow-through, separate from the normal tool catalog."""

import json
from collections.abc import Callable
from typing import Any

from google.adk.tools import BaseTool
from google.adk.tools.tool_context import ToolContext
from google.genai import types

from t_bot.errors import BotError


class ContinuationTool(BaseTool):
    def __init__(self, target: BaseTool, verify: Callable[[], None] = lambda: None):
        super().__init__(name=target.name, description=target.description)
        self.target = target
        self.verify = verify
        self.called = False
        self.finished = False
        self.result: Any = None

    def _get_declaration(self) -> types.FunctionDeclaration | None:
        return self.target._get_declaration()

    async def run_async(self, *, args: dict, tool_context: ToolContext) -> Any:
        if self.called:
            return {"error": "Нову можливість уже викликано; автоматичного повтору немає."}
        self.called = True
        try:
            self.verify()
            self.result = await self.target.run_async(args=args, tool_context=tool_context)
        except BotError as exc:
            self.result = {"error": str(exc)}
        self.finished = True
        return self.result

    def report(self) -> str:
        if not self.called:
            return "Початкову дію не виконано: модель не викликала нову можливість."
        if not self.finished:
            return (
                "Виклик розпочався, але результат не підтверджено. Автоматичного повтору не було."
            )
        if isinstance(self.result, dict) and self.result.get("error"):
            return "Нова можливість повернула помилку: " + str(self.result["error"])[:1000]
        if self.result is None or self.result == "":
            return "Нову можливість викликано, але вона не повернула результату."
        outcome = (
            self.result
            if isinstance(self.result, str)
            else json.dumps(self.result, ensure_ascii=False, default=str)
        )
        return "Результат виклику нової можливості: " + outcome[:2000]
