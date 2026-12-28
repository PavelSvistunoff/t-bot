"""Owner-scoped Telegram approval of one revision at a time."""

import asyncio
import json
import secrets
from collections.abc import Awaitable, Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from functools import partial

import jsonschema

from t_bot.errors import BotError
from t_bot.store import Store
from t_bot.team_stages import SPEC_SCHEMA
from t_bot.tool_contract import validate_tool_contract

SpecReview = Callable[[dict], Awaitable[dict]]

SECTIONS = {
    "1": ("objective", "Мета"),
    "2": ("requirements", "Вимоги"),
    "3": ("acceptance_criteria", "Критерії приймання"),
    "4": ("happy_path", "Успішні сценарії"),
    "5": ("failure_path", "Обробка помилок"),
    "6": ("tool_contract", "Публічний контракт (JSON)"),
}
APPROVAL_SECONDS = 900


@contextmanager
def pause_deadline(deadline: asyncio.Timeout | None) -> Iterator[None]:
    if deadline is None or deadline.when() is None:
        yield
        return
    loop = asyncio.get_running_loop()
    end = deadline.when()
    assert end is not None
    remaining = end - loop.time()
    deadline.reschedule(None)
    try:
        yield
    finally:
        deadline.reschedule(loop.time() + remaining)


@dataclass
class PendingSpec:
    user_id: int
    chat_id: int
    spec: dict
    decision: asyncio.Future[dict | None]


class SpecApprovals:
    def __init__(self, store: Store) -> None:
        self.store = store
        self.pending: dict[str, PendingSpec] = {}

    async def review(
        self, user_id: int, chat_id: int, job_id: int, name: str, original: str, spec: dict
    ) -> dict:
        try:
            async with asyncio.timeout(APPROVAL_SECONDS):
                while True:
                    token = secrets.token_hex(6)
                    draft = PendingSpec(
                        user_id, chat_id, spec, asyncio.get_running_loop().create_future()
                    )
                    self.pending[token] = draft
                    try:
                        text = render_spec(token, job_id, name, original, spec)
                        await self.store.retry_write(partial(self.store.notify, chat_id, text))
                        edited = await draft.decision
                    finally:
                        self.pending.pop(token, None)
                    if edited is None:
                        return spec
                    spec = edited
        except TimeoutError as exc:
            raise BotError("Час погодження ТЗ вичерпано. Розробку зупинено.") from exc

    def respond(self, command: str, text: str, user_id: int, chat_id: int) -> str:
        parts = text.split(maxsplit=3)
        draft = self.pending.get(parts[1]) if len(parts) >= 2 else None
        if (
            not draft
            or draft.decision.done()
            or draft.user_id != user_id
            or draft.chat_id != chat_id
        ):
            raise BotError("Ця редакція ТЗ недоступна або вже неактуальна.")
        if command == "/approve":
            if len(parts) != 2:
                raise BotError("/approve КОД")
            draft.decision.set_result(None)
            return "ТЗ погоджено. Продовжую розробку."
        if command != "/edit_spec" or len(parts) != 4 or parts[2] not in SECTIONS:
            raise BotError("/edit_spec КОД НОМЕР_РОЗДІЛУ НОВИЙ_ТЕКСТ")
        field, _ = SECTIONS[parts[2]]
        if field == "tool_contract":
            if field not in draft.spec:
                raise BotError("Це ТЗ не містить контракту інструмента.")
            try:
                contract = json.loads(parts[3])
                validate_tool_contract(contract)
            except (ValueError, TypeError) as exc:
                raise BotError("Контракт має бути коректним JSON-об’єктом.") from exc
            draft.decision.set_result({**draft.spec, field: contract})
            return "Контракт оновлено. Перевірте нову редакцію ТЗ."
        lines = [line.strip() for line in parts[3].splitlines() if line.strip()]
        updated = {**draft.spec, field: parts[3].strip() if field == "objective" else lines}
        field_schema = SPEC_SCHEMA["properties"][field]
        if not jsonschema.Draft202012Validator(field_schema).is_valid(updated[field]):
            raise BotError("Мета — до 2000 символів. Список — 1–20 рядків до 1000 символів кожен.")
        draft.decision.set_result(updated)
        return "Зміни внесено. Перевірте нову редакцію ТЗ."


def render_spec(token: str, job_id: int, name: str, original: str, spec: dict) -> str:
    sections = [f"ТЗ · {name} · задача {job_id}", f"Ваше повідомлення\n{original}"]
    for number, (key, label) in SECTIONS.items():
        if key == "tool_contract" and key not in spec:
            continue
        value = spec[key]
        if key == "tool_contract":
            body = json.dumps(value, ensure_ascii=False, indent=2)
        else:
            body = value if isinstance(value, str) else "\n".join(f"• {line}" for line in value)
        sections.append(f"{number}. {label}\n{body}")
    sections.append(
        "Developer чекає на погодження. На розгляд разом із правками є 15 хвилин.\n"
        f"Погодити: /approve {token}\n"
        "Замінити розділ (кожен пункт з нового рядка), наприклад:\n"
        f"/edit_spec {token} 2 Нові вимоги\n"
        f"Скасувати: /cancel {job_id}"
    )
    return "\n\n".join(sections)
