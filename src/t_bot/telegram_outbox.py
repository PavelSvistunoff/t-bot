"""Durable delivery of Telegram replies with per-chat retry scheduling."""

import asyncio
import logging
import sqlite3
from collections.abc import Awaitable, Callable
from functools import partial
from time import monotonic, time

from telegram.error import BadRequest, ChatMigrated, Forbidden, RetryAfter, TelegramError

from t_bot.store import Store

logger = logging.getLogger(__name__)


def chunks(text: str, limit: int = 3500) -> list[str]:
    if limit < 2:
        raise ValueError("Telegram chunk limit must be at least two UTF-16 code units")
    result: list[str] = []
    start = size = 0
    for index, character in enumerate(text):
        width = 2 if ord(character) > 0xFFFF else 1
        if size + width > limit:
            result.append(text[start:index])
            start, size = index, 0
        size += width
    if start < len(text):
        result.append(text[start:])
    return result or ["(порожня відповідь)"]


class TelegramOutbox:
    def __init__(self, store: Store, send: Callable[..., Awaitable[object]]) -> None:
        self.store = store
        self.send = send
        self._outbox_resume_at = 0.0
        self._outbox_backoff = 0.0
        self._outbox_receipt: tuple[int, int, bool] | None = None

    def defer_outbox(self) -> None:
        self._outbox_backoff = min(30.0, max(1.0, self._outbox_backoff * 2))
        self._outbox_resume_at = monotonic() + self._outbox_backoff

    async def _persist_outbox_receipt(self) -> None:
        if self._outbox_receipt is not None:
            message_id, next_part, complete = self._outbox_receipt
            await self.store.retry_write(
                lambda: self.store.record_outbox_progress(message_id, next_part, complete=complete)
            )
            self._outbox_receipt = None
            self._outbox_backoff = 0.0

    def _log_outbox_storage_error(self, error: sqlite3.Error) -> None:
        receipt = self._outbox_receipt
        logger.error(
            "telegram.outbox_storage_failed",
            extra={
                "outbox_id": receipt[0] if receipt else None,
                "error_type": type(error).__name__,
            },
        )

    async def flush(self) -> None:
        if monotonic() < self._outbox_resume_at:
            return
        # The API may have accepted a chunk even if SQLite could not save its cursor.
        # Retry that write before sending more text in this process.
        await self._persist_outbox_receipt()
        await self.store.retry_confirmed_audits()
        blocked: set[int] = set()
        for message in self.store.ready_messages(time()):
            if message["chat_id"] in blocked:
                continue
            parts = chunks(message["text"])
            try:
                for index in range(message["next_part"], len(parts)):
                    await self.send(chat_id=message["chat_id"], text=parts[index])
                    self._outbox_receipt = (message["id"], index + 1, index + 1 == len(parts))
                    await self._persist_outbox_receipt()
                    message["retry_count"] = 0
            except RetryAfter as exc:
                seconds = exc.retry_after
                delay = seconds.total_seconds() if hasattr(seconds, "total_seconds") else seconds
                self._outbox_resume_at = monotonic() + float(delay)
                return
            except (BadRequest, Forbidden, ChatMigrated) as exc:
                # BadRequest inherits NetworkError but is a definite rejection, not transport loss.
                error_type = type(exc).__name__
                await self.store.retry_write(
                    partial(self.store.mark_outbox_failed, message["id"], error_type)
                )
                logger.warning(
                    "telegram.message_undeliverable",
                    extra={"outbox_id": message["id"], "error_type": error_type},
                )
            except TelegramError as exc:
                delay = min(30, 2 ** min(5, message["retry_count"]))
                await self.store.retry_write(
                    partial(self.store.delay_message, message["id"], time() + delay)
                )
                blocked.add(message["chat_id"])
                logger.warning("telegram.delivery_failed", extra={"error_type": type(exc).__name__})

    async def deliver(self) -> None:
        while True:
            try:
                await self.flush()
            except sqlite3.Error as exc:
                self.defer_outbox()
                self._log_outbox_storage_error(exc)
            await asyncio.sleep(0.5)

    async def drain(self) -> None:
        try:
            async with asyncio.timeout(5):
                # Give an already-confirmed chunk one last chance to save, even in backoff.
                await self._persist_outbox_receipt()
                await self.store.retry_confirmed_audits()
                await self.flush()
        except TimeoutError:
            pass  # Undelivered messages remain durable for next startup.
        except sqlite3.Error as exc:
            self._log_outbox_storage_error(exc)
