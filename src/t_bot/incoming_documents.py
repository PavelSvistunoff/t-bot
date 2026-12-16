"""Receive operator-approved Telegram documents without executing their contents."""

import asyncio
import secrets
import sys
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from time import monotonic

import httpx
from telegram import Bot, Document
from telegram.error import TelegramError

from t_bot.basic_tools import run_sync_operation
from t_bot.config import Settings
from t_bot.errors import BotError
from t_bot.filesystem import FileSystem
from t_bot.store import Store

DOCUMENT_MAX_BYTES = 20_000_000
CONFIRM_SECONDS = 300
SAVE_DOCUMENT = "/savefile"


def safe_filename(value: str | None) -> str:
    name = unicodedata.normalize("NFC", value or "").strip()
    if (
        not name
        or name.startswith(".")
        or any(character in '/\\<>:"|?*' for character in name)
        or any(unicodedata.category(character).startswith("C") for character in name)
        or len(name.encode("utf-8")) > 180
    ):
        raise BotError("Непідтримуване ім’я документа. Перейменуйте файл і надішліть знову.")
    return name


@dataclass(frozen=True)
class PendingDocument:
    file_id: str
    name: str
    size: int
    code: str
    expires_at: float

    @property
    def path(self) -> str:
        return f"incoming/{self.name}"


async def download_document(bot: Bot, pending: PendingDocument) -> bytearray:
    try:
        async with asyncio.timeout(60):
            remote = await bot.get_file(pending.file_id, read_timeout=15, connect_timeout=10)
            url = httpx.URL(remote.file_path or "")
            if (
                url.scheme != "https"
                or url.host != "api.telegram.org"
                or url.port is not None
                or url.userinfo
                or url.query
                or url.fragment
                or not url.path.startswith(f"/file/bot{bot.token}/")
                or remote.file_size not in (None, pending.size)
            ):
                raise BotError("Telegram повернув несподівані метадані документа.")
            return await read_document_body(url, pending.size)
    except (TelegramError, httpx.HTTPError, httpx.InvalidURL, TimeoutError) as exc:
        # HTTP and Telegram exceptions may contain the URL with the bot token.
        raise BotError(
            "Не вдалося завантажити документ із Telegram. Надішліть його знову."
        ) from exc


async def read_document_body(url: httpx.URL, expected_size: int) -> bytearray:
    data = bytearray()
    async with httpx.AsyncClient(
        trust_env=False, follow_redirects=False, headers={"Accept-Encoding": "identity"}
    ) as client:
        async with client.stream("GET", url) as response:
            response.raise_for_status()
            if response.headers.get("content-encoding", "identity").strip().lower() != "identity":
                raise BotError("Неочікуване кодування документа.")
            async for chunk in response.aiter_raw():
                if len(data) + len(chunk) > expected_size:
                    raise BotError("Розмір документа не збігся з підтвердженим.")
                data.extend(chunk)
    if len(data) != expected_size:
        raise BotError("Розмір документа не збігся з підтвердженим.")
    return data


class IncomingDocuments:
    def __init__(self, settings: Settings, store: Store):
        self.settings = settings
        self.store = store
        self.pending: dict[int, PendingDocument] = {}
        # May be configured independently: incoming must not overlap with any application state.
        protected = (
            settings.data_dir,
            settings.extensions_dir,
            settings.sqlite_database_dir,
            Path(sys.prefix),
            Path(sys.base_prefix),
            Path(__file__).parent,
        )
        self.filesystem = FileSystem(
            settings.filesystem_root,
            settings.filesystem_max_file_bytes,
            tuple(path for path in protected if path is not None),
        )

    @property
    def max_bytes(self) -> int:
        return min(DOCUMENT_MAX_BYTES, self.settings.attachment_max_bytes)

    def authorize(self, user_id: int, chat_id: int) -> None:
        if not self.settings.is_private_operator(user_id, chat_id):
            raise BotError("Файли приймаються лише від явних операторів у приватному чаті.")

    async def offer(self, update_id: int, user_id: int, chat_id: int, document: Document) -> None:
        self.authorize(user_id, chat_id)
        try:
            pending = self.prepare(document)
        except BotError as exc:
            message = str(exc)
            await self.store.retry_write(lambda: self._record_offer(update_id, chat_id, message))
            return
        message = (
            f"Документ: {pending.name} ({pending.size} байтів).\n"
            f"Зберегти в {pending.path}? Підтвердіть за 5 хв: {SAVE_DOCUMENT} {pending.code}"
        )
        if await self.store.retry_write(lambda: self._record_offer(update_id, chat_id, message)):
            self.prune_expired()
            self.pending[user_id] = pending

    def _record_offer(self, update_id: int, chat_id: int, message: str) -> bool:
        with self.store.transaction():
            if not self.store.claim_update(update_id):
                return False
            self.store.notify(chat_id, message)
            return True

    def prepare(self, document: Document) -> PendingDocument:
        size = document.file_size
        if size is None or not 1 <= size <= self.max_bytes:
            raise BotError(
                f"Потрібен документ із відомим розміром від 1 до {self.max_bytes} байтів."
            )
        return PendingDocument(
            document.file_id,
            safe_filename(document.file_name),
            size,
            secrets.token_hex(8),
            monotonic() + CONFIRM_SECONDS,
        )

    def prune_expired(self) -> None:
        now = monotonic()
        self.pending = {
            user_id: item for user_id, item in self.pending.items() if item.expires_at > now
        }

    async def confirm(self, args: list[str], user_id: int, chat_id: int, bot: Bot) -> str:
        self.authorize(user_id, chat_id)
        self.prune_expired()
        if len(args) != 1:
            raise BotError(f"{SAVE_DOCUMENT} КОД")
        pending = self.pending.get(user_id)
        if (
            pending is None
            or not args[0].isascii()
            or not secrets.compare_digest(pending.code, args[0])
        ):
            raise BotError("Код неправильний або прострочений. Надішліть документ знову.")
        del self.pending[user_id]
        data = await download_document(bot, pending)
        await self.store.retry_write(
            lambda: self.store.audit(user_id, "attachment.save_requested", f"{pending.size} bytes")
        )
        try:
            await run_sync_operation(
                self.filesystem.create_attachment, pending.path, data, self.max_bytes
            )
        except FileExistsError:
            raise BotError("Файл із таким ім’ям уже є. Його не перезаписано.") from None
        except OSError as exc:
            raise BotError("Не вдалося підтвердити запис файла. Перевірте робочу папку.") from exc
        return f"Збережено: {pending.path} ({pending.size} байтів)."
