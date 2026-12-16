import asyncio
import json
import logging
import sqlite3
from time import monotonic

from telegram import Bot, InputFile, Message, Update
from telegram.error import (
    BadRequest,
    ChatMigrated,
    Forbidden,
    NetworkError,
    RetryAfter,
    TelegramError,
)
from telegram.ext import Application, ContextTypes, MessageHandler, filters

from t_bot.config import Settings
from t_bot.control import RestartControl
from t_bot.current_time import current_datetime, format_datetime
from t_bot.errors import BotError
from t_bot.extensions import Extensions
from t_bot.help_guide import render_help
from t_bot.jobs import Jobs
from t_bot.ollama import Ollama
from t_bot.screenshot import ScreenCapture, ScreenImage
from t_bot.store import Store
from t_bot.tool_names import BASIC_TOOL_DESCRIPTIONS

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


async def send_text(bot: Bot, chat_id: int, text: str) -> None:
    for part in chunks(text):
        await bot.send_message(chat_id=chat_id, text=part)


def normalize_request(text: str) -> str:
    return " ".join(text.casefold().split()).strip(' ?!.,…«»"“”')


def is_screenshot_request(text: str) -> bool:
    normalized = normalize_request(text)
    if normalized in {"що зараз на екрані", "що на екрані"}:
        return True
    return bool(normalized) and normalized.split()[0].split("@")[0] == "/screenshot"


def is_time_request(text: str) -> bool:
    normalized = normalize_request(text)
    if normalized in {"котра година", "скока время"}:
        return True
    return bool(normalized) and normalized.split()[0].split("@")[0] == "/time"


def is_help_request(text: str) -> bool:
    if normalize_request(text) in {"допомога", "help"}:
        return True
    words = text.split(maxsplit=1)
    return bool(words) and words[0].partition("@")[0].casefold() in {"/help", "/start"}


class TelegramAdapter:
    def __init__(
        self,
        settings: Settings,
        store: Store,
        ollama: Ollama,
        extensions: Extensions,
        jobs: Jobs,
        restart: RestartControl,
    ):
        self.settings = settings
        self.store = store
        self.ollama = ollama
        self.extensions = extensions
        self.jobs = jobs
        self.restart = restart
        self.application = (
            Application.builder()
            .token(
                settings.telegram_bot_token.get_secret_value(),
            )
            .build()
        )
        self.application.add_handler(
            MessageHandler(filters.UpdateType.MESSAGE & filters.TEXT, self.handle)
        )
        self.application.add_error_handler(self.on_error)
        self.sender: asyncio.Task | None = None
        self.initialized = False
        self.sending = True
        self._outbox_resume_at = 0.0
        self._outbox_backoff = 0.0
        self._outbox_receipt: tuple[int, int, bool] | None = None
        self.screen_capture = ScreenCapture(
            settings.screenshot_timeout_seconds,
            settings.screenshot_max_bytes,
        )
        self.screenshot_lock = asyncio.Lock()

    async def send_file(self, user_id: int, chat_id: int, filename: str, data: bytes) -> dict:
        """Upload already validated bytes; never let Telegram interpret a local path or URL."""
        self.settings.authorize(user_id)
        if not data or len(data) > self.settings.attachment_max_bytes:
            raise BotError("Розмір вкладення має бути від 1 до ATTACHMENT_MAX_BYTES байтів.")
        self.store.audit(user_id, "attachment.send", str(chat_id))
        try:
            message = await self.application.bot.send_document(
                chat_id=chat_id,
                document=InputFile(data, filename=filename),
                write_timeout=120,
                read_timeout=30,
            )
        except TelegramError as exc:
            raise BotError(
                "Не вдалося підтвердити надсилання файлу. Перевірте чат і з’єднання; "
                "запит автоматично не повторюється."
            ) from exc
        self.store.audit(user_id, "attachment.sent", str(chat_id))
        return {
            "status": "sent",
            "chat_id": chat_id,
            "message_id": message.message_id,
            "filename": filename,
            "size_bytes": len(data),
            "delivery": "document",
        }

    async def _send_screen_image(self, image: ScreenImage, chat_id: int) -> tuple[Message, str]:
        bot = self.application.bot
        if image.fits_telegram_photo:
            try:
                message = await bot.send_photo(
                    chat_id=chat_id,
                    photo=InputFile(image.data, filename="screen.png"),
                    caption="Що зараз на екрані",
                    write_timeout=30,
                    read_timeout=30,
                )
                return message, "photo"
            except BadRequest as exc:
                # Retry as a file only for definite image rejection, not unknown delivery failures.
                if not any(word in str(exc).casefold() for word in ("photo", "image", "dimension")):
                    raise
        message = await bot.send_document(
            chat_id=chat_id,
            document=InputFile(image.data, filename="screen.png"),
            caption="Скріншот екрана",
            write_timeout=30,
            read_timeout=30,
        )
        return message, "document"

    async def send_screenshot(self, user_id: int, chat_id: int) -> dict:
        self.settings.authorize(user_id)
        async with self.screenshot_lock:
            self.store.audit(user_id, "screenshot.capture", str(chat_id))
            image = await self.screen_capture.capture()
            try:
                message, delivery = await self._send_screen_image(image, chat_id)
            except TelegramError as exc:
                raise BotError(
                    "Не вдалося підтвердити надсилання скріншота. Перевірте чат і з’єднання; "
                    "запит автоматично не повторюється."
                ) from exc
            self.store.audit(user_id, "screenshot.sent", str(chat_id))
            return {
                "status": "sent",
                "chat_id": chat_id,
                "message_id": message.message_id,
                "delivery": delivery,
                "width": image.width,
                "height": image.height,
            }

    async def handle(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not update.effective_user or not update.effective_chat or not update.effective_message:
            return
        user_id, chat_id = update.effective_user.id, update.effective_chat.id
        text = update.effective_message.text or ""
        command_text = text.lstrip()
        if command_text.startswith("/"):
            target = command_text.split(maxsplit=1)[0].partition("@")[2]
            if target and target.casefold() != context.bot.username.casefold():
                return
        try:
            self.settings.authorize(user_id)
            screen_request = is_screenshot_request(text)
            time_request = is_time_request(text)
            help_request = is_help_request(text)
            if screen_request or time_request or help_request:
                if self.store.claim_update(update.update_id):
                    if help_request:
                        self.store.notify(chat_id, await self.command("/help", user_id, chat_id))
                    elif time_request:
                        self.store.notify(chat_id, await self.command("/time", user_id, chat_id))
                    else:
                        await self.send_screenshot(user_id, chat_id)
                return
            if not command_text.startswith("/"):
                self.jobs.submit(update.update_id, user_id, chat_id, text)
                return
            if not self.store.claim_update(update.update_id):
                return
            response = await self.command(command_text, user_id, chat_id)
            self.store.notify(chat_id, response)
        except (BotError, ValueError) as exc:
            message = str(exc) if isinstance(exc, BotError) else "Некоректні аргументи. /help"
            if self.settings.allows(user_id):
                self.store.notify(chat_id, message)
            else:
                await send_text(context.bot, chat_id, "Доступ заборонено.")

    async def command(self, text: str, user_id: int, chat_id: int) -> str:
        self.settings.authorize(user_id)
        parts = text.split()
        command = parts[0].split("@")[0].lower()
        args = parts[1:]
        if command in {"/start", "/help"}:
            self.store.audit(user_id, "help.read", "")
            return render_help(record.manifest for record in self.extensions.records())
        if command == "/builds":
            reports = await asyncio.to_thread(self.extensions.team.reports, user_id)
            return (
                json.dumps(reports, ensure_ascii=False, indent=2) if reports else "Конвеєрів немає."
            )
        if command == "/build":
            if len(args) != 1:
                raise BotError("/build BUILD_ID")
            report = await asyncio.to_thread(self.extensions.team.report, args[0], user_id)
            return json.dumps(report, ensure_ascii=False, indent=2)
        if command == "/time":
            self.store.audit(user_id, "clock.read", self.settings.bot_timezone)
            return format_datetime(current_datetime(self.settings.bot_timezone))
        if command == "/models":
            return "\n".join(await self.ollama.models()) or "Моделей немає."
        if command == "/model":
            return await self._model_command(args, user_id)
        if command in {"/agents", "/tools", "/extensions"}:
            return self._list_extensions(command)
        if command == "/source":
            if len(args) not in {1, 2}:
                raise BotError("/source ID [VERSION]")
            record = self.extensions.get(args[0], int(args[1]) if len(args) == 2 else None)
            source = self.extensions.verified_source(
                record, self.extensions.directory(record.manifest)
            ).decode("utf-8")
            return record.manifest.model_dump_json(indent=2) + "\n\n" + source
        if command == "/extension":
            if len(args) not in {2, 3}:
                raise BotError("/extension enable|disable|delete|rollback ID [VERSION]")
            return await self.extensions.manage(
                args[1],
                args[0],  # type: ignore[arg-type]
                user_id,
                int(args[2]) if len(args) > 2 else None,
            )
        if command == "/cancel":
            if len(args) != 1:
                raise BotError("/cancel TASK_ID")
            return self.jobs.cancel(int(args[0]), user_id, chat_id)
        if command == "/new":
            return self._start_new_session(user_id, chat_id)
        if command == "/restart":
            return self.restart.request(user_id, chat_id, "Telegram /restart")
        if command == "/status":
            return await self._status(user_id, chat_id)
        return "Невідома команда. /help"

    async def _model_command(self, args: list[str], user_id: int) -> str:
        if not args:
            return "Поточна модель: " + self.store.get("model:root", self.settings.default_model)
        model, agent_id = args[0], args[1] if len(args) > 1 else "root"
        await self.ollama.require_model(model)
        if agent_id != "root" and self.extensions.get(agent_id).manifest.kind == "tool":
            raise BotError("Інструмент не має моделі.")
        self.store.set("model:" + agent_id, model)
        self.store.audit(user_id, "model", f"{agent_id}:{model}")
        return f"{agent_id}: {model}; застосовується з наступного повідомлення."

    def _list_extensions(self, command: str) -> str:
        records = self.extensions.records(active_only=command != "/extensions")
        if command == "/tools":
            records = [record for record in records if record.manifest.kind == "tool"]
        elif command == "/agents":
            records = [record for record in records if record.manifest.kind != "tool"]
        listing = (
            "\n".join(
                f"{record.manifest.id} v{record.manifest.version} "
                f"[{'active' if record.active else 'inactive'}] ({record.manifest.kind}, "
                f"parent={record.manifest.parent}): {record.manifest.description}"
                for record in records
            )
            or "Розширень немає. Попросіть агента створити потрібне."
        )
        if command == "/tools":
            builtins = "\n".join(
                f"{name}: {description}" for name, description in BASIC_TOOL_DESCRIPTIONS.items()
            )
            return "Базові інструменти:\n" + builtins + "\n\nРозширення:\n" + listing
        return listing

    def _start_new_session(self, user_id: int, chat_id: int) -> str:
        if self.store.has_pending_jobs(user_id, chat_id):
            raise BotError("Спершу завершіть або скасуйте поточні задачі.")
        key = f"session_generation:{user_id}:{chat_id}"
        self.store.set(key, self.store.get(key, 0) + 1)
        return "Розпочато нову сесію."

    async def _status(self, user_id: int, chat_id: int) -> str:
        try:
            models = await self.ollama.models()
            health = "Ollama: доступна"
        except BotError:
            models, health = [], "Ollama: недоступна"
        model = self.store.get("model:root", self.settings.default_model)
        return (
            f"{health}\nМодель: {model} ({'встановлена' if model in models else 'відсутня'})\n"
            f"Черга: {self.jobs.queue.qsize()}\n"
            + json.dumps(self.store.jobs(user_id, chat_id), ensure_ascii=False, indent=2)
        )

    async def on_error(self, update: object, context: ContextTypes.DEFAULT_TYPE) -> None:
        logger.error("telegram.handler_failed", extra={"error_type": type(context.error).__name__})

    def defer_outbox(self) -> None:
        self._outbox_backoff = min(30.0, max(1.0, self._outbox_backoff * 2))
        self._outbox_resume_at = monotonic() + self._outbox_backoff

    def _persist_outbox_receipt(self) -> None:
        if self._outbox_receipt is not None:
            message_id, next_part, complete = self._outbox_receipt
            self.store.record_outbox_progress(message_id, next_part, complete=complete)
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
        self._persist_outbox_receipt()
        for message in self.store.pending_messages():
            parts = chunks(message["text"])
            try:
                for index in range(message["next_part"], len(parts)):
                    await self.application.bot.send_message(
                        chat_id=message["chat_id"], text=parts[index]
                    )
                    self._outbox_receipt = (message["id"], index + 1, index + 1 == len(parts))
                    self._persist_outbox_receipt()
            except RetryAfter as exc:
                seconds = exc.retry_after
                delay = seconds.total_seconds() if hasattr(seconds, "total_seconds") else seconds
                self._outbox_resume_at = monotonic() + float(delay)
                return
            except (BadRequest, Forbidden, ChatMigrated) as exc:
                # BadRequest inherits NetworkError but is a definite rejection, not transport loss.
                error_type = type(exc).__name__
                self.store.mark_outbox_failed(message["id"], error_type)
                logger.warning(
                    "telegram.message_undeliverable",
                    extra={"outbox_id": message["id"], "error_type": error_type},
                )
            except NetworkError:
                # Only the in-flight part has an uncertain delivery outcome.
                self.defer_outbox()
                return
            except TelegramError as exc:
                self._outbox_resume_at = monotonic() + 5
                logger.warning("telegram.delivery_failed", extra={"error_type": type(exc).__name__})
                return

    async def deliver(self) -> None:
        while self.sending:
            try:
                await self.flush()
            except sqlite3.Error as exc:
                self.defer_outbox()
                self._log_outbox_storage_error(exc)
            await asyncio.sleep(0.5)

    async def start(self) -> None:
        await self.application.initialize()  # getMe verifies the configured token.
        self.initialized = True
        await self.application.start()
        assert self.application.updater is not None
        await self.application.updater.start_polling(drop_pending_updates=False)
        self.sender = asyncio.create_task(self.deliver(), name="telegram-outbox")

    async def stop_polling(self) -> None:
        if self.application.updater and self.application.updater.running:
            await self.application.updater.stop()
        if self.application.running:
            await self.application.stop()

    async def close(self) -> None:
        self.sending = False
        if self.sender:
            self.sender.cancel()
            await asyncio.gather(self.sender, return_exceptions=True)
        try:
            if self.initialized:
                async with asyncio.timeout(5):
                    # Give an already-confirmed chunk one last chance to save, even in backoff.
                    self._persist_outbox_receipt()
                    await self.flush()
        except TimeoutError:
            pass  # Undelivered messages remain durable for next startup.
        except sqlite3.Error as exc:
            self._log_outbox_storage_error(exc)
        finally:
            await self.application.shutdown()
