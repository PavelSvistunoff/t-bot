import asyncio
import json
import logging
import sqlite3
from functools import partial
from time import monotonic, time

from telegram import Bot, InputFile, Message, Update
from telegram.error import (
    BadRequest,
    ChatMigrated,
    Forbidden,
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
from t_bot.host_admin import HOST_COMMANDS, HostAdmin
from t_bot.incoming_documents import SAVE_DOCUMENT, IncomingDocuments
from t_bot.jobs import Jobs
from t_bot.ollama import Ollama
from t_bot.screenshot import ScreenCapture, ScreenImage
from t_bot.store import Store, is_sqlite_locked
from t_bot.tool_names import BASIC_TOOL_DESCRIPTIONS

logger = logging.getLogger(__name__)

# These commands may await Ollama, disk/report reads, or Telegram media delivery.
_SLOW_COMMANDS = {"/models", "/model", "/extension", "/screenshot", "/build", "/builds"}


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


_SHORTCUT_PHRASES = {
    "допомога": "/help",
    "help": "/help",
    "котра година": "/time",
    "скока время": "/time",
    "що зараз на екрані": "/screenshot",
    "що на екрані": "/screenshot",
}


def _first_word(text: str) -> str:
    words = text.split(maxsplit=1)
    return words[0] if words else ""


def _command_addressee(text: str) -> str:
    if not text.startswith("/"):
        return ""
    return _first_word(text).partition("@")[2]


def _shortcut_command(text: str) -> str | None:
    normalized = normalize_request(text)
    if phrase_command := _SHORTCUT_PHRASES.get(normalized):
        return phrase_command

    # Help uses the literal first token. Time and screenshot also accept surrounding punctuation.
    raw_command = _first_word(text).partition("@")[0].casefold()
    if raw_command in {"/help", "/start"}:
        return "/help"
    normalized_command = _first_word(normalized).partition("@")[0]
    return normalized_command if normalized_command in {"/time", "/screenshot"} else None


def is_screenshot_request(text: str) -> bool:
    return _shortcut_command(text) == "/screenshot"


def is_time_request(text: str) -> bool:
    return _shortcut_command(text) == "/time"


def is_help_request(text: str) -> bool:
    return _shortcut_command(text) == "/help"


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
        self.host = HostAdmin(settings, store)
        self.incoming_documents = IncomingDocuments(settings, store)
        self.application = (
            Application.builder()
            .token(
                settings.telegram_bot_token.get_secret_value(),
            )
            .build()
        )
        self.application.add_handler(
            MessageHandler(filters.UpdateType.MESSAGE & filters.TEXT, self.receive)
        )
        self.application.add_handler(
            MessageHandler(filters.UpdateType.MESSAGE & filters.Document.ALL, self.receive_document)
        )
        self.application.add_error_handler(self.on_error)
        self.sender: asyncio.Task | None = None
        self._command_lanes: dict[str, tuple[int, asyncio.Task[None]]] = {}
        self._accepting_slow_commands = True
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
        await self.store.audit_async(user_id, "attachment.send", str(chat_id))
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
        await self.store.audit_async(user_id, "attachment.sent", str(chat_id))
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
            await self.store.audit_async(user_id, "screenshot.capture", str(chat_id))
            image = await self.screen_capture.capture()
            try:
                message, delivery = await self._send_screen_image(image, chat_id)
            except TelegramError as exc:
                raise BotError(
                    "Не вдалося підтвердити надсилання скріншота. Перевірте чат і з’єднання; "
                    "запит автоматично не повторюється."
                ) from exc
            await self.store.audit_async(user_id, "screenshot.sent", str(chat_id))
            return {
                "status": "sent",
                "chat_id": chat_id,
                "message_id": message.message_id,
                "delivery": delivery,
                "width": image.width,
                "height": image.height,
            }

    async def receive_document(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        user, chat, message = update.effective_user, update.effective_chat, update.effective_message
        if not user or not chat or not message or not message.document:
            return
        try:
            await self.incoming_documents.offer(
                update.update_id, user.id, chat.id, message.document
            )
        except BotError as exc:
            # Do not echo any file metadata into an unauthorized chat.
            await send_text(context.bot, chat.id, str(exc))
        except sqlite3.OperationalError as exc:
            if not is_sqlite_locked(exc):
                raise
            await send_text(context.bot, chat.id, "Сховище зайняте. Надішліть документ пізніше.")

    async def receive(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        """Keep the ordered Telegram intake free while one slow command runs."""
        if not update.effective_user or not update.effective_chat or not update.effective_message:
            return
        user_id = update.effective_user.id
        text = (update.effective_message.text or "").lstrip()
        addressee = _command_addressee(text)
        if addressee and addressee.casefold() != context.bot.username.casefold():
            return
        command = _shortcut_command(text) or _first_word(text).partition("@")[0].casefold()
        if command in HOST_COMMANDS and self.host.allowed(user_id, update.effective_chat.id):
            await self._defer_command("host", update, context)
        elif command == SAVE_DOCUMENT and self.settings.is_private_operator(
            user_id, update.effective_chat.id
        ):
            await self._defer_command("upload", update, context)
        elif command in _SLOW_COMMANDS and self.settings.allows(user_id):
            await self._defer_command("general", update, context)
        else:
            await self.handle(update, context)

    async def _defer_command(
        self, lane: str, update: Update, context: ContextTypes.DEFAULT_TYPE
    ) -> None:
        previous = self._command_lanes.get(lane)
        running = previous is not None and not previous[1].done()
        if (running and previous and previous[0] == update.update_id) or self.store.has_update(
            update.update_id
        ):
            return
        if not self._accepting_slow_commands or running:
            if chat := update.effective_chat:
                await self._notify_slow_command_busy(chat.id, context.bot)
            return
        task = self.application.create_task(
            self._execute_slow_command(update, context),
            update=update,
            name=f"telegram-{lane}-command",
        )
        self._command_lanes[lane] = (update.update_id, task)

    async def _execute_slow_command(
        self, update: Update, context: ContextTypes.DEFAULT_TYPE
    ) -> None:
        try:
            await self.handle(update, context)
        except asyncio.CancelledError:
            if chat := update.effective_chat:
                try:
                    await self.store.retry_write(
                        lambda: self.store.notify(
                            chat.id,
                            "Команду перервано. Вона могла вже змінити стан або надіслати файл; "
                            "перевірте результат перед повтором.",
                        )
                    )
                except sqlite3.Error as exc:
                    logger.warning(
                        "telegram.control_interruption_notice_failed",
                        extra={"error_type": type(exc).__name__},
                    )
            raise

    async def _notify_slow_command_busy(self, chat_id: int, bot: Bot) -> None:
        message = "Бот зайнятий іншою командою або завершує роботу. Цю команду не розпочато."
        try:
            await self.store.retry_write(lambda: self.store.notify(chat_id, message))
        except sqlite3.OperationalError as exc:
            if not is_sqlite_locked(exc):
                raise
            await send_text(bot, chat_id, message)

    async def _stop_slow_command(self) -> None:
        self._accepting_slow_commands = False
        tasks = [task for _, task in self._command_lanes.values()]
        self._command_lanes.clear()
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

    async def handle(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not update.effective_user or not update.effective_chat or not update.effective_message:
            return
        user_id, chat_id = update.effective_user.id, update.effective_chat.id
        text = update.effective_message.text or ""
        command_text = text.lstrip()
        addressee = _command_addressee(command_text)
        if addressee and addressee.casefold() != context.bot.username.casefold():
            return

        try:
            await self._dispatch_text(
                update.update_id, user_id, chat_id, text, command_text, context.bot
            )
        except sqlite3.OperationalError as exc:
            if not is_sqlite_locked(exc):
                raise
            await send_text(
                context.bot,
                chat_id,
                "Сховище тимчасово зайняте. Не вдалося підтвердити результат; "
                "перевірте /status перед повторною спробою.",
            )

    async def _dispatch_text(
        self, update_id: int, user_id: int, chat_id: int, text: str, command_text: str, bot: Bot
    ) -> None:
        try:
            self.settings.authorize(user_id)
            shortcut = _shortcut_command(text)
            if shortcut is None and not command_text.startswith("/"):
                await self.store.retry_write(
                    lambda: self.jobs.submit(update_id, user_id, chat_id, text)
                )
                return

            if not await self.store.retry_write(lambda: self.store.claim_update(update_id)):
                return
            if shortcut == "/screenshot":
                await self.send_screenshot(user_id, chat_id)
                return
            response = await self.command(shortcut or command_text, user_id, chat_id)
            await self.store.retry_write(lambda: self.store.notify(chat_id, response))
        except (BotError, ValueError) as exc:
            message = str(exc) if isinstance(exc, BotError) else "Некоректні аргументи. /help"
            if self.settings.allows(user_id):
                await self.store.retry_write(lambda: self.store.notify(chat_id, message))
            else:
                await send_text(bot, chat_id, "Доступ заборонено.")

    async def command(self, text: str, user_id: int, chat_id: int) -> str:
        self.settings.authorize(user_id)
        parts = text.split()
        command = parts[0].split("@")[0].lower()
        args = parts[1:]
        if command in HOST_COMMANDS:
            return await self.host.dispatch(command, args, user_id, chat_id)
        if command == SAVE_DOCUMENT:
            return await self.incoming_documents.confirm(
                args, user_id, chat_id, self.application.bot
            )
        return await self._standard_command(command, args, user_id, chat_id)

    async def _standard_command(
        self, command: str, args: list[str], user_id: int, chat_id: int
    ) -> str:
        match command:
            case "/start" | "/help":
                await self.store.retry_write(lambda: self.store.audit(user_id, "help.read", ""))
                return render_help(record.manifest for record in self.extensions.records())
            case "/time":
                await self.store.retry_write(
                    lambda: self.store.audit(user_id, "clock.read", self.settings.bot_timezone)
                )
                return format_datetime(current_datetime(self.settings.bot_timezone))
            case "/status":
                return self._status(user_id, chat_id)
            case "/builds":
                return await self._list_build_reports(user_id)
            case "/build":
                return await self._read_build_report(args, user_id, chat_id)
            case "/models":
                return "\n".join(await self.ollama.models()) or "Моделей немає."
            case "/model":
                return await self._model_command(args, user_id)
            case "/agents" | "/tools" | "/extensions" | "/source" | "/extension":
                return await self._extension_command(command, args, user_id)
            case "/cancel" | "/new" | "/restart":
                return await self.store.retry_write(
                    lambda: self._control_command(command, args, user_id, chat_id)
                )
            case _:
                return "Невідома команда. /help"

    async def _extension_command(self, command: str, args: list[str], user_id: int) -> str:
        if command == "/source":
            return self._read_extension_source(args)
        if command == "/extension":
            return await self._manage_extension(args, user_id)
        return self._list_extensions(command)

    def _control_command(self, command: str, args: list[str], user_id: int, chat_id: int) -> str:
        if command == "/cancel":
            if len(args) != 1:
                raise BotError("/cancel TASK_ID")
            return self.jobs.cancel(int(args[0]), user_id, chat_id)
        if command == "/new":
            return self._start_new_session(user_id, chat_id)
        return self.restart.request(user_id, chat_id, "Telegram /restart")

    async def _list_build_reports(self, user_id: int) -> str:
        reports = await asyncio.to_thread(self.extensions.team.reports, user_id)
        return json.dumps(reports, ensure_ascii=False, indent=2) if reports else "Конвеєрів немає."

    async def _read_build_report(self, args: list[str], user_id: int, chat_id: int) -> str:
        if len(args) != 1:
            raise BotError("/build BUILD_ID")
        report = await asyncio.to_thread(self.extensions.team.report, args[0], user_id)
        data = await asyncio.to_thread(
            lambda: json.dumps(report, ensure_ascii=False, indent=2).encode("utf-8")
        )
        summary = (
            f"Конвеєр {report['id']} · {report['extension_id']}\n"
            f"Статус {report['status']} · етап {report['stage']}\n"
            f"Викликів моделі {report.get('calls', 0)}"
        )
        if report.get("error"):
            summary += "\n" + str(report["error"])[:500]
        if len(data) > self.settings.attachment_max_bytes:
            return summary + "\nЗвіт перевищує ліміт вкладення. Файл збережено у team_runs."
        try:
            await self.send_file(user_id, chat_id, "report.json", data)
        except BotError as exc:
            return summary + "\n" + str(exc)
        return summary

    def _read_extension_source(self, args: list[str]) -> str:
        if len(args) not in {1, 2}:
            raise BotError("/source ID [VERSION]")
        extension_id = args[0]
        version = int(args[1]) if len(args) == 2 else None
        record = self.extensions.get(extension_id, version)
        directory = self.extensions.directory(record.manifest)
        source = self.extensions.verified_source(record, directory).decode("utf-8")
        return record.manifest.model_dump_json(indent=2) + "\n\n" + source

    async def _manage_extension(self, args: list[str], user_id: int) -> str:
        if len(args) not in {2, 3}:
            raise BotError("/extension enable|disable|delete|rollback ID [VERSION]")
        action, extension_id = args[:2]
        version = int(args[2]) if len(args) == 3 else None
        return await self.extensions.manage(extension_id, action, user_id, version)

    async def _model_command(self, args: list[str], user_id: int) -> str:
        if not args:
            return "Поточна модель: " + self.store.get("model:root", self.settings.default_model)
        model, agent_id = args[0], args[1] if len(args) > 1 else "root"
        await self.ollama.require_model(model)
        if agent_id != "root" and self.extensions.get(agent_id).manifest.kind == "tool":
            raise BotError("Інструмент не має моделі.")
        await self.store.change_model(user_id, agent_id, model)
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

    def _status(self, user_id: int, chat_id: int) -> str:
        model = self.store.get("model:root", self.settings.default_model)
        return (
            f"Модель: {model} (доступність: /models)\n"
            f"Черга: {self.jobs.queue.qsize()}\n"
            + json.dumps(self.store.jobs(user_id, chat_id), ensure_ascii=False, indent=2)
        )

    async def on_error(self, update: object, context: ContextTypes.DEFAULT_TYPE) -> None:
        logger.error("telegram.handler_failed", extra={"error_type": type(context.error).__name__})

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
        blocked: set[int] = set()
        for message in self.store.ready_messages(time()):
            if message["chat_id"] in blocked:
                continue
            parts = chunks(message["text"])
            try:
                for index in range(message["next_part"], len(parts)):
                    await self.application.bot.send_message(
                        chat_id=message["chat_id"], text=parts[index]
                    )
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
        await self._stop_slow_command()
        if self.application.updater and self.application.updater.running:
            await self.application.updater.stop()
        if self.application.running:
            await self.application.stop()

    async def close(self) -> None:
        await self._stop_slow_command()
        self.sending = False
        if self.sender:
            self.sender.cancel()
            await asyncio.gather(self.sender, return_exceptions=True)
        try:
            if self.initialized:
                async with asyncio.timeout(5):
                    # Give an already-confirmed chunk one last chance to save, even in backoff.
                    await self._persist_outbox_receipt()
                    await self.flush()
        except TimeoutError:
            pass  # Undelivered messages remain durable for next startup.
        except sqlite3.Error as exc:
            self._log_outbox_storage_error(exc)
        finally:
            await self.application.shutdown()
