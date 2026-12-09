import asyncio
import logging
import sqlite3
from collections import deque

from t_bot.config import Settings
from t_bot.errors import BotError
from t_bot.runtime import AgentRuntime
from t_bot.store import Store

logger = logging.getLogger(__name__)


class SessionQueue:
    """Bounded FIFO per conversation; workers never wait on a busy conversation."""

    def __init__(self, maxsize: int):
        self.maxsize = maxsize
        self.pending: deque[tuple[int, tuple[int, int]]] = deque()
        self.active: dict[int, tuple[int, int]] = {}
        self.busy: set[tuple[int, int]] = set()
        self.changed = asyncio.Event()
        self.drained = asyncio.Event()
        self.drained.set()

    def qsize(self) -> int:
        return len(self.pending)

    def empty(self) -> bool:
        return not self.pending

    def full(self) -> bool:
        return self.qsize() >= self.maxsize

    def put_nowait(self, job_id: int, session: tuple[int, int]) -> None:
        if self.full():
            raise asyncio.QueueFull
        self.pending.append((job_id, session))
        self.drained.clear()
        self.changed.set()

    async def get(self) -> int:
        while True:
            for entry in self.pending:
                job_id, session = entry
                if session not in self.busy:
                    self.pending.remove(entry)
                    self.busy.add(session)
                    self.active[job_id] = session
                    return job_id
            self.changed.clear()
            await self.changed.wait()

    def task_done(self, job_id: int) -> None:
        self.busy.remove(self.active.pop(job_id))
        self.changed.set()
        if not self.pending and not self.active:
            self.drained.set()

    def remove_pending(self, job_id: int) -> None:
        for entry in self.pending:
            if entry[0] == job_id:
                self.pending.remove(entry)
                if not self.pending and not self.active:
                    self.drained.set()
                break

    async def join(self) -> None:
        await self.drained.wait()


class Jobs:
    def __init__(self, settings: Settings, store: Store, runtime: AgentRuntime):
        self.settings = settings
        self.store = store
        self.runtime = runtime
        self.queue = SessionQueue(settings.queue_size)
        self.running: dict[int, asyncio.Task] = {}
        self.workers: list[asyncio.Task] = []
        self.accepting = True

    def start(self) -> None:
        self.store.recover()
        self.workers = [
            asyncio.create_task(self.worker(), name=f"worker-{index}")
            for index in range(self.settings.max_parallel_tasks)
        ]

    def submit(self, update_id: int, user_id: int, chat_id: int, text: str) -> bool:
        self.settings.authorize(user_id)
        if self.store.has_update(update_id):
            return False
        if not self.accepting:
            raise BotError("Бот завершує роботу. Надішліть запит після перезапуску.")
        if len(text) > self.settings.max_input_chars:
            raise BotError("Повідомлення завелике.")
        if self.queue.full():
            raise BotError("Черга заповнена. Спробуйте пізніше.")
        with self.store.transaction():
            if not self.store.enqueue(update_id, user_id, chat_id, text):
                return False
            self.store.notify(chat_id, f"Задачу {update_id} додано до черги. /cancel {update_id}")
        self.queue.put_nowait(update_id, (user_id, chat_id))
        return True

    def cancel(self, job_id: int, user_id: int, chat_id: int) -> str:
        self.settings.authorize(user_id)
        try:
            job = self.store.job(job_id)
        except KeyError as exc:
            raise BotError("Задачу не знайдено.") from exc
        if job["user_id"] != user_id or job["chat_id"] != chat_id:
            raise BotError("Доступ до задачі заборонено.")
        if job["status"] not in {"queued", "running"}:
            return "Задача вже завершена."
        if not self.store.finish(job_id, "cancelled", f"Задачу {job_id} скасовано."):
            return "Задача вже завершена."
        self.queue.remove_pending(job_id)
        task = self.running.get(job_id)
        if task:
            task.cancel()
        return "Скасування запитано."

    async def worker(self) -> None:
        while True:
            job_id = await self.queue.get()
            try:
                job = await self.claim(job_id)
                if job is None:
                    continue
                task = asyncio.create_task(self.execute(job))
                self.running[job_id] = task
                try:
                    await task
                except asyncio.CancelledError:
                    worker = asyncio.current_task()
                    if worker is not None and worker.cancelling():
                        raise
                finally:
                    self.running.pop(job_id, None)
            except sqlite3.Error as exc:
                logger.error(
                    "job.storage_failed", extra={"job_id": job_id, "error_type": type(exc).__name__}
                )
                try:
                    self.store.finish(
                        job_id, "interrupted", f"Задачу {job_id} перервано через помилку сховища."
                    )
                except sqlite3.Error:
                    # A subsequent startup recovery can terminate still-pending durable rows.
                    logger.error("job.storage_recovery_failed", extra={"job_id": job_id})
            finally:
                self.queue.task_done(job_id)

    async def claim(self, job_id: int) -> dict | None:
        for delay in (0.05, 0.15, None):
            try:
                return self.store.begin_job(job_id)
            except sqlite3.OperationalError as exc:
                code = getattr(exc, "sqlite_errorcode", 0)
                if delay is None or (code & 0xFF) not in {
                    sqlite3.SQLITE_BUSY,
                    sqlite3.SQLITE_LOCKED,
                }:
                    raise
                await asyncio.sleep(delay)
        return None

    async def execute(self, job: dict) -> None:
        job_id = job["id"]
        extra = {"job_id": job_id, "user_id": job["user_id"], "chat_id": job["chat_id"]}
        logger.info("job.started", extra=extra)
        try:
            result = await self.runtime.run(job["user_id"], job["chat_id"], job_id, job["text"])
            if self.store.finish(job_id, "done", result):
                logger.info("job.done", extra=extra)
        except asyncio.CancelledError:
            if self.store.job(job_id)["status"] != "cancelled":
                self.store.finish(job_id, "interrupted", f"Задачу {job_id} перервано.")
            raise
        except (BotError, TimeoutError) as exc:
            message = str(exc) if isinstance(exc, BotError) else "Перевищено час виконання задачі."
            self.store.finish(job_id, "failed", message)
            logger.warning("job.failed", extra={**extra, "error_type": type(exc).__name__})
        except Exception as exc:
            # External providers may include credentials/prompts in exception strings.
            logger.error("job.failed", extra={**extra, "error_type": type(exc).__name__})
            self.store.finish(
                job_id,
                "failed",
                "Помилка моделі або інструмента. Перевірте Ollama, пам’ять та /model; "
                "дії з побічними ефектами автоматично не повторюються.",
            )

    async def shutdown(self) -> None:
        self.accepting = False
        try:
            async with asyncio.timeout(self.settings.shutdown_timeout_seconds):
                await self.queue.join()
        except TimeoutError:
            pass  # Outstanding jobs below are explicitly interrupted, never silently retried.
        for worker in self.workers:
            worker.cancel()
        await asyncio.gather(*self.workers, return_exceptions=True)
        self.store.recover()
