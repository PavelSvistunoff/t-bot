import asyncio
import os
import time
from contextlib import AsyncExitStack

from t_bot.config import Settings
from t_bot.control import RestartControl
from t_bot.errors import BotError
from t_bot.extensions import Extensions
from t_bot.jobs import Jobs
from t_bot.ollama import Ollama
from t_bot.runtime import AgentRuntime
from t_bot.sandbox import Sandbox
from t_bot.store import Store
from t_bot.supervisor import RESTART_EXIT_CODE, process_lock, termination_signals
from t_bot.telegram import TelegramAdapter


async def run_worker(settings: Settings) -> int:
    settings.require_telegram()
    stop = asyncio.Event()
    with process_lock(settings.data_dir / "worker.lock"), termination_signals(stop):
        async with AsyncExitStack() as cleanup:
            store = Store(settings.data_dir / "state.sqlite3")
            cleanup.callback(store.close)
            started = time.time()
            store.set("worker_state", {"ready": False, "pid": os.getpid(), "started": started})
            cleanup.callback(
                lambda: store.set("worker_state", {"ready": False, "stopped": time.time()})
            )
            ollama = Ollama(settings.ollama_base_url, settings.model_timeout_seconds)
            cleanup.push_async_callback(ollama.close)
            sandbox = Sandbox(settings)
            extensions = Extensions(settings, store, sandbox, ollama)
            pending_restart = store.get("restart_pending")
            restart = RestartControl(settings, store, stop)
            runtime = AgentRuntime(settings, store, ollama, extensions, restart)
            cleanup.push_async_callback(runtime.close)
            jobs = Jobs(settings, store, runtime)
            adapter = TelegramAdapter(settings, store, ollama, extensions, jobs, restart)
            cleanup.push_async_callback(adapter.close)
            cleanup.push_async_callback(jobs.shutdown)
            cleanup.push_async_callback(adapter.stop_polling)
            cleanup.callback(setattr, jobs, "accepting", False)
            runtime.screenshot_sender = adapter.send_screenshot
            runtime.admin.approvals = adapter.approvals
            runtime.file_sender = adapter.send_file
            await extensions.team.recover(
                {(r.manifest.id, r.build_id): r.digest for r in extensions.records() if r.build_id}
            )
            jobs.start()
            await adapter.start()
            ready = await readiness_before_stop(stop, ollama, runtime, store, settings)
            if ready is None:
                return RESTART_EXIT_CODE if restart.requested else 0
            health = "готовий" if ready else "потребує налаштування моделі: /models, /model"
            store.set(
                "worker_state",
                {
                    "ready": ready,
                    "pid": os.getpid(),
                    "started": started,
                },
            )
            if pending_restart:
                with store.transaction():
                    store.notify(pending_restart["chat_id"], f"Перезапуск завершено. Бот {health}.")
                    if store.get("restart_pending") == pending_restart:
                        store.set("restart_pending", None)
            await stop.wait()
        return RESTART_EXIT_CODE if restart.requested else 0


async def readiness_before_stop(
    stop: asyncio.Event, ollama: Ollama, runtime: AgentRuntime, store: Store, settings: Settings
) -> bool | None:
    """Keep startup diagnostics interruptible without making model failures fatal."""

    async def probe() -> bool:
        try:
            await ollama.require_model(store.get("model:root", settings.default_model))
            runtime.build_agent()
            await runtime.sessions.get_session(
                app_name="t_bot", user_id="system", session_id="readiness"
            )
        except (BotError, ValueError):
            return False
        return True

    if stop.is_set():
        return None
    readiness = asyncio.create_task(probe())
    stopping = asyncio.create_task(stop.wait())
    try:
        await asyncio.wait((readiness, stopping), return_when=asyncio.FIRST_COMPLETED)
        return None if stop.is_set() else readiness.result()
    finally:
        for task in (readiness, stopping):
            if not task.done():
                task.cancel()
        await asyncio.gather(readiness, stopping, return_exceptions=True)
